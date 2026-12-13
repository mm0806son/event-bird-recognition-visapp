"""Track detections and confirm alerts one event window at a time."""
from __future__ import annotations

import math

from ebr.evaluation import monitoring as mon
from ebr.tracking import association


def fast_groups(preds: list[list[float]]) -> list[association.Group]:
    """Equivalent greedy grouping with one vectorized pairwise IoU matrix."""
    import numpy as np
    if not preds:
        return []
    boxes = np.asarray(preds, dtype=np.float64)[:, :4]
    extent = np.maximum(0., np.minimum(boxes[:, None, 2:], boxes[None, :, 2:]) -
                        np.maximum(boxes[:, None, :2], boxes[None, :, :2]))
    inter = extent[:, :, 0] * extent[:, :, 1]
    areas = np.maximum(0., boxes[:, 2]-boxes[:, 0]) * np.maximum(0., boxes[:, 3]-boxes[:, 1])
    ious = inter / np.maximum(areas[:, None] + areas[None, :] - inter, 1e-12)
    groups, representatives = [], []
    for i, pred in enumerate(preds):
        if pred[4] >= association.TAU_ASSOC:
            matches = np.flatnonzero(ious[representatives, i] >= association.NMS_IOU)
            matches = [j for j in matches if groups[j].rep[4] >= association.TAU_ASSOC]
            if matches:
                groups[matches[0]].members.append(i)
            else:
                groups.append(association.Group([i], list(pred), association.SCORE_FLOOR, association.SCORE_FLOOR))
                representatives.append(i)
        else:
            groups.append(association.Group([i], list(pred), association.SCORE_FLOOR, association.SCORE_FLOOR))
            representatives.append(i)
    for group in groups:
        for i in group.members:
            if int(preds[i][5]) == association.BIRD:
                group.s_bird = max(group.s_bird, preds[i][4])
            else:
                group.s_insect = max(group.s_insect, preds[i][4])
    return groups


class OnlineSmoother:
    """Update the active tracks from the latest detector output."""

    def __init__(self, vectorized: bool = False) -> None:
        self.vectorized = vectorized
        self.tracks: list[association.Track] = []
        self.next_id = 0

    def step(self, predictions: list[list[float]], now: float) -> list[list[float]]:
        preds = association.frame_predictions({'pred': predictions})
        groups = fast_groups(preds) if self.vectorized else association.group_predictions(preds)
        assigned: set[int] = set()
        centers = [track.predicted_center(now) for track in self.tracks]
        gates = [max(association.GATE_MIN_PX, association.GATE_SIZE_FACTOR * t.recent[-1].box.size) for t in self.tracks]
        distances = None
        if self.vectorized and self.tracks and groups:
            import numpy as np
            xy = np.asarray(centers)
            group_xy = np.asarray([[(g.rep[0]+g.rep[2])/2, (g.rep[1]+g.rep[3])/2] for g in groups])
            delta = group_xy[:, None, :] - xy[None, :, :]
            distances = np.hypot(delta[:, :, 0], delta[:, :, 1])
            distances[distances > np.asarray(gates)[None, :]] = np.inf
        for group_index, group in enumerate(groups):
            obs = association.Observation(now, association.TrackBox(now, *group.rep[:4]),
                                  group.s_bird, group.s_insect)
            if group.rep[4] < association.TAU_ASSOC:
                group.window = [obs]
                continue
            best, best_d = None, math.inf
            if distances is not None:
                candidates = distances[group_index].copy()
                for used_index in assigned:
                    if used_index < len(candidates):
                        candidates[used_index] = math.inf
                index = int(candidates.argmin())
                if math.isfinite(candidates[index]):
                    best = index
            elif not self.vectorized:
                cx, cy = obs.box.cx, obs.box.cy
                for index, track in enumerate(self.tracks):
                    if index in assigned:
                        continue
                    px, py = centers[index]
                    gate = gates[index]
                    distance = math.hypot(cx - px, cy - py)
                    if distance <= gate and distance < best_d:
                        best, best_d = index, distance
            if best is None:
                if group.rep[4] < association.TAU_NEW:
                    group.window = [obs]
                    continue
                self.tracks.append(association.Track(self.next_id, now, []))
                centers.append((obs.box.cx, obs.box.cy))
                gates.append(max(association.GATE_MIN_PX, association.GATE_SIZE_FACTOR * obs.box.size))
                self.next_id += 1
                best = len(self.tracks) - 1
            assigned.add(best)
            track = self.tracks[best]
            track.recent.append(obs)
            limit = now - association.MAX_WINDOW_FRAMES * association.FRAME_US - association.HORIZON_TOLERANCE_US
            track.recent = [o for o in track.recent if o.t_us >= limit]
            track.missed = 0
            group.window = list(track.recent)
        survivors = []
        for index, track in enumerate(self.tracks):
            if index not in assigned:
                track.missed += 1
            if track.missed <= association.MAX_MISSED:
                survivors.append(track)
        self.tracks = survivors
        return association.smooth_predictions(preds, groups)


class OnlineAlerts:
    """Emit one trigger per chain after two consecutive bird detections."""

    def __init__(self, tau: float) -> None:
        self.tau = tau
        self.active: list[mon.Chain] = []
        self.confirmed: set[int] = set()
        self.next_id = 0
        self.pos = -1

    def step(self, predictions: list[list[float]]) -> list[dict]:
        self.pos += 1
        pos = self.pos
        dets = mon.candidate_detections({'pred': predictions}, 'pred', False, mon.TAU_GRID[0])
        dets = [d for d in dets if d.score >= self.tau]
        self.active = [c for c in self.active if pos - c.entries[-1].pos - 1 <= mon.MAX_GAP]
        live = {c.key for c in self.active}
        self.confirmed.intersection_update(live)
        assigned = mon.match_detections(self.active, dets, pos)
        output = []
        for i, det in enumerate(dets):
            if i in assigned:
                chain = self.active[assigned[i]]
                run = chain.entries[-1].run + 1 if chain.entries[-1].pos == pos - 1 else 1
                chain.entries.append(mon.Entry(pos, det.box, run))
                chain.entries = chain.entries[-2:]
            else:
                chain = mon.Chain('', [mon.Entry(pos, det.box, 1)], self.next_id)
                self.next_id += 1
                self.active.append(chain)
            trigger = chain.key not in self.confirmed and chain.entries[-1].run >= mon.PRIMARY_M
            if trigger:
                self.confirmed.add(chain.key)
            if chain.key in self.confirmed:
                output.append(dict(track_id=chain.key, box=list(det.box), trigger=trigger))
        return output
