"""Causal grouping, motion prediction and class-score smoothing."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional, Sequence

from ebr.evaluation.detection import evaluate, overlap

FRAME_US = 33333.0
HORIZON_TOLERANCE_US = 1000.0
SMOOTH_FRAMES = 6
BIRD, INSECT, BACKGROUND = 0, 1, 2
TOP_K = 100
TAU_ASSOC = 0.01
TAU_NEW = 0.05
NMS_IOU = 0.5
GATE_MIN_PX = 8.0
GATE_SIZE_FACTOR = 1.5
MAX_MISSED = 2
MAX_WINDOW_FRAMES = 10
SCORE_FLOOR = 1e-3
PRED_TO_FULL_RES = 2.0


@dataclass(frozen=True)
class TrackBox:
    """One axis-aligned box of one track at reference time t_us."""

    t_us: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def size(self) -> float:
        """Geometric-mean side length, floored at 1 px."""
        return math.sqrt(max(1.0, self.width * self.height))


@dataclass(frozen=True)
class Observation:
    t_us: float
    box: TrackBox            # half-resolution coordinates
    s_bird: float
    s_insect: float


@dataclass
class Group:
    members: list[int]                       # indices into the frame's top-100 predictions
    rep: list[float]                         # representative prediction
    s_bird: float
    s_insect: float
    track_id: Optional[int] = None
    window: list[Observation] = field(default_factory=list)  # <= MAX_WINDOW_FRAMES back, incl. now
    age_frames: float = 0.0


@dataclass
class Track:
    track_id: int
    birth_us: float
    recent: list[Observation]
    missed: int = 0

    def predicted_center(self, now_us: float) -> tuple[float, float]:
        last = self.recent[-1].box
        vx = vy = 0.0
        if len(self.recent) >= 2:
            prev = self.recent[-2].box
            dt = last.t_us - prev.t_us
            vx, vy = (last.cx - prev.cx) / dt, (last.cy - prev.cy) / dt
        ahead = now_us - last.t_us
        return last.cx + vx * ahead, last.cy + vy * ahead


def frame_predictions(record: dict) -> list[list[float]]:
    """Top-100 predictions by score, as evaluate() truncates them."""
    return sorted(record['pred'], key=lambda p: -p[4])[:TOP_K]


def group_predictions(preds: Sequence[Sequence[float]], nms_iou: float = NMS_IOU) -> list[Group]:
    """Class-agnostic greedy NMS grouping; suppressed predictions join the suppressor's group."""
    groups: list[Group] = []
    for i, p in enumerate(preds):
        if p[4] >= TAU_ASSOC:
            for g in groups:
                if g.rep[4] >= TAU_ASSOC and overlap(g.rep[:4], p[:4]) >= nms_iou:
                    g.members.append(i)
                    break
            else:
                groups.append(Group([i], list(p), SCORE_FLOOR, SCORE_FLOOR))
        else:
            groups.append(Group([i], list(p), SCORE_FLOOR, SCORE_FLOOR))
    for g in groups:
        for i in g.members:
            p = preds[i]
            if int(p[5]) == BIRD:
                g.s_bird = max(g.s_bird, p[4])
            else:
                g.s_insect = max(g.s_insect, p[4])
    return groups


def observe(records: Sequence[dict]) -> list[tuple[list[list[float]], list[Group]]]:
    """Group and causally track every record; returns per record (top-100 preds, groups)."""
    out: list = [None] * len(records)
    order = sorted(range(len(records)), key=lambda i: (records[i]['sequence'],
                                                        records[i]['meta']['reference_us']))
    tracks: list[Track] = []
    next_id = 0
    previous: Optional[tuple[str, float]] = None
    for index in order:
        record = records[index]
        now = float(record['meta']['reference_us'])
        seq = record['sequence']
        if (previous is None or previous[0] != seq or record['meta'].get('reset_before')
                or abs(now - previous[1] - FRAME_US) > 1.0):
            tracks = []
        previous = (seq, now)
        preds = frame_predictions(record)
        groups = group_predictions(preds)
        assigned: set[int] = set()
        for g in groups:  # descending representative score
            obs = Observation(now, TrackBox(now, *g.rep[:4]), g.s_bird, g.s_insect)
            if g.rep[4] < TAU_ASSOC:
                g.window = [obs]
                continue
            best, best_d = None, math.inf
            for k, track in enumerate(tracks):
                if k in assigned:
                    continue
                px, py = track.predicted_center(now)
                gate = max(GATE_MIN_PX, GATE_SIZE_FACTOR * track.recent[-1].box.size)
                d = math.hypot(obs.box.cx - px, obs.box.cy - py)
                if d <= gate and d < best_d:
                    best, best_d = k, d
            if best is None:
                if g.rep[4] < TAU_NEW:
                    g.window = [obs]
                    continue
                tracks.append(Track(next_id, now, []))
                next_id += 1
                best = len(tracks) - 1
            assigned.add(best)
            track = tracks[best]
            track.recent.append(obs)
            limit = now - MAX_WINDOW_FRAMES * FRAME_US - HORIZON_TOLERANCE_US
            track.recent = [o for o in track.recent if o.t_us >= limit]
            track.missed = 0
            g.track_id = track.track_id
            g.window = list(track.recent)
            g.age_frames = (now - track.birth_us) / FRAME_US
        survivors = []
        for k, track in enumerate(tracks):
            if k not in assigned:
                track.missed += 1
            if track.missed <= MAX_MISSED:
                survivors.append(track)
        tracks = survivors
        out[index] = (preds, groups)
    return out


def _base_record(record: dict, preds, new_preds, groups) -> dict:
    track_ids: list[Optional[int]] = [None] * len(preds)
    for g in groups:
        for i in g.members:
            track_ids[i] = g.track_id
    return dict(sequence=record['sequence'], meta=record['meta'], pred=new_preds,
                gt=record['gt'], ignore=record['ignore'], pred_track_id=track_ids)


def smooth_predictions(preds: Sequence[Sequence[float]], groups: Sequence[Group]) -> list[list[float]]:
    """Fuse each class score with the mean score of its track over the recent window."""
    updated = [list(p) for p in preds]
    for group in groups:
        now = group.window[-1].t_us
        start = now - SMOOTH_FRAMES * FRAME_US - HORIZON_TOLERANCE_US
        recent = [o for o in group.window if o.t_us >= start]
        means = (sum(o.s_bird for o in recent) / len(recent),
                 sum(o.s_insect for o in recent) / len(recent))
        for i in group.members:
            updated[i][4] = math.sqrt(preds[i][4] * means[int(preds[i][5])])
    return updated


def smooth(records: list[dict]) -> list[dict]:
    """Fuse the current confidence with the recent mean for the same class."""
    result = []
    for record, (preds, groups) in zip(records, observe(records), strict=True):
        updated = smooth_predictions(preds, groups)
        result.append(_base_record(record, preds, updated, groups))
    return result


def _full_size(box: Sequence[float]) -> float:
    return PRED_TO_FULL_RES * math.sqrt(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))


def size_bin_ap(records: Sequence[dict], lo: float, hi: float) -> Optional[float]:
    """Bird AP50 with out-of-bin bird GT moved to ignore (other predictions still count)."""
    binned = []
    for r in records:
        gt, ignore = [], list(r['ignore'])
        for g in r['gt']:
            if int(g[4]) == BIRD and not lo <= _full_size(g) < hi:
                ignore.append(list(g[:4]))
            else:
                gt.append(g)
        binned.append(dict(pred=r['pred'], gt=gt, ignore=ignore))
    return evaluate(binned)['bird']['AP50']
