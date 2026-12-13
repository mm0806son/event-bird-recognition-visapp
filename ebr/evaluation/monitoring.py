"""Evaluate confirmed alerts, latency and false alerts per annotated minute.

Records contain half-resolution boxes in xyxy order. Detector rows end
in score and class. Ground-truth rows end in class and optional track ID.
Class 0 denotes birds and class 1 denotes insects.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from ebr.evaluation.detection import overlap

FRAME_US = 33333
BIRD, INSECT = 0, 1
TOP_K = 100
NMS_IOU = 0.5
GATE_MIN_PX = 8.0
GATE_SIZE_FACTOR = 1.5
MAX_GAP = 2
BIRD_IOU = 0.5
INSECT_IOU = 0.3
IGNORE_IOA = 0.5
PRIMARY_M = 2
TAU_GRID = tuple([0.005] + [round(k / 100, 2) for k in range(1, 100)])
LATENCY_LIMITS_MS = (100, 200, 330)
PRED_TO_FULL_RES = 2.0
SIZE_EDGES_PX = (24.0, 32.0, 48.0)  # full-resolution sqrt(w*h) of the track median
STRATA = ('<24', '24-32', '32-48', '>=48')
FAR_STRATA = ('<24', '24-32')  # far birds: median size below 32 px

TrackKey = tuple[str, int, int]  # (sequence, segment_id, identity)
Box = tuple[float, float, float, float]


# Data preparation

@dataclass(frozen=True)
class Det:
    score: float
    box: Box
    track_id: Optional[int] = None


@dataclass
class Frame:
    sequence: str
    segment_id: int
    reference_us: int
    new_segment: bool
    bird_gt: list[tuple[TrackKey, Box]]
    insect_gt: list[Box]
    ignore: list[Box]
    dets: list[Det] = field(default_factory=list)  # sorted by descending score
    all_preds: list[tuple[float, Box, int]] = field(default_factory=list)  # (score, box, cls), top-100


@dataclass
class TrackInfo:
    sequence: str
    onset_us: int
    frames: int = 0
    sides: list[float] = field(default_factory=list)  # half-resolution sqrt(w*h) per frame

    @property
    def size_px(self) -> float:
        """Median full-resolution sqrt(w*h) over the track's GT boxes."""
        return PRED_TO_FULL_RES * statistics.median(self.sides)

    @property
    def stratum(self) -> str:
        return STRATA[bisect_right(SIZE_EDGES_PX, self.size_px)]


@dataclass
class Prepared:
    frames: list[Frame]
    tracks: dict[TrackKey, TrackInfo]
    minutes: float
    external: bool


def box_of(values: Sequence[float]) -> Box:
    return (float(values[0]), float(values[1]), float(values[2]), float(values[3]))


def center_in_box(inner: Box, outer: Box) -> bool:
    cx, cy = 0.5 * (inner[0] + inner[2]), 0.5 * (inner[1] + inner[3])
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def frame_scores(record: dict, score_source: str) -> list[float]:
    if score_source == 'pred':
        return [float(p[4]) for p in record['pred']]
    if score_source == 'alert_score':
        scores = record.get('alert_score')
        if scores is None or len(scores) != len(record['pred']):
            raise ValueError('alert_score missing or not parallel to pred')
        return [float(s) for s in scores]
    raise ValueError(f'Unknown score source: {score_source}')


def candidate_detections(record: dict, score_source: str, external: bool, min_tau: float) -> list[Det]:
    """Top-100 by score, bird class only, score >= min_tau, then per-frame suppression."""
    scores = frame_scores(record, score_source)
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:TOP_K]
    track_ids = record.get('track_id') if external else None
    if external and (track_ids is None or len(track_ids) != len(record['pred'])):
        raise ValueError('track_id missing or not parallel to pred')
    kept: list[Det] = []
    seen_ids: set[int] = set()
    for i in order:
        pred = record['pred'][i]
        if int(pred[5]) != BIRD or scores[i] < min_tau:
            continue
        box = box_of(pred)
        if external:
            tid = track_ids[i]
            if tid is None or tid in seen_ids:
                continue
            seen_ids.add(tid)
            kept.append(Det(scores[i], box, int(tid)))
        elif all(overlap(box, k.box) < NMS_IOU for k in kept):
            kept.append(Det(scores[i], box))
    return kept


def all_predictions(record: dict, score_source: str) -> list[tuple[float, Box, int]]:
    """Top-100 predictions of both classes with score >= the lowest grid tau."""
    scores = frame_scores(record, score_source)
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:TOP_K]
    return [(scores[i], box_of(record['pred'][i]), int(record['pred'][i][5]))
            for i in order if scores[i] >= TAU_GRID[0]]


def prepare(records: Sequence[dict], score_source: str = 'pred', tracker: str = 'internal') -> Prepared:
    """Sort frames, mark causal reset boundaries, collect GT tracks and candidates."""
    if tracker not in ('internal', 'external'):
        raise ValueError(f'Unknown tracker: {tracker}')
    external = tracker == 'external'
    order = sorted(range(len(records)),
                   key=lambda i: (records[i]['sequence'], records[i]['meta']['reference_us']))
    frames: list[Frame] = []
    tracks: dict[TrackKey, TrackInfo] = {}
    previous: Optional[tuple[str, float]] = None
    for index in order:
        record = records[index]
        meta = record['meta']
        sequence = record['sequence']
        now = float(meta['reference_us'])
        new_segment = (previous is None or previous[0] != sequence or bool(meta.get('reset_before'))
                       or abs(now - previous[1] - FRAME_US) > 1.0)
        previous = (sequence, now)
        segment = int(meta['segment_id'])
        bird_gt: list[tuple[TrackKey, Box]] = []
        insect_gt: list[Box] = []
        for g in record['gt']:
            if int(g[4]) == BIRD:
                if len(g) < 6:
                    raise ValueError('Bird GT without identity; attach identities first')
                key = (sequence, segment, int(g[5]))
                bird_gt.append((key, box_of(g)))
                info = tracks.setdefault(key, TrackInfo(sequence, int(meta['reference_us'])))
                info.frames += 1
                info.sides.append(math.sqrt(max(0.0, (g[2] - g[0]) * (g[3] - g[1]))))
            else:
                insect_gt.append(box_of(g))
        frames.append(Frame(sequence, segment, int(meta['reference_us']), new_segment, bird_gt,
                            insect_gt, [box_of(b) for b in record['ignore']],
                            candidate_detections(record, score_source, external, TAU_GRID[0]),
                            all_predictions(record, score_source)))
    return Prepared(frames, tracks, len(frames) * FRAME_US / 6e7, external)


def attach_identities(records: Sequence[dict], annotation_frames: dict[str, list[dict]]) -> list[dict]:
    """Return records whose GT rows carry the annotation identity as sixth element.

    Match boxes within each recording, frame and class. Each annotation
    can supply one identity, allowing for rounding to half-resolution pixels.
    """
    from ebr.data.dataset import scaled_box
    out = []
    for record in records:
        if all(len(g) >= 6 for g in record['gt']):
            out.append(record)
            continue
        meta = record['meta']
        frame = annotation_frames[record['sequence']][int(meta['frame_index'])]
        if frame['reference_us'] != meta['reference_us'] or frame['segment_id'] != meta['segment_id']:
            raise ValueError(f"Annotation frame mismatch: {record['sequence']} {meta['frame_index']}")
        rows = [(scaled_box(r['box']), r['category'] - 1, r['identity'])
                for r in frame['rows'] if r['category'] != -1]
        if len(rows) != len(record['gt']):
            raise ValueError(f"GT count differs from annotations: {record['sequence']} {meta['frame_index']}")
        used: set[int] = set()
        gt = []
        for g in record['gt']:
            best, best_d = None, math.inf
            for j, (box, cls, _) in enumerate(rows):
                if j in used or cls != int(g[4]):
                    continue
                d = max(abs(a - b) for a, b in zip(box, g[:4]))
                if d < best_d:
                    best, best_d = j, d
            if best is None or best_d > 1e-2:
                raise ValueError(f"GT box not found in annotations: {record['sequence']} {meta['frame_index']}")
            used.add(best)
            gt.append(list(g[:5]) + [rows[best][2]])
        out.append(dict(record, gt=gt))
    return out


# Causal chains

@dataclass
class Entry:
    pos: int           # index into Prepared.frames
    box: Box
    run: int           # consecutive detections ending here


@dataclass
class Chain:
    sequence: str
    entries: list[Entry] = field(default_factory=list)
    key: Optional[int] = None  # external track id

    def predicted_center(self, now: int) -> tuple[float, float]:
        last = self.entries[-1]
        lx, ly = 0.5 * (last.box[0] + last.box[2]), 0.5 * (last.box[1] + last.box[3])
        if len(self.entries) >= 2:
            prev = self.entries[-2]
            px, py = 0.5 * (prev.box[0] + prev.box[2]), 0.5 * (prev.box[1] + prev.box[3])
            span = last.pos - prev.pos
            vx, vy = (lx - px) / span, (ly - py) / span
        else:
            vx = vy = 0.0
        ahead = now - last.pos
        return lx + vx * ahead, ly + vy * ahead


def box_size(box: Box) -> float:
    return math.sqrt(max(1.0, (box[2] - box[0]) * (box[3] - box[1])))


def match_detections(active: Sequence[Chain], detections: Sequence[Det], pos: int) -> dict[int, int]:
    """Match predicted centers to detections in increasing order of distance.

    Break ties by chain and detection index so offline and streaming alerts agree.
    """
    pairs = []
    for k, chain in enumerate(active):
        px, py = chain.predicted_center(pos)
        gate = max(GATE_MIN_PX, GATE_SIZE_FACTOR * box_size(chain.entries[-1].box))
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det.box
            distance = math.hypot((x1 + x2) / 2 - px, (y1 + y2) / 2 - py)
            if distance <= gate:
                pairs.append((distance, k, i))

    assigned: dict[int, int] = {}
    used_chains: set[int] = set()
    for _, k, i in sorted(pairs):
        if k not in used_chains and i not in assigned:
            used_chains.add(k)
            assigned[i] = k
    return assigned


def build_chains(prepared: Prepared, tau: float, max_gap: int = MAX_GAP) -> list[Chain]:
    """Causal chains of bird candidates with score >= tau; independent of m."""
    finished: list[Chain] = []
    active: list[Chain] = []
    for pos, frame in enumerate(prepared.frames):
        if frame.new_segment:
            finished.extend(active)
            active = []
        dets = [d for d in frame.dets if d.score >= tau]
        # Retire chains that exceeded the allowed number of missed frames.
        keep = []
        for chain in active:
            if pos - chain.entries[-1].pos - 1 > max_gap:
                finished.append(chain)
            else:
                keep.append(chain)
        active = keep
        if prepared.external:
            by_key = {c.key: k for k, c in enumerate(active)}
            assigned = {i: by_key[d.track_id] for i, d in enumerate(dets) if d.track_id in by_key}
        else:
            assigned = match_detections(active, dets, pos)
        for i, d in enumerate(dets):
            if i in assigned:
                chain = active[assigned[i]]
                run = chain.entries[-1].run + 1 if chain.entries[-1].pos == pos - 1 else 1
                chain.entries.append(Entry(pos, d.box, run))
            else:
                chain = Chain(frame.sequence, [Entry(pos, d.box, 1)], d.track_id)
                active.append(chain)
    finished.extend(active)
    return finished


# Labelling and summary

BIRD_L, INSECT_L, IGNORE_L, BACKGROUND_L = 'bird', 'insect', 'ignore', 'background'


@dataclass
class EntryLabel:
    label: str
    hit_tracks: tuple[TrackKey, ...]    # bird tracks with IoU >= 0.5
    loose_tracks: tuple[TrackKey, ...]  # bird tracks whose box contains the alert centre


def label_entry(frame: Frame, box: Box) -> EntryLabel:
    hits = tuple(k for k, g in frame.bird_gt if overlap(box, g) >= BIRD_IOU)
    loose = tuple(k for k, g in frame.bird_gt if center_in_box(box, g))
    if hits:
        label = BIRD_L
    elif any(overlap(box, g) >= INSECT_IOU for g in frame.insect_gt):
        label = INSECT_L
    elif any(overlap(box, ig, True) >= IGNORE_IOA for ig in frame.ignore):
        label = IGNORE_L
    else:
        label = BACKGROUND_L
    return EntryLabel(label, hits, loose)


def label_chains(prepared: Prepared, chains: Sequence[Chain]) -> list[list[EntryLabel]]:
    return [[label_entry(prepared.frames[e.pos], e.box) for e in chain.entries] for chain in chains]


def episode_class(labels: Sequence[str]) -> str:
    """bird if any bird frame; else majority of insect/ignore/background (ties: insect > ignore > background)."""
    if BIRD_L in labels:
        return BIRD_L
    counts = {name: labels.count(name) for name in (INSECT_L, IGNORE_L, BACKGROUND_L)}
    return max(counts, key=lambda name: (counts[name], -(INSECT_L, IGNORE_L, BACKGROUND_L).index(name)))


def quantile(values: Sequence[float], q: float) -> float:
    return statistics.quantiles(values, n=4, method='inclusive')[q] if len(values) > 1 else values[0]


def alert_outcomes(chains: Sequence[Chain], labels: Sequence[Sequence[EntryLabel]], m: int,
                   sequence: Optional[str] = None) -> tuple[int, dict[str, int], dict[TrackKey, int], dict[TrackKey, int]]:
    """Alert count, episode classes, and the first correct alert frame per GT bird track."""
    first_hit: dict[TrackKey, int] = {}
    first_loose: dict[TrackKey, int] = {}
    counts = {BIRD_L: 0, INSECT_L: 0, IGNORE_L: 0, BACKGROUND_L: 0}
    alerts = 0
    for chain, chain_labels in zip(chains, labels):
        if sequence is not None and chain.sequence != sequence:
            continue
        start = next((i for i, e in enumerate(chain.entries) if e.run >= m), None)
        if start is None:
            continue
        alerts += 1
        alerted = chain_labels[start:]
        counts[episode_class([l.label for l in alerted])] += 1
        for entry, lab in zip(chain.entries[start:], alerted):
            for key in lab.hit_tracks:
                first_hit[key] = min(first_hit.get(key, entry.pos), entry.pos)
            for key in lab.loose_tracks:
                first_loose[key] = min(first_loose.get(key, entry.pos), entry.pos)
    return alerts, counts, first_hit, first_loose


def track_latencies(prepared: Prepared, first: dict[TrackKey, int], keys: Iterable[TrackKey]) -> list[float]:
    """Latency in ms from track onset to first correct alert, for the discovered tracks among keys."""
    return [(prepared.frames[first[k]].reference_us - prepared.tracks[k].onset_us) / 1000.0
            for k in keys if k in first]


def latency_stats(lat: Sequence[float]) -> dict[str, Any]:
    return dict(latency_median_ms=statistics.median(lat) if lat else None,
                latency_q1_ms=quantile(lat, 0) if lat else None,
                latency_q3_ms=quantile(lat, 2) if lat else None)


def summarize(prepared: Prepared, chains: Sequence[Chain], labels: Sequence[Sequence[EntryLabel]],
              m: int, tau: float, sequence: Optional[str] = None) -> dict[str, Any]:
    """Monitoring metrics for one (tau, m); optionally restricted to one recording."""
    tracks = {k: t for k, t in prepared.tracks.items() if sequence is None or t.sequence == sequence}
    minutes = (prepared.minutes if sequence is None else
               sum(f.sequence == sequence for f in prepared.frames) * FRAME_US / 6e7)
    alerts, counts, first_hit, first_loose = alert_outcomes(chains, labels, m, sequence)
    lat = track_latencies(prepared, first_hit, tracks)
    lat_loose = track_latencies(prepared, first_loose, tracks)
    far = [k for k, t in tracks.items() if t.stratum in FAR_STRATA]
    far_lat = track_latencies(prepared, first_hit, far)
    total_tracks = len(tracks)

    def rate(n: float, total: int = total_tracks) -> Optional[float]:
        return n / total if total else None

    def per_min(n: int) -> Optional[float]:
        return n / minutes if minutes else None

    row: dict[str, Any] = dict(
        tau=tau, m=m, alerts=alerts, true_alerts=counts[BIRD_L],
        fa_insect=counts[INSECT_L], fa_background=counts[BACKGROUND_L],
        ignored_episodes=counts[IGNORE_L],
        fa_insect_per_min=per_min(counts[INSECT_L]), fa_background_per_min=per_min(counts[BACKGROUND_L]),
        fa_total_per_min=per_min(counts[INSECT_L] + counts[BACKGROUND_L]),
        bird_tracks=total_tracks, tracks_shorter_than_m=sum(t.frames < m for t in tracks.values()),
        discovered=len(lat), discovery=rate(len(lat)),
        discovered_loose=len(lat_loose), discovery_loose=rate(len(lat_loose)),
        far_tracks=len(far), far_discovered=len(far_lat), far_discovery=rate(len(far_lat), len(far)),
        far_latency_median_ms=statistics.median(far_lat) if far_lat else None,
        duplicate_true_alerts=max(0, counts[BIRD_L] - len(lat)), **latency_stats(lat))
    for limit in LATENCY_LIMITS_MS:
        row[f'discovery_{limit}ms'] = rate(sum(x <= limit for x in lat))
    return row


SPLIT_ROLES = ('validation', 'test_final')


def load_records(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        payload = json.load(stream)
    records = payload.get('records') if isinstance(payload, dict) else payload
    if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
        raise ValueError('Expected a records list or a metadata/records export envelope')
    return records


def annotation_frames(data: Path, split: Path, role: str = 'validation') -> dict[str, list[dict]]:
    """Load the annotated frames of one evaluation split."""
    if role == 'validation':
        from ebr.data.dataset import load_sequences
        datasets = load_sequences(data, split, 'validation')
    elif role == 'test_final':
        from ebr.data.dataset import load_test_final
        datasets = load_test_final(data, split)
    else:
        raise ValueError(f'Unknown split role: {role}')
    return {d.sequence_id: d.frames for d in datasets}
