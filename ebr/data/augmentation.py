"""Paste transformed bird trajectories into raw event windows before binning.

The seed, epoch, recording and chunk determine the sampled training examples.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import re
import statistics
from typing import Any, Sequence

FRAME_US = 33333
HALF_WINDOW_US = 16666.5
FORMAT_KEYS = ('x', 'y', 't', 'p', 'frame_t', 'frame_cx', 'frame_cy', 'frame_w', 'frame_h',
               'frame_interpolated')
PASTE_IDENTITY_BASE = -1000
# Condition R uses [1, 2]; condition R2 (density matched) uses [2, 3.7].
MAX_KEEP_EXPONENT = 4.0


# --------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class AugmentParams:
    chunk_probability: float
    paste_count_probabilities: tuple[tuple[int, float], ...]
    scale_range: tuple[float, float]
    keep_exponent_range: tuple[float, float]
    flip_probability: float
    min_box_side_px: float
    max_box_sqrt_area_px: float
    min_visible_events: int
    border_margin_px: float
    gt_clearance_px: float
    placement_attempts: int
    track_attempts: int
    sensor_wh: tuple[int, int]
    visibility_resamples: int = 0
    label_margin_px: float = 0.0
    placement_label_margin_px: float = 0.0

    @property
    def max_sqrt_area(self) -> float:
        return math.inf if self.max_box_sqrt_area_px is None else self.max_box_sqrt_area_px

    @classmethod
    def from_config(cls, block: dict) -> 'AugmentParams':
        if block.get('name') != 'far_bird_paste_v1' or block.get('apply_to') != 'train_only':
            raise ValueError('Expected far_bird_paste_v1 with apply_to=train_only')
        counts = tuple(sorted((int(k), float(v))
                              for k, v in block['paste_count_probabilities'].items()))
        params = cls(
            chunk_probability=float(block['chunk_probability']),
            paste_count_probabilities=counts,
            scale_range=tuple(float(v) for v in block['scale_log_uniform']),
            keep_exponent_range=tuple(float(v) for v in block['keep_exponent_uniform']),
            flip_probability=float(block['horizontal_flip_probability']),
            min_box_side_px=float(block['min_box_side_px']),
            max_box_sqrt_area_px=(None if block['max_box_sqrt_area_px'] is None
                                  else float(block['max_box_sqrt_area_px'])),
            min_visible_events=int(block['min_visible_events']),
            border_margin_px=float(block['border_margin_px']),
            gt_clearance_px=float(block['gt_clearance_px']),
            placement_attempts=int(block['placement_attempts']),
            track_attempts=int(block['track_attempts']),
            sensor_wh=tuple(int(v) for v in block['sensor_wh']),
            visibility_resamples=int(block.get('visibility_resamples', 0)),
            label_margin_px=float(block.get('label_margin_px', 0.0)),
            placement_label_margin_px=float(block.get('placement_label_margin_px', 0.0)))
        lo, hi = params.scale_range
        g_lo, g_hi = params.keep_exponent_range
        if not 0 < lo <= hi <= 1:
            raise ValueError('Scale range must satisfy 0 < lo <= hi <= 1')
        if not 1.0 <= g_lo <= g_hi <= MAX_KEEP_EXPONENT:
            raise ValueError('Keep exponent must lie in [1, 4] (keep between s^4 and s)')
        if params.visibility_resamples < 0:
            raise ValueError('visibility_resamples must be >= 0')
        if not 0 <= params.label_margin_px <= 32:
            raise ValueError('label_margin_px must lie in [0, 32]')
        if not 0 <= params.placement_label_margin_px <= 32:
            raise ValueError('placement_label_margin_px must lie in [0, 32]')
        if not 0 <= params.chunk_probability <= 1 or not 0 <= params.flip_probability <= 1:
            raise ValueError('Invalid probability')
        if abs(sum(p for _, p in counts) - 1) > 1e-9 or any(k < 1 for k, _ in counts):
            raise ValueError('Paste count probabilities must sum to 1 over counts >= 1')
        if params.sensor_wh != (1280, 720):
            raise ValueError('EV-Flying sensor is 1280x720')
        return params


# --------------------------------------------------------------------------- pure helpers
def chunk_rng(seed: int, epoch: int, sequence_index: int, chunk_start: int) -> random.Random:
    """Derive a repeatable random stream for one training chunk."""
    return random.Random(f'farbird:v1:{seed}:{epoch}:{sequence_index}:{chunk_start}')


def log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def keep_probability(scale: float, exponent: float) -> float:
    """Event keep rate s**gamma (R: gamma in [1, 2]; R2: [2, 3.7]; s = 1 gives 1)."""
    if not 0 < scale <= 1 or not 1 <= exponent <= MAX_KEEP_EXPONENT:
        raise ValueError('Invalid scale or exponent')
    return scale ** exponent


@dataclass(frozen=True)
class TrackMeta:
    """Per-frame box trajectory of one bank track (pure Python, for planning)."""
    track_id: str
    frame_cx: tuple[float, ...]
    frame_cy: tuple[float, ...]
    frame_w: tuple[float, ...]
    frame_h: tuple[float, ...]

    @property
    def n_frames(self) -> int:
        return len(self.frame_cx)


def paste_boxes(meta: TrackMeta, k0: int, n: int, scale: float, flip: int,
                center: tuple[float, float]) -> list[list[float]]:
    """Full-resolution xyxy GT boxes of a pasted track for chunk frames 0..n-1.

    Trajectory displacement and box size are both multiplied by `scale`, so
    the speed in body lengths per second is preserved.
    """
    if flip not in (-1, 1):
        raise ValueError('flip must be +1 or -1')
    boxes = []
    for j in range(n):
        k = k0 + j
        cx = center[0] + scale * flip * (meta.frame_cx[k] - meta.frame_cx[k0])
        cy = center[1] + scale * (meta.frame_cy[k] - meta.frame_cy[k0])
        w, h = scale * meta.frame_w[k], scale * meta.frame_h[k]
        boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return boxes


def label_box(box: Sequence[float], scale: float, margin_px: float,
              sensor_wh: tuple[int, int]) -> list[float]:
    """GT box written for a pasted bird (full resolution xyxy).

    Human EV-Flying boxes are the event extent plus a near-constant margin, so
    scaling the whole source box by s also shrinks that margin. With margin_px
    = alpha the label keeps it: w' = s*w + (1 - s)*alpha (same for h), centred
    and clipped to the sensor. Planning, placement and events still use the
    scaled box, so alpha = 0 returns it unchanged and alpha > 0 changes labels only.
    """
    if margin_px == 0:
        return list(box)
    grow = (1.0 - scale) * margin_px / 2.0
    return [max(0.0, box[0] - grow), max(0.0, box[1] - grow),
            min(float(sensor_wh[0]), box[2] + grow), min(float(sensor_wh[1]), box[3] + grow)]


def placement_range(meta: TrackMeta, k0: int, n: int, scale: float, flip: int,
                    margin: float, sensor_wh: tuple[int, int]) -> tuple[float, float, float, float] | None:
    """Range of chunk-frame-0 centres keeping every pasted box inside the sensor."""
    rel = paste_boxes(meta, k0, n, scale, flip, (0.0, 0.0))
    x_lo = margin - min(b[0] for b in rel)
    x_hi = sensor_wh[0] - margin - max(b[2] for b in rel)
    y_lo = margin - min(b[1] for b in rel)
    y_hi = sensor_wh[1] - margin - max(b[3] for b in rel)
    if x_lo > x_hi or y_lo > y_hi:
        return None
    return x_lo, x_hi, y_lo, y_hi


def boxes_clear(a: Sequence[float], b: Sequence[float], clearance: float) -> bool:
    """True when the boxes are separated by at least `clearance` px (no overlap)."""
    return (a[2] + clearance <= b[0] or b[2] + clearance <= a[0]
            or a[3] + clearance <= b[1] or b[3] + clearance <= a[1])


@dataclass(frozen=True)
class PastePlan:
    track_index: int
    k0: int
    scale: float
    exponent: float
    keep: float
    flip: int
    center: tuple[float, float]
    boxes: tuple[tuple[float, ...], ...]
    thinning_seed: int
    identity: int


def plan_chunk(rng: random.Random, tracks: Sequence[TrackMeta], params: AugmentParams,
               n_frames: int, existing: Sequence[Sequence[Sequence[float]]]) -> list[PastePlan]:
    """Decide pastes for one chunk; `existing[j]` are all GT/ignore boxes of chunk frame j."""
    if len(existing) != n_frames:
        raise ValueError('Existing boxes must be given per chunk frame')
    if rng.random() >= params.chunk_probability:
        return []
    draw, count = rng.random(), params.paste_count_probabilities[-1][0]
    acc = 0.0
    for k, p in params.paste_count_probabilities:
        acc += p
        if draw < acc:
            count = k
            break
    plans: list[PastePlan] = []
    for paste in range(count):
        plan = plan_one(rng, tracks, params, n_frames, existing, plans, PASTE_IDENTITY_BASE - paste)
        if plan is not None:
            plans.append(plan)
    return plans


def plan_one(rng: random.Random, tracks: Sequence[TrackMeta], params: AugmentParams,
             n_frames: int, existing: Sequence[Sequence[Sequence[float]]],
             plans: Sequence[PastePlan], identity: int) -> PastePlan | None:
    """Draw one paste (up to track_attempts) clear of existing boxes and prior `plans`."""
    for _ in range(params.track_attempts):
        index = rng.randrange(len(tracks))
        meta = tracks[index]
        if meta.n_frames < n_frames:
            continue
        k0 = rng.randrange(meta.n_frames - n_frames + 1)
        scale = log_uniform(rng, *params.scale_range)
        exponent = rng.uniform(*params.keep_exponent_range)
        flip = -1 if rng.random() < params.flip_probability else 1
        thinning_seed = rng.getrandbits(63)
        sides = [scale * v for k in range(k0, k0 + n_frames)
                 for v in (meta.frame_w[k], meta.frame_h[k])]
        areas = [scale * math.sqrt(meta.frame_w[k] * meta.frame_h[k])
                 for k in range(k0, k0 + n_frames)]
        if min(sides) < params.min_box_side_px or max(areas) > params.max_sqrt_area:
            continue
        grow = (1 - scale) * params.placement_label_margin_px / 2
        bounds = placement_range(meta, k0, n_frames, scale, flip, params.border_margin_px + grow,
                                 params.sensor_wh)
        if bounds is None:
            continue
        placed = None
        for _ in range(params.placement_attempts):
            center = (rng.uniform(bounds[0], bounds[1]), rng.uniform(bounds[2], bounds[3]))
            boxes = paste_boxes(meta, k0, n_frames, scale, flip, center)
            checked = [label_box(b, scale, params.placement_label_margin_px, params.sensor_wh)
                       for b in boxes]
            if all(boxes_clear(checked[j], other, params.gt_clearance_px)
                   for j in range(n_frames) for other in existing[j]) and all(
                    boxes_clear(checked[j], label_box(prior.boxes[j], prior.scale,
                                params.placement_label_margin_px, params.sensor_wh),
                                params.gt_clearance_px)
                    for prior in plans for j in range(n_frames)):
                placed = (center, boxes)
                break
        if placed is None:
            continue
        return PastePlan(
            track_index=index, k0=k0, scale=scale, exponent=exponent,
            keep=keep_probability(scale, exponent), flip=flip, center=placed[0],
            boxes=tuple(tuple(b) for b in placed[1]), thinning_seed=thinning_seed,
            identity=identity)
    return None


# --------------------------------------------------------------------------- bank I/O (numpy)
@dataclass
class BankTrack:
    meta: TrackMeta
    arrays: dict
    info: dict


@dataclass
class Bank:
    path: Path
    index: dict
    tracks: list[BankTrack] = field(default_factory=list)


def validate_track_arrays(arrays: dict, info: dict | None = None) -> None:
    import numpy as np
    dtypes = dict(x=np.float32, y=np.float32, t=np.int64, p=np.uint8, frame_t=np.int64,
                  frame_cx=np.float32, frame_cy=np.float32, frame_w=np.float32,
                  frame_h=np.float32, frame_interpolated=np.uint8)
    if set(arrays) != set(FORMAT_KEYS):
        raise ValueError(f'Bank track keys differ from format: {sorted(arrays)}')
    for key, dtype in dtypes.items():
        if arrays[key].dtype != dtype or arrays[key].ndim != 1:
            raise ValueError(f'Bank array {key} must be 1-D {np.dtype(dtype).name}')
    n, f = len(arrays['t']), len(arrays['frame_t'])
    if n < 1 or f < 8 or any(len(arrays[k]) != n for k in ('x', 'y', 'p')) or any(
            len(arrays[k]) != f for k in FORMAT_KEYS[4:]):
        raise ValueError('Bank array lengths inconsistent or too short')
    if not (arrays['frame_t'] == FRAME_US * np.arange(f)).all():
        raise ValueError('frame_t must be 33333*k')
    if arrays['frame_cx'][0] != 0 or arrays['frame_cy'][0] != 0:
        raise ValueError('Origin must be the frame-0 box centre')
    if not ((arrays['frame_w'] > 0).all() and (arrays['frame_h'] > 0).all()):
        raise ValueError('Nonpositive box size')
    for key in ('x', 'y', 'frame_cx', 'frame_cy', 'frame_w', 'frame_h'):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f'Nonfinite {key}')
    t = arrays['t']
    if (np.diff(t) < 0).any() or t[0] < -HALF_WINDOW_US or t[-1] >= arrays['frame_t'][-1] + HALF_WINDOW_US:
        raise ValueError('Event times unsorted or outside the track support')
    if not np.isin(arrays['p'], (0, 1)).all() or not np.isin(arrays['frame_interpolated'], (0, 1)).all():
        raise ValueError('Polarity / interpolation flags must be 0/1')
    if info is not None and (info['n_events'] != n or info['n_frames'] != f):
        raise ValueError(f"index.json counts disagree with npz: {info['id']}")


def load_bank(path: Path | str) -> Bank:
    import numpy as np
    path = Path(path)
    index = json.loads((path / 'index.json').read_text())
    if (index.get('format'), index.get('version')) != ('far_bird_bank', 1):
        raise ValueError('Not a far_bird_bank v1 directory')
    if index.get('frame_period_us') != FRAME_US or index.get('sensor_reference_wh') != [1280, 720]:
        raise ValueError('Bank frame period or sensor reference differs')
    if not index.get('tracks'):
        raise ValueError('Empty bank')
    bank = Bank(path=path, index=index)
    seen = set()
    for info in index['tracks']:
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', info['id']) or info['id'] in seen:
            raise ValueError(f"Invalid or duplicate track id: {info['id']}")
        seen.add(info['id'])
        file = (path / info['file']).resolve()
        if not file.is_relative_to(path.resolve()) or file.name != info['id'] + '.npz':
            raise ValueError('Track file must be tracks/<id>.npz inside the bank')
        with np.load(file, allow_pickle=False) as data:
            arrays = {key: np.array(data[key]) for key in data.files}
        validate_track_arrays(arrays, info)
        meta = TrackMeta(info['id'], *(tuple(float(v) for v in arrays[k])
                                       for k in ('frame_cx', 'frame_cy', 'frame_w', 'frame_h')))
        bank.tracks.append(BankTrack(meta=meta, arrays=arrays, info=info))
    return bank


def save_track(path: Path, arrays: dict) -> None:
    """Save one track as a compressed NumPy archive."""
    import numpy as np
    validate_track_arrays(arrays)
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, **arrays)


# --------------------------------------------------------------------------- realisation
def realize_paste(track: BankTrack, plan: PastePlan, first_reference_us: int,
                  n_frames: int, sensor_wh: tuple[int, int] = (1280, 720)) -> tuple[Any, list[int]]:
    """Return pasted events (N,4 float64: x, y, polarity, t) and per-frame event counts."""
    import numpy as np
    a = track.arrays
    k0 = plan.k0
    t0 = int(a['frame_t'][k0])
    begin = t0 - HALF_WINDOW_US
    end = int(a['frame_t'][k0 + n_frames - 1]) + HALF_WINDOW_US
    left = int(np.searchsorted(a['t'], begin, side='left'))
    right = int(np.searchsorted(a['t'], end, side='left'))
    keep = np.random.default_rng(plan.thinning_seed).random(right - left) < plan.keep
    x = a['x'][left:right][keep].astype(np.float64)
    y = a['y'][left:right][keep].astype(np.float64)
    t = a['t'][left:right][keep]
    p = a['p'][left:right][keep]
    cx0, cy0 = float(a['frame_cx'][k0]), float(a['frame_cy'][k0])
    X = np.floor(plan.center[0] + plan.scale * plan.flip * (x - cx0))
    Y = np.floor(plan.center[1] + plan.scale * (y - cy0))
    T = (first_reference_us + (t - t0)).astype(np.float64)
    inside = (X >= 0) & (X < sensor_wh[0]) & (Y >= 0) & (Y < sensor_wh[1])
    events = np.stack([X[inside], Y[inside], p[inside].astype(np.float64), T[inside]], axis=1)
    counts = []
    for j in range(n_frames):
        ref = first_reference_us + j * FRAME_US
        counts.append(int(((events[:, 3] >= ref - HALF_WINDOW_US)
                           & (events[:, 3] < ref + HALF_WINDOW_US)).sum()))
    return events, counts


@dataclass
class AugmentState:
    """Shared mutable state: current epoch (set by the epoch_order hook) and counters."""
    seed: int
    epoch: int = 0
    stats: dict = field(default_factory=dict)

    def record(self, plans: list, kept: list, chunk_frames: int, resampled: int = 0) -> None:
        row = self.stats.setdefault(str(self.epoch), dict(
            chunks=0, chunks_with_paste=0, planned=0, pasted=0, dropped_invisible=0,
            resample_draws=0, pasted_boxes=0, scales=[], keeps=[], events_per_frame=[]))
        row['chunks'] += 1
        row['planned'] += len(plans)
        row['pasted'] += len(kept)
        row['resample_draws'] += resampled
        row['dropped_invisible'] += len(plans) + resampled - len(kept)
        row['chunks_with_paste'] += bool(kept)
        row['pasted_boxes'] += len(kept) * chunk_frames
        for plan, _, counts in kept:
            row['scales'].append(round(plan.scale, 4))
            row['keeps'].append(round(plan.keep, 4))
            row['events_per_frame'].extend(counts)

    def summary(self) -> dict:
        out = {}
        for epoch, row in self.stats.items():
            out[epoch] = {k: v for k, v in row.items() if not isinstance(v, list)}
            for key in ('scales', 'keeps', 'events_per_frame'):
                values = row[key]
                out[epoch][key] = (dict(count=len(values), median=statistics.median(values),
                                        minimum=min(values), maximum=max(values))
                                   if values else dict(count=0))
        return out


class _WindowProxy:
    """Minimal EVSequenceDataset stand-in holding one augmented event window."""

    def __init__(self, events: Any, frame: dict, window_us: float, sequence_id: str) -> None:
        self._events = events
        self.frames = [frame]
        self.window_us = window_us
        self.sequence_id = sequence_id

    def _array(self) -> Any:
        return self._events


class FarBirdTrainDataset:
    """Wrap one train_full EVSequenceDataset; augment raw events + GT before representation."""

    def __init__(self, base: Any, sequence_index: int, bank: Bank, params: AugmentParams,
                 state: AugmentState, chunk_length: int, train_names: Sequence[str],
                 forbidden_names: Sequence[str]) -> None:
        if base.sequence_id not in train_names or base.sequence_id in forbidden_names:
            raise ValueError(f'Augmentation only allowed on train_full: {base.sequence_id}')
        if getattr(base, 'window_us', FRAME_US) != FRAME_US:
            raise ValueError('Trajectory augmentation requires 33333 us windows')
        self.base = base
        self.sequence_index = sequence_index
        self.bank = bank
        self.params = params
        self.state = state
        self.chunk_of: dict[int, list[int]] = {}
        for chunk in base.contiguous_chunks(chunk_length):
            for i in chunk:
                self.chunk_of[i] = chunk
        self._cache: dict[tuple, list] = {}

    def __len__(self) -> int:
        return len(self.base)

    def __getattr__(self, name: str) -> Any:
        if name == 'base':
            raise AttributeError(name)
        return getattr(self.base, name)

    def chunk_pastes(self, chunk: list[int]) -> list:
        key = (self.state.seed, self.state.epoch, chunk[0])
        if key in self._cache:
            return self._cache[key]
        frames = [self.base.frames[i] for i in chunk]
        refs = [f['reference_us'] for f in frames]
        if any(b - a != FRAME_US for a, b in zip(refs, refs[1:])):
            raise ValueError('Training chunk is not contiguous')
        existing = [[row['box'] for row in f['rows']] for f in frames]
        rng = chunk_rng(self.state.seed, self.state.epoch, self.sequence_index, chunk[0])
        plans = plan_chunk(rng, [t.meta for t in self.bank.tracks], self.params, len(chunk), existing)
        kept = []
        for plan in plans:
            events, counts = realize_paste(self.bank.tracks[plan.track_index], plan, refs[0],
                                           len(chunk), self.params.sensor_wh)
            if min(counts) >= self.params.min_visible_events:
                kept.append((plan, events, counts))
        # Visibility resampling (R2 rate matching; 0 for R/R0 keeps their RNG stream intact):
        # each invisible paste may be replaced by a fresh draw, at most
        # visibility_resamples draws per chunk, clear of the pastes actually kept.
        missing, budget, resampled = len(plans) - len(kept), self.params.visibility_resamples, 0
        while missing and budget:
            budget -= 1
            resampled += 1
            plan = plan_one(rng, [t.meta for t in self.bank.tracks], self.params, len(chunk),
                            existing, [p for p, _, _ in kept],
                            PASTE_IDENTITY_BASE - len(plans) - resampled)
            if plan is None:
                continue
            events, counts = realize_paste(self.bank.tracks[plan.track_index], plan, refs[0],
                                           len(chunk), self.params.sensor_wh)
            if min(counts) >= self.params.min_visible_events:
                kept.append((plan, events, counts))
                missing -= 1
        self.state.record(plans, kept, len(chunk), resampled)
        if len(self._cache) >= 2:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = kept
        return kept

    def __getitem__(self, index: int) -> dict:
        import numpy as np
        from ebr.data.dataset import EVSequenceDataset, observation_support
        chunk = self.chunk_of[index]
        pastes = self.chunk_pastes(chunk)
        if not pastes:
            return self.base[index]
        j = chunk.index(index)
        frame = self.base.frames[index]
        reference = frame['reference_us']
        begin, end = observation_support(reference, FRAME_US)
        events = self.base._array()
        times = events[:, 3]
        left = int(np.searchsorted(times, begin, side='left'))
        right = int(np.searchsorted(times, end, side='left'))
        parts = [np.array(events[left:right, :4], dtype=np.float64)]
        rows = list(frame['rows'])
        labels = [label_box(plan.boxes[j], plan.scale, self.params.label_margin_px,
                            self.params.sensor_wh) for plan, _, _ in pastes]
        for (plan, pasted, _), label in zip(pastes, labels):
            inside = (pasted[:, 3] >= begin) & (pasted[:, 3] < end)
            parts.append(pasted[inside])
            rows.append(dict(reference_us=reference, box=label,
                             identity=plan.identity, category=1))
        merged = np.concatenate(parts, axis=0)
        merged = merged[np.argsort(merged[:, 3], kind='stable')]
        proxy = _WindowProxy(merged, dict(frame, rows=rows), FRAME_US, self.base.sequence_id)
        sample = EVSequenceDataset.__getitem__(proxy, 0)
        meta = sample['meta']
        meta['frame_index'] = index
        meta['partial_recording_support'] = bool(begin < events[0, 3] or end > events[-1, 3])
        meta['far_bird'] = dict(
            pastes=len(pastes), pasted_events=int(sum(len(p) for p in parts[1:])),
            tracks=[self.bank.tracks[p.track_index].meta.track_id for p, _, _ in pastes],
            scales=[p.scale for p, _, _ in pastes], keeps=[p.keep for p, _, _ in pastes],
            boxes=labels)
        return sample


def wrap_train(datasets: list, bank: Bank, params: AugmentParams, state: AugmentState,
               chunk_length: int, split: dict) -> list:
    train, validation = list(split['train_full']), list(split['validation'])
    forbidden = set(validation) | set(split.get('test_final') or [])
    return [FarBirdTrainDataset(ds, i, bank, params, state, chunk_length, train, sorted(forbidden))
            for i, ds in enumerate(datasets)]
