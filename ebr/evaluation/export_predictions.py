"""Export predictions at specified scene scales.

Coordinates shrink about the sensor centre. Event thinning is deterministic
per sensor row. Only --test-scales requests held-out recordings.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Sequence
import zlib

from ebr.utils.paths import run_id, work_dir

SCRATCH = work_dir()
SENSOR_WIDTH, SENSOR_HEIGHT = 1280, 720
CENTER_X, CENTER_Y = 640.0, 360.0
THINNING_SEED = 20261022
REGISTERED_SCALES = (1.0, 0.85, 0.7, 0.6, 0.5, 0.4, 0.33, 0.27)
DEFAULT_VALIDATION_SCALES = (1.0, 0.5, 0.27)
# Squared scale models apparent area. Cubic thinning is an optional sensitivity test.
KEEP_EXPONENTS = (2.0, 3.0)
DEFAULT_KEEP_EXPONENT = 2.0
FAMILIES = ('recurrent', 'single_window', 'smamba', 'evrt_frame')
VALIDATION_SEQUENCES = frozenset({'Train/3', 'Train/11', 'Train/15', 'Train/22'})
VALIDATION_SCOPE = dict(frames=5364, bird=1594, insect=5840)
REPRODUCTION_TOLERANCE = 1e-4
MASK64 = (1 << 64) - 1
GOLDEN_GAMMA = 0x9E3779B97F4A7C15
MIX1, MIX2 = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
RECORD_KEYS = frozenset({'sequence', 'meta', 'pred', 'gt', 'ignore'})
META_KEYS = ('frame_index', 'cutoff_us', 'begin_us', 'valid_image_hw')
METRIC_KEYS = ('gt_boxes', 'AP50', 'AP50_95', 'recall_at_score025_iou050',
               'precision_at_score025_iou050')
# Scalar reference for the distance transform

def check_scale(scale: float) -> float:
    """Use the scale factors from the distance sweep."""
    if isinstance(scale, bool) or float(scale) not in REGISTERED_SCALES:
        raise ValueError(f'Unsupported scale factor: {scale}')
    return float(scale)


def scale_label(scale: float) -> str:
    return f'k{check_scale(scale):.2f}'


def check_exponent(exponent: float) -> float:
    if isinstance(exponent, bool) or float(exponent) not in KEEP_EXPONENTS:
        raise ValueError(f'Expected one of {KEEP_EXPONENTS} for the keep exponent, got {exponent}')
    return float(exponent)


def keep_probability(scale: float, exponent: float = DEFAULT_KEEP_EXPONENT) -> float:
    """Events per object scale with apparent edge length times displacement
    (exponent 2); exponent 3 adds per-pixel contrast attenuation."""
    scale = check_scale(scale)
    if check_exponent(exponent) == 2.0:
        return scale * scale
    return scale * scale * scale


def output_stem(split_name: str, scale: float, exponent: float = DEFAULT_KEEP_EXPONENT) -> str:
    """Distinguish cubic thinning from the default area-based scaling."""
    suffix = '' if check_exponent(exponent) == 2.0 or check_scale(scale) == 1.0 else '_g3'
    return f'{split_name}_{scale_label(scale)}{suffix}'


def transform_coordinate(value: float, scale: float, center: float) -> float:
    """Affine shrink about the centre; exact identity when scale == 1."""
    return scale * value + (1.0 - scale) * center


def transform_pixel(x: int, y: int, scale: float) -> tuple[int, int]:
    """Map an integer sensor pixel by the image of its centre."""
    check_scale(scale)
    if not (0 <= x < SENSOR_WIDTH and 0 <= y < SENSOR_HEIGHT):
        raise ValueError('Pixel outside sensor')
    nx = math.floor(transform_coordinate(x + 0.5, scale, CENTER_X))
    ny = math.floor(transform_coordinate(y + 0.5, scale, CENTER_Y))
    if not (0 <= nx < SENSOR_WIDTH and 0 <= ny < SENSOR_HEIGHT):
        raise ValueError('Transformed pixel outside sensor')
    return nx, ny


def transform_box(box: Sequence[float], scale: float) -> list[float]:
    """Clip like the loader, then apply the same affine map as the events."""
    check_scale(scale)
    if len(box) != 4:
        raise ValueError('Expected x1,y1,x2,y2')
    x1, y1, x2, y2 = (float(v) for v in box)
    clipped = [max(0.0, min(float(SENSOR_WIDTH), x1)), max(0.0, min(float(SENSOR_HEIGHT), y1)),
               max(0.0, min(float(SENSOR_WIDTH), x2)), max(0.0, min(float(SENSOR_HEIGHT), y2))]
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        raise ValueError('Box degenerate after clipping')
    return [transform_coordinate(clipped[0], scale, CENTER_X),
            transform_coordinate(clipped[1], scale, CENTER_Y),
            transform_coordinate(clipped[2], scale, CENTER_X),
            transform_coordinate(clipped[3], scale, CENTER_Y)]


def stream_key(sequence_id: str, seed: int = THINNING_SEED) -> int:
    """Per-recording thinning stream; independent of windows and checkpoints."""
    return (seed * (1 << 32) + zlib.crc32(sequence_id.encode('utf-8'))) & MASK64


def splitmix64_mix(z: int) -> int:
    z &= MASK64
    z = ((z ^ (z >> 30)) * MIX1) & MASK64
    z = ((z ^ (z >> 27)) * MIX2) & MASK64
    return z ^ (z >> 31)


def thinning_uniform(key: int, index: int) -> float:
    """Uniform [0, 1) value for one recording row (53-bit exact)."""
    if index < 0:
        raise ValueError('Event row index must be non-negative')
    z = splitmix64_mix((key + (index + 1) * GOLDEN_GAMMA) & MASK64)
    return (z >> 11) * 2.0 ** -53


def load_fixed_pixels(path: Path) -> frozenset[tuple[int, int]]:
    """Sensor hot pixels (full resolution) that the scale transform leaves in place."""
    pixels = json.loads(Path(path).read_text())['pixels']
    out = set()
    for x, y in pixels:
        if not (isinstance(x, int) and isinstance(y, int) and 0 <= x < SENSOR_WIDTH and 0 <= y < SENSOR_HEIGHT):
            raise ValueError(f'Invalid fixed pixel: {(x, y)}')
        out.add((x, y))
    if len(out) != len(pixels):
        raise ValueError('Duplicate fixed pixels')
    return frozenset(out)


def transform_event_rows_reference(rows: Iterable[Sequence[float]], first_index: int,
                                   scale: float, key: int,
                                   exponent: float = DEFAULT_KEEP_EXPONENT,
                                   fixed: frozenset[tuple[int, int]] = frozenset()) -> list[list[float]]:
    """Scalar reference for x, y, polarity, time rows starting at first_index.

    Events on `fixed` sensor pixels (hot pixels) are kept unthinned and unmoved;
    every other row sees the same thinning stream and mapping as without them.
    """
    probability = keep_probability(scale, exponent)
    result = []
    for offset, (x, y, polarity, timestamp) in enumerate(rows):
        if fixed and x == math.floor(x) and y == math.floor(y) and (int(x), int(y)) in fixed:
            result.append([float(x), float(y), float(polarity), float(timestamp)])
            continue
        if thinning_uniform(key, first_index + offset) >= probability:
            continue
        if x != math.floor(x) or y != math.floor(y):
            raise ValueError('Non-integer event coordinate')
        nx, ny = transform_pixel(int(x), int(y), scale)
        result.append([float(nx), float(ny), float(polarity), float(timestamp)])
    return result


def transform_description(scale: float, seed: int = THINNING_SEED,
                          exponent: float = DEFAULT_KEEP_EXPONENT,
                          fixed: frozenset[tuple[int, int]] = frozenset()) -> dict:
    description = dict(
        model='whole-scene shrink about sensor centre (640,360) in 1280x720 coordinates; '
              'same canvas and representation; simulates k-times fewer pixels per side, same FOV',
        scale=check_scale(scale), label=scale_label(scale),
        event_mapping='x_new=floor(k*(x+0.5)+(1-k)*640), y_new=floor(k*(y+0.5)+(1-k)*360)',
        box_mapping='clip to [0,1280]x[0,720], then v_new=k*v+(1-k)*c; loader then clips and halves',
        keep_probability=keep_probability(scale, exponent), keep_exponent=check_exponent(exponent),
        thinning='independent Bernoulli per event row: SplitMix64((seed*2^32+crc32(sequence_id))'
                 f' + (row+1)*0x9E3779B97F4A7C15), top 53 bits < k^{exponent:g}',
        seed=seed, collisions='accumulated with np.add.at',
        time_and_polarity='unchanged')
    if fixed:
        description['fixed_pixels'] = dict(count=len(fixed), rule='preserve all events at hot pixel coordinates')
    return description


# Vectorized event transform

def thinning_uniform_array(key: int, indices: Any) -> Any:
    import numpy as np
    with np.errstate(over='ignore'):
        z = np.uint64(key) + (np.asarray(indices, dtype=np.uint64) + np.uint64(1)) * np.uint64(GOLDEN_GAMMA)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(MIX1)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(MIX2)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0 ** -53


def fixed_codes(fixed: frozenset[tuple[int, int]]) -> Any:
    import numpy as np
    return np.array(sorted(x * SENSOR_HEIGHT + y for x, y in fixed), dtype=np.int64)


def transform_event_block(block: Any, first_index: int, scale: float, key: int,
                          exponent: float = DEFAULT_KEEP_EXPONENT, fixed: Any = None) -> Any:
    """Thin and remap x, y, polarity, time rows [first_index, first_index+len).

    `fixed` holds sensor pixel codes x*720+y (see fixed_codes) kept in place.
    """
    import numpy as np
    block = np.asarray(block, dtype=np.float64)
    if block.ndim != 2 or block.shape[1] != 4 or first_index < 0:
        raise ValueError('Expected N x 4 sensor block with non-negative first row')
    x, y = block[:, 0], block[:, 1]
    if len(block) and not ((x >= 0) & (x < SENSOR_WIDTH) & (y >= 0) & (y < SENSOR_HEIGHT)
                           & (x == np.floor(x)) & (y == np.floor(y))).all():
        raise ValueError('Invalid source coordinate before scale transform')
    indices = np.arange(first_index, first_index + len(block), dtype=np.uint64)
    keep = thinning_uniform_array(key, indices) < keep_probability(scale, exponent)
    if fixed is not None and len(fixed):
        on_fixed = np.isin(x.astype(np.int64) * SENSOR_HEIGHT + y.astype(np.int64), fixed)
        keep |= on_fixed
        moved = ~on_fixed[keep]
    else:
        moved = np.ones(int(keep.sum()), dtype=bool)
    out = block[keep].copy()
    out[moved, 0] = np.floor(scale * (out[moved, 0] + 0.5) + (1.0 - scale) * CENTER_X)
    out[moved, 1] = np.floor(scale * (out[moved, 1] + 0.5) + (1.0 - scale) * CENTER_Y)
    if len(out) and not ((out[:, 0] >= 0) & (out[:, 0] < SENSOR_WIDTH)
                         & (out[:, 1] >= 0) & (out[:, 1] < SENSOR_HEIGHT)).all():
        raise ValueError('Transformed coordinate outside sensor')
    return out


class ScaledEvents:
    """Keep the original timestamp index and transform each sensor slice on demand."""

    def __init__(self, events: Any, scale: float, sequence_id: str,
                 seed: int = THINNING_SEED, exponent: float = DEFAULT_KEEP_EXPONENT,
                 fixed: frozenset[tuple[int, int]] = frozenset()) -> None:
        self.events = events
        self.scale = check_scale(scale)
        self.exponent = check_exponent(exponent)
        self.key = stream_key(sequence_id, seed)
        self.fixed = fixed_codes(fixed) if fixed else None
        self.shape = events.shape
        self.dtype = events.dtype

    def __len__(self) -> int:
        return len(self.events)

    def __getitem__(self, key: Any) -> Any:
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError('Unsupported event access')
        rows, columns = key
        if isinstance(rows, slice) and rows == slice(None) and columns == 3:
            return self.events[:, 3]
        if isinstance(rows, int) and not isinstance(rows, bool) and columns == 3:
            return self.events[rows, 3]
        if (isinstance(rows, slice) and rows.step is None and isinstance(rows.start, int)
                and isinstance(rows.stop, int) and 0 <= rows.start <= rows.stop
                and isinstance(columns, slice) and columns == slice(None, 4)):
            return transform_event_block(self.events[rows.start:rows.stop, :4], rows.start,
                                         self.scale, self.key, self.exponent, self.fixed)
        raise TypeError(f'Unsupported event access: {key!r}')


def scaled_frames(frames: list[dict], scale: float) -> list[dict]:
    """Map each annotation box to the new scale."""
    return [dict(frame, rows=[dict(row, box=transform_box(row['box'], scale))
                              for row in frame['rows']]) for frame in frames]


def scaled_dataset(dataset: Any, scale: float, seed: int = THINNING_SEED,
                   exponent: float = DEFAULT_KEEP_EXPONENT,
                   fixed: frozenset[tuple[int, int]] = frozenset()) -> Any:
    """Shallow view of an EVSequenceDataset whose __getitem__ sees scaled data."""
    view = copy.copy(dataset)
    view.frames = scaled_frames(dataset.frames, scale)
    view._events = ScaledEvents(dataset._array(), scale, dataset.sequence_id, seed, exponent, fixed)
    view.scale_transform = transform_description(scale, seed, exponent, fixed)
    return view


# Dataset partitions and prediction records

def assert_no_test(sequence_ids: Iterable[str], split: dict) -> None:
    """Check recording membership before training or validation."""
    allowed = set(split['train_full']) | set(split['validation'])
    held_out = set(split.get('test_final', []))
    if not held_out or allowed & held_out:
        raise ValueError('Split must declare a disjoint test set')
    for sequence_id in sequence_ids:
        if (not isinstance(sequence_id, str) or not sequence_id.startswith('Train/')
                or sequence_id in held_out or sequence_id not in allowed):
            raise ValueError(f'Recording outside the training and validation splits: {sequence_id!r}')


def assert_test_final(datasets: Sequence[Any], split: dict) -> None:
    """Match test inputs to the recording IDs and directory in the dataset."""
    ids = [ds.sequence_id for ds in datasets]
    if sorted(ids) != sorted(split.get('test_final') or []) or len(set(ids)) != len(ids) or not ids:
        raise ValueError(f'Unexpected Test recordings: {ids}')
    for ds in datasets:
        for path in (Path(ds.event_path), Path(ds.annotation_path)):
            if path.parent.parent.name != 'Test':
                raise ValueError(f'Test recording path outside official Test folder: {path}')


def plan_scales(validation: Sequence[float], train: Sequence[float],
                test: Sequence[float]) -> list[tuple[str, float]]:
    """(split, scale) export list; k=1 validation is always included."""
    scales = [('validation', check_scale(s)) for s in validation]
    scales += [('train', check_scale(s)) for s in train]
    scales += [('test', check_scale(s)) for s in test]
    if ('validation', 1.0) not in scales:
        raise ValueError('k=1 validation export is required for the reproduction check')
    if len(set(scales)) != len(scales):
        raise ValueError('Duplicate split/scale pair')
    return scales


def assert_train_paths(datasets: Iterable[Any]) -> None:
    for ds in datasets:
        for path in (Path(ds.event_path), Path(ds.annotation_path)):
            if path.parent.parent.name != 'Train':
                raise ValueError(f'Recording path outside official Train folder: {path}')


def validate_record(record: dict) -> None:
    """Match the record schema written by the training validate() loops."""
    if set(record) != RECORD_KEYS:
        raise ValueError(f'Unexpected record keys: {sorted(record)}')
    if not isinstance(record['sequence'], str) or record['meta'].get('sequence_id') != record['sequence']:
        raise ValueError('Record sequence mismatch')
    missing = [key for key in META_KEYS if key not in record['meta']]
    if missing:
        raise ValueError(f'Missing meta keys: {missing}')
    if record['meta']['valid_image_hw'] != [360, 640]:
        raise ValueError('Unexpected coordinate system')
    for name, width in (('pred', 6), ('gt', 5), ('ignore', 4)):
        for row in record[name]:
            if len(row) != width or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in row):
                raise ValueError(f'Malformed {name} row')
    for row in record['pred']:
        if int(row[5]) not in (0, 1) or row[5] != int(row[5]) or not 0.0 <= row[4] <= 1.0:
            raise ValueError('Malformed prediction class or score')


def _metric_differences(new: dict, old: dict, prefix: str, out: dict) -> None:
    for category in ('bird', 'insect'):
        for key in METRIC_KEYS:
            a, b = new[category][key], old[category][key]
            name = f'{prefix}{category}.{key}'
            if a is None or b is None:
                out[name] = None if a is b else float('inf')
            else:
                out[name] = abs(float(a) - float(b))
    out[f'{prefix}frames'] = abs(new['frames'] - old['frames'])


def compare_metrics(new: dict, old: dict, tolerance: float = REPRODUCTION_TOLERANCE) -> dict:
    """Absolute differences, overall and per sequence, against stored metrics."""
    differences: dict[str, float | None] = {}
    _metric_differences(new, old, '', differences)
    if set(new.get('per_sequence', {})) != set(old.get('per_sequence', {})):
        raise ValueError('Per-sequence scope differs')
    for sequence_id in sorted(new.get('per_sequence', {})):
        _metric_differences(new['per_sequence'][sequence_id], old['per_sequence'][sequence_id],
                            f'{sequence_id}.', differences)
    finite = [v for v in differences.values() if v is not None]
    largest = max(finite) if finite else 0.0
    return dict(max_abs_difference=largest, tolerance=tolerance,
                reproduced=largest <= tolerance, differences=differences)


def compare_records(new: list[dict], old: list[dict]) -> dict:
    """Frame-aligned comparison of exported and stored validation predictions."""
    if len(new) != len(old):
        return dict(same_frames=False, new_frames=len(new), stored_frames=len(old))
    alignment = gt_mismatch = count_mismatch = class_mismatch = 0
    largest = 0.0
    for a, b in zip(new, old):
        if (a['sequence'] != b['sequence'] or a['meta']['frame_index'] != b['meta']['frame_index']
                or a['meta']['cutoff_us'] != b['meta']['cutoff_us']):
            alignment += 1
            continue
        gt_mismatch += a['gt'] != b['gt'] or a['ignore'] != b['ignore']
        if len(a['pred']) != len(b['pred']):
            count_mismatch += 1
            continue
        for p, q in zip(a['pred'], b['pred']):
            class_mismatch += int(p[5]) != int(q[5])
            largest = max(largest, *(abs(float(u) - float(v)) for u, v in zip(p[:5], q[:5])))
    return dict(same_frames=True, frames=len(new), misaligned_frames=alignment,
                gt_or_ignore_mismatch_frames=gt_mismatch,
                prediction_count_mismatch_frames=count_mismatch,
                class_mismatch_predictions=class_mismatch,
                max_abs_box_or_score_difference=largest,
                identical=(alignment == gt_mismatch == count_mismatch == class_mismatch == 0
                           and largest == 0.0))


def check_validation_scope(metrics: dict) -> None:
    observed = dict(frames=metrics['frames'], bird=metrics['bird']['gt_boxes'],
                    insect=metrics['insect']['gt_boxes'])
    if observed != VALIDATION_SCOPE:
        raise ValueError(f'Validation scope changed: {observed}')


def write_json_new(path: Path, value: Any) -> None:
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def write_gz_json_new(path: Path, value: Any) -> None:
    with gzip.open(Path(path), 'xt') as stream:
        json.dump(value, stream, allow_nan=False)


def require_new_output(output: Path) -> None:
    if not output.resolve().is_relative_to(SCRATCH / 'runs') or output.exists():
        raise ValueError('Choose a new output directory under EBR_WORKDIR/runs')


# GPU prediction and checkpoint selection

def paper_checkpoint(run_dir: Path, family: str, info: dict) -> tuple[int, Path, list[int]]:
    """Replay the validation rule from a fresh or archived training directory."""
    config = info['config']
    interval = config['validation_every']
    limit = config['frame_epochs' if family == 'evrt_frame' else 'epochs']
    aug = config.get('augmentation')
    condition = aug.get('condition') if isinstance(aug, dict) else None
    patience = {'R0': 20, 'R2': 20, 'R2M': 10}.get(condition)
    if info.get('recipe') == 'simulated' or condition == 'V':
        patience = 20
    if family == 'smamba':
        # The comparison used the final available validation before each timeout.
        limit = {7: 38, 11: 36, 23: 40}[info['seed']]

    scores = {}
    for epoch in range(interval, limit + 1, interval):
        if info.get('format') == 'paper-v1':
            score = info['validation'][str(epoch)]
        else:
            path = run_dir / f'epoch{epoch:03d}_metrics.json'
            score = json.loads(path.read_text())['metrics']['bird']['AP50_95']
        if not math.isfinite(score):
            raise ValueError(f'Invalid validation AP at epoch {epoch}')
        scores[epoch] = score
        # Insertion order preserves the first maximum in case of a tie.
        best = max(scores, key=scores.get)
        if patience and epoch - best >= patience:
            break
    if not scores:
        raise ValueError('No validation epochs')
    best = max(scores, key=scores.get)
    names = {
        'evrt_frame': f'epoch{best:03d}_ema_transfer.pt',
        'smamba': f'best_epoch{best:03d}_weights.pt',
        'recurrent': f'epoch{best:03d}.pt',
    }
    checkpoint = run_dir / names[family]
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return best, checkpoint, list(scores)


def load_model(family: str, checkpoint: Path, epoch: int, upstream: Path,
               expected_seed: int | None = None,
               paper_config: dict | None = None) -> tuple[Any, dict, str]:
    import torch
    state = torch.load(checkpoint, map_location='cpu', weights_only=paper_config is not None)
    if expected_seed is not None and (family != 'smamba' or paper_config is not None) and state.get('seed') != expected_seed:
        raise ValueError('Checkpoint seed differs from run metadata')
    if state['epoch'] != epoch:
        raise ValueError('Checkpoint epoch differs from its file name')
    if family == 'evrt_frame':
        from ebr.models.evrtdetr import EvRTDETRAdapter
        from tools.train_evrtdetr import load_detector
        if state['stage'] != 'frame' or state.get('ema_detector') is None:
            raise ValueError('Expected a frame-stage checkpoint with EMA detector weights')
        model = EvRTDETRAdapter().cuda()
        load_detector(model, state['ema_detector'])
        weights = 'ema_detector'
    elif family == 'smamba':
        from ebr.models.smamba import SMambaAdapter
        model = SMambaAdapter(upstream).cuda()
        model.load_state_dict(state['model'])
        weights = 'model'
    else:
        from ebr.models.rvt import build_model
        if state['mode'] != family:
            raise ValueError('Checkpoint mode differs from requested family')
        model = build_model(upstream, normalization='gn8').cuda()
        model.load_state_dict(state['model'])
        weights = 'model'
    cfg = paper_config if paper_config is not None else state['config']
    del state
    model.eval()
    return model, cfg, weights


def predict(family: str, model: Any, datasets: list, cfg: dict) -> tuple[list, dict]:
    """Delegate to the exact validate() each training run used."""
    if family == 'evrt_frame':
        from tools.train_evrtdetr import validate
        return validate(model, datasets, cfg)
    from ebr.evaluation.recurrent import validate
    return validate(model, datasets, 'recurrent' if family == 'smamba' else family, cfg, 0)


def transform_self_check(dataset: Any, rows: int = 20000,
                         exponent: float = DEFAULT_KEEP_EXPONENT,
                         fixed: frozenset[tuple[int, int]] = frozenset()) -> dict:
    """numpy transform == scalar reference; scale 1 view == original samples;
    fixed-pixel events survive unmoved."""
    import numpy as np
    events = dataset._array()
    report = {}
    codes = fixed_codes(fixed) if fixed else None
    for start in (0, max(0, len(events) // 2)):
        block = np.asarray(events[start:start + rows, :4], dtype=np.float64)
        key = stream_key(dataset.sequence_id)
        on_fixed = [row for row in block.tolist() if (int(row[0]), int(row[1])) in fixed]
        for scale in REGISTERED_SCALES:
            vectorised = transform_event_block(block, start, scale, key, exponent, codes)
            reference = transform_event_rows_reference(block.tolist(), start, scale, key, exponent, fixed)
            if vectorised.tolist() != reference:
                raise RuntimeError(f'numpy transform differs from reference at k={scale}')
            if scale == 1.0 and not np.array_equal(vectorised, block):
                raise RuntimeError('k=1 transform is not the identity')
            if fixed:
                from collections import Counter
                expected = Counter(map(tuple, on_fixed))
                found = Counter(tuple(row) for row in vectorised.tolist() if tuple(row) in expected)
                if any(found[row] < count for row, count in expected.items()):
                    raise RuntimeError(f'fixed-pixel event lost or moved at k={scale}')
            report[f'start{start}_{scale_label(scale)}'] = dict(rows=len(block), kept=len(vectorised),
                                                                on_fixed_pixels=len(on_fixed))
    identity = scaled_dataset(dataset, 1.0, fixed=fixed)
    for index in range(min(3, len(dataset))):
        a, b = dataset[index], identity[index]
        for key in ('input', 'labels', 'gt_xyxy', 'classes', 'ignore_xyxy'):
            if not np.array_equal(a[key], b[key]):
                raise RuntimeError(f'k=1 sample differs in {key}')
        if a['meta'] != b['meta']:
            raise RuntimeError('k=1 sample meta differs')
    report['identity_samples_checked'] = min(3, len(dataset))
    report['keep_exponent'] = check_exponent(exponent)
    report['fixed_pixels'] = len(fixed)
    report['sequence'] = dataset.sequence_id
    return report


def summarise(metrics: dict) -> dict:
    return {category: {key: metrics[category][key] for key in ('gt_boxes', 'AP50', 'AP50_95')}
            for category in ('bird', 'insect')}


def export(args: argparse.Namespace, run_info: dict, epoch: int, checkpoint: Path,
           considered: list[int] | None, status: str, extra_metadata: dict) -> None:
    output = args.output
    require_new_output(output)
    run_dir = args.run_dir.resolve()
    exponent = check_exponent(args.keep_exponent)
    fixed = load_fixed_pixels(args.fixed_pixels) if args.fixed_pixels else frozenset()
    if args.family == 'evrt_frame':
        if run_info.get('stage') != 'frame':
            raise ValueError('Expected an EvRT frame-stage run')
    elif run_info.get('mode') != ('recurrent' if args.family == 'smamba' else args.family):
        raise ValueError('Run mode differs from requested family')
    split = json.loads(args.split.read_text())
    scales = plan_scales(args.validation_scales, args.train_scales, args.test_scales)
    include_test = any(name == 'test' for name, _ in scales)

    import torch
    from ebr.data.dataset import load_sequences
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    datasets = {name: load_sequences(args.data, args.split, name)
                for name in ('train', 'validation')}
    for group in datasets.values():
        assert_no_test([ds.sequence_id for ds in group], split)
        assert_train_paths(group)
    if ({ds.sequence_id for ds in datasets['validation']} != VALIDATION_SEQUENCES
            or len(datasets['train']) != 17):
        raise ValueError('Registered 17/4 recording scope changed')
    if include_test:
        from ebr.data.dataset import load_test_final
        datasets['test'] = load_test_final(args.data, args.split)
        assert_test_final(datasets['test'], split)
    sys.path.insert(0, str(args.upstream))
    packaged = run_info.get('format') == 'paper-v1'
    model, cfg, weights = load_model(
        args.family, checkpoint, epoch, args.upstream, expected_seed=run_info['seed'],
        paper_config=run_info['config'] if packaged else None,
    )
    if cfg != run_info['config']:
        raise ValueError('Checkpoint config differs from run metadata')
    output.mkdir()
    started = time.monotonic()
    base = dict(family=args.family, epoch=epoch,
                checkpoint=str(checkpoint), checkpoint_status=status, weights=weights,
                export_job=run_id(),
                code_directory=str(Path(__file__).resolve().parent), data=str(args.data),
                split_file=str(args.split), upstream=str(args.upstream), config=cfg,
                torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                record_format='training validate(): sequence, meta, pred=[x1,y1,x2,y2,score,cls], '
                              'gt=[x1,y1,x2,y2,cls], ignore=[x1,y1,x2,y2]; 640x360 half-resolution; '
                              'cls 0=bird 1=insect',
                validated_epochs_considered=considered, keep_exponent=exponent)
    if fixed:
        base['fixed_pixels'] = dict(file=str(args.fixed_pixels), count=len(fixed))
    base.update(extra_metadata)
    self_check = transform_self_check(datasets['validation'][0], exponent=exponent, fixed=fixed)
    write_json_new(output / 'transform_self_check.json', self_check)
    outputs = []
    for split_name, scale in scales:
        views = [scaled_dataset(ds, scale, exponent=exponent, fixed=fixed) for ds in datasets[split_name]]
        tick = time.monotonic()
        records, metrics = predict(args.family, model, views, cfg)
        for record in records:
            validate_record(record)
        if split_name == 'validation':
            check_validation_scope(metrics)
        stem = output_stem(split_name, scale, exponent)
        metadata = dict(base, split=split_name, scale=scale,
                        transform=transform_description(scale, exponent=exponent, fixed=fixed),
                        sequences=[ds.sequence_id for ds in views], frames=len(records),
                        inference_seconds=time.monotonic() - tick)
        write_gz_json_new(output / f'{stem}_predictions.json.gz', dict(metadata=metadata, records=records))
        write_json_new(output / f'{stem}_metrics.json', dict(metadata=metadata, metrics=metrics))
        outputs.append(dict(split=split_name, scale=scale, stem=stem, frames=len(records),
                            seconds=metadata['inference_seconds'], summary=summarise(metrics)))
        print(json.dumps(dict(event='exported', **outputs[-1])), flush=True)
        if split_name == 'validation' and scale == 1.0:
            stored = json.loads((run_dir / f'epoch{epoch:03d}_metrics.json').read_text())
            reproduction = dict(stored_metrics=str(run_dir / f'epoch{epoch:03d}_metrics.json'),
                                metrics=compare_metrics(metrics, stored['metrics']))
            final = run_dir / 'final_predictions.json.gz'
            if final.exists() and status == 'completed' and epoch == 66:
                with gzip.open(final, 'rt') as stream:
                    reproduction['records'] = compare_records(records, json.load(stream))
                reproduction['stored_predictions'] = str(final)
            write_json_new(output / 'reproduction.json', reproduction)
            print(json.dumps(dict(event='reproduction',
                                  reproduced=reproduction['metrics']['reproduced'],
                                  max_abs_difference=reproduction['metrics']['max_abs_difference'],
                                  records=reproduction.get('records'))), flush=True)
        del records, views
    write_json_new(output / 'export.json', dict(base, outputs=outputs, transform_self_check=self_check,
                                                command=sys.argv, seconds=time.monotonic() - started))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=FAMILIES, required=True)
    for name in ('run-dir', 'data', 'split', 'upstream', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--keep-exponent', type=float, default=DEFAULT_KEEP_EXPONENT,
                        help='Event keep probability k**exponent for shrunk views (2 or 3)')
    parser.add_argument('--fixed-pixels', type=Path,
                        help='JSON with sensor hot pixels left in place by the scale transform')
    parser.add_argument('--validation-scales', type=float, nargs='+',
                        default=list(DEFAULT_VALIDATION_SCALES))
    parser.add_argument('--train-scales', type=float, nargs='*', default=[1.0])
    parser.add_argument('--test-scales', type=float, nargs='*', default=[],
                        help='held-out test scales')
    return parser


def main() -> None:
    args = make_parser().parse_args()
    info = json.loads((args.run_dir / 'run.json').read_text())
    epoch, checkpoint, history = paper_checkpoint(args.run_dir, args.family, info)
    export(args, info, epoch, checkpoint, history, 'paper_validation', {})


if __name__ == '__main__':
    main()
