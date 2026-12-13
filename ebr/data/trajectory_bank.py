"""Extract bird trajectories from the 17 EV-Flying training recordings.

Interpolate boxes at event timestamps. Use only position, polarity and
time because the sensor files repeat annotation labels over 33 ms windows."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable

from ebr.data.annotations import parse_annotations, validate_split

FRAME_US = 33333
HALF_WINDOW_US = 16666.5
SENSOR_W, SENSOR_H = 1280, 720
BIRD, INSECT, IGNORE = 1, 2, -1

# Selection thresholds, fixed before building (documented in index.json).
SELECTION = dict(
    max_gap_frames=2,          # bridge at most 2 missing annotations by linear interpolation
    dilation_fraction=0.15,    # dilate each side by 15% of the box side ...
    dilation_px=2.0,           # ... plus 2 px (full resolution)
    border_margin_px=4.0,      # dilated box must stay >= 4 px inside the sensor
    min_frames=8,              # keep runs of >= 8 frames (~267 ms, two 4-frame chunks)
    min_events=1,
    other_object_overlap='frame dropped if dilated bird box intersects any other GT box '
                         '(bird, insect or ignore; different identity) at that reference',
    border_rule='frame dropped if its dilated box is within border_margin_px of the sensor edge',
    split_rule='a track is split at dropped frames and at gaps > max_gap_frames; '
               'sub-runs shorter than min_frames are excluded',
    event_columns='x, y, polarity, timestamp_us',
)


def train_sequences(split: dict) -> list[str]:
    """Return training recordings in split order."""
    train, validation = validate_split(split)
    if set(train) & set(validation):
        raise ValueError('Train/validation overlap')
    if any(not name.startswith('Train/') for name in train):
        raise ValueError('Only official Train recordings may be used')
    return list(train)


def dilate(box: list[float]) -> list[float]:
    x1, y1, x2, y2 = box
    mx = SELECTION['dilation_fraction'] * (x2 - x1) + SELECTION['dilation_px']
    my = SELECTION['dilation_fraction'] * (y2 - y1) + SELECTION['dilation_px']
    return [x1 - mx, y1 - my, x2 + mx, y2 + my]


def intersects(a: list[float], b: list[float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def inside_sensor(box: list[float], margin: float) -> bool:
    return (box[0] >= margin and box[1] >= margin
            and box[2] <= SENSOR_W - margin and box[3] <= SENSOR_H - margin)


def interpolate_track(rows: list[dict]) -> list[list[tuple[int, list[float], bool]]]:
    """Split one identity's rows into gap-bridged runs of (reference_us, box, interpolated)."""
    runs: list[list[tuple[int, list[float], bool]]] = []
    current: list[tuple[int, list[float], bool]] = []
    previous = None
    for row in rows:
        ref, box = row['reference_us'], [float(v) for v in row['box']]
        if previous is not None:
            steps = (ref - previous[0]) // FRAME_US
            if (ref - previous[0]) % FRAME_US or steps < 1:
                raise ValueError('Annotation off the 33333 us grid or duplicated')
            if steps - 1 > SELECTION['max_gap_frames']:
                runs.append(current)
                current = []
            else:
                for k in range(1, steps):
                    a = k / steps
                    interp = [(1 - a) * p + a * q for p, q in zip(previous[1], box)]
                    current.append((previous[0] + k * FRAME_US, interp, True))
        current.append((ref, box, False))
        previous = (ref, box)
    if current:
        runs.append(current)
    return runs


def select_runs(rows: list[dict]) -> tuple[list[dict], dict]:
    """Return clean bird runs of one recording and exclusion counters (stdlib only)."""
    by_ref: dict[int, list[tuple[tuple[int, int], list[float]]]] = {}
    birds: dict[int, list[dict]] = {}
    for row in rows:
        by_ref.setdefault(row['reference_us'], []).append(
            ((row['category'], row['identity']), row['box']))
        if row['category'] == BIRD:
            birds.setdefault(row['identity'], []).append(row)
    counters = dict(bird_tracks=len(birds), frames_border=0, frames_overlap=0,
                    runs_too_short=0, frames_in_short_runs=0, gap_splits=0)
    selected = []
    for identity, track in sorted(birds.items()):
        track.sort(key=lambda r: r['reference_us'])
        gap_runs = interpolate_track(track)
        counters['gap_splits'] += len(gap_runs) - 1
        for gap_run in gap_runs:
            good: list[tuple[int, list[float], bool]] = []
            pieces = []
            for ref, box, interp in gap_run:
                wide = dilate(box)
                ok = True
                if not inside_sensor(wide, SELECTION['border_margin_px']):
                    counters['frames_border'] += 1
                    ok = False
                elif any(key != (BIRD, identity) and intersects(wide, other)
                         for key, other in by_ref.get(ref, [])):
                    counters['frames_overlap'] += 1
                    ok = False
                if ok:
                    good.append((ref, box, interp))
                else:
                    pieces.append(good)
                    good = []
            pieces.append(good)
            for piece in pieces:
                if not piece:
                    continue
                if len(piece) < SELECTION['min_frames']:
                    counters['runs_too_short'] += 1
                    counters['frames_in_short_runs'] += len(piece)
                    continue
                selected.append(dict(identity=identity, frames=piece))
    return selected, counters


def extract_run(events: Any, run: dict) -> dict:
    """Cut label-free events inside the interpolated dilated box of one run (numpy)."""
    import numpy as np
    refs = np.asarray([f[0] for f in run['frames']], dtype=np.int64)
    boxes = np.asarray([f[1] for f in run['frames']], dtype=np.float64)
    begin, end = refs[0] - HALF_WINDOW_US, refs[-1] + HALF_WINDOW_US
    times = events[:, 3]
    left = int(np.searchsorted(times, begin, side='left'))
    right = int(np.searchsorted(times, end, side='left'))
    sensor = np.array(events[left:right, :4], dtype=np.float64)  # x, y, p, t only
    if len(sensor) and not (np.isfinite(sensor).all()
                            and np.isin(sensor[:, 2], (0.0, 1.0)).all()
                            and (sensor[:, 3] == np.floor(sensor[:, 3])).all()
                            and (np.diff(sensor[:, 3]) >= 0).all()
                            and (sensor[:, 3] >= begin).all() and (sensor[:, 3] < end).all()):
        raise ValueError('Invalid event slice')
    t = sensor[:, 3]
    reft = refs.astype(np.float64)
    x1, y1, x2, y2 = (np.interp(t, reft, boxes[:, i]) for i in range(4))
    mx = SELECTION['dilation_fraction'] * (x2 - x1) + SELECTION['dilation_px']
    my = SELECTION['dilation_fraction'] * (y2 - y1) + SELECTION['dilation_px']
    px, py = sensor[:, 0] + 0.5, sensor[:, 1] + 0.5
    keep = (px >= x1 - mx) & (px < x2 + mx) & (py >= y1 - my) & (py < y2 + my)
    sensor = sensor[keep]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    origin_x, origin_y = cx[0], cy[0]
    arrays = dict(
        x=(sensor[:, 0] + 0.5 - origin_x).astype(np.float32),
        y=(sensor[:, 1] + 0.5 - origin_y).astype(np.float32),
        t=(sensor[:, 3] - refs[0]).astype(np.int64),
        p=sensor[:, 2].astype(np.uint8),
        frame_t=(refs - refs[0]).astype(np.int64),
        frame_cx=(cx - origin_x).astype(np.float32),
        frame_cy=(cy - origin_y).astype(np.float32),
        frame_w=(boxes[:, 2] - boxes[:, 0]).astype(np.float32),
        frame_h=(boxes[:, 3] - boxes[:, 1]).astype(np.float32),
        frame_interpolated=np.asarray([f[2] for f in run['frames']], dtype=np.uint8))
    return arrays


def track_summary(arrays: dict) -> dict:
    import numpy as np
    sizes = np.sqrt(arrays['frame_w'].astype(np.float64) * arrays['frame_h'])
    edges = np.concatenate([arrays['frame_t'] - HALF_WINDOW_US,
                            arrays['frame_t'][-1:] + HALF_WINDOW_US])
    per_frame = np.histogram(arrays['t'], bins=edges)[0]
    speeds = np.hypot(np.diff(arrays['frame_cx']), np.diff(arrays['frame_cy'])) / (FRAME_US * 1e-6)
    return dict(n_events=int(len(arrays['t'])), n_frames=int(len(arrays['frame_t'])),
                n_interpolated_frames=int(arrays['frame_interpolated'].sum()),
                median_box_sqrt_area_px=float(np.median(sizes)),
                median_events_per_frame=float(np.median(per_frame)),
                min_events_per_frame=int(per_frame.min()),
                median_speed_px_per_s=float(np.median(speeds)) if len(speeds) else 0.0,
                on_fraction=float(arrays['p'].mean()) if len(arrays['p']) else 0.0)


def distribution(values: Iterable[float]) -> dict:
    values = sorted(values)
    if not values:
        return dict(count=0)
    q = lambda f: values[min(len(values) - 1, int(f * (len(values) - 1) + 0.5))]
    return dict(count=len(values), minimum=values[0], p10=q(0.1), median=statistics.median(values),
                p90=q(0.9), maximum=values[-1])


def build(data: Path, split_path: Path, output: Path, only: list[str] | None = None) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Trajectory bank already exists at {output}')
    split = json.loads(split_path.read_text())
    names = train_sequences(split)
    if only:
        if not set(only) <= set(names):
            raise ValueError('Requested recordings outside train_full')
        names = [n for n in names if n in only]
    import numpy as np
    output.mkdir(parents=False)
    (output / 'tracks').mkdir()
    tracks, per_recording = [], {}
    for name in names:
        folder = data / name
        rows = parse_annotations((folder / 'coordinates.txt').read_text().splitlines())
        runs, counters = select_runs(rows)
        events = np.load(folder / (folder.name + '.npy'), mmap_mode='r', allow_pickle=False)
        if events.dtype != np.dtype('<f8') or events.ndim != 2 or events.shape[1] != 6:
            raise ValueError(f'Unexpected event array layout: {name}')
        kept = 0
        for index, run in enumerate(runs):
            arrays = extract_run(events, run)
            if len(arrays['t']) < SELECTION['min_events']:
                counters['runs_no_events'] = counters.get('runs_no_events', 0) + 1
                continue
            track_id = f"{name.replace('/', '-')}_id{run['identity']}_r{index}"
            relative = f'tracks/{track_id}.npz'
            with (output / relative).open('xb') as stream:
                np.savez_compressed(stream, **arrays)
            summary = track_summary(arrays)
            tracks.append(dict(id=track_id, file=relative, **summary, source=dict(
                recording=name, identity=run['identity'],
                first_reference_us=int(run['frames'][0][0]),
                last_reference_us=int(run['frames'][-1][0]))))
            kept += 1
        counters['tracks_kept'] = kept
        per_recording[name] = counters
        print(json.dumps(dict(event='recording', name=name, **counters)), flush=True)
    stats = dict(
        tracks=len(tracks), recordings_with_tracks=len({t['source']['recording'] for t in tracks}),
        events_total=sum(t['n_events'] for t in tracks),
        frames_total=sum(t['n_frames'] for t in tracks),
        n_frames=distribution(t['n_frames'] for t in tracks),
        n_events=distribution(t['n_events'] for t in tracks),
        median_box_sqrt_area_px=distribution(t['median_box_sqrt_area_px'] for t in tracks),
        median_events_per_frame=distribution(t['median_events_per_frame'] for t in tracks),
        median_speed_px_per_s=distribution(t['median_speed_px_per_s'] for t in tracks),
        per_recording=per_recording)
    index = dict(format='far_bird_bank', version=1, source='real_ev_flying_train_full',
                 builder='ebr/data/trajectory_bank.py',
                 created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                 frame_period_us=FRAME_US, event_window_us=FRAME_US,
                 sensor_reference_wh=[SENSOR_W, SENSOR_H], source_pixel_scale=1.0,
                 coordinate_convention='event pixel centre minus frame-0 box centre, '
                                       'full-resolution px; t minus frame-0 reference, us',
                 selection=SELECTION,
                 inputs=dict(data=str(data), split=str(split_path), recordings=names),
                 tracks=tracks, statistics=stats)
    with (output / 'index.json').open('x') as stream:
        json.dump(index, stream, indent=2, allow_nan=False)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', nargs='*', help='subset of train_full recordings (debug)')
    args = parser.parse_args()
    index = build(args.data, args.split, args.output, args.only)
    stats = {k: v for k, v in index['statistics'].items() if k != 'per_recording'}
    print(json.dumps(dict(event='bank_built', output=str(args.output), **stats)), flush=True)


if __name__ == '__main__':
    sys.exit(main())
