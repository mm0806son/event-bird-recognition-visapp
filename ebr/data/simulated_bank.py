"""Build the simulated-track ablation from FBD-SV training videos.

Select trajectories, interpolate frames with v2e, then crop the resulting
events into the same bank format as the real EV-Flying tracks.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import statistics
import xml.etree.ElementTree as ET

SOURCE_FPS = 25.0
FRAME_DT_US = 40000
IMAGE_W, IMAGE_H = 1280, 720


# --------------------------------------------------------------------------
# Track selection
# --------------------------------------------------------------------------

def parse_train_tracks(archive: Path) -> dict[str, dict[str, list[tuple[int, list[float], int]]]]:
    """Return clip -> track_id -> sorted [(frame, [x1, y1, x2, y2], difficulty)]."""
    from ebr.data.annotations import archive_members
    tracks: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for name, content in archive_members(archive):
        parts = Path(name).parts
        if 'train' not in parts:
            continue
        root = ET.fromstring(content)
        width = int(root.findtext('size/width'))
        height = int(root.findtext('size/height'))
        if (width, height) != (IMAGE_W, IMAGE_H):
            raise ValueError(f'Unexpected label size {width}x{height}: {name}')
        for obj in root.findall('object'):
            identity = obj.findtext('trackid', obj.findtext('track_id'))
            box = [float(obj.findtext('bndbox/' + k)) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
            difficulty = int(obj.findtext('difficult', '0'))
            tracks[Path(name).parent.name][identity].append((int(Path(name).stem), box, difficulty))
    return {clip: {tid: sorted(items, key=lambda r: r[0]) for tid, items in objs.items()}
            for clip, objs in tracks.items()}


def track_metrics(items: list[tuple[int, list[float], int]]) -> dict:
    """Motion and size metrics of one labelled track (pixels, source resolution)."""
    frames = [f for f, _, _ in items]
    boxes = [b for _, b, _ in items]
    centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    diagonals = [math.hypot(b[2] - b[0], b[3] - b[1]) for b in boxes]
    span = math.hypot(max(c[0] for c in centers) - min(c[0] for c in centers),
                      max(c[1] for c in centers) - min(c[1] for c in centers))
    steps = [math.hypot(centers[i + 1][0] - centers[i][0], centers[i + 1][1] - centers[i][1]) /
             (frames[i + 1] - frames[i]) for i in range(len(items) - 1)]
    border = sum(b[0] <= 1 or b[1] <= 1 or b[2] >= IMAGE_W - 1 or b[3] >= IMAGE_H - 1 for b in boxes)
    diag = statistics.median(diagonals)
    return dict(labels=len(items), first_frame=frames[0], last_frame=frames[-1],
                duplicate_frames=len(set(frames)) != len(frames),
                median_diagonal_px=diag, center_span_px=span, relative_span=span / diag,
                median_step_px_per_frame=statistics.median(steps) if steps else 0.0,
                border_fraction=border / len(items),
                median_difficulty=statistics.median(d for _, _, d in items))


def is_flying_candidate(m: dict, args: argparse.Namespace) -> bool:
    """Moving, continuous, mid-sized, mostly in frame; perched birds fail the span tests."""
    return (not m['duplicate_frames'] and m['labels'] >= args.min_labels
            and (m['last_frame'] - m['first_frame'] + 1) <= 1.25 * m['labels']
            and m['center_span_px'] >= args.min_span_px
            and m['relative_span'] >= args.min_relative_span
            and m['median_step_px_per_frame'] >= args.min_step_px
            and m['median_step_px_per_frame'] <= args.max_step_diagonals * m['median_diagonal_px']
            and args.min_diagonal_px <= m['median_diagonal_px'] <= args.max_diagonal_px
            and m['border_fraction'] <= args.max_border_fraction)


def select_tracks(tracks: dict, groups: list[list[str]], frame_counts: dict[str, int],
                  args: argparse.Namespace) -> dict:
    rng = random.Random(args.seed)
    group_of = {clip: gi for gi, group in enumerate(groups) for clip in group}
    per_group: dict[int, list[dict]] = defaultdict(list)
    n_candidate_clips = n_candidate_tracks = 0
    for clip, objects in sorted(tracks.items()):
        if frame_counts[clip] > args.max_clip_frames:
            continue
        found = []
        for tid, items in objects.items():
            m = track_metrics(items)
            if is_flying_candidate(m, args):
                found.append(dict(track_id=tid, metrics=m, frames=[f for f, _, _ in items],
                                  boxes=[b for _, b, _ in items]))
        if not found:
            continue
        n_candidate_clips += 1
        n_candidate_tracks += len(found)
        found.sort(key=lambda t: -t['metrics']['labels'])
        everything = {tid: dict(frames=[f for f, _, _ in items], boxes=[b for _, b, _ in items])
                      for tid, items in objects.items()}
        per_group[group_of[clip]].append(dict(clip=clip, n_frames=frame_counts[clip],
                                               group=group_of[clip], tracks=found[:args.tracks_per_clip],
                                               all_tracks=everything))
    chosen: dict[int, list[dict]] = {}
    for gi, clips in per_group.items():
        # Spread picks over box size so one group contributes different apparent sizes.
        clips.sort(key=lambda c: statistics.median(t['metrics']['median_diagonal_px'] for t in c['tracks']))
        cap = args.clips_per_group_large if len(groups[gi]) >= args.large_group else args.clips_per_group
        if len(clips) <= cap:
            chosen[gi] = clips
        else:
            idx = sorted({round(i * (len(clips) - 1) / (cap - 1)) for i in range(cap)}) if cap > 1 else [len(clips) // 2]
            chosen[gi] = [clips[i] for i in idx]
    order = sorted(chosen)
    rng.shuffle(order)
    ranked: list[dict] = []
    rank = 0
    while any(len(chosen[g]) > rank for g in order):
        for g in order:
            if len(chosen[g]) > rank:
                clip = dict(chosen[g][rank])
                clip['rank_in_group'] = rank
                ranked.append(clip)
        rank += 1
    selected, frames_total, tracks_total = [], 0, 0
    for clip in ranked:
        if tracks_total >= args.max_tracks or frames_total + clip['n_frames'] > args.max_frames:
            continue
        selected.append(clip)
        frames_total += clip['n_frames']
        tracks_total += len(clip['tracks'])
    return dict(candidate_clips=n_candidate_clips, candidate_tracks=n_candidate_tracks,
                groups_with_candidates=len(per_group), clips=selected,
                total_frames=frames_total, total_tracks=tracks_total,
                groups_used=len({c['group'] for c in selected}))


def cmd_select(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    metadata = json.loads(args.video_metadata.read_text())
    frame_counts = metadata.get('frame_counts')
    if frame_counts is None:
        frame_counts = {Path(v['path']).stem: int(v['nb_frames'])
                        for v in metadata['videos'] if '/train/' in v['path']}
    groups = json.loads(args.groups.read_text())['groups']
    tracks = parse_train_tracks(args.archive)
    if len(tracks) != 400 or tracks.keys() != frame_counts.keys():
        raise ValueError('Expected labels and frame counts for the same 400 FBD-SV training clips')
    result = select_tracks(tracks, groups, frame_counts, args)
    result['parameters'] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                            if k not in ('command', 'func')}
    result['scope'] = 'FBD-SV-2024 training tracks selected by bounding-box motion'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k not in ('clips', 'parameters')},
                     ensure_ascii=False))


# --------------------------------------------------------------------------
# Bank geometry (pure Python; shared with tests)
# --------------------------------------------------------------------------

BANK_FRAME_US = 33333          # far_bird_bank v1 frame period (EV-Flying 33 ms)
HALF_WINDOW_US = 16666.5       # event window half width around each reference time
DILATION_FRACTION = 0.15       # identical to the real bank (ebr/data/trajectory_bank.py)
DILATION_PX = 2.0
BORDER_MARGIN_PX = 4.0
MIN_FRAMES = 8
MAX_LABEL_GAP = 2              # bridge at most 2 missing annotations
V2E_PARAMS = dict(pos_thres=0.2, neg_thres=0.2, sigma_thres=0.03, cutoff_hz=0.0,
                  leak_rate_hz=0.05, shot_noise_rate_hz=0.1, refractory_period=0.0005)


def label_runs(frames: list[int], max_gap: int = MAX_LABEL_GAP) -> list[list[int]]:
    """Split sorted label frame indices into runs with at most max_gap missing labels inside."""
    runs: list[list[int]] = []
    for i, frame in enumerate(frames):
        if i and frame - frames[i - 1] - 1 <= max_gap:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def box_at(time_us: float, frames: list[int], boxes: list[list[float]]) -> list[float] | None:
    """Linearly interpolate a box in time (labels sit at frame*40 ms); None outside the support."""
    from bisect import bisect_right
    t = time_us / FRAME_DT_US
    if t < frames[0] or t > frames[-1]:
        return None
    j = min(bisect_right(frames, t), len(frames) - 1)
    i = max(j - 1, 0)
    if frames[j] == frames[i]:
        return list(boxes[i])
    a = (t - frames[i]) / (frames[j] - frames[i])
    return [(1 - a) * p + a * q for p, q in zip(boxes[i], boxes[j])]


def gap_bridged(time_us: float, frames: list[int]) -> bool:
    """True if the bracketing labels at time_us are not adjacent frames (a labelling gap)."""
    from bisect import bisect_right
    t = time_us / FRAME_DT_US
    j = min(bisect_right(frames, t), len(frames) - 1)
    return frames[j] - frames[max(j - 1, 0)] > 1


def dilate(box: list[float]) -> list[float]:
    mx = DILATION_FRACTION * (box[2] - box[0]) + DILATION_PX
    my = DILATION_FRACTION * (box[3] - box[1]) + DILATION_PX
    return [box[0] - mx, box[1] - my, box[2] + mx, box[3] + my]


def boxes_intersect(a: list[float], b: list[float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def bank_runs(track: dict, others: dict[str, dict]) -> list[dict]:
    """Resample one labelled track onto the 33333 us bank grid and cut it into clean runs.

    Grid reference times start 16.7 ms after the first label of a label run and stop 16.7 ms
    before its last label, so every +-16.7 ms event window lies inside the labelled span.
    Frames whose dilated box nears the sensor edge or hits any other labelled object are
    dropped (same rules as the real bank); the track splits there.
    """
    frames, boxes = track['frames'], track['boxes']
    result = []
    for run in label_runs(frames):
        f = [frames[i] for i in run]
        b = [boxes[i] for i in run]
        t_first, t_last = f[0] * FRAME_DT_US, f[-1] * FRAME_DT_US
        ref0 = int(round(t_first + HALF_WINDOW_US))
        k = 0
        pieces: list[list[dict]] = [[]]
        while ref0 + BANK_FRAME_US * k <= t_last - HALF_WINDOW_US:
            ref = ref0 + BANK_FRAME_US * k
            k += 1
            box = box_at(ref, f, b)
            wide = dilate(box)
            ok = (wide[0] >= BORDER_MARGIN_PX and wide[1] >= BORDER_MARGIN_PX
                  and wide[2] <= IMAGE_W - BORDER_MARGIN_PX and wide[3] <= IMAGE_H - BORDER_MARGIN_PX)
            if ok:
                for other in others.values():
                    if other is track:
                        continue
                    ob = box_at(ref, other['frames'], other['boxes'])
                    if ob is not None and boxes_intersect(wide, ob):
                        ok = False
                        break
            if ok:
                pieces[-1].append(dict(ref_us=ref, box=box, gap_bridged=gap_bridged(ref, f)))
            elif pieces[-1]:
                pieces.append([])
        result.extend(dict(frames=piece) for piece in pieces if len(piece) >= MIN_FRAMES)
    return result


def v2e_flags(params: dict) -> list[str]:
    return ['--pos_thres', str(params['pos_thres']), '--neg_thres', str(params['neg_thres']),
            '--sigma_thres', str(params['sigma_thres']), '--cutoff_hz', str(params['cutoff_hz']),
            '--leak_rate_hz', str(params['leak_rate_hz']),
            '--shot_noise_rate_hz', str(params['shot_noise_rate_hz']),
            '--refractory_period', str(params['refractory_period'])]


# --------------------------------------------------------------------------
# v2e staging and conversion
# --------------------------------------------------------------------------

OLD_GRID = 'inputFrameCounter + np.array(range(numOutputFramesThisBatch))*interframeTime'
NEW_GRID = 'inputFrameCounter + (np.array(range(numOutputFramesThisBatch)) + 0.5)*interframeTime'
OLD_SCALE = 'f = srcVideoRealProcessedDuration/(\n                    np.max(interpTimes)-np.min(interpTimes))'
NEW_SCALE = 'f = srcFrameIntervalS'
FIRST_RETURN = '            return None  # on first input frame we just setup the state of all internal nodes of pixels'
FIRST_FIX = '            self.t_previous = t_frame\n'


def patch_text(text: str, old: str, new: str, label: str) -> str:
    """Exact single-occurrence replacement; refuses unexpected upstream source."""
    if text.count(old) != 1:
        raise ValueError(f'Incompatible v2e source at {label}')
    return text.replace(old, new)


def stage_aligned_v2e(prefix: Path, destination: Path) -> Path:
    """Align interpolated frames to half steps and initialize time at the first frame.
    """
    import shutil
    core = prefix / 'lib/python3.10/site-packages/v2ecore'
    cli = patch_text((prefix / 'bin/v2e.py').read_text(), OLD_SCALE, NEW_SCALE, 'v2e.py scale')
    slomo = patch_text((core / 'slomo.py').read_text(), OLD_GRID, NEW_GRID, 'slomo.py grid')
    emulator = patch_text((core / 'emulator.py').read_text(), FIRST_RETURN, FIRST_FIX + FIRST_RETURN,
                          'emulator.py first frame')
    for name, source in (('v2e.py', cli), ('slomo.py', slomo), ('emulator.py', emulator)):
        compile(source, name, 'exec')
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(core, destination / 'v2ecore', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (destination / 'v2e.py').write_text(cli)
    (destination / 'v2ecore/slomo.py').write_text(slomo)
    (destination / 'v2ecore/emulator.py').write_text(emulator)
    return destination / 'v2e.py'


def read_train_video(archive: Path, clip: str, destination: Path) -> Path:
    """Copy one videos/train member out of the zip; any other split is refused."""
    import zipfile
    if not clip.startswith('bird_') or '/' in clip:
        raise ValueError(f'Bad clip name: {clip}')
    member = f'FBD-SV-2024/videos/train/{clip}.mp4'
    with zipfile.ZipFile(archive) as source:
        data = source.read(member)
    with destination.open('xb') as stream:
        stream.write(data)
    return destination


def extract_tracks(events, clip_entry: dict) -> list[dict]:
    """Cut label-free events from one clip's v2e output into far_bird_bank track arrays.

    events: (N, 4) array of t[us], x, y, polarity as written by v2e (sorted by t).
    """
    import numpy as np
    times = events[:, 0].astype(np.int64)
    others = clip_entry['all_tracks']
    out = []
    for track in clip_entry['tracks']:
        for r_index, run in enumerate(bank_runs(others[track['track_id']], others)):
            refs = np.asarray([f['ref_us'] for f in run['frames']], dtype=np.int64)
            boxes = np.asarray([f['box'] for f in run['frames']], dtype=np.float64)
            left = int(np.searchsorted(times, refs[0] - HALF_WINDOW_US, side='left'))
            right = int(np.searchsorted(times, refs[-1] + HALF_WINDOW_US, side='left'))
            part = events[left:right]
            t = part[:, 0].astype(np.float64)
            x1, y1, x2, y2 = (np.interp(t, refs.astype(np.float64), boxes[:, i]) for i in range(4))
            mx = DILATION_FRACTION * (x2 - x1) + DILATION_PX
            my = DILATION_FRACTION * (y2 - y1) + DILATION_PX
            px, py = part[:, 1] + 0.5, part[:, 2] + 0.5
            keep = (px >= x1 - mx) & (px < x2 + mx) & (py >= y1 - my) & (py < y2 + my)
            # Compare event density inside the dilated box with the surrounding ring.
            half_x, half_y = (x2 - x1) / 2 + mx, (y2 - y1) / 2 + my
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            outer = (np.abs(px - cx) < 2 * half_x) & (np.abs(py - cy) < 2 * half_y)
            ring_events = int((outer & ~keep).sum())
            sensor = part[keep]
            if len(sensor) < 1:
                continue
            centre_x = (boxes[:, 0] + boxes[:, 2]) / 2
            centre_y = (boxes[:, 1] + boxes[:, 3]) / 2
            arrays = dict(
                x=(sensor[:, 1] + 0.5 - centre_x[0]).astype(np.float32),
                y=(sensor[:, 2] + 0.5 - centre_y[0]).astype(np.float32),
                t=(sensor[:, 0].astype(np.int64) - refs[0]),
                p=sensor[:, 3].astype(np.uint8),
                frame_t=(refs - refs[0]).astype(np.int64),
                frame_cx=(centre_x - centre_x[0]).astype(np.float32),
                frame_cy=(centre_y - centre_y[0]).astype(np.float32),
                frame_w=(boxes[:, 2] - boxes[:, 0]).astype(np.float32),
                frame_h=(boxes[:, 3] - boxes[:, 1]).astype(np.float32),
                # No grid frame coincides with a 40 ms annotation; every box is resampled.
                frame_interpolated=np.ones(len(refs), dtype=np.uint8))
            # frame_t must be exactly 33333*k: enforce by construction of refs.
            assert np.array_equal(arrays['frame_t'], BANK_FRAME_US * np.arange(len(refs)))
            out.append(dict(
                arrays=arrays, run_index=r_index, track_id=track['track_id'],
                first_ref_us=int(refs[0]), last_ref_us=int(refs[-1]),
                origin_xy=(float(centre_x[0]), float(centre_y[0])),
                gap_bridged_frames=int(sum(f['gap_bridged'] for f in run['frames'])),
                ring_to_box_density=float((ring_events / 3.0) / len(sensor))))
    return out


def distribution(values) -> dict:
    values = sorted(values)
    if not values:
        return dict(count=0)
    q = lambda f: values[min(len(values) - 1, int(f * (len(values) - 1) + 0.5))]
    return dict(count=len(values), minimum=values[0], p10=q(0.1), median=statistics.median(values),
                p90=q(0.9), maximum=values[-1])


def summarize_arrays(arrays: dict) -> dict:
    import numpy as np
    sizes = np.sqrt(arrays['frame_w'].astype(np.float64) * arrays['frame_h'])
    edges = np.concatenate([arrays['frame_t'] - HALF_WINDOW_US, arrays['frame_t'][-1:] + HALF_WINDOW_US])
    per_frame = np.histogram(arrays['t'], bins=edges)[0]
    speeds = np.hypot(np.diff(arrays['frame_cx']), np.diff(arrays['frame_cy'])) / (BANK_FRAME_US * 1e-6)
    return dict(n_events=int(len(arrays['t'])), n_frames=int(len(arrays['frame_t'])),
                n_interpolated_frames=int(arrays['frame_interpolated'].sum()),
                median_box_sqrt_area_px=float(np.median(sizes)),
                median_events_per_frame=float(np.median(per_frame)),
                min_events_per_frame=int(per_frame.min()),
                median_speed_px_per_s=float(np.median(speeds)) if len(speeds) else 0.0,
                on_fraction=float(arrays['p'].mean()))


class BankWriter:
    """Exclusive-create bank directory in far_bird_bank v1 layout."""

    def __init__(self, directory: Path, header: dict) -> None:
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(f'Refusing to overwrite existing bank: {directory}')
        directory.mkdir(parents=False)
        (directory / 'tracks').mkdir()
        self.directory, self.header, self.tracks = directory, header, []

    def add(self, item: dict, clip: str, group: int, variant: str) -> None:
        import numpy as np
        track_id = f'{clip}_id{item["track_id"]}_r{item["run_index"]}_{variant}'
        relative = f'tracks/{track_id}.npz'
        with (self.directory / relative).open('xb') as stream:
            np.savez_compressed(stream, **item['arrays'])
        self.tracks.append(dict(
            id=track_id, file=relative, **summarize_arrays(item['arrays']),
            source=dict(fbd_clip=clip, fbd_track_id=item['track_id'], source_group_index=group,
                        video_time_first_ref_us=item['first_ref_us'], video_time_last_ref_us=item['last_ref_us'],
                        origin_x_px=item['origin_xy'][0], origin_y_px=item['origin_xy'][1],
                        gap_bridged_frames=item['gap_bridged_frames'], v2e_variant=variant,
                        ring_to_box_density=item['ring_to_box_density'])))

    def finish(self, extra_statistics: dict) -> dict:
        from datetime import datetime, timezone
        tracks = self.tracks
        stats = dict(
            tracks=len(tracks), source_clips=len({t['source']['fbd_clip'] for t in tracks}),
            events_total=sum(t['n_events'] for t in tracks), frames_total=sum(t['n_frames'] for t in tracks),
            n_frames=distribution(t['n_frames'] for t in tracks),
            n_events=distribution(t['n_events'] for t in tracks),
            median_box_sqrt_area_px=distribution(t['median_box_sqrt_area_px'] for t in tracks),
            median_events_per_frame=distribution(t['median_events_per_frame'] for t in tracks),
            median_speed_px_per_s=distribution(t['median_speed_px_per_s'] for t in tracks),
            **extra_statistics)
        index = dict(format='far_bird_bank', version=1, source='v2e_fbd_sv_2024_train',
                     builder='ebr/data/simulated_bank.py',
                     created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                     frame_period_us=BANK_FRAME_US, event_window_us=BANK_FRAME_US,
                     sensor_reference_wh=[IMAGE_W, IMAGE_H], source_pixel_scale=1.0,
                     coordinate_convention='event pixel centre minus frame-0 box centre, '
                                           'full-resolution px; t minus frame-0 reference, us',
                     tracks=tracks, statistics=stats, **self.header)
        with (self.directory / 'index.json').open('x') as stream:
            json.dump(index, stream, indent=2, allow_nan=False)
        return index


def bank_header(args: argparse.Namespace, selection: dict, variant: str, v2e_args: list[str],
                params: dict | None = None) -> dict:
    return dict(
        selection=dict(
            fbd_selection=selection['parameters'],
            bank_rules=dict(
                frame_grid='box track resampled linearly from 40 ms FBD labels to the 33333 us bank grid; first '
                           'reference = first label of a label run + 16667 us, last reference <= last label - '
                           '16667 us so every event window lies inside the labelled span',
                max_label_gap=MAX_LABEL_GAP, dilation_fraction=DILATION_FRACTION, dilation_px=DILATION_PX,
                border_margin_px=BORDER_MARGIN_PX, min_frames=MIN_FRAMES,
                other_object_overlap='frame dropped if dilated box intersects any other labelled object of the clip',
                split_rule='track split at dropped frames and label gaps > max_label_gap; runs < min_frames excluded',
                event_columns='v2e timestamp_us, x, y, polarity',
                frame_interpolated='1 for all frames: every grid box is resampled from 40 ms labels')),
        inputs=dict(
            source_dataset='FBD-SV-2024 videos/train',
            fbd_archive=str(args.archive), selection_file=str(args.selection),
            clips=[c['clip'] for c in selection['clips']],
            v2e_variant=variant, v2e_params=dict(params or V2E_PARAMS), v2e_extra_args=v2e_args,
            v2e_time_alignment='Super SloMo half-step image positions, '
                               'emulator clock initialized at the first frame',
            source_fps=SOURCE_FPS, source_resolution=[IMAGE_W, IMAGE_H],
            domain_notes='v2e events generated from 25 fps RGB video'))


def run_v2e(entry: Path, python: Path, video: Path, out_dir: Path, weight: Path, interpolate: bool,
            seed: int, log_path: Path, timeout: int, params: dict) -> float:
    import subprocess
    import time
    command = [str(python), str(entry), '-i', str(video), '--output_folder', str(out_dir),
               '--slomo_model', str(weight), '--no_preview', '--skip_video_output',
               '--output_width', str(IMAGE_W), '--output_height', str(IMAGE_H), '--batch_size', '2',
               *v2e_flags(params), '--dvs_h5', 'events.h5', '--dvs_emulator_seed', str(seed)]
    command += ['--auto_timestamp_resolution', 'True'] if interpolate else ['--disable_slomo']
    start = time.monotonic()
    with log_path.open('x') as log:
        log.write(' '.join(command) + '\n')
        log.flush()
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout,
                       env=dict(os.environ, OMP_NUM_THREADS='1'))
    return time.monotonic() - start


def load_events(path: Path, n_frames: int):
    import h5py
    import numpy as np
    with h5py.File(path, 'r') as data:
        events = data['events'][:]
    if events.ndim != 2 or events.shape[1] != 4 or len(events) == 0:
        raise ValueError(f'Expected a nonempty four-column event array in {path}')
    if not np.all(events[1:, 0] >= events[:-1, 0]):
        raise ValueError(f'Nonmonotonic timestamps in {path}')
    if events[:, 1].max() >= IMAGE_W or events[:, 2].max() >= IMAGE_H:
        raise ValueError(f'Coordinates outside the sensor in {path}')
    if not np.isin(events[:, 3], (0, 1)).all():
        raise ValueError(f'Invalid event polarity in {path}')
    if events[-1, 0] > (n_frames - 1) * FRAME_DT_US + 1:
        raise ValueError(f'Event after the last frame in {path}')
    return events


def convert_clip(order: int, clip_entry: dict, context: dict) -> dict:
    """Convert one clip and return its tracks in memory for ordered writing."""
    import time
    clip = clip_entry['clip']
    record = dict(clip=clip, order=order, n_frames=clip_entry['n_frames'])
    if time.monotonic() - context['started'] > context['wall_limit_s']:
        record['skipped_wall_limit'] = True
        return dict(record=record, items={})
    clip_dir = context['run_dir'] / 'clips' / clip
    clip_dir.mkdir(parents=True)
    video = read_train_video(context['archive'], clip, clip_dir / f'{clip}.mp4')
    items = {}
    for variant, interpolate in context['variants'].items():
        out_dir = clip_dir / variant
        try:
            record[f'{variant}_seconds'] = run_v2e(
                context['entry'], context['python'], video, out_dir, context['weights'], interpolate,
                context['seed'] + order, clip_dir / f'{variant}.log', timeout=context['clip_timeout_s'],
                params=context['params'])
            events = load_events(out_dir / 'events.h5', clip_entry['n_frames'])
            items[variant] = extract_tracks(events, clip_entry)
            record[f'{variant}_events_total'] = int(len(events))
            record[f'{variant}_tracks'] = len(items[variant])
        except Exception as error:
            record[f'{variant}_error'] = repr(error)
            print(f'FAILED {clip} {variant}: {error!r}', flush=True)
    return dict(record=record, items=items)


def cmd_convert(args: argparse.Namespace) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import time
    started = time.monotonic()
    selection = json.loads(args.selection.read_text())
    clips = selection['clips'][:args.max_clips] if args.max_clips else selection['clips']
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    variants = {name: name == 'interp' for name in args.variants}
    params = dict(pos_thres=args.pos_thres, neg_thres=args.neg_thres, sigma_thres=args.sigma_thres,
                  cutoff_hz=args.cutoff_hz, leak_rate_hz=args.leak_rate_hz,
                  shot_noise_rate_hz=args.shot_noise_rate_hz, refractory_period=args.refractory_period)
    with (run_dir / 'v2e_params.json').open('x') as out:
        json.dump(params, out, indent=1)
    context = dict(started=started, params=params, wall_limit_s=args.wall_limit_s, run_dir=run_dir, archive=args.archive,
                   entry=stage_aligned_v2e(args.v2e_prefix, run_dir / 'source'),
                   python=args.v2e_prefix / 'bin/python', weights=args.weights, seed=args.seed,
                   clip_timeout_s=args.clip_timeout_s, variants=variants)
    selection_used = dict(selection, clips=clips)
    writers = {}
    for variant in variants:
        header = bank_header(args, selection_used, variant,
                             ['--auto_timestamp_resolution', 'True'] if variants[variant] else ['--disable_slomo'],
                             params)
        writers[variant] = BankWriter(args.bank_root / f'{args.bank_name}_{variant}', header)
    per_clip = []
    # Preserve selection order even when conversion jobs finish out of order.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(convert_clip, order, entry, context) for order, entry in enumerate(clips)]
        for clip_entry, future in zip(clips, futures):
            result = future.result()
            for variant, items in result['items'].items():
                for item in items:
                    writers[variant].add(item, clip_entry['clip'], clip_entry['group'], variant)
            per_clip.append(result['record'])
            print(json.dumps(result['record']), flush=True)
            (run_dir / 'progress.json').write_text(json.dumps(per_clip, indent=1))
    done = [r for r in per_clip if not r.get('skipped_wall_limit')]
    extra = dict(clips_attempted=len(done), clips_skipped_wall_limit=len(per_clip) - len(done),
                 clips_failed=sum(any(k.endswith('_error') for k in r) for r in done),
                 v2e_process_seconds_interp=sum(r.get('interp_seconds', 0.0) for r in done),
                 v2e_process_seconds_nointerp=sum(r.get('nointerp_seconds', 0.0) for r in done),
                 job_wall_seconds=time.monotonic() - started, parallel_workers=args.workers,
                 frames_converted=sum(r['n_frames'] for r in done),
                 converted_clips=[r['clip'] for r in done])
    if len(done) != len(clips) or extra['clips_failed']:
        raise RuntimeError(f'Incomplete v2e conversion. See {run_dir / "progress.json"}')
    for variant, writer in writers.items():
        index = writer.finish(extra)
        print(json.dumps(dict(event='bank_built', variant=variant, directory=str(writer.directory),
                                  tracks=len(index['tracks']), events=index['statistics']['events_total'])), flush=True)


def add_bank_commands(sub) -> None:
    p = sub.add_parser('select', help='choose flying-bird tracks from FBD-SV train labels')
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--video-metadata', type=Path, default=Path('splits/fbd_training_groups.json'))
    p.add_argument('--groups', type=Path, default=Path('splits/fbd_training_groups.json'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--min-labels', type=int, default=10)
    p.add_argument('--min-span-px', type=float, default=40.0)
    p.add_argument('--min-relative-span', type=float, default=3.0)
    p.add_argument('--min-step-px', type=float, default=3.0)
    p.add_argument('--max-step-diagonals', type=float, default=0.7,
                   help='skip tracks moving more than this many box diagonals per 25 fps frame '
                        '(frame interpolation is unreliable for such displacements)')
    p.add_argument('--min-diagonal-px', type=float, default=12.0)
    p.add_argument('--max-diagonal-px', type=float, default=160.0)
    p.add_argument('--max-border-fraction', type=float, default=0.2)
    p.add_argument('--max-clip-frames', type=int, default=100)
    p.add_argument('--tracks-per-clip', type=int, default=2)
    p.add_argument('--clips-per-group', type=int, default=2)
    p.add_argument('--clips-per-group-large', type=int, default=4)
    p.add_argument('--large-group', type=int, default=8)
    p.add_argument('--max-tracks', type=int, default=200)
    p.add_argument('--max-frames', type=int, default=6500)
    p.set_defaults(func=cmd_select)

    def add_run_args(q: argparse.ArgumentParser) -> None:
        q.add_argument('--selection', type=Path, required=True)
        q.add_argument('--archive', type=Path, required=True)
        q.add_argument('--bank-root', type=Path, required=True)
        q.add_argument('--bank-name', required=True, help='banks are written to <root>/<name>_interp|nointerp')

    p = sub.add_parser('convert', help='convert selected video clips to event trajectories')
    add_run_args(p)
    p.add_argument('--run-dir', type=Path, default=Path.cwd(), help='directory for v2e outputs')
    p.add_argument('--v2e-prefix', type=Path, default=Path(
        '.venv'))
    p.add_argument('--weights', type=Path, default=Path(
        'weights/SuperSloMo39.ckpt'))
    p.add_argument('--seed', type=int, default=1000)
    p.add_argument('--variants', nargs='+', choices=('interp', 'nointerp'), default=['interp', 'nointerp'])
    p.add_argument('--pos-thres', type=float, default=V2E_PARAMS['pos_thres'])
    p.add_argument('--neg-thres', type=float, default=V2E_PARAMS['neg_thres'])
    p.add_argument('--sigma-thres', type=float, default=V2E_PARAMS['sigma_thres'])
    p.add_argument('--cutoff-hz', type=float, default=V2E_PARAMS['cutoff_hz'])
    p.add_argument('--leak-rate-hz', type=float, default=V2E_PARAMS['leak_rate_hz'])
    p.add_argument('--shot-noise-rate-hz', type=float, default=V2E_PARAMS['shot_noise_rate_hz'])
    p.add_argument('--refractory-period', type=float, default=V2E_PARAMS['refractory_period'])
    p.add_argument('--max-clips', type=int, default=0, help='debug: only the first N clips')
    p.add_argument('--wall-limit-s', type=float, default=17000.0, help='stop starting new clips after this')
    p.add_argument('--clip-timeout-s', type=int, default=1500)
    p.add_argument('--workers', type=int, default=3, help='concurrent v2e processes sharing the GPU')
    p.set_defaults(func=cmd_convert)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_bank_commands(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
