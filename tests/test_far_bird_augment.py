"""Tests for the far-bird bank and paste augmentation."""
import dataclasses
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

from ebr.data import augmentation as fa
from ebr.data import trajectory_bank as fb

try:
    import numpy as np
except ImportError:
    np = None

needs_numpy = unittest.skipIf(np is None, 'Requires NumPy')
SPLIT = json.loads((ROOT / 'splits' / 'ev_flying_v1.json').read_text())
CONFIG = json.loads((ROOT / 'configs' / 'evrtdetr_farbird.json').read_text())
PARAMS = fa.AugmentParams.from_config(CONFIG['augmentation'])


def moving_meta(frames=12, vx=300.0, vy=-90.0, w=30.0, h=20.0, track_id='syn'):
    """Constant-velocity track: px/s velocity, frame step 33333 us."""
    dt = fa.FRAME_US * 1e-6
    return fa.TrackMeta(track_id, tuple(vx * dt * k for k in range(frames)),
                        tuple(vy * dt * k for k in range(frames)),
                        tuple(w for _ in range(frames)), tuple(h for _ in range(frames)))


class PureGeometryTest(unittest.TestCase):
    def test_scale_preserves_relative_speed(self):
        meta = moving_meta()
        original = math.hypot(meta.frame_cx[5] - meta.frame_cx[1],
                              meta.frame_cy[5] - meta.frame_cy[1]) / meta.frame_w[1]
        for scale in (0.35, 0.5, 0.8):
            for flip in (1, -1):
                boxes = fa.paste_boxes(meta, 1, 5, scale, flip, (600.0, 300.0))
                c0 = ((boxes[0][0] + boxes[0][2]) / 2, (boxes[0][1] + boxes[0][3]) / 2)
                c4 = ((boxes[4][0] + boxes[4][2]) / 2, (boxes[4][1] + boxes[4][3]) / 2)
                width = boxes[0][2] - boxes[0][0]
                self.assertAlmostEqual(width, scale * 30.0)
                relative = math.hypot(c4[0] - c0[0], c4[1] - c0[1]) / width
                self.assertAlmostEqual(relative, original, places=9)  # body lengths per time

    def test_box_transform(self):
        meta = moving_meta(frames=8, vx=333.33, vy=0.0, w=40.0, h=20.0)
        boxes = fa.paste_boxes(meta, 2, 3, 0.5, -1, (100.0, 200.0))
        self.assertEqual(boxes[0], [90.0, 195.0, 110.0, 205.0])
        dx = 0.5 * -1 * (meta.frame_cx[3] - meta.frame_cx[2])
        self.assertAlmostEqual((boxes[1][0] + boxes[1][2]) / 2, 100.0 + dx)
        self.assertLess(boxes[1][0], boxes[0][0])  # flipped: moves left
        bounds = fa.placement_range(meta, 0, 4, 0.5, 1, 4.0, (1280, 720))
        for cx, cy in ((bounds[0], bounds[2]), (bounds[1], bounds[3])):
            for b in fa.paste_boxes(meta, 0, 4, 0.5, 1, (cx, cy)):
                self.assertGreaterEqual(b[0], 4.0 - 1e-9)
                self.assertGreaterEqual(b[1], 4.0 - 1e-9)
                self.assertLessEqual(b[2], 1276.0 + 1e-9)
                self.assertLessEqual(b[3], 716.0 + 1e-9)
        self.assertTrue(fa.boxes_clear([0, 0, 10, 10], [18, 0, 20, 10], 8))
        self.assertFalse(fa.boxes_clear([0, 0, 10, 10], [17, 0, 20, 10], 8))

    def test_label_box_keeps_margin(self):
        box = [100.0, 200.0, 112.0, 208.0]
        self.assertEqual(fa.label_box(box, 0.5, 0.0, (1280, 720)), box)
        wide = fa.label_box(box, 0.5, 8.0, (1280, 720))
        self.assertAlmostEqual(wide[2] - wide[0], 12.0 + 0.5 * 8.0)  # s*w + (1-s)*alpha
        self.assertAlmostEqual(wide[3] - wide[1], 8.0 + 0.5 * 8.0)
        self.assertAlmostEqual(wide[0] + wide[2], box[0] + box[2])  # centred
        self.assertEqual(fa.label_box(box, 1.0, 8.0, (1280, 720)), box)  # s = 1: no change
        self.assertEqual(fa.label_box([0.5, 1.0, 9.0, 9.0], 0.4, 8.0, (1280, 720))[:2], [0.0, 0.0])
        with self.assertRaises(ValueError):
            fa.AugmentParams.from_config(dict(CONFIG['augmentation'], label_margin_px=40.0))

    def test_keep_between_s2_and_s(self):
        for s in (0.35, 0.6, 0.8):
            self.assertAlmostEqual(fa.keep_probability(s, 1.0), s)
            self.assertAlmostEqual(fa.keep_probability(s, 2.0), s * s)
        with self.assertRaises(ValueError):
            fa.keep_probability(0.5, 4.5)
        bad = dict(CONFIG['augmentation'], keep_exponent_uniform=[0.5, 2.0])
        with self.assertRaises(ValueError):
            fa.AugmentParams.from_config(bad)

    def test_plan_constraints_and_determinism(self):
        tracks = [moving_meta(track_id=f't{i}', w=20.0 + 5 * i, h=15.0 + 3 * i) for i in range(6)]
        existing = [[[600.0, 300.0, 680.0, 360.0]] for _ in range(4)]
        planned, scales = 0, []
        for chunk in range(400):
            a = fa.plan_chunk(fa.chunk_rng(7, 3, 2, chunk), tracks, PARAMS, 4, existing)
            b = fa.plan_chunk(fa.chunk_rng(7, 3, 2, chunk), tracks, PARAMS, 4, existing)
            self.assertEqual(a, b)
            for plan in a:
                planned += 1
                scales.append(plan.scale)
                self.assertTrue(0.35 <= plan.scale <= 0.8)
                self.assertTrue(plan.scale ** 2 - 1e-12 <= plan.keep <= plan.scale + 1e-12)
                for j, box in enumerate(plan.boxes):
                    self.assertTrue(box[0] >= 4 and box[1] >= 4 and box[2] <= 1276 and box[3] <= 716)
                    self.assertGreaterEqual(min(box[2] - box[0], box[3] - box[1]), 8.0 - 1e-9)
                    self.assertTrue(fa.boxes_clear(box, existing[j][0], PARAMS.gt_clearance_px))
                    for other in a:
                        if other is not plan:
                            self.assertTrue(fa.boxes_clear(box, other.boxes[j], 8.0))
        self.assertGreater(planned, 80)  # p=0.3 x ~1.25 pastes over 400 chunks
        differs = sum(fa.plan_chunk(fa.chunk_rng(7, 3, 2, c), tracks, PARAMS, 4, existing)
                      != fa.plan_chunk(fa.chunk_rng(7, 4, 2, c), tracks, PARAMS, 4, existing)
                      for c in range(100))
        self.assertGreater(differs, 20)  # epoch changes the draw

    def test_config_recipe_identical_except_augmentation(self):
        full = json.loads((ROOT / 'configs' / 'evrtdetr_full.json').read_text())
        mine = dict(CONFIG)
        self.assertIsInstance(mine.pop('augmentation'), dict)
        full.pop('augmentation')
        self.assertEqual(mine, full)


R0_CONFIG = json.loads((ROOT / 'configs' / 'evrtdetr_farbird_r0.json').read_text())
R2_CONFIG = json.loads((ROOT / 'configs' / 'evrtdetr_farbird_r2.json').read_text())
R0_PARAMS = fa.AugmentParams.from_config(R0_CONFIG['augmentation'])
R2_PARAMS = fa.AugmentParams.from_config(R2_CONFIG['augmentation'])
R2M_CONFIG = json.loads((ROOT / 'configs' / 'evrtdetr_farbird_r2m.json').read_text())
R2M_PARAMS = fa.AugmentParams.from_config(R2M_CONFIG['augmentation'])


class ConditionConfigTest(unittest.TestCase):
    def test_only_tested_parameters_differ(self):
        allowed = dict(R0={'condition', 'condition_note', 'scale_log_uniform',
                           'max_box_sqrt_area_px', 'visibility_resamples', 'chunk_probability',
                           'rate_matching'},
                       R2={'condition', 'condition_note', 'keep_exponent_uniform',
                           'visibility_resamples', 'rate_matching'})
        for name, cfg in (('R0', R0_CONFIG), ('R2', R2_CONFIG)):
            other = dict(cfg)
            block = other.pop('augmentation')
            reference = dict(CONFIG)
            ref_block = reference.pop('augmentation')
            self.assertEqual(other, reference)  # training recipe identical
            changed = {k for k in set(block) | set(ref_block) if block.get(k) != ref_block.get(k)}
            self.assertLessEqual(changed, allowed[name])
            self.assertEqual(block['condition'], name)
        self.assertEqual(PARAMS.visibility_resamples, 0)
        self.assertEqual(PARAMS.max_sqrt_area, 40.0)
        self.assertEqual(R0_PARAMS.scale_range, (1.0, 1.0))
        self.assertEqual(R0_PARAMS.max_sqrt_area, math.inf)
        self.assertEqual(R2_PARAMS.keep_exponent_range, (2.0, 3.7))
        self.assertEqual(R2_PARAMS.visibility_resamples, 1)  # calibrated rate-matching K
        self.assertEqual(R0_PARAMS.chunk_probability, 0.287)  # calibrated rate-matching p

    def test_r0_unit_scale_pastes_bank_size(self):
        big = moving_meta(w=80.0, h=60.0, track_id='big')  # rejected by R's 40 px cap
        n = 0
        for chunk in range(300):
            for plan in fa.plan_chunk(fa.chunk_rng(11, 1, 0, chunk), [big], R0_PARAMS, 4, [[]] * 4):
                n += 1
                self.assertEqual(plan.scale, 1.0)
                self.assertEqual(plan.keep, 1.0)
                for j, box in enumerate(plan.boxes):
                    self.assertAlmostEqual(box[2] - box[0], big.frame_w[plan.k0 + j])
                    self.assertAlmostEqual(box[3] - box[1], big.frame_h[plan.k0 + j])
            for plan in fa.plan_chunk(fa.chunk_rng(11, 1, 0, chunk), [big], PARAMS, 4, [[]] * 4):
                self.assertLessEqual(plan.scale * math.sqrt(80.0 * 60.0), 40.0 + 1e-9)  # R cap
        self.assertGreater(n, 50)

    def test_r2_keep_bounds(self):
        tracks = [moving_meta(track_id=f't{i}', w=20.0 + 6 * i, h=15.0 + 4 * i) for i in range(6)]
        n = 0
        for chunk in range(400):
            for plan in fa.plan_chunk(fa.chunk_rng(23, 2, 1, chunk), tracks, R2_PARAMS, 4, [[]] * 4):
                n += 1
                self.assertTrue(plan.scale ** 3.7 - 1e-12 <= plan.keep <= plan.scale ** 2 + 1e-12)
        self.assertGreater(n, 80)
        with self.assertRaises(ValueError):
            fa.AugmentParams.from_config(dict(R2_CONFIG['augmentation'], keep_exponent_uniform=[2.0, 4.5]))

    def test_same_rng_stream_as_r(self):
        """R0 differs from R only in drawn values, not in the number of RNG draws per plan."""
        tracks = [moving_meta(track_id=f't{i}', w=12.0, h=10.0) for i in range(3)]
        for chunk in range(50):
            a, b = fa.chunk_rng(7, 1, 0, chunk), fa.chunk_rng(7, 1, 0, chunk)
            pa = fa.plan_one(a, tracks, PARAMS, 4, [[]] * 4, [], -1000)
            pb = fa.plan_one(b, tracks, R0_PARAMS, 4, [[]] * 4, [], -1000)
            if pa is not None and pb is not None:
                self.assertEqual((pa.track_index, pa.k0, pa.flip, pa.thinning_seed),
                                 (pb.track_index, pb.k0, pb.flip, pb.thinning_seed))


    def test_r2m_differs_from_r2_in_labels_only(self):
        other, reference = dict(R2M_CONFIG), dict(R2_CONFIG)
        block, ref_block = other.pop('augmentation'), reference.pop('augmentation')
        self.assertEqual(other, reference)  # training recipe identical
        changed = {k for k in set(block) | set(ref_block) if block.get(k) != ref_block.get(k)}
        self.assertEqual(changed, {'condition', 'condition_note', 'label_margin_px'})
        self.assertEqual(block['condition'], 'R2M')
        self.assertEqual(R2M_PARAMS.label_margin_px, 8.0)
        self.assertEqual((PARAMS.label_margin_px, R0_PARAMS.label_margin_px, R2_PARAMS.label_margin_px),
                         (0.0, 0.0, 0.0))
        self.assertEqual(dataclasses.replace(R2M_PARAMS, label_margin_px=0.0), R2_PARAMS)
        tracks = [moving_meta(track_id=f't{i}', w=20.0 + 6 * i, h=15.0 + 4 * i) for i in range(6)]
        for chunk in range(200):  # planning, placement and thinning seeds are unchanged
            self.assertEqual(fa.plan_chunk(fa.chunk_rng(7, 3, 1, chunk), tracks, R2_PARAMS, 4, [[]] * 4),
                             fa.plan_chunk(fa.chunk_rng(7, 3, 1, chunk), tracks, R2M_PARAMS, 4, [[]] * 4))


class ResumeSupportTest(unittest.TestCase):
    """Resume training with the same trajectory bank."""

    def test_resume_arguments_and_config(self):
        from tools import train_evrtdetr as tf
        args = tf.build_parser().parse_args([
            '--data', 'd', '--split', 's', '--config', 'c', '--upstream', 'u', '--output', 'o',
            '--seed', '11', '--bank', 'b', '--resume', '/x/results/epoch036.pt'])
        self.assertEqual(args.resume, Path('/x/results/epoch036.pt'))
        a = tf.resolve_config(R2_CONFIG, Path('/banks/real'))
        b = tf.resolve_config(R2_CONFIG, Path('/banks/real'))
        self.assertEqual(a, b)  # run() compares checkpoint['config'] == cfg on resume
        self.assertEqual(a['augmentation']['bank_path'], '/banks/real')
        self.assertNotEqual(R2_CONFIG['augmentation']['bank_path'], '/banks/real')  # input untouched

    def test_epoch_determinism_survives_restart(self):
        """Plans depend only on (seed, epoch, sequence, chunk), not on what ran before."""
        tracks = [moving_meta(track_id=f't{i}') for i in range(4)]
        fresh = [fa.plan_chunk(fa.chunk_rng(7, 37, 3, c), tracks, R2_PARAMS, 4, [[]] * 4) for c in range(60)]
        for c in range(60):  # simulate earlier epochs consuming other RNGs
            fa.plan_chunk(fa.chunk_rng(7, 36, 3, c), tracks, R2_PARAMS, 4, [[]] * 4)
        again = [fa.plan_chunk(fa.chunk_rng(7, 37, 3, c), tracks, R2_PARAMS, 4, [[]] * 4) for c in range(60)]
        self.assertEqual(fresh, again)


class _FakeBase:
    def __init__(self, sequence_id):
        self.sequence_id = sequence_id
        self.window_us = fa.FRAME_US
        self.frames = []

    def contiguous_chunks(self, length):
        return []

    def __len__(self):
        return 0


class SplitSafetyTest(unittest.TestCase):
    def test_no_validation_or_test_touched(self):
        names = fb.train_sequences(SPLIT)
        self.assertEqual(sorted(names), sorted(SPLIT['train_full']))
        self.assertFalse(set(names) & set(SPLIT['validation']))
        self.assertTrue(all(n.startswith('Train/') for n in names))
        bank = fa.Bank(path=Path('.'), index={}, tracks=[])
        state = fa.AugmentState(seed=7)
        for name in SPLIT['validation'] + SPLIT['test_final']:
            with self.assertRaises(ValueError):
                fa.wrap_train([_FakeBase(name)], bank, PARAMS, state, 4, SPLIT)
        wrapped = fa.wrap_train([_FakeBase(SPLIT['train_full'][0])], bank, PARAMS, state, 4, SPLIT)
        self.assertEqual(wrapped[0].sequence_id, SPLIT['train_full'][0])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                fb.build(Path(tmp), ROOT / 'splits' / 'ev_flying_v1.json', Path(tmp) / 'bank',
                         only=[SPLIT['validation'][0]])
            self.assertFalse((Path(tmp) / 'bank').exists())

    def test_no_output_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / 'bank'
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                fb.build(Path(tmp), ROOT / 'splits' / 'ev_flying_v1.json', existing)
            from tools import train_evrtdetr as tf
            target = Path(tmp) / 'x.json'
            tf.save_json(target, {'a': 1})
            with self.assertRaises(FileExistsError):
                tf.save_json(target, {'a': 2})
            self.assertEqual(json.loads(target.read_text()), {'a': 1})

    def test_run_selection_rules(self):
        F = fa.FRAME_US
        rows = []
        for k in range(30):
            if k in (10, 11):  # 2-frame gap: bridged by interpolation
                continue
            x = 100 + 10 * k if k < 20 else 2  # frames >= 20 touch the left border
            rows.append(dict(reference_us=k * F, box=[x, 300, x + 20, 320], identity=5, category=1))
        rows.append(dict(reference_us=5 * F, box=[148, 300, 160, 320], identity=9, category=2))
        rows.sort(key=lambda r: r['reference_us'])
        runs, counters = fb.select_runs(rows)
        self.assertEqual(counters['frames_overlap'], 1)
        self.assertEqual(counters['frames_border'], 10)
        self.assertEqual([len(r['frames']) for r in runs], [14])  # frames 6..19
        self.assertEqual(sum(f[2] for f in runs[0]['frames']), 2)
        self.assertEqual(counters['runs_too_short'], 1)  # frames 0..4


@needs_numpy
class NumpyBankTest(unittest.TestCase):
    def synthetic_arrays(self, frames=10, n=2000, seed=0):
        rng = np.random.default_rng(seed)
        t = np.sort(rng.integers(-16666, fa.FRAME_US * (frames - 1) + 16666, n)).astype(np.int64)
        x = rng.normal(0, 5, n) + 10.0 * t / fa.FRAME_US  # body moves with frame_cx
        return dict(x=x.astype(np.float32), y=rng.normal(0, 3, n).astype(np.float32),
                    t=t, p=rng.integers(0, 2, n).astype(np.uint8),
                    frame_t=(fa.FRAME_US * np.arange(frames)).astype(np.int64),
                    frame_cx=(10.0 * np.arange(frames)).astype(np.float32),
                    frame_cy=np.zeros(frames, np.float32),
                    frame_w=np.full(frames, 30, np.float32), frame_h=np.full(frames, 20, np.float32),
                    frame_interpolated=np.zeros(frames, np.uint8))

    def write_bank(self, root, arrays_list):
        root.mkdir()
        (root / 'tracks').mkdir()
        tracks = []
        for i, arrays in enumerate(arrays_list):
            tid = f'trk{i}'
            fa.save_track(root / 'tracks' / f'{tid}.npz', arrays)
            tracks.append(dict(id=tid, file=f'tracks/{tid}.npz', n_events=len(arrays['t']),
                               n_frames=len(arrays['frame_t'])))
        index = dict(format='far_bird_bank', version=1, source='test', frame_period_us=fa.FRAME_US,
                     event_window_us=fa.FRAME_US, sensor_reference_wh=[1280, 720], tracks=tracks)
        (root / 'index.json').write_text(json.dumps(index))

    def test_bank_format_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            arrays = self.synthetic_arrays()
            self.write_bank(Path(tmp) / 'bank', [arrays])
            bank = fa.load_bank(Path(tmp) / 'bank')
            self.assertEqual(len(bank.tracks), 1)
            for key in fa.FORMAT_KEYS:
                np.testing.assert_array_equal(bank.tracks[0].arrays[key], arrays[key])
                self.assertEqual(bank.tracks[0].arrays[key].dtype, arrays[key].dtype)
            with self.assertRaises(FileExistsError):
                fa.save_track(Path(tmp) / 'bank' / 'tracks' / 'trk0.npz', arrays)
            broken = dict(arrays, frame_t=arrays['frame_t'] + 1)
            with self.assertRaises(ValueError):
                fa.validate_track_arrays(broken)
            labelled = dict(arrays, label=np.zeros(len(arrays['t']), np.float32))
            with self.assertRaises(ValueError):
                fa.validate_track_arrays(labelled)

    def test_thinning_determinism_and_rate(self):
        arrays = self.synthetic_arrays(n=20000)
        track = fa.BankTrack(meta=fa.TrackMeta('a', *(tuple(map(float, arrays[k])) for k in
                                                   ('frame_cx', 'frame_cy', 'frame_w', 'frame_h'))),
                             arrays=arrays, info={})
        plan = fa.PastePlan(0, 2, 0.5, 1.5, 0.5 ** 1.5, 1, (640.0, 360.0), ((0,) * 4,) * 4, 123, -1000)
        a, ca = fa.realize_paste(track, plan, 10 * fa.FRAME_US, 4)
        b, cb = fa.realize_paste(track, plan, 10 * fa.FRAME_US, 4)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(ca, cb)
        c, _ = fa.realize_paste(track, dataclasses.replace(plan, thinning_seed=124),
                                10 * fa.FRAME_US, 4)
        self.assertFalse(len(a) == len(c) and np.array_equal(a, c))
        window = ((arrays['t'] >= 2 * fa.FRAME_US - 16666.5)
                  & (arrays['t'] < 5 * fa.FRAME_US + 16666.5)).sum()
        self.assertAlmostEqual(len(a) / window, plan.keep, delta=0.02)
        # Integer pixels, valid polarity, times aligned to the chunk window.
        self.assertTrue((a[:, 0] == np.floor(a[:, 0])).all() and np.isin(a[:, 2], (0, 1)).all())
        self.assertTrue((a[:, 3] >= 10 * fa.FRAME_US - 16666.5).all())
        self.assertTrue((a[:, 3] < 13 * fa.FRAME_US + 16666.5).all())
        # The mean pasted x tracks the scaled trajectory (speed scaled by s).
        mean0 = a[np.abs(a[:, 3] - 10 * fa.FRAME_US) < 16666, 0].mean()
        mean3 = a[np.abs(a[:, 3] - 13 * fa.FRAME_US) < 16666, 0].mean()
        self.assertAlmostEqual(mean3 - mean0, 0.5 * 30.0, delta=1.5)

    def test_bank_extraction_label_free(self):
        F = fa.FRAME_US
        frames = [(k * F, [100.0 + 4 * k, 200.0, 120.0 + 4 * k, 210.0], False) for k in range(8)]
        rng = np.random.default_rng(1)
        rows = []
        for t in range(-16000, 7 * F + 16000, 50):
            cx = 110 + 4 * t / F
            rows.append([math.floor(cx + rng.normal(0, 3)), math.floor(205 + rng.normal(0, 2)), 1, t])
            rows.append([600, 600, 0, t])  # far-away background, excluded
        events = np.full((len(rows), 6), np.nan)
        events[:, :4] = np.asarray(rows, float)  # NaN labels expose accidental use of annotation columns.
        arrays = fb.extract_run(events, dict(identity=1, frames=frames))
        fa.validate_track_arrays(arrays)
        self.assertFalse((np.abs(arrays['x']) > 200).any())
        self.assertEqual(arrays['frame_cx'][0], 0.0)
        self.assertAlmostEqual(float(arrays['frame_cx'][7]), 28.0)
        self.assertGreater(len(arrays['t']), 0.9 * len(rows) / 2)


@needs_numpy
class NumpyWrapperTest(unittest.TestCase):
    """End-to-end: wrapped dataset reuses the original representation code."""

    def test_wrapped_sample(self):
        from ebr.data.dataset import EVSequenceDataset
        F = fa.FRAME_US
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'Train' / '0'
            folder.mkdir(parents=True)
            lines = [f'{k * F / 1e6:.6f}: 300.0, 300.0, 340.0, 330.0, 1, 2' for k in range(1, 9)]
            (folder / 'coordinates.txt').write_text('\n'.join(lines) + '\n')
            rng = np.random.default_rng(0)
            n = 40000
            ev = np.zeros((n, 6))
            ev[:, 0] = rng.integers(0, 1280, n)
            ev[:, 1] = rng.integers(0, 720, n)
            ev[:, 2] = rng.integers(0, 2, n)
            ev[:, 3] = np.sort(rng.integers(0, 10 * F, n))
            np.save(folder / '0.npy', ev)
            base = EVSequenceDataset(tmp, 'Train/0')
            bank_dir = Path(tmp) / 'bank'
            NumpyBankTest.write_bank(None, bank_dir, [NumpyBankTest.synthetic_arrays(None, frames=12, n=30000)])
            bank = fa.load_bank(bank_dir)
            params = fa.AugmentParams.from_config(dict(CONFIG['augmentation'], chunk_probability=1.0))
            state = fa.AugmentState(seed=7, epoch=1)
            split = dict(SPLIT, train_full=['Train/0'], validation=[])
            ds = fa.wrap_train([base], bank, params, state, 4, split)[0]
            sample = ds[0]
            fb_meta = sample['meta']['far_bird']
            self.assertGreaterEqual(fb_meta['pastes'], 1)
            self.assertEqual(sample['input'].shape, (10, 384, 640))
            self.assertEqual(len(sample['gt_xyxy']), 1 + fb_meta['pastes'])
            plain = base[0]
            self.assertGreater(sample['input'].sum(), plain['input'].sum())
            self.assertEqual(sample['meta']['event_count'], plain['meta']['event_count'] + fb_meta['pasted_events'])
            # Added counts concentrate around the pasted boxes on the 640 grid.
            diff = np.expm1(sample['input'].astype(np.float64)).round() - np.expm1(
                plain['input'].astype(np.float64)).round()
            self.assertTrue((diff >= 0).all())
            ys, xs = np.nonzero(diff.sum(0))
            near = np.zeros(len(xs), bool)
            for b in fb_meta['boxes']:
                h = [v / 2 for v in b]
                near |= ((xs >= h[0] - 8) & (xs <= h[2] + 8) & (ys >= h[1] - 8) & (ys <= h[3] + 8))
            self.assertGreater(near.mean(), 0.95)
            np.testing.assert_array_equal(sample['classes'][1:], np.zeros(fb_meta['pastes'], int))
            again = ds[0]
            np.testing.assert_array_equal(again['input'], sample['input'])
            # Recomputing after clearing the cache reproduces the same sample.
            state.epoch = 1
            ds._cache.clear()
            np.testing.assert_array_equal(ds[0]['input'], sample['input'])


    def test_margin_labels_change_gt_only(self):
        from ebr.data.dataset import EVSequenceDataset
        F = fa.FRAME_US
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'Train' / '0'
            folder.mkdir(parents=True)
            lines = [f'{k * F / 1e6:.6f}: 300.0, 300.0, 340.0, 330.0, 1, 2' for k in range(1, 9)]
            (folder / 'coordinates.txt').write_text('\n'.join(lines) + '\n')
            rng = np.random.default_rng(1)
            n = 40000
            ev = np.zeros((n, 6))
            ev[:, 0] = rng.integers(0, 1280, n)
            ev[:, 1] = rng.integers(0, 720, n)
            ev[:, 2] = rng.integers(0, 2, n)
            ev[:, 3] = np.sort(rng.integers(0, 10 * F, n))
            np.save(folder / '0.npy', ev)
            base = EVSequenceDataset(tmp, 'Train/0')
            bank_dir = Path(tmp) / 'bank'
            NumpyBankTest.write_bank(None, bank_dir, [NumpyBankTest.synthetic_arrays(None, frames=12, n=30000)])
            bank = fa.load_bank(bank_dir)
            split = dict(SPLIT, train_full=['Train/0'], validation=[])
            samples = {}
            for name, cfg in (('R2', R2_CONFIG), ('R2M', R2M_CONFIG)):
                params = fa.AugmentParams.from_config(dict(cfg['augmentation'], chunk_probability=1.0))
                ds = fa.wrap_train([base], bank, params, fa.AugmentState(seed=7, epoch=1), 4, split)[0]
                samples[name] = ds[0]
            a, b = samples['R2'], samples['R2M']
            self.assertGreaterEqual(a['meta']['far_bird']['pastes'], 1)
            np.testing.assert_array_equal(a['input'], b['input'])  # identical events
            np.testing.assert_array_equal(a['classes'], b['classes'])
            natural = len(a['gt_xyxy']) - a['meta']['far_bird']['pastes']
            np.testing.assert_array_equal(a['gt_xyxy'][:natural], b['gt_xyxy'][:natural])
            for box_a, box_b, scale in zip(a['gt_xyxy'][natural:], b['gt_xyxy'][natural:],
                                           a['meta']['far_bird']['scales']):
                grow = (1 - scale) * 8.0 / 2  # full resolution -> 640 grid halves the margin
                np.testing.assert_allclose((box_b[2] - box_b[0]) - (box_a[2] - box_a[0]), grow, atol=1e-4)
                np.testing.assert_allclose((box_b[3] - box_b[1]) - (box_a[3] - box_a[1]), grow, atol=1e-4)
                np.testing.assert_allclose(box_b[0] + box_b[2], box_a[0] + box_a[2], atol=1e-4)


@needs_numpy
class NumpyResampleTest(unittest.TestCase):
    """Visibility resampling: K=0 reproduces the R path; K>0 only adds draws after it."""

    def test_visibility_resampling(self):
        from ebr.data.dataset import EVSequenceDataset
        F = fa.FRAME_US
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'Train' / '0'
            folder.mkdir(parents=True)
            lines = [f'{k * F / 1e6:.6f}: 300.0, 300.0, 340.0, 330.0, 1, 2' for k in range(1, 41)]
            (folder / 'coordinates.txt').write_text('\n'.join(lines) + '\n')
            ev = np.zeros((1000, 6))
            ev[:, 0] = np.arange(1000) % 1280
            ev[:, 3] = np.sort(np.linspace(0, 42 * F, 1000).round())
            np.save(folder / '0.npy', ev)
            base = EVSequenceDataset(tmp, 'Train/0')
            bank_dir = Path(tmp) / 'bank'
            sparse = NumpyBankTest.synthetic_arrays(None, frames=12, n=300, seed=1)   # ~25/frame
            dense = NumpyBankTest.synthetic_arrays(None, frames=12, n=30000, seed=2)
            NumpyBankTest.write_bank(None, bank_dir, [sparse, dense, sparse])
            bank = fa.load_bank(bank_dir)
            split = dict(SPLIT, train_full=['Train/0'], validation=[])
            results = {}
            for k in (0, 6):
                block = dict(R2_CONFIG['augmentation'], chunk_probability=1.0, visibility_resamples=k)
                params = fa.AugmentParams.from_config(block)
                state = fa.AugmentState(seed=7, epoch=1)
                ds = fa.wrap_train([base], bank, params, state, 4, split)[0]
                kept = [ds.chunk_pastes(c) for c in base.contiguous_chunks(4)]
                results[k] = (kept, state.summary()['1'])
                ds._cache.clear()
                again = [ds.chunk_pastes(c) for c in base.contiguous_chunks(4)]
                self.assertEqual([[p for p, _, _ in x] for x in kept], [[p for p, _, _ in x] for x in again])
            k0, k6 = results[0], results[6]
            self.assertEqual(k0[1]['resample_draws'], 0)
            self.assertGreater(k6[1]['pasted'], k0[1]['pasted'])
            # Resampling only appends: the first kept pastes are the K=0 ones.
            for a, b in zip(k0[0], k6[0]):
                self.assertEqual([p for p, _, _ in a], [p for p, _, _ in b][:len(a)])

if __name__ == '__main__':
    unittest.main()
