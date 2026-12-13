"""Test distance simulation, data partitions and prediction records."""
import gzip
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from ebr.evaluation import export_predictions as ex

ROOT = Path(__file__).resolve().parents[1]

try:
    import numpy as np
except ImportError:
    np = None

SPLIT = json.loads((ROOT / 'splits' / 'ev_flying_v1.json').read_text())


def record(**changes):
    value = dict(sequence='Train/3',
                 meta=dict(sequence_id='Train/3', frame_index=0, cutoff_us=50000.0,
                           begin_us=16667.0, valid_image_hw=[360, 640]),
                 pred=[[1.0, 2.0, 3.0, 4.0, 0.5, 0.0]], gt=[[1.0, 2.0, 3.0, 4.0, 1]],
                 ignore=[[0.0, 0.0, 1.0, 1.0]])
    value.update(changes)
    return value


class TransformMathTests(unittest.TestCase):
    def test_registered_scales_only(self):
        for scale in (1.0, 0.5, 0.27):
            self.assertEqual(ex.check_scale(scale), scale)
        for bad in (0.3, 0.0, 1.5, -0.5, True):
            with self.assertRaises(ValueError):
                ex.check_scale(bad)
        self.assertEqual([ex.scale_label(s) for s in (1.0, 0.5, 0.27)], ['k1.00', 'k0.50', 'k0.27'])
        self.assertEqual(ex.keep_probability(1.0), 1.0)
        self.assertEqual(ex.keep_probability(0.5), 0.25)

    def test_pixel_identity_and_range(self):
        rng = random.Random(1)
        for _ in range(2000):
            x, y = rng.randrange(1280), rng.randrange(720)
            self.assertEqual(ex.transform_pixel(x, y, 1.0), (x, y))
        for scale in (0.5, 0.27):
            for x, y in ((0, 0), (1279, 719), (0, 719), (1279, 0), (640, 360)):
                nx, ny = ex.transform_pixel(x, y, scale)
                self.assertTrue(0 <= nx < 1280 and 0 <= ny < 720)
            # Centre pixel stays at the centre; extent shrinks by k.
            self.assertEqual(ex.transform_pixel(640, 360, scale), (640, 360))
            left, _ = ex.transform_pixel(0, 0, scale)
            right, _ = ex.transform_pixel(1279, 0, scale)
            self.assertLessEqual(abs((right - left + 1) - 1280 * scale), 2)
        self.assertEqual(ex.transform_pixel(0, 0, 0.5), (320, 180))
        with self.assertRaises(ValueError):
            ex.transform_pixel(1280, 0, 0.5)

    def test_box_identity_clip_and_consistency_with_events(self):
        box = [123.456, 7.1, 300.9, 88.25]
        self.assertEqual(ex.transform_box(box, 1.0), box)
        self.assertEqual(ex.transform_box([-10.0, -5.0, 20.0, 30.0], 1.0), [0.0, 0.0, 20.0, 30.0])
        self.assertEqual(ex.transform_box([0.0, 0.0, 1280.0, 720.0], 0.5), [320.0, 180.0, 960.0, 540.0])
        with self.assertRaises(ValueError):
            ex.transform_box([1290.0, 0.0, 1300.0, 5.0], 0.5)
        rng = random.Random(7)
        for scale in (0.5, 0.27):
            for _ in range(3000):
                x1, y1 = rng.uniform(0, 1200), rng.uniform(0, 650)
                b = [x1, y1, x1 + rng.uniform(1, 80), y1 + rng.uniform(1, 70)]
                tb = ex.transform_box(b, scale)
                self.assertAlmostEqual(tb[2] - tb[0], scale * (b[2] - b[0]), places=9)
                self.assertAlmostEqual(tb[3] - tb[1], scale * (b[3] - b[1]), places=9)
                # A pixel whose centre lies inside the box maps to a pixel whose
                # (transformed) centre lies inside the transformed box.
                px = min(1279, max(0, math.floor(rng.uniform(b[0], b[2]) - 0.5)))
                py = min(719, max(0, math.floor(rng.uniform(b[1], b[3]) - 0.5)))
                if b[0] <= px + 0.5 <= b[2] and b[1] <= py + 0.5 <= b[3]:
                    cx = ex.transform_coordinate(px + 0.5, scale, ex.CENTER_X)
                    cy = ex.transform_coordinate(py + 0.5, scale, ex.CENTER_Y)
                    self.assertTrue(tb[0] - 1e-9 <= cx <= tb[2] + 1e-9)
                    self.assertTrue(tb[1] - 1e-9 <= cy <= tb[3] + 1e-9)
                    nx, ny = ex.transform_pixel(px, py, scale)
                    self.assertTrue(nx <= cx < nx + 1 and ny <= cy < ny + 1)

    def test_frames_copied_not_mutated(self):
        frames = [dict(reference_us=33333, rows=[dict(box=[10.0, 20.0, 30.0, 40.0], category=1,
                                                      identity=3)], reset_before=True)]
        out = ex.scaled_frames(frames, 0.5)
        self.assertEqual(frames[0]['rows'][0]['box'], [10.0, 20.0, 30.0, 40.0])
        self.assertEqual(out[0]['rows'][0]['box'], [325.0, 190.0, 335.0, 200.0])
        self.assertEqual(out[0]['rows'][0]['category'], 1)
        self.assertTrue(out[0]['reset_before'])


class ThinningTests(unittest.TestCase):
    def test_splitmix64_reference_vector(self):
        # First SplitMix64 output for state 0 (published reference value).
        self.assertEqual(ex.splitmix64_mix(ex.GOLDEN_GAMMA), 0xE220A8397B1DCDAF)
        self.assertEqual(ex.thinning_uniform(0, 0), (0xE220A8397B1DCDAF >> 11) * 2.0 ** -53)

    def test_deterministic_and_window_independent(self):
        key = ex.stream_key('Train/3')
        self.assertEqual(key, ex.stream_key('Train/3', ex.THINNING_SEED))
        self.assertNotEqual(key, ex.stream_key('Train/11'))
        self.assertNotEqual(key, ex.stream_key('Train/3', 1))
        rows = [[float(i % 1280), float(i % 720), float(i % 2), float(1000 + i)] for i in range(3000)]
        whole = ex.transform_event_rows_reference(rows, 500, 0.5, key)
        pieces = (ex.transform_event_rows_reference(rows[:1234], 500, 0.5, key)
                  + ex.transform_event_rows_reference(rows[1234:], 500 + 1234, 0.5, key))
        self.assertEqual(whole, pieces)
        self.assertEqual(whole, ex.transform_event_rows_reference(rows, 500, 0.5, key))

    def test_keep_rates(self):
        key = ex.stream_key('Train/0')
        for scale in (0.5, 0.27):
            p = ex.keep_probability(scale)
            n = 200000
            kept = sum(ex.thinning_uniform(key, i) < p for i in range(n))
            self.assertLess(abs(kept / n - p), 5 * math.sqrt(p * (1 - p) / n))
        rows = [[1.0, 2.0, 1.0, 5.0]] * 500
        self.assertEqual(ex.transform_event_rows_reference(rows, 0, 1.0, key), rows)


class GuardTests(unittest.TestCase):
    def test_test_recordings_rejected(self):
        ex.assert_no_test(SPLIT['train_full'] + SPLIT['validation'], SPLIT)
        for bad in SPLIT['test_final'] + ['Test/5', 'Train/5', 'Train/99', '../Test/5', 5]:
            with self.assertRaises(ValueError):
                ex.assert_no_test(['Train/3', bad], SPLIT)
        broken = dict(SPLIT, test_final=[])
        with self.assertRaises(ValueError):
            ex.assert_no_test(['Train/3'], broken)

    def test_train_path_guard(self):
        class Fake:
            def __init__(self, folder):
                self.event_path = Path('/data') / folder / '3' / '3.npy'
                self.annotation_path = Path('/data') / folder / '3' / 'coordinates.txt'
        ex.assert_train_paths([Fake('Train')])
        with self.assertRaises(ValueError):
            ex.assert_train_paths([Fake('Test')])

    def test_test_final_scales_and_registered_recordings(self):
        self.assertEqual(ex.plan_scales([1.0], [], []), [('validation', 1.0)])
        with self.assertRaises(ValueError):  # reproduction check still required
            ex.plan_scales([0.5], [], [1.0])
        with self.assertRaises(ValueError):
            ex.plan_scales([1.0], [], [0.55])
        self.assertEqual(ex.plan_scales([1.0], [], [1.0, 0.5]),
                         [('validation', 1.0), ('test', 1.0), ('test', 0.5)])
        self.assertEqual(ex.output_stem('test', 0.5, 3.0), 'test_k0.50_g3')
        self.assertEqual(ex.output_stem('test', 1.0, 3.0), 'test_k1.00')

        class Fake:
            def __init__(self, sequence_id, folder='Test'):
                self.sequence_id = sequence_id
                number = sequence_id.split('/')[1]
                self.event_path = Path('/data') / folder / number / f'{number}.npy'
                self.annotation_path = Path('/data') / folder / number / 'coordinates.txt'
        ex.assert_test_final([Fake(name) for name in SPLIT['test_final']], SPLIT)
        with self.assertRaises(ValueError):
            ex.assert_test_final([Fake(name) for name in SPLIT['test_final'][:5]], SPLIT)
        with self.assertRaises(ValueError):
            ex.assert_test_final([Fake(name, 'Train') for name in SPLIT['test_final']], SPLIT)

    def test_no_overwrite_and_output_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'a.json'
            ex.write_json_new(path, {'x': 1})
            with self.assertRaises(FileExistsError):
                ex.write_json_new(path, {'x': 2})
            self.assertEqual(json.loads(path.read_text()), {'x': 1})
            gz = Path(folder) / 'b.json.gz'
            ex.write_gz_json_new(gz, {'records': []})
            with self.assertRaises(FileExistsError):
                ex.write_gz_json_new(gz, {'records': [1]})
            with gzip.open(gz, 'rt') as stream:
                self.assertEqual(json.load(stream), {'records': []})
            with patch.object(ex, 'SCRATCH', Path(folder)):
                target = Path(folder) / 'runs' / 'baseline'
                ex.require_new_output(target)
                target.mkdir(parents=True)
                with self.assertRaises(ValueError):
                    ex.require_new_output(target)
                with self.assertRaises(ValueError):
                    ex.require_new_output(Path(folder) / 'elsewhere')


class RecordTests(unittest.TestCase):
    def test_schema(self):
        ex.validate_record(record())
        bad = [record(extra=1), record(sequence='Train/11'), record(pred=[[1.0, 2.0, 3.0, 4.0, 0.5]]),
               record(pred=[[1.0, 2.0, 3.0, 4.0, 0.5, 2.0]]), record(gt=[[1.0, 2.0, 3.0, 4.0]]),
               record(ignore=[[0.0, 0.0, float('nan'), 1.0]]),
               record(meta=dict(sequence_id='Train/3', frame_index=0, cutoff_us=1.0,
                                begin_us=0.0, valid_image_hw=[720, 1280]))]
        meta = dict(record()['meta'])
        del meta['begin_us']
        bad.append(record(meta=meta))
        for value in bad:
            with self.assertRaises(ValueError):
                ex.validate_record(value)

    def test_metric_and_record_comparison(self):
        def metrics(ap):
            row = dict(gt_boxes=3, AP50=ap, AP50_95=ap / 2, recall_at_score025_iou050=0.5,
                       precision_at_score025_iou050=0.5)
            return dict(bird=dict(row), insect=dict(row, AP50=None, AP50_95=None), frames=2)
        a = dict(metrics(0.5), per_sequence={'Train/3': metrics(0.5)})
        self.assertTrue(ex.compare_metrics(a, a)['reproduced'])
        b = dict(metrics(0.6), per_sequence={'Train/3': metrics(0.5)})
        result = ex.compare_metrics(b, a)
        self.assertFalse(result['reproduced'])
        self.assertAlmostEqual(result['max_abs_difference'], 0.1)
        same = ex.compare_records([record()], [record()])
        self.assertTrue(same['identical'])
        moved = ex.compare_records([record(pred=[[1.0, 2.0, 3.0, 4.5, 0.5, 0.0]])], [record()])
        self.assertFalse(moved['identical'])
        self.assertEqual(moved['max_abs_box_or_score_difference'], 0.5)
        self.assertFalse(ex.compare_records([record()], [])['same_frames'])

    def test_validation_scope(self):
        ex.check_validation_scope(dict(frames=5364, bird=dict(gt_boxes=1594), insect=dict(gt_boxes=5840)))
        with self.assertRaises(ValueError):
            ex.check_validation_scope(dict(frames=5364, bird=dict(gt_boxes=1593), insect=dict(gt_boxes=5840)))


@unittest.skipIf(np is None, 'Requires NumPy')
class NumpyTransformTests(unittest.TestCase):
    def test_vectorised_matches_reference(self):
        rng = np.random.default_rng(3)
        block = np.stack([rng.integers(0, 1280, 5000), rng.integers(0, 720, 5000),
                          rng.integers(0, 2, 5000), np.arange(5000) + 100.0], 1).astype(np.float64)
        key = ex.stream_key('Train/15')
        for scale in ex.REGISTERED_SCALES:
            out = ex.transform_event_block(block, 777, scale, key)
            self.assertEqual(out.tolist(), ex.transform_event_rows_reference(block.tolist(), 777, scale, key))
        self.assertTrue(np.array_equal(ex.transform_event_block(block, 777, 1.0, key), block))
        with self.assertRaises(ValueError):
            ex.transform_event_block(block + 0.5, 0, 0.5, key)

    def test_proxy_rejects_unknown_access(self):
        events = np.zeros((10, 6))
        events[:, 3] = np.arange(10)
        proxy = ex.ScaledEvents(events, 0.5, 'Train/3')
        self.assertTrue(np.array_equal(proxy[:, 3], events[:, 3]))
        self.assertEqual(proxy[-1, 3], 9.0)
        for key in ((slice(0, 5), slice(None)), (slice(0, 5, 2), slice(None, 4)), 3, (slice(None), 0)):
            with self.assertRaises(TypeError):
                proxy[key]

    def test_dataset_wrapper_on_synthetic_recording(self):
        from ebr.data.dataset import EVSequenceDataset
        with tempfile.TemporaryDirectory() as folder:
            seq = Path(folder) / 'Train' / '0'
            seq.mkdir(parents=True)
            reference = 33333 * 3
            # Box around (200..240, 100..130); events inside it and at the corner.
            (seq / 'coordinates.txt').write_text(f'{reference / 1e6:.6f}: 200.0, 100.0, 240.0, 130.0, 4, 1\n')
            rows = [[x, y, 1.0, float(reference - 16000 + i), 0.0, 0.0]
                    for i, (x, y) in enumerate((x, y) for x in range(200, 240, 2) for y in range(100, 130, 3))]
            rows.append([0.0, 0.0, 0.0, float(reference + 16000), 0.0, 0.0])
            np.save(seq / '0.npy', np.asarray(rows, dtype='<f8'))
            ds = EVSequenceDataset(folder, 'Train/0')
            base = ds[0]
            same = ex.scaled_dataset(ds, 1.0)[0]
            for key in ('input', 'gt_xyxy', 'labels', 'ignore_xyxy'):
                self.assertTrue(np.array_equal(base[key], same[key]))
            self.assertEqual(base['meta'], same['meta'])
            small = ex.scaled_dataset(ds, 0.5)[0]
            box = ex.transform_box([200.0, 100.0, 240.0, 130.0], 0.5)
            self.assertTrue(np.allclose(small['gt_xyxy'][0], [v / 2 for v in box]))
            counts = np.expm1(small['input']).round().astype(int)
            self.assertEqual(int(counts.sum()), small['meta']['event_count'])
            self.assertLess(small['meta']['event_count'], base['meta']['event_count'])
            ys, xs = np.nonzero(counts.sum(0))
            hb = small['gt_xyxy'][0]
            corner = ex.transform_pixel(0, 0, 0.5)
            for x, y in zip(xs, ys):
                inside = hb[0] - 0.5 <= x <= hb[2] and hb[1] - 0.5 <= y <= hb[3]
                self.assertTrue(inside or (x, y) == (corner[0] // 2, corner[1] // 2))
            self.assertEqual(ds.frames[0]['rows'][0]['box'], [200.0, 100.0, 240.0, 130.0])


class RangeExtensionTests(unittest.TestCase):
    """Check scale transforms and their default parameters."""

    def test_scales_exponents_and_defaults(self):
        for scale in (0.85, 0.7, 0.6, 0.4, 0.33):
            self.assertEqual(ex.check_scale(scale), scale)
        self.assertEqual(tuple(ex.DEFAULT_VALIDATION_SCALES), (1.0, 0.5, 0.27))
        for scale in ex.REGISTERED_SCALES:
            self.assertEqual(ex.keep_probability(scale), scale * scale)
            self.assertEqual(ex.keep_probability(scale, 2.0), ex.keep_probability(scale))
            self.assertEqual(ex.keep_probability(scale, 3.0), scale * scale * scale)
        for bad in (1.0 + 1e-9, 2.5, 4.0, True):
            with self.assertRaises(ValueError):
                ex.keep_probability(0.5, bad)

    def test_output_stems(self):
        self.assertEqual(ex.output_stem('validation', 0.5), 'validation_k0.50')
        self.assertEqual(ex.output_stem('validation', 0.5, 3.0), 'validation_k0.50_g3')
        self.assertEqual(ex.output_stem('validation', 1.0, 3.0), 'validation_k1.00')
        self.assertEqual(ex.output_stem('validation', 0.85), 'validation_k0.85')

    def test_exponent_reference_thinning(self):
        key = ex.stream_key('Train/3')
        rows = [[float(i % 1280), float(i % 720), 1.0, float(i)] for i in range(4000)]
        default = ex.transform_event_rows_reference(rows, 10, 0.5, key)
        self.assertEqual(default, ex.transform_event_rows_reference(rows, 10, 0.5, key, 2.0))
        sparse = ex.transform_event_rows_reference(rows, 10, 0.5, key, 3.0)
        self.assertLess(len(sparse), len(default))
        # Same uniform stream: the k**3 survivors are a subset of the k**2 survivors.
        self.assertTrue(all(row in default for row in sparse))
        self.assertEqual(ex.transform_event_rows_reference(rows, 10, 1.0, key, 3.0), rows)
        self.assertEqual(ex.transform_description(0.5, exponent=3.0)['keep_probability'], 0.125)

    @unittest.skipIf(np is None, 'Requires NumPy')
    def test_vectorised_exponent_matches_reference(self):
        rng = np.random.default_rng(5)
        block = np.stack([rng.integers(0, 1280, 5000), rng.integers(0, 720, 5000),
                          rng.integers(0, 2, 5000), np.arange(5000) + 100.0], 1).astype(np.float64)
        key = ex.stream_key('Train/22')
        for scale in ex.REGISTERED_SCALES:
            out = ex.transform_event_block(block, 321, scale, key, 3.0)
            self.assertEqual(out.tolist(),
                             ex.transform_event_rows_reference(block.tolist(), 321, scale, key, 3.0))

class FixedPixelTests(unittest.TestCase):
    """Hot pixels stay in sensor coordinates during scaling."""

    HOT = frozenset({(1139, 401), (328, 713)})

    @staticmethod
    def rows(n: int = 6000) -> list[list[float]]:
        out = []
        for i in range(n):
            if i % 3 == 0:
                x, y = (1139, 401) if i % 2 else (328, 713)
            else:
                x, y = (i * 7) % 1280, (i * 13) % 720
            out.append([float(x), float(y), float(i % 2), float(i)])
        return out

    def test_reference_keeps_hot_pixels_and_leaves_other_rows_unchanged(self):
        key = ex.stream_key('Train/3')
        rows = self.rows()
        for exponent in (2.0, 3.0):
            for scale in (0.85, 0.5, 0.33):
                plain = ex.transform_event_rows_reference(rows, 40, scale, key, exponent)
                fixed = ex.transform_event_rows_reference(rows, 40, scale, key, exponent, self.HOT)
                hot = [r for r in rows if (int(r[0]), int(r[1])) in self.HOT]
                self.assertEqual([r for r in fixed if r in hot], hot)
                cold = [r for r in rows if (int(r[0]), int(r[1])) not in self.HOT]
                cold_plain = ex.transform_event_rows_reference(
                    [r if (int(r[0]), int(r[1])) not in self.HOT else [0.0, 0.0, 0.0, -1.0] for r in rows],
                    40, scale, key, exponent)
                self.assertEqual([r for r in fixed if r not in hot],
                                 [r for r in cold_plain if r[3] >= 0])
                self.assertGreater(len(fixed), len(plain))
                self.assertTrue(len(cold) > 0)
        self.assertEqual(ex.transform_event_rows_reference(rows, 40, 1.0, key, 2.0, self.HOT), rows)
        self.assertNotIn('fixed_pixels', ex.transform_description(0.5))
        self.assertEqual(ex.transform_description(0.5, fixed=self.HOT)['fixed_pixels']['count'], 2)

    def test_load_fixed_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'hot.json'
            path.write_text(json.dumps(dict(pixels=[[1139, 401], [328, 713]])))
            self.assertEqual(ex.load_fixed_pixels(path), self.HOT)
            for bad in ([[1280, 0]], [[1, 1], [1, 1]], [[1.5, 2]]):
                path.write_text(json.dumps(dict(pixels=bad)))
                with self.assertRaises(ValueError):
                    ex.load_fixed_pixels(path)
        repo = Path(__file__).resolve().parent.parent / 'configs/sensor_hot_pixels_v1.json'
        loaded = ex.load_fixed_pixels(repo)
        self.assertIn((1139, 401), loaded)
        self.assertEqual(len(loaded), 35)

    @unittest.skipIf(np is None, 'Requires NumPy')
    def test_vectorised_fixed_matches_reference(self):
        block = np.asarray(self.rows(), dtype=np.float64)
        key = ex.stream_key('Train/22')
        codes = ex.fixed_codes(self.HOT)
        for exponent in (2.0, 3.0):
            for scale in ex.REGISTERED_SCALES:
                out = ex.transform_event_block(block, 77, scale, key, exponent, codes)
                self.assertEqual(out.tolist(), ex.transform_event_rows_reference(
                    block.tolist(), 77, scale, key, exponent, self.HOT))
                self.assertEqual(ex.transform_event_block(block, 77, scale, key, exponent).tolist(),
                                 ex.transform_event_rows_reference(block.tolist(), 77, scale, key, exponent))


if __name__ == '__main__':
    unittest.main()
