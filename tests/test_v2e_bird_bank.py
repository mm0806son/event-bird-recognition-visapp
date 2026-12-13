"""Test simulated event selection and trajectory extraction."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import unittest

from ebr.data import simulated_bank as bank

try:
    import numpy as np
except ImportError:
    np = None

DT = bank.FRAME_DT_US


def straight_track(n=20, start=0, x0=200.0, step=10.0, y0=300.0, size=30.0):
    frames = list(range(start, start + n))
    boxes = [[x0 + step * i, y0, x0 + step * i + size, y0 + size] for i in range(n)]
    return dict(frames=frames, boxes=boxes)


class GeometryTests(unittest.TestCase):
    def test_label_runs_bridge_two_missing_labels_only(self):
        self.assertEqual(bank.label_runs([0, 1, 4, 5]), [[0, 1, 2, 3]])  # gap of 2 missing is bridged
        self.assertEqual(bank.label_runs([0, 1, 5, 6]), [[0, 1], [2, 3]])  # 3 missing splits

    def test_box_at_interpolates_linearly_and_rejects_outside(self):
        frames, boxes = [0, 2], [[0, 0, 10, 10], [20, 0, 30, 10]]
        self.assertEqual(bank.box_at(DT, frames, boxes), [10, 0, 20, 10])
        self.assertEqual(bank.box_at(0, frames, boxes), [0, 0, 10, 10])
        self.assertEqual(bank.box_at(2 * DT, frames, boxes), [20, 0, 30, 10])
        self.assertIsNone(bank.box_at(-1, frames, boxes))
        self.assertIsNone(bank.box_at(2 * DT + 1, frames, boxes))

    def test_gap_bridged_flag(self):
        self.assertFalse(bank.gap_bridged(0.5 * DT, [0, 1, 4]))
        self.assertTrue(bank.gap_bridged(2.5 * DT, [0, 1, 4]))

    def test_bank_runs_grid_and_support(self):
        track = straight_track(n=20)
        runs = bank.bank_runs(track, {'1': track})
        self.assertEqual(len(runs), 1)
        refs = [f['ref_us'] for f in runs[0]['frames']]
        self.assertEqual(refs[0], round(16666.5))  # first label at 0 us
        self.assertTrue(all(b - a == bank.BANK_FRAME_US for a, b in zip(refs, refs[1:])))
        # Every +-16.7 ms window lies inside the labelled span 0 .. 19*40 ms.
        self.assertLessEqual(refs[-1] + bank.HALF_WINDOW_US, 19 * DT)
        self.assertGreater(refs[-1] + bank.BANK_FRAME_US + bank.HALF_WINDOW_US, 19 * DT)

    def test_short_track_gives_no_run(self):
        track = straight_track(n=7)  # 240 ms span -> < 8 grid frames
        self.assertEqual(bank.bank_runs(track, {'1': track}), [])

    def test_border_frames_are_dropped_and_split(self):
        track = straight_track(n=40, x0=20.0, step=5.0)
        # Box starts 20 px from the left, dilated box stays inside; push one part to the edge.
        track['boxes'][20] = [0.0, 300.0, 30.0, 330.0]
        runs = bank.bank_runs(track, {'1': track})
        for run in runs:
            for frame in run['frames']:
                wide = bank.dilate(frame['box'])
                self.assertGreaterEqual(wide[0], bank.BORDER_MARGIN_PX)
        self.assertTrue(all(len(r['frames']) >= bank.MIN_FRAMES for r in runs))

    def test_overlap_with_other_object_drops_frames(self):
        track = straight_track(n=40, x0=100.0, step=4.0)
        blocker = dict(frames=list(range(40)), boxes=[[600.0, 100.0, 640.0, 140.0]] * 40)
        self.assertEqual(len(bank.bank_runs(track, {'1': track, '2': blocker})), 1)
        crossing = dict(frames=list(range(40)),
                        boxes=[[140.0, 305.0, 200.0, 345.0]] * 40)  # overlaps frames near x=140..200
        runs = bank.bank_runs(track, {'1': track, '2': crossing})
        for run in runs:
            for frame in run['frames']:
                self.assertFalse(bank.boxes_intersect(bank.dilate(frame['box']), crossing['boxes'][0]))


class PatchTests(unittest.TestCase):
    def test_patch_text_requires_exactly_one_occurrence(self):
        self.assertEqual(bank.patch_text('a b c', 'b', 'X', 't'), 'a X c')
        with self.assertRaises(ValueError):
            bank.patch_text('a b b', 'b', 'X', 't')
        with self.assertRaises(ValueError):
            bank.patch_text('a', 'b', 'X', 't')

    @unittest.skipUnless(os.environ.get('V2E_TEST_PREFIX'), 'needs the installed v2e (V2E_TEST_PREFIX)')
    def test_patches_apply_to_installed_v2e(self):
        prefix = Path(os.environ['V2E_TEST_PREFIX'])
        with tempfile.TemporaryDirectory() as tmp:
            entry = bank.stage_aligned_v2e(prefix, Path(tmp) / 'source')
            self.assertIn('f = srcFrameIntervalS', entry.read_text())
            slomo = (Path(tmp) / 'source/v2ecore/slomo.py').read_text()
            self.assertIn('+ 0.5)*interframeTime', slomo)
            emulator = (Path(tmp) / 'source/v2ecore/emulator.py').read_text()
            self.assertIn('self.t_previous = t_frame\n' + bank.FIRST_RETURN, emulator)

    def test_only_train_videos_can_be_read(self):
        with self.assertRaises(ValueError):
            bank.read_train_video(Path('/nonexistent.zip'), '../val/bird_1', Path('/tmp/never'))
        with self.assertRaises(ValueError):
            bank.read_train_video(Path('/nonexistent.zip'), 'val_clip', Path('/tmp/never'))


class SelectionTests(unittest.TestCase):
    def args(self, **kw):
        base = dict(min_labels=10, min_span_px=40.0, min_relative_span=3.0, min_step_px=3.0,
                    max_step_diagonals=1.5, min_diagonal_px=12.0, max_diagonal_px=160.0, max_border_fraction=0.2,
                    max_clip_frames=100, tracks_per_clip=2, clips_per_group=2, clips_per_group_large=4,
                    large_group=8, max_tracks=200, max_frames=5000, seed=0)
        base.update(kw)
        return argparse.Namespace(**base)

    def items(self, track):
        return [(f, b, 1) for f, b in zip(track['frames'], track['boxes'])]

    def test_perched_bird_is_not_a_flying_candidate(self):
        perched = straight_track(n=30, step=0.2)
        flying = straight_track(n=30, step=12.0)
        args = self.args()
        self.assertFalse(bank.is_flying_candidate(bank.track_metrics(self.items(perched)), args))
        self.assertTrue(bank.is_flying_candidate(bank.track_metrics(self.items(flying)), args))

    def test_group_cap_and_budget(self):
        tracks, frame_counts = {}, {}
        groups = [[f'bird_{i}' for i in range(10)], ['bird_10'], ['bird_11']]
        for i in range(12):
            tracks[f'bird_{i}'] = {'1': self.items(straight_track(n=30, step=12.0 + i))}
            frame_counts[f'bird_{i}'] = 30
        result = bank.select_tracks(tracks, groups, frame_counts, self.args())
        used = [c['group'] for c in result['clips']]
        self.assertLessEqual(used.count(0), 4)  # large group cap
        self.assertEqual(sorted(set(used)), [0, 1, 2])
        small = bank.select_tracks(tracks, groups, frame_counts, self.args(max_frames=60))
        self.assertLessEqual(small['total_frames'], 60)


@unittest.skipIf(np is None, 'numpy not available')
class ExtractionTests(unittest.TestCase):
    def clip_entry(self):
        track = straight_track(n=20, x0=200.0, step=10.0, y0=300.0, size=30.0)
        return dict(clip='bird_9', n_frames=20, group=3,
                    tracks=[dict(track_id='1', **track)], all_tracks={'1': track})

    def synthetic_events(self):
        rng = np.random.default_rng(0)
        t = np.sort(rng.integers(1, 19 * DT, size=20000))
        # Half of the events ride on the bird (box centre moves 10 px per 40 ms), half are far away.
        centre_x = 215.0 + 10.0 * t / DT
        on_bird = rng.random(len(t)) < 0.5
        x = np.where(on_bird, centre_x + rng.uniform(-10, 10, len(t)), rng.uniform(900, 1200, len(t)))
        y = np.where(on_bird, 315.0 + rng.uniform(-10, 10, len(t)), rng.uniform(10, 700, len(t)))
        return np.stack([t, np.floor(x), np.floor(y), rng.integers(0, 2, len(t))], axis=1).astype(np.uint32), on_bird

    def test_extracted_arrays_satisfy_bank_format(self):
        events, _ = self.synthetic_events()
        items = bank.extract_tracks(events, self.clip_entry())
        self.assertEqual(len(items), 1)
        arrays = items[0]['arrays']
        self.assertEqual(arrays['x'].dtype, np.float32)
        self.assertEqual(arrays['t'].dtype, np.int64)
        self.assertEqual(arrays['p'].dtype, np.uint8)
        self.assertTrue(np.array_equal(arrays['frame_t'], bank.BANK_FRAME_US * np.arange(len(arrays['frame_t']))))
        self.assertEqual(arrays['frame_cx'][0], 0)
        self.assertEqual(arrays['frame_cy'][0], 0)
        self.assertTrue((np.diff(arrays['t']) >= 0).all())
        self.assertGreaterEqual(arrays['t'][0], -bank.HALF_WINDOW_US)
        self.assertLess(arrays['t'][-1], arrays['frame_t'][-1] + bank.HALF_WINDOW_US)
        # Far-away events are excluded; box-relative coordinates stay close to the box.
        self.assertLess(np.abs(arrays['x']).max(), 200)
        self.assertEqual(float(arrays['frame_w'][0]), 30.0)

    def test_coordinates_use_pixel_centres_relative_to_frame0_centre(self):
        entry = self.clip_entry()
        ref0 = round(bank.HALF_WINDOW_US)
        # One event exactly at the first reference time, pixel (215, 315): box centre there is
        # 200 + 10 * ref0 / 40000 + 15 horizontally.
        events = np.array([[ref0, 216, 315, 1]], dtype=np.uint32)
        items = bank.extract_tracks(events, entry)
        centre_x = 200.0 + 10.0 * ref0 / DT + 15.0
        arrays = items[0]['arrays']
        self.assertAlmostEqual(float(arrays['x'][0]), 216.5 - centre_x, places=3)
        self.assertAlmostEqual(float(arrays['y'][0]), 315.5 - 315.0, places=3)
        self.assertEqual(int(arrays['t'][0]), 0)
        self.assertEqual(int(arrays['p'][0]), 1)

    def test_round_trip_through_real_bank_loader(self):
        try:
            from ebr.data.augmentation import load_bank
        except ImportError:
            self.skipTest('far_bird_augment not importable')
        events, _ = self.synthetic_events()
        entry = self.clip_entry()
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(archive=Path('x.zip'), selection=Path('sel.json'))
            selection = dict(parameters={'seed': 0}, clips=[entry])
            writer = bank.BankWriter(Path(tmp) / 'bank', bank.bank_header(args, selection, 'interp', ['--x']))
            for item in bank.extract_tracks(events, entry):
                writer.add(item, 'bird_9', 3, 'interp')
            writer.finish({})
            loaded = load_bank(Path(tmp) / 'bank')
            self.assertEqual(len(loaded.tracks), 1)
            self.assertEqual(loaded.index['source'], 'v2e_fbd_sv_2024_train')
            with self.assertRaises(FileExistsError):
                bank.BankWriter(Path(tmp) / 'bank', {})
            json.dumps(loaded.index, allow_nan=False)

    def test_no_events_in_box_gives_no_track(self):
        events = np.array([[5000, 1200, 700, 1]], dtype=np.uint32)
        self.assertEqual(bank.extract_tracks(events, self.clip_entry()), [])


if __name__ == '__main__':
    unittest.main()
