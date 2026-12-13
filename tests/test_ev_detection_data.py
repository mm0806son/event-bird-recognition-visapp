"""Check event bins, box coordinates and recording boundaries."""

import io
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from ebr.data.dataset import EVSequenceDataset, frame_chunks, group_frames, load_sequences, scaled_box, sensor_bin, write_manifest
from ebr.data import dataset as edd
from ebr.data.annotations import parse_annotations

ROOT = Path(__file__).resolve().parents[1]


class DetectionDataTests(unittest.TestCase):
    def test_temporal_bins_and_polarity(self):
        self.assertEqual(sensor_bin(16667, 33333, 0), 0)
        self.assertEqual(sensor_bin(23333, 33333, 0), 0)
        self.assertEqual(sensor_bin(23334, 33333, 0), 1)
        self.assertEqual(sensor_bin(49999, 33333, 1), 9)
        with self.assertRaises(ValueError):
            sensor_bin(49999.5, 33333, 1)
        with self.assertRaises(ValueError):
            sensor_bin(16666, 33333, 0)

    def test_same_timestamp_objects_and_duplicate_ids_retained(self):
        rows = parse_annotations(io.StringIO("0: 0,0,10,10,5,2\n0: 20,20,30,30,5,2\n"))
        frames = group_frames(rows)
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(frames[0]["rows"]), 2)

    def test_gap_reset_and_chunks(self):
        rows = parse_annotations(io.StringIO("0: 0,0,10,10,1,1\n0.033333: 0,0,10,10,1,1\n0.133332: 0,0,10,10,1,1\n"))
        frames = group_frames(rows)
        self.assertEqual([f["reset_before"] for f in frames], [True, False, True])
        self.assertEqual(frame_chunks(frames, 4), [[0, 1], [2]])
        self.assertEqual(len(frames), 3)  # Missing timestamps were not invented as negatives.

    def test_ignore_skips_loss_and_preserves_labels(self):
        rows = parse_annotations(io.StringIO("0: 0,0,10,10,1,1\n0: 10,10,20,20,9,-1\n"))
        frame = group_frames(rows)[0]
        self.assertTrue(frame["skip_loss"])
        self.assertEqual(len(frame["rows"]), 2)

    def test_clipping_scaling_and_tiny_box(self):
        self.assertEqual(scaled_box([-2, 712, 1282, 727]), [0, 356, 640, 360])
        self.assertEqual(scaled_box([1, 1, 2, 2]), [.5, .5, 1, 1])
        with self.assertRaises(ValueError):
            scaled_box([-3, -3, -1, -1])

    def test_test_paths_rejected_before_reads(self):
        with patch("pathlib.Path.read_bytes", side_effect=AssertionError("read")):
            with self.assertRaises(ValueError):
                load_sequences("unused", "unused", "test")
            with self.assertRaises(ValueError):
                EVSequenceDataset("unused", "Test/5")
            with self.assertRaises(ValueError):  # unregistered Test recording
                EVSequenceDataset("unused", "Test/1",
                                  allow_test=True)

    def test_test_final_registration_matches_split(self):
        split = json.loads((ROOT / "splits" / "ev_flying_v1.json").read_text())
        self.assertEqual(set(split["test_final"]), edd.TEST_FINAL_SEQUENCES)
        self.assertEqual(len(split["test_final"]), 6)

    def test_manifest_exclusive_write(self):
        with patch("pathlib.Path.open", side_effect=FileExistsError) as opened:
            with self.assertRaises(FileExistsError):
                write_manifest("existing", [])
            opened.assert_called_once_with("x")


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class DetectionArrayTests(unittest.TestCase):
    def dataset(self, events):
        import numpy as np
        dataset = EVSequenceDataset.__new__(EVSequenceDataset)
        dataset.sequence_id = "Train/0"
        dataset.frames = group_frames(parse_annotations(io.StringIO("0.033333: -2,712,4,727,1,1\n")))
        dataset._events = np.asarray(events, dtype=np.float64)
        return dataset

    def test_histogram_and_extra_columns_do_not_affect_input(self):
        import numpy as np
        events = [[0, 0, 0, 16666, 999, 999], [0, 0, 0, 16667, 999, 999],
                  [0, 0, 0, 16667, 998, 998], [1279, 719, 1, 49999, 997, 997],
                  [0, 0, 0, 50000, 996, 996]]
        result = self.dataset(events)[0]
        self.assertEqual(result["meta"]["event_count"], 3)
        self.assertEqual(result["input"].shape, (10, 384, 640))
        self.assertAlmostEqual(float(result["input"][0, 0, 0]), math_log(3), places=6)
        self.assertAlmostEqual(float(result["input"][9, 359, 639]), math_log(2), places=6)
        self.assertFalse(result["input"][:, 360:, :].any())
        self.assertTrue(np.array_equal(result["gt_xyxy"], [[0, 356, 2, 360]]))
        self.assertEqual(result["labels"].tolist(), [[0, 1, 358, 2, 4]])

    def test_zero_event_window_keeps_gt(self):
        result = self.dataset([[0, 0, 0, 100, -1, 0], [0, 0, 0, 90000, -1, 0]])[0]
        self.assertFalse(result["input"].any())
        self.assertEqual(len(result["labels"]), 1)
        self.assertFalse(result["meta"]["skip_loss"])


def math_log(value):
    import math
    return math.log(value)


if __name__ == "__main__":
    unittest.main()
