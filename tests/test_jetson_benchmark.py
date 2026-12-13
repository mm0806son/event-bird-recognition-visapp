"""Check deployment boundaries and telemetry arithmetic without a GPU."""
import unittest

import numpy as np

from ebr.deployment.tensorrt_runtime import (
    PowerLog, compare_predictions, postprocess, preprocess, preprocess_sparse,
)


class DeploymentChecks(unittest.TestCase):
    def test_sparse_builder_preserves_dense_representation(self):
        rng = np.random.default_rng(7)
        events = np.column_stack((rng.integers(0, 1280, 1000),
                                  rng.integers(0, 720, 1000),
                                  rng.integers(0, 2, 1000),
                                  rng.integers(100000, 133333, 1000)))
        events = np.concatenate((events, events[:100], events[:100]))
        np.testing.assert_array_equal(preprocess(events, 100000),
                                      preprocess_sparse(events, 100000))
        empty = np.empty((0, 4))
        np.testing.assert_array_equal(preprocess(empty, 0), preprocess_sparse(empty, 0))

    def test_comparison_ignores_query_order_and_enforces_class(self):
        reference = np.array([[0, 0, 10, 10, .8, 0], [20, 20, 30, 30, .9, 1]])
        result = compare_predictions(reference[::-1], reference)
        self.assertEqual(result['matched'], 2)
        changed = reference.copy()
        changed[0, 5] = 1
        self.assertEqual(compare_predictions(changed, reference)['matched'], 1)

    def test_polarity_time_and_padding_boundaries(self):
        events = np.array([[0, 0, 0, 0], [0, 0, 0, 0],
                           [1279, 719, 1, 33332]], dtype=float)
        x = preprocess(events, 0)
        self.assertEqual(x.shape, (1, 10, 384, 640))
        self.assertEqual(np.count_nonzero(x), 2)
        self.assertAlmostEqual(float(x[0, 0, 0, 0]), np.log(3), places=6)
        self.assertAlmostEqual(float(x[0, 9, 359, 639]), np.log(2), places=6)
        self.assertFalse(x[:, :, 360:, :].any())

    def test_decoding_clips_padded_region(self):
        pred = postprocess(np.array([[[8., -8.]]]),
                           np.array([[[.5, .9, .25, .25]]]))
        self.assertEqual(pred.shape, (1, 6))
        np.testing.assert_allclose(pred[0, :4], [240, 297.6, 400, 360])
        self.assertEqual(pred[0, 5], 0)

    def test_power_integrates_irregular_samples(self):
        monitor = PowerLog.__new__(PowerLog)
        monitor.rows = [dict(monotonic_s=t, watts=w) for t, w in
                        [(0., 2.), (.25, 6.), (1., 6.)]]
        result = monitor.interval(0., 1.)
        self.assertAlmostEqual(result['energy_j_observed'], 5.5)
        self.assertAlmostEqual(result['mean_w'], 5.5)
        self.assertEqual(result['coverage_fraction'], 1.)

    def test_power_rejects_short_coverage(self):
        monitor = PowerLog.__new__(PowerLog)
        monitor.rows = [dict(monotonic_s=t, watts=3.) for t in [0., .1]]
        with self.assertRaisesRegex(RuntimeError, 'coverage'):
            monitor.interval(0., 1.)


if __name__ == '__main__':
    unittest.main()
