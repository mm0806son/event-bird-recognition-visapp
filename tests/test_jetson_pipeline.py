"""Test worker ordering, tracker state and error propagation."""
from contextlib import redirect_stdout
from io import StringIO
import json
import multiprocessing as mp
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from ebr.deployment import benchmark, metrics
from ebr.deployment.benchmark import alert_worker, put_checked, receive_checked
from ebr.tracking.online_tracker import OnlineSmoother, OnlineAlerts


class PipelineTests(unittest.TestCase):
    def test_fifo_preserves_original_alert_rules(self):
        context = mp.get_context('spawn')
        with tempfile.TemporaryDirectory() as directory:
            inbox, result = context.Queue(maxsize=2), context.Queue()
            worker = context.Process(target=alert_worker, args=(inbox, result, directory, .63))
            worker.start()
            try:
                self.assertEqual(receive_checked(result, worker)['status'], 'ready')
                smoother, alerts = OnlineSmoother(vectorized=True), OnlineAlerts(.63)
                expected = []
                for index in range(40):
                    reference = (index+1)*33333
                    raw = [[index*.2, 10., index*.2+12, 22., .85, 0.],
                           [index*.2, 10., index*.2+12, 22., .1, 1.]] if index%9 else []
                    expected.append(dict(reference_us=reference,
                                         alerts=alerts.step(smoother.step(raw, reference))))
                    stamp = time.monotonic()
                    put_checked(inbox, worker, dict(index=index, reference_us=reference,
                        pred=raw, started_at=stamp, available_at=stamp, decoded_at=stamp))
                put_checked(inbox, worker, None)
                self.assertEqual(receive_checked(result, worker)['frames'], 40)
                worker.join(5)
                self.assertEqual(worker.exitcode, 0)
                actual = [json.loads(s) for s in (Path(directory)/'alerts.jsonl').read_text().splitlines()]
                self.assertEqual(actual, expected)
                rows = [json.loads(s) for s in (Path(directory)/'timings.jsonl').read_text().splitlines()]
                self.assertEqual([r['index'] for r in rows], list(range(40)))
            finally:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
                inbox.close()
                result.close()

    def test_reordered_window_propagates_error(self):
        context = mp.get_context('spawn')
        with tempfile.TemporaryDirectory() as directory:
            inbox, result = context.Queue(maxsize=2), context.Queue()
            worker = context.Process(target=alert_worker, args=(inbox, result, directory, .63))
            worker.start()
            try:
                receive_checked(result, worker)
                inbox.put({'index': 1})
                with self.assertRaisesRegex(RuntimeError, 'Expected window 0'):
                    receive_checked(result, worker)
                worker.join(5)
                self.assertNotEqual(worker.exitcode, 0)
                with self.assertRaisesRegex(RuntimeError, 'exited early'):
                    put_checked(inbox, worker, None)
            finally:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
                inbox.close()
                result.close()


class ReplayTests(unittest.TestCase):
    def test_complete_windows_and_recording_layouts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / 'Train' / '3'
            train.mkdir(parents=True)
            data = np.array([[0, 0, 1, 0, 99], [1, 2, 0, 100000, 99]], dtype=float)
            np.save(train / '3.npy', data)
            np.save(root / '11.npy', data)
            sensor, refs = benchmark.load_recording(root, 3, None)
            self.assertEqual(list(refs), [33333, 66666])
            np.testing.assert_array_equal(sensor, data[:, :4])
            _, limited = benchmark.load_recording(root, 11, 1)
            self.assertEqual(list(limited), [33333])
            np.save(root / '15.npy', data[::-1])
            with self.assertRaisesRegex(ValueError, 'Invalid sensor stream'):
                benchmark.load_recording(root, 15, None)

    def test_serial_and_parallel_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / '3.npy', np.array([[0, 0, 1, 0], [1, 2, 0, 120000]], dtype=float))
            alert_logs = []
            for pace in ('serial', 'realtime', 'saturated'):
                target = root / pace

                def power_interval(start, end):
                    sample = dict(monotonic_s=start, gpu_clock_hz=1e9, watts=8.,
                                  text='RAM 3000/8000MB CPU [5%@1000] gpu@42.5C')
                    (target / 'power.jsonl').write_text(json.dumps(sample))
                    return dict(start_monotonic_s=start, end_monotonic_s=end,
                                sampled_seconds=end - start, coverage_fraction=1.,
                                energy_j_observed=(end - start) * 8.)

                with patch.object(benchmark, 'Runner') as runner, patch.object(
                        benchmark, 'PowerLog') as power, patch.object(
                        benchmark, 'warmup'), redirect_stdout(StringIO()):
                    runner.return_value.infer.return_value = (
                        np.array([[9., -9.]]), np.array([[.5, .5, .2, .2]]), .01)
                    power.return_value.interval.side_effect = power_interval
                    benchmark.main(['--engine', 'detector.engine', '--data', directory,
                                    '--output', str(target), '--recordings', '3', '--pace', pace])
                    self.assertEqual(runner.return_value.infer.call_count, 3)
                serial = pace == 'serial'
                alerts = target / ('3_alerts.jsonl' if serial else '3/alerts.jsonl')
                alert_logs.append(alerts.read_text())
                result = metrics.summarize(target)
                self.assertEqual(result['windows' if serial else 'frames'], 3)
                self.assertAlmostEqual(result['board_power_w'], 8.)
                self.assertEqual('backlog_ms' in result['timing'], pace != 'saturated')
                if serial:
                    path = target / 'report.json'
                    report = json.loads(path.read_text())
                    del report['pace']
                    path.write_text(json.dumps(report))
                    self.assertEqual(metrics.summarize(target), result)
            self.assertEqual(len(set(alert_logs)), 1)


if __name__ == '__main__':
    unittest.main()
