"""CPU tests for checkpoint selection, evaluation and inference."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ebr.evaluation import metrics as paper_metrics
from tools import reproduce
from ebr.evaluation.export_predictions import make_parser, paper_checkpoint


class SelectionTests(unittest.TestCase):
    def test_early_stop_uses_first_peak_and_ignores_later_epochs(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)
            for epoch, ap in enumerate([.2, .4, .4, .3, .3, .3, .3, .8], start=1):
                row = {'metrics': {'bird': {'AP50_95': ap}}}
                (run / f'epoch{2 * epoch:03d}_metrics.json').write_text(json.dumps(row))
            expected = run / 'epoch004_ema_transfer.pt'
            expected.touch()
            config = dict(frame_epochs=66, validation_every=2, augmentation={'condition': 'R2M'})
            epoch, path, history = paper_checkpoint(run, 'evrt_frame', {'config': config})
            self.assertEqual((epoch, path, history[-1]), (4, expected, 14))

    def test_baseline_requires_complete_validation(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = dict(frame_epochs=66, validation_every=2, augmentation='none')
            with self.assertRaises(FileNotFoundError):
                paper_checkpoint(Path(root), 'evrt_frame', dict(config=cfg))

    def test_validation_budget_and_tie_break(self):
        rows = [dict(tau=t, discovery=r, fa_total_per_min=f)
                for t, r, f in [(.2, .9, 8), (.3, .8, 4), (.4, .8, 4), (.5, .6, 1)]]
        self.assertEqual(paper_metrics.thresholds(rows), {1: .5, 5: .4, 10: .2})

    def test_confirmation_pairs_tracks_within_each_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seed in reproduce.SEEDS:
                for method, offset in [('baseline', 0), ('augmented', 10)]:
                    run = root / method / f'seed-{seed}'
                    run.mkdir(parents=True)
                    times = [['Test/5', 0, 7, seed + offset], ['Test/5', offset + 1, 7, 999]]
                    scale = {'alerts': {'5': {'confirmation_ms': times}}}
                    record = dict(seed=seed, method=method, scales={'0.50': scale})
                    (run / 'metrics.json').write_text(json.dumps(record))
            result = paper_metrics.paired_confirmation(root, reproduce.SEEDS)
            self.assertEqual([row['tracks'] for row in result['per_seed']], [1, 1, 1])
            self.assertEqual(result['mean_median_ms'], {'baseline': 41 / 3, 'augmented': 71 / 3})

    def test_summary_requires_all_three_seeds(self):
        with tempfile.TemporaryDirectory() as root:
            paths = []
            for seed, score in [(7, .4), (11, .5), (23, .6)]:
                point = dict(discovery=score, fa_total_per_min=2, small=dict(discovery=None))
                row = dict(detection=dict(AP50=score), alerts={k: point for k in (1, 5, 10)})
                path = Path(root) / f'{seed}.json'
                path.write_text(json.dumps(dict(seed=seed, method='test', scales={'1.00': row})))
                paths.append(path)
            result = paper_metrics.aggregate(paths)['scales']['1.00']
            self.assertAlmostEqual(result['detection']['AP50']['mean'], 50)
            self.assertAlmostEqual(result['detection']['AP50']['sd'], 10)
            self.assertIsNone(result['alerts']['5']['small_recall'])
            with self.assertRaises(ValueError):
                paper_metrics.aggregate([paths[0], paths[1], paths[1]])

    def test_training_commands_use_matching_config_and_bank(self):
        with tempfile.TemporaryDirectory() as root, patch.object(reproduce, 'execute') as launch:
            with patch.dict('os.environ', {'EBR_WORKDIR': root}):
                for method, config in reproduce.CONFIGS.items():
                    args = reproduce.build_parser().parse_args([
                        'train', '--method', method, '--seed', '7', '--data', 'data', '--upstream', 'src',
                        '--resume', 'previous/epoch010.pt',
                    ])
                    reproduce.train(args, Path(root) / method / 'results')
                    command = launch.call_args.args
                    if method in ('rvt', 'smamba'):
                        from tools import train_recurrent as trainer
                    else:
                        from tools import train_evrtdetr as trainer
                    self.assertEqual(command[0], trainer.__name__)
                    parsed = trainer.build_parser().parse_args(list(map(str, command[1:])))
                    self.assertEqual(parsed.seed, 7)
                    self.assertEqual(parsed.resume, Path("previous/epoch010.pt"))
                    self.assertEqual(parsed.family if method in ('rvt', 'smamba') else parsed.recipe, method)
                    self.assertIn(reproduce.ROOT / 'configs' / f'{config}.json', command)
                    if method == 'simulated':
                        self.assertIn(Path(root) / 'banks/simulated_interp', command)
                    if method == 'augmented':
                        self.assertIn(Path(root) / 'banks/real', command)

    def test_paper_export_arguments_for_all_detectors(self):
        parser = make_parser()
        with tempfile.TemporaryDirectory() as folder, patch.object(reproduce, 'execute') as launch:
            root = Path(folder)
            for method in reproduce.CONFIGS:
                source = root / 'weights/paper' / method / 'seed-7'
                source.mkdir(parents=True)
                (source / 'run.json').write_text(json.dumps(dict(seed=7, recipe=method)))
                args = reproduce.argparse.Namespace(
                    step='export', seed=7, method=method, trained=False, data='data', upstream='src')
                with patch.object(reproduce, 'ROOT', root):
                    reproduce.run_seed(args, root / 'runs' / method)
                module, *options = launch.call_args.args
                self.assertEqual(module, 'ebr.evaluation.export_predictions')
                export = parser.parse_args(list(map(str, options)))
                self.assertEqual(export.family, reproduce.family(method))
                self.assertEqual(export.run_dir, source)
                self.assertEqual(export.validation_scales, [1.0])
                self.assertEqual(export.train_scales, [])
                self.assertIn(0.5, export.test_scales)
                self.assertTrue((reproduce.ROOT / export.fixed_pixels.relative_to(root)).is_file())

    def test_inference_keeps_empty_windows_and_half_open_boundaries(self):
        import numpy as np
        from tools.infer import predict_stream

        # The second window starts at 49,999.5 µs. The third is empty.
        events = np.array([[0, 0, 0, t] for t in (0, 49999, 50000, 116666, 150000)])
        inputs = []

        def detect(tensor):
            inputs.append(tensor)
            return [[10, 10, 24, 24, .98, 0]] if tensor.any() else []

        rows = list(predict_stream(events, detect, .63))
        self.assertEqual([r['reference_us'] for r in rows], [33333, 66666, 99999, 133332])
        self.assertEqual(inputs[0].shape, (1, 10, 384, 640))
        self.assertGreater(inputs[0][0, 4, 0, 0], 0)
        self.assertGreater(inputs[1][0, 0, 0, 0], 0)
        self.assertFalse(inputs[2].any())
        self.assertTrue(rows[1]['alerts'][0]['trigger'])
        json.dumps(rows, allow_nan=False)

    def test_inference_rejects_unsorted_recordings(self):
        import numpy as np
        from tools.infer import windows
        with self.assertRaisesRegex(ValueError, 'sorted'):
            list(windows(np.array([[0, 0, 1, 20], [0, 0, 1, 10]], dtype=np.uint32)))

    def test_evaluate_all_seeds_and_single_seed(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', {'EBR_WORKDIR': folder}):
            root = Path(folder) / 'runs/augmented'
            for seed in reproduce.SEEDS:
                run = root / f'seed-{seed}/results'
                run.mkdir(parents=True)
                (run / 'run.json').write_text(json.dumps(dict(seed=seed, job='local')))
            command = ['reproduce.py', 'evaluate', '--upstream', 'model', '--data', 'data', '--trained']
            with patch.object(reproduce, 'execute') as launch, patch.object(
                    paper_metrics, 'score', return_value={'scales': {}}) as score:
                with patch.object(sys, 'argv', command):
                    reproduce.main()
                self.assertEqual(launch.call_count, 3)
                self.assertEqual(score.call_count, 3)
                self.assertTrue((root / 'summary.json').is_file())
                self.assertIn(root / 'seed-23/results', launch.call_args.args)
            with patch.object(sys, 'argv', command + ['--seed', '11']), patch.object(
                    reproduce, 'run_seed') as single:
                reproduce.main()
                single.assert_called_once()
                self.assertEqual(single.call_args.args[0].seed, 11)
