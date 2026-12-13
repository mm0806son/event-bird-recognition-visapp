"""Test recurrent training, scheduling and checkpoint resume."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ebr.utils.training_state import (
    CHUNKS, convergence_report, epoch_order, require_output, restore_validation_history, save_json,
)
from tools.train_recurrent import make_scheduler, save_full_state, validate_config


class FullBaselineTests(unittest.TestCase):
    def test_paired_permutations_and_epoch_changes(self):
        for seed in (7, 11, 23):
            self.assertEqual(epoch_order(seed, 1), epoch_order(seed, 1))
            self.assertNotEqual(epoch_order(seed, 1), epoch_order(seed, 2))
            self.assertEqual(sorted(epoch_order(seed, 66)), list(range(CHUNKS)))
        self.assertEqual(CHUNKS * 66, 402534)

    def test_model_specific_normalization_and_snapshots(self):
        for family, filename in [('smamba', 'ev_smamba_baseline'), ('rvt', 'ev_full_baseline')]:
            cfg = json.loads(Path(f'configs/{filename}.json').read_text())
            validate_config(cfg, family)
            with self.assertRaises(ValueError):
                validate_config(cfg, 'rvt' if family == 'smamba' else 'smamba')
            saved = [e for e in range(2, 67, 2) if save_full_state(family, e, 66)]
            expected = [2, 10, 20, 30, 40, 50, 60, 66] if family == 'smamba' else list(range(2, 67, 2))
            self.assertEqual(saved, expected)

    def test_training_config_and_output_directory(self):
        cfg = json.loads(Path('configs/ev_full_baseline.json').read_text())
        validate_config(cfg)
        with self.assertRaises(ValueError):
            validate_config(dict(cfg, epochs=4))
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'EBR_WORKDIR': folder}):
            run = Path(folder) / 'runs' / 'experiment'
            require_output(run)
            run.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                require_output(run)
            with self.assertRaises(ValueError):
                require_output(Path(folder) / 'outside')
            p = Path(folder) / 'result.json'
            save_json(p, {'x': 1})
            with self.assertRaises(FileExistsError):
                save_json(p, {'x': 2})

    def test_plateau_is_change_not_absolute_performance(self):
        history = [dict(epoch=e, metrics={'bird': {'AP50': .1, 'AP50_95': .01}})
                   for e in range(48, 67, 2)]
        losses = [dict(epoch=e, loss_mean=5.) for e in range(47, 67)]
        self.assertEqual(convergence_report(history, losses)['status'], 'late_recipe_plateau')
        improving = copy.deepcopy(history)
        for row in improving[-5:]:
            row['metrics']['bird']['AP50'] += .02
        self.assertEqual(convergence_report(improving, losses)['status'], 'plateau_not_established')
        falling_loss = copy.deepcopy(losses)
        for row in falling_loss[-10:]:
            row['loss_mean'] = 4.5
        falling_ap = copy.deepcopy(history)
        for row in falling_ap[-5:]:
            row['metrics']['bird'] = {'AP50': .08, 'AP50_95': .00}
        self.assertEqual(convergence_report(falling_ap, falling_loss)['status'], 'possible_overfitting')
        self.assertEqual(convergence_report([], [])['status'], 'insufficient_history')

    def test_resume_requires_the_best_weights(self):
        history = [dict(epoch=2, metrics={'bird': {'AP50_95': .2}})]
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            output = source / 'resumed'
            output.mkdir()
            with self.assertRaises(FileNotFoundError):
                restore_validation_history(source, output, history, 'frame')

    def test_resume_preserves_earlier_peaks_and_first_tie(self):
        history = [dict(epoch=epoch, metrics={'bird': {'AP50_95': score}})
                   for epoch, score in [(2, .2), (4, .2), (6, .3)]]
        for family, pattern in [('rvt', 'epoch{:03d}.pt'), ('smamba', 'best_epoch{:03d}_weights.pt'),
                                ('frame', 'epoch{:03d}_ema_transfer.pt')]:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as folder:
                source = Path(folder)
                output = source / 'resumed'
                output.mkdir()
                for epoch in (2, 4, 6):
                    (source / pattern.format(epoch)).write_bytes(b'weights')
                restore_validation_history(source, output, history, family)
                for epoch in (2, 6):
                    name = pattern.format(epoch)
                    self.assertTrue((output / name).samefile(source / name))
                self.assertFalse((output / pattern.format(4)).exists())
                rows = sorted(output.glob('epoch*_metrics.json'))
                self.assertEqual([json.loads(p.read_text()) for p in rows], history)
                with self.assertRaises(FileExistsError):
                    restore_validation_history(source, output, history, family)

    def test_trajectory_bank_only_wraps_training_sequences(self):
        from tools import train_evrtdetr as trainer
        args = trainer.build_parser().parse_args([
            '--data', 'd', '--split', 'splits/ev_flying_v1.json', '--upstream', 'u',
            '--config', 'configs/evrtdetr_farbird.json', '--output', 'o',
            '--seed', '11', '--recipe', 'simulated'])
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'EBR_WORKDIR': folder}):
            cfg = trainer.training_config(args)
            expected = str(Path(folder).resolve() / 'banks' / 'simulated_interp')
            self.assertEqual(cfg['augmentation']['bank_path'], expected)
        train, validation = [object()], [object()]
        with patch.object(trainer, 'load_sequences', side_effect=[train, validation]), \
                patch.object(trainer, 'load_bank') as bank, patch.object(trainer, 'wrap_train') as wrap:
            wrapped, val, state = trainer.prepare_data(args, cfg)
        bank.assert_called_once_with(expected)
        self.assertIs(wrapped, wrap.return_value)
        self.assertIs(wrap.call_args.args[0], train)
        self.assertIs(wrap.call_args.args[3], state)
        self.assertIs(val, validation)
        self.assertEqual(state.seed, 11)
        args.recipe = 'density'
        with self.assertRaises(ValueError):
            trainer.training_config(args)

    def test_validation_recordings(self):
        from ebr.data import dataset as data
        with patch.object(data, 'EVSequenceDataset') as dataset:
            data.load_sequences('unused', 'splits/ev_flying_v1.json', 'validation')
        self.assertEqual([c.args[1] for c in dataset.call_args_list],
                         ['Train/3', 'Train/11', 'Train/15', 'Train/22'])

    def require_gpu(self):
        if not os.environ.get('EV_REQUIRE_FULL_GPU_TEST'):
            self.skipTest('Set EV_REQUIRE_FULL_GPU_TEST=1 to run GPU tests')
        import torch
        self.assertTrue(torch.cuda.is_available())

    def test_gpu_schedule_and_resume_equivalence(self):
        self.require_gpu()
        import torch
        from ebr.utils.training_state import capture_rng, restore_rng
        cfg = json.loads(Path('configs/ev_full_baseline.json').read_text())
        torch.manual_seed(7)
        net = torch.nn.Linear(3, 1).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=cfg['learning_rate'])
        scheduler = make_scheduler(opt, cfg, 1000)
        self.assertAlmostEqual(opt.param_groups[0]['lr'], cfg['learning_rate'] / 20)
        def step(model, optimizer, schedule):
            optimizer.zero_grad(set_to_none=True)
            model(torch.randn(4, 3, device='cuda')).square().mean().backward()
            optimizer.step()
            schedule.step()
        for _ in range(7):
            step(net, opt, scheduler)
        saved = copy.deepcopy((net.state_dict(), opt.state_dict(), scheduler.state_dict()))
        rng = capture_rng()
        for _ in range(7):
            step(net, opt, scheduler)
        other = torch.nn.Linear(3, 1).cuda()
        opt2 = torch.optim.AdamW(other.parameters(), lr=cfg['learning_rate'])
        sched2 = make_scheduler(opt2, cfg, 1000)
        other.load_state_dict(saved[0])
        opt2.load_state_dict(saved[1])
        sched2.load_state_dict(saved[2])
        restore_rng(rng)
        for _ in range(7):
            step(other, opt2, sched2)
        for key, value in net.state_dict().items():
            self.assertTrue(torch.equal(value, other.state_dict()[key]))
        self.assertEqual(scheduler.state_dict(), sched2.state_dict())
        for _ in range(985):
            opt.step()
            scheduler.step()
        self.assertAlmostEqual(opt.param_groups[0]['lr'], cfg['learning_rate'] / 10000, places=12)

    def test_gpu_real_inputs_paired_models_and_eval_train(self):
        self.require_gpu()
        import torch
        from ebr.data import dataset as data
        from ebr.models.rvt import build_model
        from ebr.utils.training_state import restore_training_caches
        torch.manual_seed(7)
        first = build_model(Path(os.environ['RVT_UPSTREAM']), normalization='gn8').cuda()
        torch.manual_seed(7)
        second = build_model(Path(os.environ['RVT_UPSTREAM']), normalization='gn8').cuda()
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(first.parameters(), second.parameters())))
        datasets = data.load_sequences(os.environ['EV_DATA'], 'splits/ev_flying_v1.json', 'train')
        ds = datasets[0]
        chunk = next(ids for ids in ds.contiguous_chunks(4)
                     if all(not ds.frames[i]['skip_loss'] for i in ids) and len(ids) == 4)
        sample = ds[chunk[0]]
        x = torch.from_numpy(sample['input']).unsqueeze(0).cuda()
        target = torch.from_numpy(sample['labels']).unsqueeze(0).cuda()
        for model in (first, second):
            model.eval()
            with torch.inference_mode():
                model(x)
            self.assertTrue(restore_training_caches(model))
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
            states = None
            terms = []
            for i in chunk:
                s = ds[i]
                if model is second:
                    states = None
                _, result, states = model(torch.from_numpy(s['input']).unsqueeze(0).cuda(),
                                          states=states,
                                          targets=torch.from_numpy(s['labels']).unsqueeze(0).cuda())
                terms.append(result['loss'])
            loss = torch.stack(terms).mean()
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(any(p.grad is not None for p in model.parameters()))
            optimizer.step()


if __name__ == '__main__':
    unittest.main()
