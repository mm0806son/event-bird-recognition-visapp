"""Run individual stages of the EV-Flying experiments."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from ebr.evaluation.export_predictions import paper_checkpoint
from ebr.utils.paths import work_dir


SPLIT = ROOT / 'splits/ev_flying_v1.json'
CATALOG = ROOT / 'configs/paper_models.json'
SEEDS = (7, 11, 23)
CONFIGS = {
    'baseline': 'evrtdetr_full',
    'paste': 'evrtdetr_farbird_r0',
    'scaling': 'evrtdetr_farbird',
    'simulated': 'evrtdetr_farbird',
    'density': 'evrtdetr_farbird_r2',
    'augmented': 'evrtdetr_farbird_r2m',
    'rvt': 'ev_full_baseline',
    'smamba': 'ev_smamba_baseline',
}
SCALES = (1.0, 0.85, 0.70, 0.60, 0.50, 0.40, 0.33)


def family(method: str) -> str:
    return {'rvt': 'recurrent', 'smamba': 'smamba'}.get(method, 'evrt_frame')


def check_weights() -> None:
    """Replay validation selection and check that all expected files are present."""
    detector = ROOT / 'weights/paper/detector.onnx'
    if detector.stat().st_size != 80_840_503:
        raise ValueError(f'Unexpected file size for {detector}')
    models = json.loads(CATALOG.read_text())
    for method in CONFIGS:
        for seed in SEEDS:
            expected = models[method][str(seed)]
            path = ROOT / expected['path']
            info = json.loads((path.parent / 'run.json').read_text())
            epoch, selected, epochs = paper_checkpoint(path.parent, family(method), info)
            if (path != selected or epoch != expected['epoch'] or info['epoch'] != epoch
                    or info['recipe'] != method or info['seed'] != seed
                    or path.stat().st_size != expected['bytes']
                    or epochs[-1] != expected['last_validation']):
                raise ValueError(f'Checkpoint metadata mismatch for {path}')
            row = json.loads((path.parent / f'epoch{epoch:03d}_metrics.json').read_text())
            if row['metrics']['bird']['AP50_95'] != info['validation'][str(epoch)]:
                raise ValueError(f'Inconsistent validation metrics for {path}')
            print(f'{method:12} seed {seed:2}  epoch {epoch:2}  {path.name}')


def execute(module: str, *arguments: object) -> None:
    """Keep upstream Python packages isolated in the current environment."""
    command = [sys.executable, '-B', '-m', module, *map(str, arguments)]
    subprocess.run(command, cwd=ROOT, check=True)


def train(args: argparse.Namespace, output: Path) -> None:
    method = args.method
    options = ['--seed', args.seed, '--data', args.data, '--split', SPLIT,
               '--upstream', args.upstream, '--output', output,
               '--config', ROOT / 'configs' / f'{CONFIGS[method]}.json']
    if args.resume:
        options.extend(['--resume', args.resume])
    output.parent.mkdir(parents=True, exist_ok=True)
    if method in ('smamba', 'rvt'):
        execute('tools.train_recurrent', '--family', method, '--mode', 'recurrent', *options)
        return
    if method != 'baseline':
        bank = 'simulated_interp' if method == 'simulated' else 'real'
        options.extend(['--bank', work_dir() / 'banks' / bank])
    execute('tools.train_evrtdetr', '--recipe', method, *options)


def write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='step', required=True)
    commands.add_parser('check', help='verify the paper weights on CPU')
    commands.add_parser('compare', help='compare confirmation times on jointly detected tracks')
    stages = {
        'bank': 'extract bird tracks from training recordings',
        'train': 'train a detector or resume a run',
        'infer': 'detect birds and insects in one unlabelled .npy recording',
        'evaluate': 'export and score one seed or summarize all three seeds',
        'export': 'save validation and test predictions',
        'score': 'compute metrics from exported predictions',
        'summarize': 'aggregate metrics across seeds',
        'onnx': 'export an EvRT-DETR detector to ONNX',
    }
    for step, description in stages.items():
        cmd = commands.add_parser(step, help=description, description=description)
        if step == 'infer':
            cmd.add_argument('--input', type=Path, required=True, help='EV-Flying event array')
            cmd.add_argument('--output', type=Path, required=True, help='new JSONL file')
            cmd.add_argument('--tau', type=float, default=0.63, help='bird alert threshold')
        elif step != 'summarize':
            cmd.add_argument('--data', type=Path, required=True, help='EV-Flying root')
        if step != 'bank':
            methods = [m for m in CONFIGS if family(m) == 'evrt_frame'] if step in ('infer', 'onnx') else CONFIGS
            cmd.add_argument('--method', choices=methods, default='augmented')
        if step == 'train':
            cmd.add_argument('--resume', type=Path, help='full epoch checkpoint under EBR_WORKDIR/runs')
        if step == 'evaluate':
            cmd.add_argument('--seed', type=int, choices=SEEDS, help='default: all three seeds')
        elif step not in ('bank', 'summarize'):
            cmd.add_argument('--seed', type=int, choices=SEEDS, default=23)
        if step in ('train', 'export', 'evaluate', 'infer', 'onnx'):
            cmd.add_argument('--upstream', type=Path, required=True)
        if step in ('export', 'evaluate', 'infer', 'onnx'):
            cmd.add_argument('--trained', action='store_true', help='use a fresh training run')
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    # Resolve user paths before starting subprocesses at the repository root.
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
    if args.step == 'check':
        check_weights()
        return

    work = work_dir()
    os.environ['EBR_WORKDIR'] = str(work)
    if args.step == 'compare':
        from ebr.evaluation.metrics import paired_confirmation
        print(json.dumps(paired_confirmation(work / 'runs', SEEDS), indent=2))
        return
    if args.step == 'bank':
        (work / 'banks').mkdir(parents=True, exist_ok=True)
        execute('ebr.data.trajectory_bank', '--data', args.data, '--split', SPLIT,
                '--output', work / 'banks/real')
        return
    root = work / 'runs' / args.method
    if args.step == 'infer' and not 0.005 <= args.tau <= 1:
        parser.error('--tau must be between 0.005 and 1')
    if args.step == 'evaluate' and args.seed is None:
        for seed in SEEDS:
            run_seed(argparse.Namespace(**{**vars(args), 'seed': seed}), root)
    elif args.step != 'summarize':
        run_seed(args, root)
        return

    from ebr.evaluation.metrics import aggregate
    paths = [root / f'seed-{s}/metrics.json' for s in SEEDS]
    write_result(root / 'summary.json', aggregate(paths))


def run_seed(args: argparse.Namespace, root: Path) -> None:
    run = root / f'seed-{args.seed}'
    predictions = run / 'predictions'
    scales = SCALES if family(args.method) == 'evrt_frame' else (1.0, 0.5)
    if args.step == 'train':
        train(args, run / 'results')
        return
    if args.step != 'score':
        source = (run / 'results' if args.trained else
                  ROOT / 'weights/paper' / args.method / f'seed-{args.seed}')
        info = json.loads((source / 'run.json').read_text())
        if info['seed'] != args.seed or info.get('recipe', args.method) != args.method:
            raise ValueError(f'Wrong run for {args.method}, seed {args.seed}')
        if args.step in ('infer', 'onnx'):
            epoch, path, _ = paper_checkpoint(source, 'evrt_frame', info)
            if args.step == 'infer':
                from tools.infer import infer
                infer(args.input, args.output, args.upstream, path, info, epoch, args.tau)
            else:
                execute('ebr.deployment.export_onnx', '--data', args.data, '--split', SPLIT,
                        '--upstream', args.upstream, '--checkpoint', path, '--output', run / 'onnx')
            return
        run.mkdir(parents=True, exist_ok=True)
        common = ['--data', args.data, '--split', SPLIT, '--upstream', args.upstream]
        execute('ebr.evaluation.export_predictions', *common,
                '--family', family(args.method),
                '--run-dir', source, '--output', predictions,
                '--fixed-pixels', ROOT / 'configs/sensor_hot_pixels_v1.json',
                '--train-scales', '--validation-scales', 1, '--test-scales', *scales)

    if args.step in ('evaluate', 'score'):
        from ebr.evaluation.metrics import score
        result = score(predictions, args.data, SPLIT, list(scales))
        write_result(run / 'metrics.json', dict(method=args.method, seed=args.seed, **result))


if __name__ == '__main__':
    main()
