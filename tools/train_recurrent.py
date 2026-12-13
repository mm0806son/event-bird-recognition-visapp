"""Train matched event baselines with a complete, fixed OneCycle schedule."""
import argparse
import gzip
import json
import math
from pathlib import Path
import statistics
import sys
import time

from ebr.utils.paths import run_id, work_dir
from ebr.utils.training_state import (
    CHUNKS, FRAMES, capture_rng, convergence_report, epoch_order, require_output,
    restore_rng, restore_validation_history, restore_training_caches, save_json,
    seed_training, training_chunks,
)

MODES = ('recurrent', 'single_window')


def validate_config(cfg: dict, family: str = 'rvt') -> None:
    """The two recurrent models share a schedule but use different normalization."""
    normalization = {'rvt': 'gn8', 'smamba': 'official_BN'}[family]
    expected = dict(epochs=66, validation_every=2, chunk_length=4,
                    weight_decay=1e-4, gradient_clip=10.0, normalization=normalization,
                    pct_start=0.005, div_factor=20.0, final_div_factor=10000.0,
                    score_floor=0.001, nms_iou=0.65, max_detections=100,
                    observation_window_us=33333)
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f'Expected {key}={value} for {family}')
    if not math.isclose(cfg['learning_rate'], 2e-4 * math.sqrt(1 / 8), rel_tol=1e-12):
        raise ValueError('Unexpected batch-scaled learning rate')


def make_scheduler(optimizer, cfg: dict, total_steps: int):
    """Match upstream linear OneCycle semantics, including final LR scaling."""
    from torch.optim.lr_scheduler import OneCycleLR
    return OneCycleLR(optimizer, max_lr=cfg['learning_rate'], total_steps=total_steps,
                      pct_start=cfg['pct_start'], div_factor=cfg['div_factor'],
                      final_div_factor=cfg['final_div_factor'] / cfg['div_factor'],
                      cycle_momentum=False, anneal_strategy='linear')


def save_full_state(family: str, epoch: int, last: int) -> bool:
    """SMamba saves smaller best-model files between full optimizer snapshots."""
    return family == 'rvt' or epoch in (2, last) or epoch % 10 == 0


def run(args: argparse.Namespace, family: str) -> None:
    """Train and validate one recurrent detector."""
    require_output(args.output)
    import numpy as np
    import torch
    from ebr.data.dataset import load_sequences
    from ebr.evaluation.recurrent import validate

    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required')
    cfg = json.loads(args.config.read_text())
    validate_config(cfg, family)
    split = json.loads(args.split.read_text())
    if set(split['validation']) != {'Train/3', 'Train/11', 'Train/15', 'Train/22'}:
        raise ValueError('Registered validation recordings changed')
    seed_training(args.seed)
    train = load_sequences(args.data, args.split, 'train')
    val = load_sequences(args.data, args.split, 'validation')
    chunks = training_chunks(train, cfg['chunk_length'])
    if len(chunks) != CHUNKS:
        raise ValueError('Training chunk count changed')
    if sum(len(ds) for ds in val) != 5364:
        raise ValueError('Validation frame count changed')
    if family == 'smamba':
        from ebr.models.smamba import SMambaAdapter
        model = SMambaAdapter(args.upstream).cuda()
    else:
        from ebr.models.rvt import build_model
        model = build_model(args.upstream, normalization='gn8').cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'],
                                 weight_decay=cfg['weight_decay'])
    scheduler = make_scheduler(optimizer, cfg, cfg['epochs'] * CHUNKS)
    history, losses = [], []
    start_epoch = 1
    if args.resume is not None:
        if not args.resume.resolve().is_relative_to(work_dir() / 'runs'):
            raise ValueError('Resume source must be inside the workspace runs directory')
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        if (checkpoint['config'] != cfg or checkpoint['seed'] != args.seed
                or checkpoint['mode'] != args.mode):
            raise ValueError('Resume recipe differs')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        restore_rng(checkpoint['rng'])
        start_epoch = checkpoint['epoch'] + 1
        history, losses = checkpoint['history'], checkpoint['losses']
        if checkpoint['steps'] != checkpoint['epoch'] * CHUNKS:
            raise ValueError('Resume is not at an epoch boundary')
    args.output.mkdir(parents=True)
    if args.resume:
        restore_validation_history(args.resume.parent, args.output, history, family)
    save_json(args.output / 'run.json', dict(config=cfg, seed=args.seed, mode=args.mode, recipe=family,
              command=sys.argv, job=run_id(), data=str(args.data),
              split=str(args.split), upstream_path=str(args.upstream),
              source_directory=str(Path(__file__).resolve().parent),
              resume=str(args.resume) if args.resume else None,
              train_sequences=[d.sequence_id for d in train],
              validation_sequences=[d.sequence_id for d in val],
              training_chunks=CHUNKS, torch=torch.__version__, numpy=np.__version__,
              gpu=torch.cuda.get_device_name(), precision='FP32',
              adaptation=getattr(model, 'adaptation', None)))
    started = time.monotonic()
    with (args.output / 'train.jsonl').open('x', buffering=1) as log:
        for epoch in range(start_epoch, cfg['epochs'] + 1):
            step_losses, gradients, component_values = [], [], {}
            supervised = exposure = 0
            for local_step, index in enumerate(epoch_order(args.seed, epoch), 1):
                model.train()
                seq, indices = chunks[index]
                states = None
                optimizer.zero_grad(set_to_none=True)
                frame_losses, components = [], {}
                for frame in indices:
                    sample = train[seq][frame]
                    exposure += 1
                    if args.mode == 'single_window' or sample['meta']['reset_before']:
                        states = None
                    x = torch.from_numpy(sample['input']).unsqueeze(0).cuda()
                    if sample['meta']['skip_loss']:
                        _, _, states = model(x, states=states, retrieve_detections=False)
                        continue
                    target = torch.from_numpy(sample['labels']).unsqueeze(0).cuda()
                    _, loss_dict, states = model(x, states=states, targets=target)
                    frame_losses.append(loss_dict['loss'])
                    supervised += 1
                    for key, value in loss_dict.items():
                        if isinstance(value, (int, float)) or (torch.is_tensor(value) and value.numel() == 1):
                            components.setdefault(key, []).append(float(value.detach()) if torch.is_tensor(value) else float(value))
                loss = torch.stack(frame_losses).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                loss.backward()
                grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'],
                                                           error_if_nonfinite=True))
                lr = optimizer.param_groups[0]['lr']
                optimizer.step()
                scheduler.step()
                step = (epoch - 1) * CHUNKS + local_step
                scalar_loss = float(loss.detach())
                entry = dict(epoch=epoch, step=step, loss=scalar_loss, grad_norm=grad,
                             learning_rate=lr, seconds=time.monotonic() - started)
                log.write(json.dumps(entry, allow_nan=False) + '\n')
                step_losses.append(scalar_loss)
                gradients.append(grad)
                for key, values in components.items():
                    component_values.setdefault(key, []).append(statistics.mean(values))
                if local_step % 1000 == 0:
                    print(json.dumps(entry), flush=True)
            if exposure != FRAMES or supervised != FRAMES:
                raise ValueError('Epoch supervision count changed')
            epoch_loss = dict(epoch=epoch, updates=CHUNKS, supervised=supervised,
                              exposure=exposure, loss_mean=statistics.mean(step_losses),
                              gradient_norm_mean=statistics.mean(gradients),
                              loss_components={k: statistics.mean(v) for k, v in component_values.items()},
                              last_learning_rate=lr, seconds=time.monotonic() - started)
            losses.append(epoch_loss)
            save_json(args.output / f'epoch{epoch:03d}_training.json', epoch_loss)
            if epoch % cfg['validation_every']:
                continue
            state = capture_rng()
            records, metrics = validate(model, val, args.mode, cfg, 0)
            restore_rng(state)
            restore_training_caches(model)
            if (metrics['frames'] != 5364 or metrics['bird']['gt_boxes'] != 1594
                    or metrics['insect']['gt_boxes'] != 5840):
                raise ValueError('Validation scope changed')
            row = dict(epoch=epoch, steps=epoch * CHUNKS, metrics=metrics,
                       seconds=time.monotonic() - started)
            if family == 'smamba' and all(
                metrics['bird']['AP50_95'] > prev['metrics']['bird']['AP50_95'] for prev in history
            ):
                with (args.output / f'best_epoch{epoch:03d}_weights.pt').open('xb') as stream:
                    torch.save(dict(model=model.state_dict(), epoch=epoch, seed=args.seed, config=cfg), stream)
            history.append(row)
            save_json(args.output / f'epoch{epoch:03d}_metrics.json', row)
            if save_full_state(family, epoch, cfg['epochs']):
                checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                  scheduler=scheduler.state_dict(), rng=capture_rng(), config=cfg,
                                  seed=args.seed, mode=args.mode, epoch=epoch, steps=epoch * CHUNKS,
                                  history=history, losses=losses)
                with (args.output / f'epoch{epoch:03d}.pt').open('xb') as stream:
                    torch.save(checkpoint, stream)
                del checkpoint
            if epoch == cfg['epochs']:
                with gzip.open(args.output / 'final_predictions.json.gz', 'xt') as stream:
                    json.dump(records, stream, allow_nan=False)
            del records
            print(json.dumps(dict(event='validation', **row)), flush=True)
    best = max(history, key=lambda r: r['metrics']['bird']['AP50_95'])
    save_json(args.output / 'summary.json', dict(seed=args.seed, mode=args.mode,
              final=history[-1], best_validation=best, history=history, training=losses,
              convergence=convergence_report(history, losses), completed_epochs=cfg['epochs'],
              seconds=time.monotonic() - started))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'split', 'config', 'upstream', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--seed', type=int, choices=(7, 11, 23), required=True)
    parser.add_argument('--family', choices=('rvt', 'smamba'), default='rvt')
    parser.add_argument('--mode', choices=MODES, default='recurrent')
    parser.add_argument('--resume', type=Path)
    return parser


def main(family: str | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args()
    family = family or args.family
    if family == 'smamba' and args.mode != 'recurrent':
        parser.error('SMamba uses --mode recurrent')
    run(args, family)


if __name__ == '__main__':
    main()
