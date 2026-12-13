"""Train EvRT-DETR on EV-Flying with optional trajectory augmentation."""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

from ebr.data.augmentation import AugmentParams, AugmentState, load_bank, wrap_train
from ebr.data.dataset import load_sequences
from ebr.utils.paths import run_id, work_dir
from ebr.utils.prefetch import ordered_prefetch
from ebr.utils.training_state import (
    CHUNKS, FRAMES, capture_rng, convergence_report, epoch_order, require_output,
    restore_rng, restore_validation_history, save_json, seed_training, training_chunks,
)

DETECTOR = ('backbone', 'encoder', 'decoder')
RECIPES = ('baseline', 'paste', 'scaling', 'density', 'simulated', 'augmented')


def resolve_config(cfg: dict, bank_path: Path) -> dict:
    """Record the selected trajectory bank in the saved training recipe."""
    return dict(cfg, augmentation=dict(cfg['augmentation'], bank_path=str(bank_path)))


def training_config(args: argparse.Namespace) -> dict:
    cfg = json.loads(args.config.read_text())
    block = cfg.get('augmentation')
    if not isinstance(block, dict):
        if args.recipe != 'baseline' or args.bank:
            raise ValueError('Choose a configuration with an augmentation block for trajectory training')
        return cfg
    if args.recipe == 'baseline':
        raise ValueError('Choose a trajectory recipe for this configuration')
    condition = block.get('condition', 'R')
    expected = {'paste': 'R0', 'density': 'R2', 'augmented': 'R2M', 'scaling': 'R', 'simulated': 'R'}
    if condition in expected.values() and condition != expected[args.recipe]:
        raise ValueError(f'Configuration {args.config} does not match --recipe {args.recipe}')
    default = 'banks/simulated_interp' if args.recipe == 'simulated' else block['bank_path']
    return resolve_config(cfg, (args.bank or work_dir() / default).resolve())


def prepare_data(args: argparse.Namespace, cfg: dict) -> tuple[list, list, AugmentState | None]:
    train = load_sequences(args.data, args.split, 'train')
    val = load_sequences(args.data, args.split, 'validation')
    block = cfg.get('augmentation')
    if not isinstance(block, dict):
        return train, val, None

    bank = load_bank(block['bank_path'])
    params = AugmentParams.from_config(block)
    state = AugmentState(seed=args.seed)
    split = json.loads(args.split.read_text())
    train = wrap_train(train, bank, params, state, cfg['chunk_length'], split)
    return train, val, state


def save_checkpoint(path: Path, value: dict) -> None:
    import torch
    with path.open('xb') as stream:
        torch.save(value, stream)


def detector_state(model: Any) -> dict:
    return {name: copy.deepcopy(getattr(model, name).state_dict()) for name in DETECTOR}


def load_detector(model: Any, state: dict) -> None:
    if set(state) != set(DETECTOR):
        raise ValueError('Incomplete detector handoff')
    for name in DETECTOR:
        getattr(model, name).load_state_dict(state[name], strict=True)


def update_ema(ema: Any, model: Any, momentum: float) -> None:
    import torch
    from evlearn.torch.funcs import update_ema_model
    with torch.no_grad():
        for name in DETECTOR:
            update_ema_model(getattr(ema, name), getattr(model, name), momentum)


def postprocess(model: Any, outputs: dict, cfg: dict) -> list[list[float]]:
    import torch
    result = model.predictions(outputs)[0]
    boxes, scores, labels = result['boxes'].clone(), result['scores'], result['labels']
    boxes[:, 0::2].clamp_(0, 640)
    boxes[:, 1::2].clamp_(0, 360)
    if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
        raise FloatingPointError('Nonfinite native decoded predictions')
    if not torch.all((labels >= 0) & (labels < 2)):
        raise ValueError('Invalid decoded class')
    keep = ((scores >= cfg['score_floor']) & (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1]))
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    order = scores.argsort(descending=True)[:cfg['max_detections']]
    return torch.cat((boxes[order], scores[order, None], labels[order, None]), 1).cpu().tolist()


def validate(model: Any, datasets: list, cfg: dict) -> tuple[list, dict]:
    import torch
    from ebr.evaluation.detection import evaluate
    model.eval()
    records = []
    # Training reuses cached tensors, so validation needs regular tensors.
    with torch.no_grad():
        for ds in datasets:
            memory = None
            for index in range(len(ds)):
                sample = ds[index]
                if not model.temporal_stage or sample['meta']['reset_before']:
                    memory = None
                x = torch.from_numpy(sample['input']).unsqueeze(0).cuda()
                outputs, memory = model(x, memory=memory)
                records.append(dict(
                    sequence=ds.sequence_id, meta=sample['meta'],
                    pred=postprocess(model, outputs, cfg),
                    gt=[list(box) + [int(cls)] for box, cls in
                        zip(sample['gt_xyxy'].tolist(), sample['classes'])],
                    ignore=sample['ignore_xyxy'].tolist()))
            print(json.dumps(dict(event='validation_sequence', sequence=ds.sequence_id,
                                  frames=len(ds))), flush=True)
    metrics = evaluate(records)
    metrics['per_sequence'] = {
        ds.sequence_id: evaluate([r for r in records if r['sequence'] == ds.sequence_id])
        for ds in datasets}
    model.train()
    return records, metrics


def train_step(model: Any, optimizer: Any, samples: list, cfg: dict) -> tuple[float, float]:
    import torch
    from ebr.models.evrtdetr import target_from_sample
    model.train()
    optimizer.zero_grad(set_to_none=True)
    device = torch.device('cuda')
    if not model.temporal_stage:
        valid = [s for s in samples if not s['meta']['skip_loss']]
        x = torch.stack([torch.from_numpy(s['input']) for s in valid]).cuda()
        targets = [target_from_sample(s, device) for s in valid]
        prediction, _ = model(x, targets)
        loss = model.loss(prediction, targets)
    else:
        memory, losses = None, []
        for sample in samples:
            if sample['meta']['reset_before']:
                memory = None
            x = torch.from_numpy(sample['input']).unsqueeze(0).cuda()
            targets = [target_from_sample(sample, device)]
            prediction, memory = model(x, targets if not sample['meta']['skip_loss'] else None,
                                       memory=memory)
            if not sample['meta']['skip_loss']:
                losses.append(model.loss(prediction, targets))
        loss = torch.stack(losses).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite loss')
    loss.backward()
    parameters = [p for p in model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(parameters, cfg['gradient_clip'],
                                         error_if_nonfinite=True)
    if not any(p.grad is not None for p in parameters):
        raise RuntimeError('Missing trainable gradients')
    optimizer.step()
    return float(loss.detach()), float(norm)


def handoff(model: Any, path: Path, seed: int, cfg: dict) -> dict:
    import torch
    if not path.resolve().is_relative_to(work_dir() / 'runs'):
        raise ValueError('Handoff must originate inside the workspace runs directory')
    state = torch.load(path, map_location='cpu', weights_only=False)
    if (state['stage'] != 'frame' or state['seed'] != seed or state['config'] != cfg
            or state.get('selection') != cfg['selection']):
        raise ValueError('Handoff seed, stage, recipe or selection differs')
    load_detector(model, state['ema_detector'])
    model.zero_grad(set_to_none=True)
    model.set_stage(True)
    return dict(path=str(path), seed=seed, epoch=state['epoch'],
                selection=state['selection'], metrics=state['metrics'], source='frame_EMA')


def run(args: argparse.Namespace, *, prepare=prepare_data, check_inputs=None) -> None:
    """Use one optimizer and validation loop across all trajectory recipes."""
    require_output(args.output)
    sys.path.insert(0, str(args.upstream))
    import torch
    from ebr.models.evrtdetr import EvRTDETRAdapter

    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required')
    cfg = training_config(args)
    if (cfg['frame_epochs'], cfg['temporal_epochs'], cfg['chunk_length'],
            cfg['observation_window_us'], cfg['normalization']) != (66, 33, 4, 33333, 'official_bn'):
        raise ValueError(f'Expected the EV-Flying frame and temporal schedule in {args.config}')
    if args.frame_source:
        source = args.frame_source.resolve()
        if not source.is_relative_to(work_dir() / 'runs'):
            raise ValueError('Frame source outside project runs')
        summary = json.loads((source / 'summary.json').read_text())
        if (summary['stage'] != 'frame' or summary['seed'] != args.seed
                or summary['completed_epochs'] != cfg['frame_epochs']):
            raise ValueError('Incomplete or wrong-seed frame source')
        args.frame_checkpoint = Path(summary['best_frame_ema_checkpoint'])
        if args.frame_checkpoint.resolve().parent != source:
            raise ValueError('Selected EMA must belong to the completed frame source')
    if args.stage == 'temporal' and not args.resume and not args.frame_source and check_inputs is None:
        raise ValueError('Temporal training requires --frame-source or --resume')
    seed_training(args.seed)
    train, val, augmentation = prepare(args, cfg)
    chunks = training_chunks(train, cfg['chunk_length'])
    if (len(train), len(val), len(chunks), sum(len(d) for d in val)) != (17, 4, CHUNKS, 5364):
        raise ValueError('Expected 17 training and 4 validation recordings with 5,364 validation frames')
    args.output.mkdir(parents=True)
    if check_inputs is not None:
        check_inputs(args, cfg, train, val)
        return
    model = EvRTDETRAdapter().cuda()
    model.set_stage(args.stage == 'temporal')
    origin = None
    if args.stage == 'temporal' and not args.resume:
        origin = handoff(model, args.frame_checkpoint, args.seed, cfg)
    ema = copy.deepcopy(model).eval().requires_grad_(False) if args.stage == 'frame' else None
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg[f'{args.stage}_learning_rate'],
                                  weight_decay=cfg['weight_decay'])
    epochs = cfg[f'{args.stage}_epochs']
    scheduler = None
    if args.stage == 'temporal':
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg['temporal_learning_rate'], total_steps=epochs * len(chunks),
            pct_start=cfg['pct_start'], div_factor=cfg['div_factor'],
            final_div_factor=cfg['final_div_factor'], anneal_strategy='linear',
            cycle_momentum=cfg['cycle_momentum'])
    history, losses, start_epoch, best = [], [], 1, None
    best_transfer_path = None
    if args.resume:
        if not args.resume.resolve().is_relative_to(work_dir() / 'runs'):
            raise ValueError('Resume must be a project run')
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        if (checkpoint['config'] != cfg or checkpoint['seed'] != args.seed
                or checkpoint['stage'] != args.stage):
            raise ValueError('Resume configuration mismatch')
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        if scheduler:
            scheduler.load_state_dict(checkpoint['scheduler'])
        if ema:
            load_detector(ema, checkpoint['ema_detector'])
        restore_rng(checkpoint['rng'])
        start_epoch = checkpoint['epoch'] + 1
        history, losses, best, origin = (checkpoint[k] for k in ('history', 'losses', 'best', 'origin'))
        best_transfer_path = checkpoint['best_transfer_path']
        if checkpoint['steps'] != checkpoint['epoch'] * len(chunks):
            raise ValueError('Resume is not at an epoch boundary')
        restore_validation_history(args.resume.parent, args.output, history, args.stage)
        if best_transfer_path:
            best_transfer_path = str(args.output / Path(best_transfer_path).name)
    save_json(args.output / 'run.json', dict(config=cfg, seed=args.seed, stage=args.stage,
              job=run_id(), recipe=args.recipe,
              command=sys.argv, origin=origin,
              data=str(args.data), split=str(args.split), upstream=str(args.upstream),
              source_directory=str(Path(__file__).resolve().parent),
              execution=dict(cpu_prefetch_depth=int(os.environ.get('EV_TRAIN_PREFETCH', '0'))),
              resume=str(args.resume) if args.resume else None,
              torch=torch.__version__, gpu=torch.cuda.get_device_name(),
              chunks=len(chunks), train=[d.sequence_id for d in train],
              validation=[d.sequence_id for d in val]))
    prefetch_depth = int(os.environ.get('EV_TRAIN_PREFETCH', '0'))
    started = time.monotonic()
    with (args.output / 'train.jsonl').open('x', buffering=1) as log:
        for epoch in range(start_epoch, epochs + 1):
            batch_losses, norms, exposure, supervised = [], [], 0, 0
            # Each sampled placement is keyed by epoch, including the first resumed epoch.
            if augmentation is not None:
                augmentation.epoch = epoch
            order = epoch_order(args.seed, epoch, len(chunks))

            def load_chunk(idx):
                seq, indices = chunks[idx]
                return [train[seq][i] for i in indices]

            with ordered_prefetch(order, load_chunk, prefetch_depth) as batches:
                for local_step, samples in enumerate(batches, 1):
                    loss, norm = train_step(model, optimizer, samples, cfg)
                    if ema:
                        update_ema(ema, model, cfg['ema_momentum'])
                    lr = optimizer.param_groups[0]['lr']
                    if scheduler:
                        scheduler.step()
                    exposure += len(samples)
                    supervised += sum(not s['meta']['skip_loss'] for s in samples)
                    batch_losses.append(loss)
                    norms.append(norm)
                    if local_step in (1, 10) or local_step % 100 == 0 or local_step == len(chunks):
                        row = dict(epoch=epoch, step=(epoch - 1) * len(chunks) + local_step,
                                   loss=loss, grad_norm=norm, learning_rate=lr,
                                   seconds=time.monotonic() - started)
                        log.write(json.dumps(row, allow_nan=False) + '\n')
                        if local_step in (1, 10, 100) or local_step % 1000 == 0 or local_step == len(chunks):
                            print(json.dumps(row), flush=True)
            if exposure != FRAMES or supervised != FRAMES:
                raise ValueError('Epoch exposure changed')
            row = dict(epoch=epoch, loss_mean=statistics.mean(batch_losses),
                       gradient_norm_mean=statistics.mean(norms), exposure=exposure,
                       supervised=supervised, seconds=time.monotonic() - started)
            losses.append(row)
            save_json(args.output / f'epoch{epoch:03d}_training.json', row)
            if epoch % cfg['validation_every'] and epoch != epochs:
                continue
            rng = capture_rng()
            records, metrics = validate(ema if ema else model, val, cfg)
            restore_rng(rng)
            if (metrics['frames'], metrics['bird']['gt_boxes'], metrics['insect']['gt_boxes']) != (5364, 1594, 5840):
                raise ValueError('Validation annotation scope changed')
            row = dict(epoch=epoch, steps=epoch * len(chunks), metrics=metrics,
                       seconds=time.monotonic() - started)
            history.append(row)
            save_json(args.output / f'epoch{epoch:03d}_metrics.json', row)
            is_best = best is None or metrics['bird']['AP50_95'] > best['metrics']['bird']['AP50_95']
            if is_best:
                best = row
                if ema:
                    best_transfer_path = str(args.output / f'epoch{epoch:03d}_ema_transfer.pt')
                else:
                    save_checkpoint(args.output / f'epoch{epoch:03d}_best_model.pt',
                                    dict(model=model.state_dict(), seed=args.seed,
                                         stage=args.stage, epoch=epoch, config=cfg))
            if is_best and ema:
                save_checkpoint(args.output / f'epoch{epoch:03d}_ema_transfer.pt',
                                dict(stage='frame', seed=args.seed, config=cfg, epoch=epoch,
                                     selection=cfg['selection'], metrics=metrics,
                                     ema_detector=detector_state(ema)))
            if epoch % cfg['checkpoint_every'] == 0 or epoch == epochs:
                state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict() if scheduler else None,
                             ema_detector=detector_state(ema) if ema else None,
                             rng=capture_rng(), config=cfg, seed=args.seed, stage=args.stage,
                             epoch=epoch, steps=epoch * len(chunks), history=history,
                             losses=losses, best=best, origin=origin,
                             best_transfer_path=best_transfer_path)
                save_checkpoint(args.output / f'epoch{epoch:03d}.pt', state)
            if epoch == epochs:
                with gzip.open(args.output / 'final_predictions.json.gz', 'xt') as stream:
                    json.dump(records, stream, allow_nan=False)
            del records
            print(json.dumps(dict(event='validation', **row)), flush=True)
    if best is None:
        raise RuntimeError('No validated checkpoint')
    if augmentation is not None:
        save_json(args.output / 'farbird_augment_stats.json', dict(
            seed=args.seed, bank=cfg['augmentation']['bank_path'], per_epoch=augmentation.summary()))
    if args.stage == 'frame' and not Path(best_transfer_path).is_file():
        raise FileNotFoundError(best_transfer_path)
    save_json(args.output / 'summary.json', dict(seed=args.seed, stage=args.stage,
              final=history[-1], best_validation=best, best_frame_ema_checkpoint=best_transfer_path,
              history=history, training=losses, completed_epochs=epochs, origin=origin,
              convergence=convergence_report(history, losses), seconds=time.monotonic() - started))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'split', 'config', 'upstream', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=(7, 11, 23), required=True)
    parser.add_argument('--recipe', choices=RECIPES, default='baseline')
    parser.add_argument('--bank', type=Path, help='trajectory bank directory')
    parser.add_argument('--stage', choices=('frame', 'temporal'), default='frame')
    parser.add_argument('--frame-source', type=Path, help='completed frame run for temporal training')
    parser.add_argument('--resume', type=Path, help='checkpoint from the same recipe, seed and bank')
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == '__main__':
    main()
