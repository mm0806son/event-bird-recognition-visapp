"""Preserve training state across validation and checkpoint resumes."""
import json
from pathlib import Path
import random
import statistics

from ebr.utils.paths import work_dir

CHUNKS = 6099
FRAMES = 20415


def restore_training_caches(model) -> list[str]:
    """Clone YOLOX inference caches before resuming autograd; preserve values."""
    import torch
    changed = []

    def ordinary(value):
        if isinstance(value, torch.Tensor):
            return value.clone() if torch.is_inference(value) else value
        if isinstance(value, list):
            return [ordinary(v) for v in value]
        if isinstance(value, tuple):
            return tuple(ordinary(v) for v in value)
        if isinstance(value, dict):
            return {k: ordinary(v) for k, v in value.items()}
        return value

    with torch.no_grad():
        for name, module in model.named_modules():
            for key in ('grids', 'output_grids', 'output_strides', 'expanded_strides'):
                if hasattr(module, key):
                    setattr(module, key, ordinary(getattr(module, key)))
                    changed.append(f'{name}.{key}')
    return changed


def capture_rng() -> dict:
    import torch
    import numpy as np
    return dict(torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                python_rng=random.getstate(), numpy_rng=np.random.get_state())


def restore_rng(state: dict) -> None:
    import torch
    import numpy as np
    torch.set_rng_state(state['torch_rng'])
    torch.cuda.set_rng_state_all(state['cuda_rng'])
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])


def save_json(path: Path, value: object) -> None:
    """Save a training result to a new JSON file."""
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def epoch_order(seed: int, epoch: int, count: int = CHUNKS) -> list[int]:
    """Use the same deterministic permutation for both modes each epoch."""
    if epoch < 1 or count < 1:
        raise ValueError('Positive epoch and chunk count required')
    order = list(range(count))
    random.Random(seed * 1000003 + epoch).shuffle(order)
    return order


def convergence_report(history: list[dict], losses: list[dict]) -> dict:
    """Compare AP and training loss over the last two ten-epoch intervals."""
    if len(history) < 10 or len(losses) < 20:
        return dict(status='insufficient_history')
    before, after = history[-10:-5], history[-5:]
    changes = {key: 100 * (statistics.mean(r['metrics']['bird'][key] for r in after)
                           - statistics.mean(r['metrics']['bird'][key] for r in before))
               for key in ('AP50', 'AP50_95')}
    old_loss = statistics.mean(r['loss_mean'] for r in losses[-20:-10])
    new_loss = statistics.mean(r['loss_mean'] for r in losses[-10:])
    relative = (new_loss - old_loss) / max(abs(old_loss), 1e-12)
    plateau = all(abs(value) <= 0.5 for value in changes.values()) and abs(relative) <= 0.01
    status = 'late_recipe_plateau' if plateau else 'plateau_not_established'
    if relative < -0.01 and all(value < -0.5 for value in changes.values()):
        status = 'possible_overfitting'
    return dict(status=status, validation_changes_pp=changes,
                training_loss_relative_change=relative,
                earlier_validation_epochs=[r['epoch'] for r in before],
                later_validation_epochs=[r['epoch'] for r in after],
                interpretation='Changes between the two most recent ten-epoch intervals')


def require_output(output: Path) -> None:
    """Keep each run in a new directory under the experiment root."""
    if not output.resolve().is_relative_to(work_dir() / 'runs'):
        raise ValueError(f'Expected a directory under EBR_WORKDIR/runs, got {output}')
    if output.exists():
        raise FileExistsError(output)


def seed_training(seed: int) -> None:
    """Seed each source of randomness before constructing the detector."""
    import numpy as np
    import torch

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def training_chunks(datasets: list, length: int) -> list[tuple[int, list[int]]]:
    """Keep contiguous chunks with at least one supervised frame."""
    return [
        (sequence, indices)
        for sequence, dataset in enumerate(datasets)
        for indices in dataset.contiguous_chunks(length)
        if any(not dataset.frames[i]['skip_loss'] for i in indices)
    ]


def restore_validation_history(source: Path, output: Path, history: list[dict], family: str) -> None:
    """Replay validation through the resume epoch, linking immutable weights in the same workspace."""
    pattern = {
        'frame': 'epoch{:03d}_ema_transfer.pt',
        'temporal': 'epoch{:03d}_best_model.pt',
        'rvt': 'epoch{:03d}.pt',
        'smamba': 'best_epoch{:03d}_weights.pt',
    }[family]
    # Patience and time limits can select an earlier peak than the global maximum.
    best = float('-inf')
    for row in history:
        epoch = row['epoch']
        save_json(output / f'epoch{epoch:03d}_metrics.json', row)
        score = row['metrics']['bird']['AP50_95']
        if score > best:
            best = score
            name = pattern.format(epoch)
            (output / name).hardlink_to(source / name)
