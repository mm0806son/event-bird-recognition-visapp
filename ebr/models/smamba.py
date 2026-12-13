"""Adapt SMamba to ten-channel event windows."""
from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf


class SMambaAdapter(torch.nn.Module):
    """Replace the 20-channel stem for two polarities and five bins."""

    def __init__(self, upstream: Path) -> None:
        super().__init__()
        root = upstream.resolve(strict=True)
        config = root / 'config/model/smamba_yolox/default.yaml'
        if not config.is_file():
            raise FileNotFoundError(f'Missing SMamba configuration: {config}')
        for name in ('models', 'data', 'utils'):
            module = sys.modules.get(name)
            if module is not None:
                paths = list(getattr(module, '__path__', []))
                if not paths or any(not Path(p).resolve().is_relative_to(root) for p in paths):
                    raise RuntimeError(f'Conflicting upstream package: {name}')
        sys.path.insert(0, str(root))
        from models.detection.yolox_extension.models.detector import YoloXDetector
        cfg = OmegaConf.load(config).model
        cfg.name = 'rnndet'
        cfg.backbone.input_channels = 10
        cfg.backbone.in_res_hw = [384, 640]
        cfg.backbone.resolution_hw = [384, 640]
        cfg.backbone.stage.attention.partition_size = [6, 10]
        cfg.head.num_classes = 2
        self.detector = YoloXDetector(cfg)
        candidates = [(name, layer) for name, layer in self.detector.backbone.patch_embed.named_modules()
                      if isinstance(layer, torch.nn.Conv2d) and layer.in_channels == 20]
        if len(candidates) != 1:
            raise RuntimeError(f'Expected exactly one 20-channel stem, got {len(candidates)}')
        name, old = candidates[0]
        if old.groups != 1:
            raise RuntimeError('Unexpected grouped input stem')
        fresh = torch.nn.Conv2d(10, old.out_channels, old.kernel_size, old.stride,
                               old.padding, old.dilation, old.groups,
                               old.bias is not None, old.padding_mode)
        parent_path, _, child = name.rpartition('.')
        parent = self.detector.backbone.patch_embed.get_submodule(parent_path)
        setattr(parent, child, fresh)
        self.adaptation = {'stem': name, 'old_channels': 20, 'new_channels': 10,
                           'initialization': 'fresh_random', 'normalization': 'official_BN',
                           'time_weights': 'official_adjacent_channel_pairs_unchanged',
                           'parameters': sum(p.numel() for p in self.parameters())}

    def forward(self, x, states=None, targets=None, retrieve_detections=True):
        if tuple(x.shape[1:]) != (10, 384, 640):
            raise ValueError('Expected B,10,384,640')
        return self.detector(x, previous_states=states, targets=targets,
                             retrieve_detections=retrieve_detections)
