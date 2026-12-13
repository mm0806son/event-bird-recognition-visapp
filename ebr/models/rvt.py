"""Adapt RVT-Tiny to ten-channel event windows and two detection classes."""
from collections import Counter
from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf

EXPECTED_CHANNELS = {32: 4, 64: 26, 128: 8, 256: 1}


def convert_fresh_rvt_bn_to_gn(model: torch.nn.Module) -> dict:
    """Replace the 39 batch normalization layers immediately after RVT initialization."""
    bn_type = torch.nn.modules.batchnorm._BatchNorm
    layers = [(name, module) for name, module in model.named_modules() if isinstance(module, bn_type)]
    if len(layers) != 39 or dict(Counter(layer.num_features for _, layer in layers)) != EXPECTED_CHANNELS:
        raise ValueError('Expected RVT-Tiny with 39 BatchNorm layers at 32, 64, 128 and 256 channels')
    expected_prefixes = ('detector.fpn.', 'detector.yolox_head.')
    if sum(name.startswith(expected_prefixes[0]) for name, _ in layers) != 24:
        raise ValueError('Expected 24 PAFPN BN layers')
    if sum(name.startswith(expected_prefixes[1]) for name, _ in layers) != 15:
        raise ValueError('Expected 15 detection-head BN layers')
    for name, layer in layers:
        if type(layer) is not torch.nn.BatchNorm2d or not name.endswith('.bn'):
            raise ValueError(f'Unexpected BN module: {name}')
        if not layer.affine or not layer.track_running_stats or layer.num_features % 8:
            raise ValueError(f'Unsupported BN configuration: {name}')
        if (int(layer.num_batches_tracked) != 0 or
                not torch.equal(layer.running_mean, torch.zeros_like(layer.running_mean)) or
                not torch.equal(layer.running_var, torch.ones_like(layer.running_var)) or
                not torch.equal(layer.weight, torch.ones_like(layer.weight)) or
                not torch.equal(layer.bias, torch.zeros_like(layer.bias))):
            raise ValueError(f'GN conversion requires fresh random initialization: {name}')
    converted = []
    for name, old in layers:
        replacement = torch.nn.GroupNorm(8, old.num_features, eps=old.eps, affine=True,
                                         device=old.weight.device, dtype=old.weight.dtype)
        # Reuse the affine parameters so the two variants start from the same weights.
        replacement.weight = old.weight
        replacement.bias = old.bias
        replacement.train(old.training)
        parent_name, attribute = name.rsplit('.', 1)
        setattr(model.get_submodule(parent_name), attribute, replacement)
        converted.append(dict(name=name, source='BatchNorm2d', destination='GroupNorm',
                              channels=old.num_features, groups=8,
                              channels_per_group=old.num_features // 8, eps=old.eps))
    return dict(normalization='gn8', converted_layers=converted, channel_histogram=EXPECTED_CHANNELS)


def detach_states(states):
    """Truncate gradients at sequence boundaries."""
    if states is None:
        return None
    if isinstance(states, torch.Tensor):
        return states.detach()
    if isinstance(states, tuple):
        return tuple(detach_states(item) for item in states)
    if isinstance(states, list):
        return [detach_states(item) for item in states]
    raise TypeError(f'Unsupported recurrent state type: {type(states)}')


def model_config(input_channels=10, input_hw=(384, 640), num_classes=2):
    """Official Tiny architecture, with explicit task channels and classes."""
    if len(input_hw) != 2 or any(size <= 0 or size % 64 for size in input_hw):
        raise ValueError('Input height and width must be positive multiples of 64')
    if input_channels <= 0 or num_classes <= 0:
        raise ValueError('Input channels and classes must be positive')
    return OmegaConf.create({
        'name': 'rnndet',
        'backbone': {
            'name': 'MaxViTRNN', 'input_channels': input_channels,
            'enable_masking': False, 'partition_split_32': 2,
            'in_res_hw': list(input_hw), 'embed_dim': 32,
            'dim_multiplier': [1, 2, 4, 8], 'num_blocks': [1, 1, 1, 1],
            'T_max_chrono_init': [4, 8, 16, 32],
            'compile': {'enable': False, 'args': {}},
            'stem': {'patch_size': 4},
            'stage': {
                'downsample': {'type': 'patch', 'overlap': True, 'norm_affine': True},
                'attention': {
                    'use_torch_mha': False, 'partition_size': [size // 64 for size in input_hw],
                    'dim_head': 32, 'attention_bias': True, 'mlp_activation': 'gelu',
                    'mlp_gated': False, 'mlp_bias': True, 'mlp_ratio': 4,
                    'drop_mlp': 0, 'drop_path': 0, 'ls_init_value': 1e-5,
                },
                'lstm': {'dws_conv': False, 'dws_conv_only_hidden': True,
                         'dws_conv_kernel_size': 3, 'drop_cell_update': 0},
            },
        },
        'fpn': {'name': 'PAFPN', 'depth': 0.33, 'in_stages': [2, 3, 4],
                'depthwise': False, 'act': 'silu', 'compile': {'enable': False, 'args': {}}},
        'head': {'name': 'YoloX', 'num_classes': num_classes, 'depthwise': False,
                 'act': 'silu', 'compile': {'enable': False, 'args': {}}},
    })


def _upstream_detector(upstream_root):
    root = Path(upstream_root).resolve(strict=True)
    if not (root / 'models/detection/yolox_extension/models/detector.py').is_file():
        raise ValueError('Expected the official RVT source tree')
    # RVT imports these packages by top-level name, so they must share a source tree.
    for name in ('models', 'data', 'utils'):
        module = sys.modules.get(name)
        if module is not None:
            locations = list(getattr(module, '__path__', []))
            filename = getattr(module, '__file__', None)
            if filename:
                locations.append(filename)
            if not locations or any(not Path(p).resolve().is_relative_to(root) for p in locations):
                raise RuntimeError(f'Conflicting imported package: {name}')
    root_string = str(root)
    if root_string not in sys.path:
        sys.path.insert(0, root_string)
    from models.detection.yolox_extension.models.detector import YoloXDetector
    return YoloXDetector


class EvRVT(torch.nn.Module):
    """Return official decoded predictions, loss dictionary and recurrent states.

    Targets are B x N x 5: class, center_x, center_y, width, height in input
    pixels, padded with zero rows. Unknown/ignore frames must set
    retrieve_detections=False while training; this still advances the state.
    The caller owns sequence resets and chooses recurrent versus single-window
    behavior by supplying previous states or None.
    """

    def __init__(self, upstream_root, input_channels=10, input_hw=(384, 640), num_classes=2,
                 normalization='bn'):
        super().__init__()
        if normalization not in ('bn', 'gn8'):
            raise ValueError('normalization must be bn or gn8')
        self.input_channels = input_channels
        self.input_hw = tuple(input_hw)
        self.num_classes = num_classes
        self.config = model_config(input_channels, input_hw, num_classes)
        self.detector = _upstream_detector(upstream_root)(self.config)
        self.normalization = normalization
        self.normalization_manifest = (
            convert_fresh_rvt_bn_to_gn(self) if normalization == 'gn8'
            else dict(normalization='bn', converted_layers=[])
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if self.normalization == 'gn8' and any(
                key.endswith(('.running_mean', '.running_var', '.num_batches_tracked')) for key in state_dict):
            raise ValueError('Expected a GroupNorm checkpoint, found BatchNorm running statistics')
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, x, states=None, targets=None, retrieve_detections=True):
        if x.ndim != 4 or tuple(x.shape[1:]) != (self.input_channels, *self.input_hw):
            raise ValueError(f'Expected B,{self.input_channels},{self.input_hw[0]},{self.input_hw[1]} input')
        if self.training and retrieve_detections:
            if targets is None or targets.ndim != 3 or targets.shape[0] != x.shape[0] or targets.shape[2] != 5:
                raise ValueError('Training targets must have shape B,N,5')
        elif targets is not None:
            raise ValueError('Targets are only accepted for a supervised training forward')
        return self.detector(x, previous_states=states, targets=targets,
                             retrieve_detections=retrieve_detections)


def build_model(upstream_root, input_channels=10, input_hw=(384, 640), num_classes=2,
                normalization='bn') -> EvRVT:
    return EvRVT(upstream_root, input_channels, input_hw, num_classes, normalization)
