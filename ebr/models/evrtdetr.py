"""Build the two-class detector from the upstream EvRT-DETR components."""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


class EvRTDETRAdapter(nn.Module):
    """Use the official PResNet18 recipe with ten event channels and two classes."""

    def __init__(self, image_hw: tuple[int, int] = (384, 640)) -> None:
        super().__init__()
        from evlearn.nn.backbone.presnet_rtdetr import PResNetRTDETR
        from evlearn.nn.temporal.conv_lstm import TemporalConvLSTM
        from evlearn.bundled.rtdetr_pytorch.zoo.rtdetr.hybrid_encoder import HybridEncoder
        from evlearn.bundled.rtdetr_pytorch.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer
        from evlearn.bundled.rtdetr_pytorch.zoo.rtdetr.matcher import HungarianMatcher
        from evlearn.bundled.rtdetr_pytorch.zoo.rtdetr.rtdetr_criterion import SetCriterion
        from evlearn.bundled.rtdetr_pytorch.zoo.rtdetr.rtdetr_postprocessor import RTDETRPostProcessor

        self.image_hw = image_hw
        self.backbone = PResNetRTDETR(
            input_shape=(10, *image_hw), depth=18, variant='d',
            num_stages=4, return_idx=(1, 2, 3), act='relu',
            freeze_at=-1, freeze_norm=False, pretrained=False,
        )
        self.encoder = HybridEncoder(
            in_channels=[128, 256, 512], feat_strides=[8, 16, 32],
            hidden_dim=256, use_encoder_idx=[2], num_encoder_layers=1,
            nhead=8, dim_feedforward=1024, dropout=0., enc_act='gelu',
            pe_temperature=10000, expansion=0.5, depth_mult=1,
            act='silu', eval_spatial_size=list(image_hw),
        )
        self.decoder = RTDETRTransformer(
            num_classes=2, hidden_dim=256, num_queries=300,
            position_embed_type='sine', feat_channels=[256, 256, 256],
            feat_strides=[8, 16, 32], num_levels=3, num_decoder_points=4,
            nhead=8, num_decoder_layers=3, dim_feedforward=1024,
            dropout=0., activation='relu', num_denoising=100,
            label_noise_ratio=0.5, box_noise_scale=1., learnt_init_query=False,
            eval_spatial_size=list(image_hw), eval_idx=-1, eps=1e-2,
            aux_loss=True,
        )
        self.temporal = TemporalConvLSTM(
            fpn_shapes=[(256, image_hw[0] // s, image_hw[1] // s)
                        for s in (8, 16, 32)],
            n_layers_list=[1, 1, 1], hidden_features_list=[256, 256, 256],
            kernel_size_list=[3, 3, 3], rezero=False,
        )
        matcher = HungarianMatcher(
            weight_dict={'cost_class': 2, 'cost_bbox': 5, 'cost_giou': 2},
            use_focal_loss=True, alpha=0.25, gamma=2.,
        )
        self.criterion = SetCriterion(
            matcher=matcher, weight_dict={'loss_vfl': 1, 'loss_bbox': 5,
                                         'loss_giou': 2},
            losses=['vfl', 'boxes'], alpha=0.75, gamma=2.,
            eos_coef=1e-4, num_classes=2,
        )
        self.postprocessor = RTDETRPostProcessor(
            num_classes=2, use_focal_loss=True, num_top_queries=300,
            remap_mscoco_category=False,
        )
        self.temporal_stage = False
        self.set_stage(False)

    def set_stage(self, temporal: bool) -> None:
        """Train either the frame detector or the temporal module."""
        self.temporal_stage = temporal
        for module in (self.backbone, self.encoder, self.decoder):
            module.requires_grad_(not temporal)
        self.temporal.requires_grad_(temporal)
        self.train(self.training)

    def train(self, mode: bool = True) -> EvRTDETRAdapter:
        """Restore frozen detector evaluation modes after validation."""
        super().train(mode)
        if self.temporal_stage:
            self.backbone.eval()
            self.encoder.eval()
        return self

    def forward(
        self, frames: Tensor, targets: list[dict[str, Tensor]] | None = None,
        memory: Any = None, reset_mask: Tensor | None = None,
    ) -> tuple[dict[str, Any], Any]:
        """Process one timestamp, with explicit state and reset mask."""
        if frames.ndim != 4 or tuple(frames.shape[1:]) != (10, *self.image_hw):
            raise ValueError('Expected (batch, 10, 384, 640) event tensor')
        if self.temporal_stage:
            with torch.no_grad():
                features = self.encoder(self.backbone(frames))
            if memory is None:
                memory = self.temporal.init_mem(features)
            if reset_mask is not None:
                memory = self.temporal.reset_mem_by_mask(memory, reset_mask)
            features, memory = self.temporal(features, memory)
        else:
            features = self.encoder(self.backbone(frames))
        return self.decoder(features, targets), memory

    def loss(self, outputs: dict[str, Any], targets: list[dict[str, Tensor]]) -> Tensor:
        """Sum losses already weighted by the official criterion."""
        parts = self.criterion(outputs, targets)
        if not parts:
            raise RuntimeError('Official criterion returned no losses')
        loss = sum(parts.values())
        if not torch.isfinite(loss).all():
            raise FloatingPointError('Nonfinite detection loss')
        return loss

    def predictions(self, outputs: dict[str, Any]) -> list[dict[str, Tensor]]:
        """Return native xyxy predictions in padded input coordinates."""
        sizes = torch.tensor(
            [self.image_hw[1], self.image_hw[0]],
            device=outputs['pred_logits'].device,
        ).expand(outputs['pred_logits'].shape[0], 2)
        return self.postprocessor(outputs, sizes)


def target_from_sample(sample: dict[str, Any], device: torch.device) -> dict[str, Tensor]:
    """Map shared EV-Flying labels to official normalized DETR targets."""
    if sample['meta']['valid_image_hw'] != [360, 640]:
        raise ValueError('Unexpected source coordinate system')
    boxes = torch.as_tensor(sample['gt_xyxy'], device=device).float().clone()
    labels = torch.as_tensor(sample['classes'], device=device).long()
    if labels.numel() and not torch.all((labels >= 0) & (labels < 2)):
        raise ValueError('Expected bird=0 and insect=1')
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    extent = boxes[:, 2:] - boxes[:, :2]
    normalized = torch.cat((center, extent), dim=1)
    normalized /= normalized.new_tensor([640, 384, 640, 384])
    if not torch.isfinite(normalized).all() or torch.any(extent <= 0):
        raise ValueError('Invalid boxes')
    return {'boxes': normalized, 'labels': labels,
            'orig_size': torch.tensor([640, 384], device=device)}
