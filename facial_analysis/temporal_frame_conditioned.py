"""Temporal mono reconstruction from Tencode and one initial gray frame."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .enhanced_frame_conditioned import (
    GatedEventFrameFusion,
    MultiscaleInitialFrameEncoder,
    ResidualUpdateDecoder,
    _groups,
)
from .event_encoder import ViTSmallEventEncoder
from .teacher_student import RGBTeacherEventStudent


class CausalTemporalFeatureAggregator(nn.Module):
    """Aggregate event features over time without looking into the future."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd number")
        self.kernel_size = kernel_size
        self.depthwise = nn.Conv3d(
            channels,
            channels,
            kernel_size=(kernel_size, 1, 1),
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Conv3d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(_groups(channels), channels)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 5:
            raise ValueError(f"temporal features must be [B,C,T,H,W], got {tuple(sequence.shape)}")
        # Explicit left padding makes the convolution causal.  The final
        # output corresponds to the current event window, while earlier
        # windows provide motion/context information.
        padded = F.pad(sequence, (0, 0, 0, 0, self.kernel_size - 1, 0))
        value = self.depthwise(padded)
        value = F.gelu(self.pointwise(value))
        value = self.norm(value)
        current = value[:, :, -1]
        return current + sequence[:, :, -1]


class TemporalEnhancedResidualGrayscaleTeacherEventStudent(RGBTeacherEventStudent):
    """Faceptor-supervised causal Tencode + initial-gray reconstructor.

    The initial grayscale image is the only frame supplied to the model.  The
    other temporal information comes exclusively from a stack of Tencode
    slices.  The decoder warps/refines the anchor implicitly through a learned
    residual and confidence gate rather than regenerating the whole image from
    scratch.
    """

    def __init__(
        self,
        rgb_teacher: nn.Module,
        event_encoder: ViTSmallEventEncoder,
        *,
        image_size: int,
        decoder_channels: int = 128,
        projection_dim: int | None = None,
        perceptual_loss: bool = False,
        residual_scale: float = 0.5,
        temporal_kernel_size: int = 3,
    ):
        super().__init__(
            rgb_teacher,
            event_encoder,
            image_size=image_size,
            decoder_channels=decoder_channels,
            projection_dim=projection_dim,
            perceptual_loss=perceptual_loss,
            output_channels=1,
        )
        self.initial_frame_encoder = MultiscaleInitialFrameEncoder(1, image_size)
        self.temporal_aggregators = nn.ModuleList([
            CausalTemporalFeatureAggregator(self.event_channels, temporal_kernel_size)
            for _ in event_encoder.out_indices
        ])
        self.condition_fusions = nn.ModuleList([
            GatedEventFrameFusion(self.event_channels, self.initial_frame_encoder.widths[-1])
            for _ in event_encoder.out_indices
        ])
        self.decoder = ResidualUpdateDecoder(
            self.event_channels,
            self.initial_frame_encoder.widths,
            image_size,
            decoder_channels=decoder_channels,
            residual_scale=residual_scale,
        )
        self.temporal_kernel_size = temporal_kernel_size

    def forward(
        self,
        events: torch.Tensor,
        initial_frame: torch.Tensor,
        rgb: torch.Tensor | None = None,
        *,
        return_teacher_features: bool = False,
    ) -> dict[str, object]:
        if events.ndim != 5:
            raise ValueError(f"temporal model expects events [B,T,C,H,W], got {tuple(events.shape)}")
        if initial_frame.ndim != 4 or initial_frame.shape[1] != 1:
            raise ValueError(f"temporal model expects initial frame [B,1,H,W], got {tuple(initial_frame.shape)}")
        if events.shape[0] != initial_frame.shape[0]:
            raise ValueError("event and initial-frame batches must have the same size")
        batch_size, time_steps, channels, height, width = events.shape
        if time_steps <= 0:
            raise ValueError("temporal event input must contain at least one slice")

        flattened = events.reshape(batch_size * time_steps, channels, height, width)
        flattened_features = self.event_encoder.feature_maps(flattened)
        raw_event_features = tuple(
            self.temporal_aggregators[index](feature.reshape(
                batch_size,
                time_steps,
                feature.shape[1],
                feature.shape[2],
                feature.shape[3],
            ).permute(0, 2, 1, 3, 4))
            for index, feature in enumerate(flattened_features)
        )
        initial_features = self.initial_frame_encoder(initial_frame)
        condition = initial_features[-1]
        fused_features = tuple(
            fusion(event_features, condition)
            for fusion, event_features in zip(self.condition_fusions, raw_event_features)
        )
        reconstruction, residual, update_gate = self.decoder(
            fused_features,
            initial_features,
            initial_frame,
        )
        output: dict[str, object] = {
            "event_features": raw_event_features,
            "temporal_event_features": raw_event_features,
            "fused_event_features": fused_features,
            "rgb_reconstruction": reconstruction,
            "residual": residual,
            "update_gate": update_gate,
        }
        if rgb is not None and (return_teacher_features or self.training):
            output["teacher_features"] = self._teacher_features(rgb)
        return output
