"""Enhanced initial-frame-conditioned grayscale reconstruction.

This experiment keeps the initial grayscale frame as an explicit image-space
anchor.  Tencode features and a multiscale initial-frame pyramid are fused with
learned gates, and the decoder predicts a bounded residual update instead of
generating the complete image from coarse event features.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .event_encoder import ViTSmallEventEncoder
from .teacher_student import RGBTeacherEventStudent


def _groups(channels: int) -> int:
    groups = min(16, channels)
    while groups > 1 and channels % groups:
        groups -= 1
    return groups


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, stride: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class MultiscaleInitialFrameEncoder(nn.Module):
    """Encode the initial frame at 1/2, 1/4, 1/8 and 1/16 resolution."""

    widths = (64, 128, 256, 384)

    def __init__(self, in_channels: int, image_size: int):
        super().__init__()
        if in_channels != 1:
            raise ValueError(f"enhanced grayscale conditioning expects one channel, got {in_channels}")
        if image_size % 16:
            raise ValueError(f"image_size must be divisible by 16, got {image_size}")
        stages = []
        previous = in_channels
        for width in self.widths:
            stages.append(_ConvBlock(previous, width, stride=2))
            previous = width
        self.stages = nn.ModuleList(stages)
        self.image_size = image_size

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError(f"initial frame must be [B,1,H,W], got {tuple(image.shape)}")
        features = []
        value = image
        for stage in self.stages:
            value = stage(value)
            features.append(value)
        return tuple(features)


class GatedEventFrameFusion(nn.Module):
    """Fuse event and initial-frame features with a learned spatial gate."""

    def __init__(self, event_channels: int, condition_channels: int):
        super().__init__()
        self.event_projection = nn.Conv2d(event_channels, event_channels, 1)
        self.condition_projection = nn.Conv2d(condition_channels, event_channels, 1)
        self.gate = nn.Sequential(
            nn.Conv2d(event_channels * 2, event_channels, 1),
            nn.GroupNorm(_groups(event_channels), event_channels),
            nn.GELU(),
            nn.Conv2d(event_channels, event_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, event_features: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        event_features = self.event_projection(event_features)
        condition = self.condition_projection(condition)
        gate = self.gate(torch.cat((event_features, condition), dim=1))
        return event_features + gate * condition


class _ResidualRefinementBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(_groups(channels), channels),
            nn.GELU(),
        )
        self.second = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(_groups(channels), channels),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return F.gelu(value + self.second(self.first(value)))


class ResidualUpdateDecoder(nn.Module):
    """Decode fused event features into a gated residual update."""

    def __init__(
        self,
        event_channels: int,
        initial_widths: Sequence[int],
        image_size: int,
        *,
        decoder_channels: int = 128,
        residual_scale: float = 0.5,
    ):
        super().__init__()
        if len(initial_widths) != 4:
            raise ValueError("the residual decoder expects four initial-frame scales")
        if residual_scale <= 0:
            raise ValueError("residual_scale must be positive")
        self.image_size = image_size
        self.residual_scale = float(residual_scale)
        self.context_projection = nn.Sequential(
            nn.Conv2d(event_channels, decoder_channels, 1),
            nn.GroupNorm(_groups(decoder_channels), decoder_channels),
            nn.GELU(),
        )
        self.initial_projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(width, decoder_channels, 1),
                nn.GroupNorm(_groups(decoder_channels), decoder_channels),
                nn.GELU(),
            )
            for width in initial_widths
        ])
        self.refinement = nn.ModuleList([
            _ResidualRefinementBlock(decoder_channels) for _ in range(4)
        ])
        # Keep the prediction head at the 1/2-resolution skip. Expanding the
        # full decoder tensor to 224x224 before the head is unnecessarily
        # expensive for large batches; only the one-channel update maps need
        # to reach the final image resolution.
        high_resolution_channels = max(32, decoder_channels // 4)
        direct_channels = max(8, decoder_channels // 8)
        self.high_resolution_projection = nn.Sequential(
            nn.Conv2d(decoder_channels, high_resolution_channels, 3, padding=1),
            nn.GroupNorm(_groups(high_resolution_channels), high_resolution_channels),
            nn.GELU(),
        )
        self.direct_initial_projection = nn.Sequential(
            nn.Conv2d(1, direct_channels, 3, padding=1),
            nn.GroupNorm(_groups(direct_channels), direct_channels),
            nn.GELU(),
        )
        head_channels = high_resolution_channels + direct_channels
        hidden = max(32, head_channels // 2)
        self.head_body = nn.Sequential(
            nn.Conv2d(head_channels, hidden, 3, padding=1),
            nn.GroupNorm(_groups(hidden), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GroupNorm(_groups(hidden), hidden),
            nn.GELU(),
        )
        self.residual_head = nn.Conv2d(hidden, 1, 1)
        self.gate_head = nn.Conv2d(hidden, 1, 1)
        # Start from the useful identity prediction: output ~= initial frame.
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

    def forward(
        self,
        fused_features: Sequence[torch.Tensor],
        initial_features: Sequence[torch.Tensor],
        initial_frame: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(fused_features) == 0:
            raise ValueError("residual decoder received no fused event features")
        if len(initial_features) != 4:
            raise ValueError("residual decoder received an invalid initial-frame pyramid")

        context = torch.stack(tuple(fused_features), dim=0).mean(dim=0)
        value = self.context_projection(context)
        value = value + self.initial_projections[3](initial_features[3])
        value = self.refinement[0](value)

        for block_index, feature_index in enumerate((2, 1, 0), start=1):
            skip = initial_features[feature_index]
            value = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            value = self.refinement[block_index](value + self.initial_projections[feature_index](skip))

        value = self.high_resolution_projection(value)
        initial_half = F.interpolate(initial_frame, size=value.shape[-2:], mode="bilinear", align_corners=False)
        direct_initial = self.direct_initial_projection(initial_half)
        value = self.head_body(torch.cat((value, direct_initial), dim=1))
        residual = self.residual_scale * torch.tanh(self.residual_head(value))
        update_gate = torch.sigmoid(self.gate_head(value))
        residual = F.interpolate(residual, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        update_gate = F.interpolate(update_gate, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        reconstruction = (initial_frame + update_gate * residual).clamp(0.0, 1.0)
        return reconstruction, residual, update_gate


class EnhancedResidualGrayscaleTeacherEventStudent(RGBTeacherEventStudent):
    """Faceptor-supervised Tencode + initial-gray residual reconstructor."""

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
        self.initial_frame_channels = 1
        self.initial_frame_encoder = MultiscaleInitialFrameEncoder(1, image_size)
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

    def forward(
        self,
        events: torch.Tensor,
        initial_frame: torch.Tensor,
        rgb: torch.Tensor | None = None,
        *,
        return_teacher_features: bool = False,
    ) -> dict[str, object]:
        if initial_frame.ndim != 4 or initial_frame.shape[1] != 1:
            raise ValueError(f"enhanced model expects initial frame [B,1,H,W], got {tuple(initial_frame.shape)}")
        raw_event_features = self.event_encoder.feature_maps(events)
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
            # Keep KD on raw event features so the initial image cannot satisfy
            # the event-teacher objective by itself.
            "event_features": raw_event_features,
            "fused_event_features": fused_features,
            "rgb_reconstruction": reconstruction,
            "residual": residual,
            "update_gate": update_gate,
        }
        if rgb is not None and (return_teacher_features or self.training):
            output["teacher_features"] = self._teacher_features(rgb)
        return output
