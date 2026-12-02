"""Frame-conditioned event-to-image teacher-student models."""

from __future__ import annotations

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


class InitialFrameEncoder(nn.Module):
    """Compact CNN that maps the fixed initial frame to the event grid."""

    def __init__(self, in_channels: int, output_channels: int, image_size: int):
        super().__init__()
        if in_channels not in (1, 3):
            raise ValueError(f"initial frame must have one or three channels, got {in_channels}")
        if image_size % 16:
            raise ValueError(f"image_size must be divisible by 16, got {image_size}")
        widths = (64, 128, 256, output_channels)
        layers = []
        previous = in_channels
        for width in widths:
            layers.extend([
                nn.Conv2d(previous, width, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(_groups(width), width),
                nn.GELU(),
            ])
            previous = width
        self.network = nn.Sequential(*layers)
        self.output_channels = output_channels
        self.grid_size = image_size // 16

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] not in (1, 3):
            raise ValueError(f"initial frame must be [B,1|3,H,W], got {tuple(image.shape)}")
        features = self.network(image)
        if features.shape[-2:] != (self.grid_size, self.grid_size):
            features = F.interpolate(
                features,
                size=(self.grid_size, self.grid_size),
                mode="bilinear",
                align_corners=False,
            )
        return features


class FrameConditionedTeacherEventStudent(RGBTeacherEventStudent):
    """Event student conditioned on a fixed visual frame from clip start."""

    def __init__(
        self,
        rgb_teacher: nn.Module,
        event_encoder: ViTSmallEventEncoder,
        *,
        image_size: int,
        decoder_channels: int = 128,
        projection_dim: int | None = None,
        perceptual_loss: bool = False,
        output_channels: int = 3,
        initial_frame_channels: int = 3,
    ):
        super().__init__(
            rgb_teacher,
            event_encoder,
            image_size=image_size,
            decoder_channels=decoder_channels,
            projection_dim=projection_dim,
            perceptual_loss=perceptual_loss,
            output_channels=output_channels,
        )
        self.initial_frame_channels = initial_frame_channels
        self.initial_frame_encoder = InitialFrameEncoder(
            initial_frame_channels,
            self.event_channels,
            image_size,
        )
        self.condition_fusions = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.event_channels * 2, self.event_channels, 1),
                nn.GroupNorm(_groups(self.event_channels), self.event_channels),
                nn.GELU(),
            )
            for _ in range(4)
        ])

    def forward(
        self,
        events: torch.Tensor,
        initial_frame: torch.Tensor,
        rgb: torch.Tensor | None = None,
        *,
        return_teacher_features: bool = False,
    ) -> dict[str, object]:
        if initial_frame.ndim != 4 or initial_frame.shape[1] != self.initial_frame_channels:
            raise ValueError(
                f"conditioned model expects initial frame [B,{self.initial_frame_channels},H,W], "
                f"got {tuple(initial_frame.shape)}"
            )
        event_features = self.event_encoder.feature_maps(events)
        condition = self.initial_frame_encoder(initial_frame)
        fused_features = []
        for index, event_feature in enumerate(event_features):
            condition_map = condition
            if condition_map.shape[-2:] != event_feature.shape[-2:]:
                condition_map = F.interpolate(
                    condition_map,
                    size=event_feature.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            fusion = self.condition_fusions[min(index, len(self.condition_fusions) - 1)]
            fused_features.append(fusion(torch.cat((event_feature, condition_map), dim=1)))
        output: dict[str, object] = {
            "event_features": tuple(fused_features),
            "rgb_reconstruction": self.decoder(tuple(fused_features)),
        }
        if rgb is not None and (return_teacher_features or self.training):
            output["teacher_features"] = self._teacher_features(rgb)
        return output

