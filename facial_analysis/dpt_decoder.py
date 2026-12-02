"""Small DPT-style multiscale decoder for event-to-RGB reconstruction."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _groups(channels: int) -> int:
    groups = min(16, channels)
    while groups > 1 and channels % groups:
        groups -= 1
    return groups


class ResidualFusionBlock(nn.Module):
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

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.gelu(features + self.second(self.first(features)))


class DPTStyleRGBDecoder(nn.Module):
    """Fuse transformer depths at different resolutions and predict an image.

    ViT patch maps are spatially equal, so the reassemble layers deliberately
    assign them to a DPT-like pyramid (4x, 2x, 1x and 0.5x patch resolution)
    before top-down fusion. This keeps the decoder independent from the
    encoder's internal block implementation while using all selected depths.
    """

    def __init__(
        self,
        in_channels: int,
        output_size: int,
        *,
        decoder_channels: int = 128,
        output_channels: int = 3,
        scales: tuple[float, ...] = (4.0, 2.0, 1.0, 0.5),
    ):
        super().__init__()
        if not scales:
            raise ValueError("DPT decoder requires at least one scale")
        if output_channels <= 0:
            raise ValueError("output_channels must be positive")
        self.output_size = output_size
        self.output_channels = output_channels
        self.scales = scales
        self.reassemble = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, decoder_channels, 1),
                nn.GroupNorm(_groups(decoder_channels), decoder_channels),
                nn.GELU(),
            )
            for _ in scales
        ])
        self.fusion = nn.ModuleList([
            ResidualFusionBlock(decoder_channels) for _ in scales
        ])
        hidden = decoder_channels // 2
        self.head = nn.Sequential(
            nn.Conv2d(decoder_channels, hidden, 3, padding=1),
            nn.GroupNorm(_groups(hidden), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GroupNorm(_groups(hidden), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, output_channels, 1),
        )

    @staticmethod
    def _resize(features: torch.Tensor, scale: float) -> torch.Tensor:
        if scale == 1.0:
            return features
        height = max(1, round(features.shape[-2] * scale))
        width = max(1, round(features.shape[-1] * scale))
        return F.interpolate(features, size=(height, width), mode="bilinear", align_corners=False)

    def forward(self, feature_maps: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> torch.Tensor:
        if len(feature_maps) == 0:
            raise ValueError("DPT decoder received no feature maps")
        # If an encoder exposes fewer depths, use the deepest decoder blocks
        # while keeping the same top-down fusion semantics.
        maps = list(feature_maps)[-len(self.scales):]
        projections = []
        offset = len(self.scales) - len(maps)
        stage_ids = []
        for index, features in enumerate(maps):
            stage = offset + index
            stage_ids.append(stage)
            projections.append(self._resize(self.reassemble[stage](features), self.scales[stage]))

        fused = self.fusion[stage_ids[-1]](projections[-1])
        for index in range(len(projections) - 2, -1, -1):
            fused = F.interpolate(fused, size=projections[index].shape[-2:], mode="bilinear", align_corners=False)
            fused = self.fusion[stage_ids[index]](fused + projections[index])
        # Apply the final refinement at output resolution.  The previous
        # version predicted RGB at the 56x56 pyramid level and only then
        # interpolated it to 224x224, which encouraged overly smooth faces.
        fused = F.interpolate(
            fused,
            size=(self.output_size, self.output_size),
            mode="bilinear",
            align_corners=False,
        )
        output = self.head(fused)
        return torch.sigmoid(F.interpolate(
            output,
            size=(self.output_size, self.output_size),
            mode="bilinear",
            align_corners=False,
        ))
