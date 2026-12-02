"""Reusable ViT-Small/16 encoder for event representations.

The encoder is deliberately independent from reconstruction and downstream
heads. It exposes patch-token features and spatial feature maps so the same
weights can be promoted to an event teacher after pretraining.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from torch import nn


def _checkpoint_state(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("encoder", "event_encoder", "state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
    return checkpoint


def _strip_prefixes(key: str) -> str:
    prefixes = (
        "module.",
        "event_encoder.",
        "encoder.",
        "backbone.",
    )
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key


class ViTSmallEventEncoder(nn.Module):
    """ViT-Small/16 accepting a single-channel event representation."""

    model_name = "vit_small_patch16_224"
    embed_dim = 384
    patch_size = 16

    def __init__(
        self,
        *,
        image_size: int = 224,
        in_channels: int = 1,
        timm_pretrained: bool = False,
        checkpoint: str | Path | None = None,
        out_indices: Iterable[int] = (2, 5, 8, 11),
    ):
        super().__init__()
        if image_size % self.patch_size:
            raise ValueError(f"image_size must be divisible by {self.patch_size}, got {image_size}")
        if in_channels <= 0:
            raise ValueError("in_channels must be positive")
        try:
            import timm
        except ImportError as exc:  # pragma: no cover - supplied by the project image
            raise RuntimeError("timm is required for the ViT-Small event encoder") from exc

        # Build with three channels so timm's official ImageNet checkpoint can
        # be loaded, then adapt the patch projection to the event channels.
        self.backbone = timm.create_model(
            self.model_name,
            pretrained=timm_pretrained,
            img_size=image_size,
            in_chans=3,
            num_classes=0,
            global_pool="",
        )
        self.image_size = image_size
        self.in_channels = in_channels
        self.out_indices = tuple(int(index) for index in out_indices)
        self._adapt_input_channels(in_channels)
        if checkpoint:
            self.load_encoder_checkpoint(checkpoint)

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def output_dim(self) -> int:
        return int(getattr(self.backbone, "embed_dim", self.embed_dim))

    def _adapt_input_channels(self, in_channels: int) -> None:
        projection = self.backbone.patch_embed.proj
        if projection.in_channels == in_channels:
            return
        adapted = nn.Conv2d(
            in_channels,
            projection.out_channels,
            kernel_size=projection.kernel_size,
            stride=projection.stride,
            padding=projection.padding,
            dilation=projection.dilation,
            groups=projection.groups,
            bias=projection.bias is not None,
        )
        with torch.no_grad():
            if in_channels == 1:
                adapted.weight.copy_(projection.weight.mean(dim=1, keepdim=True))
            elif in_channels < projection.in_channels:
                adapted.weight.copy_(projection.weight[:, :in_channels])
            else:
                repeats = (in_channels + projection.in_channels - 1) // projection.in_channels
                weight = projection.weight.repeat(1, repeats, 1, 1)[:, :in_channels]
                adapted.weight.copy_(weight / repeats)
            if projection.bias is not None:
                adapted.bias.copy_(projection.bias)
        self.backbone.patch_embed.proj = adapted

    def load_encoder_checkpoint(self, checkpoint: str | Path) -> None:
        payload = torch.load(checkpoint, map_location="cpu")
        state = _checkpoint_state(payload)
        if not isinstance(state, dict):
            raise ValueError(f"event encoder checkpoint must contain a state dict: {checkpoint}")
        cleaned = {_strip_prefixes(key): value for key, value in state.items()}
        missing, unexpected = self.backbone.load_state_dict(cleaned, strict=False)
        if missing:
            print(f"Event encoder checkpoint missing {len(missing)} keys")
        if unexpected:
            print(f"Event encoder checkpoint has {len(unexpected)} unused keys")

    def _strip_prefix_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        expected = self.grid_size * self.grid_size
        if tokens.shape[1] == expected + 1:
            return tokens[:, 1:]
        if tokens.shape[1] == expected:
            return tokens
        if tokens.shape[1] > expected:
            return tokens[:, -expected:]
        raise ValueError(
            f"ViT returned {tokens.shape[1]} tokens, expected {expected} patch tokens "
            f"for image_size={self.image_size}"
        )

    def patch_tokens(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return intermediate patch tokens as ``[B, N, C]`` tensors."""

        if images.ndim != 4 or images.shape[1] != self.in_channels:
            raise ValueError(
                f"event encoder expects [B,{self.in_channels},H,W], got {tuple(images.shape)}"
            )
        try:
            outputs = self.backbone.get_intermediate_layers(images, n=self.out_indices)
        except (AttributeError, TypeError):
            # Older timm versions accept only an integer and return the last N
            # layers. The fallback still provides multiscale depth features.
            outputs = self.backbone.get_intermediate_layers(images, n=len(self.out_indices))
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        normalized = []
        for output in outputs:
            if isinstance(output, (tuple, list)):
                output = output[0]
            normalized.append(self._strip_prefix_tokens(output))
        if not normalized:
            raise RuntimeError("ViT did not return intermediate features")
        return tuple(normalized)

    def feature_maps(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return intermediate features as ``[B,C,Hpatch,Wpatch]`` maps."""

        maps = []
        for tokens in self.patch_tokens(images):
            maps.append(tokens.transpose(1, 2).reshape(
                tokens.shape[0], tokens.shape[2], self.grid_size, self.grid_size
            ))
        return tuple(maps)

    def forward_features(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.feature_maps(images)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.feature_maps(images)[-1]


class EventTeacher(nn.Module):
    """Standalone event-only teacher exported after student pretraining."""

    def __init__(self, encoder: ViTSmallEventEncoder, *, frozen: bool = True):
        super().__init__()
        self.encoder = encoder
        self.frozen = False
        self.set_frozen(frozen)

    def set_frozen(self, frozen: bool = True) -> None:
        self.frozen = frozen
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(not frozen)
        if frozen:
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def feature_maps(self, events: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.encoder.feature_maps(events)

    def patch_tokens(self, events: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.encoder.patch_tokens(events)

    def forward(self, events: torch.Tensor) -> torch.Tensor:
        return self.encoder(events)


def save_event_teacher(path: str | Path, encoder: ViTSmallEventEncoder, **metadata) -> None:
    """Save only the reusable event encoder, never the RGB teacher/decoder."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "encoder": encoder.state_dict(),
        "config": {
            "image_size": encoder.image_size,
            "in_channels": encoder.in_channels,
            "out_indices": encoder.out_indices,
            "model_name": encoder.model_name,
            **metadata,
        },
    }, path)


def load_event_teacher(
    path: str | Path,
    *,
    image_size: int | None = None,
    in_channels: int | None = None,
    frozen: bool = True,
    map_location: str | torch.device = "cpu",
) -> EventTeacher:
    payload = torch.load(path, map_location=map_location)
    config = payload.get("config", {}) if isinstance(payload, dict) else {}
    encoder = ViTSmallEventEncoder(
        image_size=image_size or int(config.get("image_size", 224)),
        in_channels=in_channels or int(config.get("in_channels", 1)),
        out_indices=config.get("out_indices", (2, 5, 8, 11)),
    )
    state = payload.get("encoder", payload) if isinstance(payload, dict) else payload
    encoder.load_state_dict(state, strict=True)
    return EventTeacher(encoder, frozen=frozen)
