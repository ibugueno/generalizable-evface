"""Adapter boundary for the official Faceptor implementation.

Faceptor's public repository is a training/testing framework rather than a
small pip package. Its model entry exposes a shared backbone, and the official
backbone returns a list of intermediate feature maps. This module keeps the
reconstruction project independent from Faceptor's experiment configuration:
the server provides a tiny factory that constructs the already-trained
Faceptor model or backbone, and this adapter extracts a spatial feature tensor.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import torch
from torch import nn


def import_object(spec: str):
    if ":" not in spec:
        raise ValueError(f"factory must use module:object syntax, got {spec!r}")
    module_name, object_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    return getattr(module, object_name)


def _call_factory(factory, checkpoint: str | None):
    if checkpoint:
        try:
            return factory(checkpoint)
        except TypeError:
            return factory(checkpoint_path=checkpoint)
    return factory()


def _extract_tensors(output: Any) -> list[torch.Tensor]:
    if isinstance(output, torch.Tensor):
        return [output]
    if isinstance(output, dict):
        tensors = []
        keys = ("backbone_output", "features", "feature", "embedding", "x")
        ordered = [output[key] for key in keys if key in output]
        ordered.extend(value for key, value in output.items() if key not in keys)
        for value in ordered:
            tensors.extend(_extract_tensors(value))
        return tensors
    if isinstance(output, (list, tuple)):
        tensors = []
        for value in output:
            tensors.extend(_extract_tensors(value))
        return tensors
    return []


def _extract_tensor(output: Any) -> torch.Tensor:
    tensors = _extract_tensors(output)
    if not tensors:
        raise TypeError(f"could not extract a tensor from Faceptor output type {type(output).__name__}")
    return tensors[-1]


def _to_spatial(features: torch.Tensor) -> torch.Tensor:
    if features.ndim == 4:
        return features
    if features.ndim == 3:
        # Accept [B, tokens, channels] and remove a CLS token when present.
        batch, tokens, channels = features.shape
        side = int(tokens**0.5)
        if side * side != tokens:
            if int((tokens - 1) ** 0.5) ** 2 == tokens - 1:
                features = features[:, 1:]
                tokens -= 1
                side = int(tokens**0.5)
            else:
                raise ValueError(f"Faceptor returned non-spatial token shape {tuple(features.shape)}")
        return features.transpose(1, 2).reshape(batch, channels, side, side)
    if features.ndim == 2:
        return features[:, :, None, None]
    raise ValueError(f"Faceptor feature tensor must be 2D, 3D or 4D, got {tuple(features.shape)}")


class FaceptorFeatureTeacher(nn.Module):
    """Frozen feature extractor around a user-supplied Faceptor factory."""

    def __init__(
        self,
        factory_spec: str,
        checkpoint: str | None = None,
        input_mean: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073),
        input_std: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711),
    ):
        super().__init__()
        factory = import_object(factory_spec)
        model = _call_factory(factory, checkpoint)
        if not isinstance(model, nn.Module):
            raise TypeError("Faceptor factory must return torch.nn.Module")
        self.model = model
        self.checkpoint = str(Path(checkpoint).resolve()) if checkpoint else None
        self.register_buffer("input_mean", torch.tensor(input_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor(input_std).view(1, 3, 1, 1), persistent=False)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.eval()

    def train(self, mode: bool = True):
        # A teacher remains in evaluation mode even when the reconstruction
        # model is switched to train mode.
        super().train(False)
        self.model.eval()
        return self

    def _raw_features(self, images: torch.Tensor) -> Any:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Faceptor expects RGB tensors [B,3,H,W], got {tuple(images.shape)}")
        # FacEvent samples are [0, 1]. Faceptor's dense prediction transform
        # uses the FaRL/CLIP channel statistics before calling the backbone.
        images = (images - self.input_mean.to(images)) / self.input_std.to(images)
        if hasattr(self.model, "backbone_module"):
            output = self.model.backbone_module(images)
        elif hasattr(self.model, "forward_features"):
            output = self.model.forward_features(images)
        else:
            output = self.model(images)
        return output

    def extract_features(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return all spatial Faceptor backbone features in layer order."""

        features = []
        for tensor in _extract_tensors(self._raw_features(images)):
            try:
                features.append(_to_spatial(tensor))
            except ValueError:
                continue
        if not features:
            raise TypeError("Faceptor output did not contain spatial feature tensors")
        return tuple(features)

    def forward_features(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.extract_features(images)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.extract_features(images)[-1]
