"""RGB-teacher/event-student pretraining model and losses."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .dpt_decoder import DPTStyleRGBDecoder
from .event_encoder import ViTSmallEventEncoder
from .image_metrics import gradient_l1, ssim


def _feature_maps(teacher: nn.Module, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if hasattr(teacher, "extract_features"):
        features = teacher.extract_features(images)
    elif hasattr(teacher, "forward_features"):
        features = teacher.forward_features(images)
    else:
        features = teacher(images)
    if isinstance(features, torch.Tensor):
        features = (features,)
    return tuple(features)


def _feature_channels(teacher: nn.Module, image_size: int) -> int:
    try:
        device = next(teacher.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    with torch.no_grad():
        features = _feature_maps(teacher, torch.zeros(1, 3, image_size, image_size, device=device))
    if not features or features[-1].ndim != 4:
        raise ValueError("RGB teacher must expose at least one spatial feature map")
    return int(features[-1].shape[1])


class RGBTeacherEventStudent(nn.Module):
    """Frozen RGB teacher, trainable event ViT and DPT image decoder.

    ``output_channels`` is three for RGB reconstruction and one for the
    grayscale variant.  A one-channel teacher target is repeated to three
    channels before it reaches Faceptor, whose pretrained interface expects
    RGB tensors.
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
        output_channels: int = 3,
    ):
        super().__init__()
        if output_channels <= 0:
            raise ValueError("output_channels must be positive")
        self.rgb_teacher = rgb_teacher
        self.event_encoder = event_encoder
        self.image_size = image_size
        self.teacher_channels = _feature_channels(rgb_teacher, image_size)
        self.event_channels = event_encoder.output_dim
        self.output_channels = output_channels
        self.projection_dim = projection_dim or self.teacher_channels
        self.feature_projection = nn.Sequential(
            nn.Linear(self.event_channels, self.projection_dim),
            nn.LayerNorm(self.projection_dim),
        )
        self.decoder = DPTStyleRGBDecoder(
            self.event_channels,
            image_size,
            decoder_channels=decoder_channels,
            output_channels=output_channels,
        )
        self.perceptual_loss_enabled = perceptual_loss
        for parameter in self.rgb_teacher.parameters():
            parameter.requires_grad_(False)
        self.rgb_teacher.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.rgb_teacher.eval()
        return self

    @staticmethod
    def _teacher_input(image: torch.Tensor) -> torch.Tensor:
        """Adapt RGB or grayscale targets to Faceptor's three-channel input."""

        if image.ndim != 4:
            raise ValueError(f"teacher input must be [B,C,H,W], got {tuple(image.shape)}")
        if image.shape[1] == 3:
            return image
        if image.shape[1] == 1:
            return image.repeat(1, 3, 1, 1)
        raise ValueError(f"teacher input must have one or three channels, got {image.shape[1]}")

    def _teacher_features(self, rgb: torch.Tensor, *, no_grad: bool = True) -> tuple[torch.Tensor, ...]:
        rgb = self._teacher_input(rgb)
        if no_grad:
            with torch.no_grad():
                return _feature_maps(self.rgb_teacher, rgb)
        return _feature_maps(self.rgb_teacher, rgb)

    @staticmethod
    def _global_feature(features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 4:
            return F.adaptive_avg_pool2d(features, 1).flatten(1)
        if features.ndim == 3:
            return features.mean(dim=1)
        if features.ndim == 2:
            return features
        raise ValueError(f"unsupported feature shape {tuple(features.shape)}")

    def forward(
        self,
        events: torch.Tensor,
        rgb: torch.Tensor | None = None,
        *,
        return_teacher_features: bool = False,
    ) -> dict[str, Any]:
        event_features = self.event_encoder.feature_maps(events)
        output: dict[str, Any] = {
            "event_features": event_features,
            "rgb_reconstruction": self.decoder(event_features),
        }
        if rgb is not None and (return_teacher_features or self.training):
            output["teacher_features"] = self._teacher_features(rgb)
        return output

    def losses(
        self,
        output: dict[str, Any],
        rgb_target: torch.Tensor,
        *,
        reconstruction_weight: float = 1.0,
        kd_weight: float = 1.0,
        perceptual_weight: float = 0.0,
        ssim_weight: float = 0.0,
        gradient_weight: float = 0.0,
        use_reconstruction: bool = True,
        use_kd: bool = True,
    ) -> dict[str, torch.Tensor]:
        if not use_reconstruction and not use_kd and perceptual_weight <= 0 and ssim_weight <= 0 and gradient_weight <= 0:
            raise ValueError("at least one reconstruction, SSIM, gradient, KD or perceptual loss must be enabled")
        zero = rgb_target.new_zeros(())
        reconstruction = F.l1_loss(output["rgb_reconstruction"], rgb_target) if use_reconstruction else zero
        structural_similarity = 1.0 - ssim(output["rgb_reconstruction"], rgb_target) if ssim_weight > 0 else zero
        gradient = gradient_l1(output["rgb_reconstruction"], rgb_target) if gradient_weight > 0 else zero

        kd = zero
        if use_kd:
            teacher_features = output.get("teacher_features")
            if teacher_features is None:
                raise ValueError("KD loss requires teacher_features; pass RGB inputs to forward")
            event_embedding = self._global_feature(output["event_features"][-1])
            teacher_embedding = self._global_feature(teacher_features[-1]).detach()
            projected = self.feature_projection(event_embedding)
            if projected.shape[1] != teacher_embedding.shape[1]:
                raise ValueError(
                    "feature_projection output and teacher embedding differ: "
                    f"{projected.shape[1]} versus {teacher_embedding.shape[1]}"
                )
            kd = F.mse_loss(F.normalize(projected, dim=1), F.normalize(teacher_embedding, dim=1))

        perceptual = zero
        if perceptual_weight > 0:
            predicted_features = self._teacher_features(output["rgb_reconstruction"], no_grad=False)
            with torch.no_grad():
                target_features = self._teacher_features(rgb_target)
            perceptual_terms = []
            for predicted, target in zip(predicted_features, target_features):
                predicted = F.normalize(self._global_feature(predicted), dim=1)
                target = F.normalize(self._global_feature(target), dim=1)
                perceptual_terms.append(F.l1_loss(predicted, target))
            perceptual = torch.stack(perceptual_terms).mean()

        total = (
            reconstruction_weight * reconstruction
            + kd_weight * kd
            + perceptual_weight * perceptual
            + ssim_weight * structural_similarity
            + gradient_weight * gradient
        )
        return {
            "total": total,
            "reconstruction": reconstruction,
            "ssim_loss": structural_similarity,
            "gradient_loss": gradient,
            "kd": kd,
            "perceptual": perceptual,
        }

    def event_teacher_state(self) -> dict[str, Any]:
        """Return metadata and weights needed without RGB teacher/decoder."""

        return {
            "encoder": self.event_encoder.state_dict(),
            "config": {
                "image_size": self.event_encoder.image_size,
                "in_channels": self.event_encoder.in_channels,
                "out_indices": self.event_encoder.out_indices,
                "model_name": self.event_encoder.model_name,
            },
        }
