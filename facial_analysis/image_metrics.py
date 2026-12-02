"""Differentiable image-quality metrics for the RGB reconstruction loop."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _validate_pair(prediction: torch.Tensor, target: torch.Tensor) -> None:
    if prediction.ndim != 4 or target.ndim != 4:
        raise ValueError("image metrics expect [B,C,H,W] tensors")
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target shapes differ: {tuple(prediction.shape)} versus {tuple(target.shape)}"
        )


def ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    window_size: int = 11,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Return mean structural similarity for images in ``[0, data_range]``.

    This is the standard uniform-window SSIM formulation.  It is kept in
    PyTorch so it can be used both as a training loss and as a metric without
    copying images to NumPy.
    """

    _validate_pair(prediction, target)
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd number")
    # A small smoke-test image can be smaller than the usual 11x11 window.
    window_size = min(window_size, prediction.shape[-2], prediction.shape[-1])
    if window_size % 2 == 0:
        window_size -= 1
    window_size = max(window_size, 1)
    padding = window_size // 2
    channels = prediction.shape[1]
    kernel = (window_size, window_size)
    kwargs = {"kernel_size": kernel, "stride": 1, "padding": padding}
    mean_prediction = F.avg_pool2d(prediction, **kwargs)
    mean_target = F.avg_pool2d(target, **kwargs)
    variance_prediction = F.avg_pool2d(prediction * prediction, **kwargs) - mean_prediction * mean_prediction
    variance_target = F.avg_pool2d(target * target, **kwargs) - mean_target * mean_target
    covariance = F.avg_pool2d(prediction * target, **kwargs) - mean_prediction * mean_target
    constant_1 = (0.01 * data_range) ** 2
    constant_2 = (0.03 * data_range) ** 2
    numerator = (2.0 * mean_prediction * mean_target + constant_1) * (2.0 * covariance + constant_2)
    denominator = (
        mean_prediction * mean_prediction + mean_target * mean_target + constant_1
    ) * (variance_prediction + variance_target + constant_2)
    score = numerator / denominator.clamp_min(torch.finfo(prediction.dtype).eps)
    # ``channels`` is deliberately unused in the formula but keeping this
    # reduction explicit makes the per-image/per-channel semantics clear.
    del channels
    return score.mean()


def psnr(prediction: torch.Tensor, target: torch.Tensor, *, data_range: float = 1.0) -> torch.Tensor:
    """Return mean peak signal-to-noise ratio in decibels."""

    _validate_pair(prediction, target)
    mse = F.mse_loss(prediction, target)
    return 10.0 * torch.log10((data_range * data_range) / mse.clamp_min(torch.finfo(prediction.dtype).eps))


def gradient_l1(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match horizontal and vertical image gradients with an L1 penalty."""

    _validate_pair(prediction, target)
    prediction_x = prediction[..., :, 1:] - prediction[..., :, :-1]
    target_x = target[..., :, 1:] - target[..., :, :-1]
    prediction_y = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_y = target[..., 1:, :] - target[..., :-1, :]
    return 0.5 * (F.l1_loss(prediction_x, target_x) + F.l1_loss(prediction_y, target_y))


class SSIMLoss(nn.Module):
    """Loss wrapper minimizing ``1 - SSIM``."""

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - ssim(prediction, target)


__all__ = ["SSIMLoss", "gradient_l1", "psnr", "ssim"]
