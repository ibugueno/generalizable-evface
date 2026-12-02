"""Small interfaces for future FLL/FER students driven by an event teacher."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .event_encoder import EventTeacher


class EventTaskStudent(nn.Module):
    """Task head boundary that consumes event-teacher features only.

    The head is intentionally injected by the caller, so FLL and FER can use
    different architectures without coupling the event encoder to a task.
    """

    def __init__(self, event_teacher: EventTeacher, head: nn.Module, *, freeze_teacher: bool = True):
        super().__init__()
        self.event_teacher = event_teacher
        self.head = head
        self.event_teacher.set_frozen(freeze_teacher)

    def forward(self, events: torch.Tensor):
        features = self.event_teacher.feature_maps(events)
        return self.head(features)


class LandmarkHead(nn.Module):
    """Minimal spatial FLL head; training/evaluation remains task-specific."""

    def __init__(self, in_channels: int, num_landmarks: int = 478):
        super().__init__()
        self.heatmaps = nn.Conv2d(in_channels, num_landmarks, 1)

    def forward(self, features: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return self.heatmaps(features[-1])


class ExpressionHead(nn.Module):
    """Configurable FER classification head over pooled event features."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.0):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_channels),
            nn.Dropout(dropout),
            nn.Linear(in_channels, num_classes),
        )

    def forward(self, features: tuple[torch.Tensor, ...]) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(features[-1], 1).flatten(1)
        return self.classifier(pooled)


def feature_distillation_loss(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
) -> torch.Tensor:
    """Dimension-agnostic feature KD helper for future task students."""

    if student_features.ndim == 4:
        student_features = F.adaptive_avg_pool2d(student_features, 1).flatten(1)
    if teacher_features.ndim == 4:
        teacher_features = F.adaptive_avg_pool2d(teacher_features, 1).flatten(1)
    if student_features.shape[-1] != teacher_features.shape[-1]:
        raise ValueError("project task-student features before feature_distillation_loss")
    return F.mse_loss(
        F.normalize(student_features, dim=-1),
        F.normalize(teacher_features.detach(), dim=-1),
    )
