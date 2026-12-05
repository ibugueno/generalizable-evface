from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.nn import functional as F

from facial_analysis.enhanced_frame_conditioned import EnhancedResidualGrayscaleTeacherEventStudent


class _FakeTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 8, 3, stride=16, padding=1)

    def extract_features(self, images):
        return (self.projection(images),)


class _FakeEventEncoder(nn.Module):
    output_dim = 16
    in_channels = 3
    out_indices = (2, 5, 8, 11)

    def feature_maps(self, events):
        base = F.avg_pool2d(events.mean(dim=1, keepdim=True), kernel_size=16)
        base = base.repeat(1, self.output_dim, 1, 1)
        return (base, base, base, base)


def test_enhanced_model_preserves_initial_frame_at_initialization():
    model = EnhancedResidualGrayscaleTeacherEventStudent(
        _FakeTeacher(),
        _FakeEventEncoder(),
        image_size=224,
        decoder_channels=32,
        residual_scale=0.5,
    )
    model.eval()
    events = torch.rand(2, 3, 224, 224)
    initial = torch.rand(2, 1, 224, 224)

    output = model(events, initial)

    assert output["rgb_reconstruction"].shape == initial.shape
    assert output["residual"].shape == initial.shape
    assert output["update_gate"].shape == initial.shape
    assert len(output["event_features"]) == 4
    assert len(output["fused_event_features"]) == 4
    torch.testing.assert_close(output["rgb_reconstruction"], initial)
