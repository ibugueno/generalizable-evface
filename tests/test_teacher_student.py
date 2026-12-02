import tempfile
import unittest
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).parents[1]))


class TeacherStudentTests(unittest.TestCase):
    def test_joint_losses_update_event_encoder_and_freeze_rgb_teacher(self):
        from facial_analysis.event_encoder import ViTSmallEventEncoder
        from facial_analysis.model import TinyRGBTeacher
        from facial_analysis.teacher_student import RGBTeacherEventStudent

        event_encoder = ViTSmallEventEncoder(image_size=32, out_indices=(0, 1, 2, 3))
        teacher = TinyRGBTeacher()
        model = RGBTeacherEventStudent(
            teacher,
            event_encoder,
            image_size=32,
            decoder_channels=32,
        )
        model.train()
        events = torch.randn(2, 1, 32, 32)
        rgb = torch.rand(2, 3, 32, 32)
        output = model(events, rgb)
        losses = model.losses(output, rgb, reconstruction_weight=1.0, kd_weight=1.0)
        losses["total"].backward()

        encoder_gradient = sum(
            parameter.grad.abs().sum().item()
            for parameter in model.event_encoder.parameters()
            if parameter.grad is not None
        )
        self.assertGreater(encoder_gradient, 0.0)
        self.assertTrue(all(parameter.grad is None for parameter in model.rgb_teacher.parameters()))
        self.assertEqual(tuple(output["rgb_reconstruction"].shape), (2, 3, 32, 32))

    def test_event_teacher_round_trip_contains_encoder_only(self):
        from facial_analysis.event_encoder import (
            EventTeacher,
            ViTSmallEventEncoder,
            load_event_teacher,
            save_event_teacher,
        )

        encoder = ViTSmallEventEncoder(image_size=32, out_indices=(0, 1, 2, 3))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "event_teacher.pt"
            save_event_teacher(path, encoder, representation="acc")
            teacher = load_event_teacher(path)
            self.assertIsInstance(teacher, EventTeacher)
            self.assertTrue(teacher.frozen)
            result = teacher(torch.randn(1, 1, 32, 32))
            self.assertEqual(tuple(result.shape), (1, 384, 2, 2))

    def test_grayscale_target_is_repeated_for_teacher_and_decoded_as_one_channel(self):
        from facial_analysis.event_encoder import ViTSmallEventEncoder
        from facial_analysis.model import TinyRGBTeacher
        from facial_analysis.teacher_student import RGBTeacherEventStudent

        event_encoder = ViTSmallEventEncoder(image_size=32, out_indices=(0, 1, 2, 3))
        teacher = TinyRGBTeacher()
        model = RGBTeacherEventStudent(
            teacher,
            event_encoder,
            image_size=32,
            decoder_channels=32,
            output_channels=1,
        )
        model.train()
        events = torch.randn(2, 1, 32, 32)
        grayscale = torch.rand(2, 1, 32, 32)
        output = model(events, grayscale)
        losses = model.losses(output, grayscale, reconstruction_weight=1.0, kd_weight=1.0)
        losses["total"].backward()

        self.assertGreater(
            sum(
                parameter.grad.abs().sum().item()
                for parameter in model.event_encoder.parameters()
                if parameter.grad is not None
            ),
            0.0,
        )
        self.assertTrue(all(parameter.grad is None for parameter in model.rgb_teacher.parameters()))
        self.assertEqual(tuple(output["rgb_reconstruction"].shape), (2, 1, 32, 32))

    def test_frame_conditioned_model_fuses_initial_rgb_frame(self):
        from facial_analysis.event_encoder import ViTSmallEventEncoder
        from facial_analysis.frame_conditioned import FrameConditionedTeacherEventStudent
        from facial_analysis.model import TinyRGBTeacher

        event_encoder = ViTSmallEventEncoder(image_size=32, out_indices=(0, 1, 2, 3))
        teacher = TinyRGBTeacher()
        model = FrameConditionedTeacherEventStudent(
            teacher,
            event_encoder,
            image_size=32,
            decoder_channels=32,
            output_channels=3,
            initial_frame_channels=3,
        )
        model.train()
        events = torch.randn(2, 1, 32, 32)
        initial_rgb = torch.rand(2, 3, 32, 32)
        target_rgb = torch.rand(2, 3, 32, 32)
        output = model(events, initial_rgb, target_rgb)
        losses = model.losses(output, target_rgb, reconstruction_weight=1.0, kd_weight=1.0)
        losses["total"].backward()

        self.assertGreater(
            sum(
                parameter.grad.abs().sum().item()
                for parameter in model.initial_frame_encoder.parameters()
                if parameter.grad is not None
            ),
            0.0,
        )
        self.assertEqual(tuple(output["rgb_reconstruction"].shape), (2, 3, 32, 32))


if __name__ == "__main__":
    unittest.main()
