#!/usr/bin/env python3
"""Train Tencode plus initial-grayscale-frame to grayscale reconstruction."""

from train_frame_conditioned_teacher_student import main


if __name__ == "__main__":
    main(default_frame_mode="grayscale", default_target_mode="grayscale")
