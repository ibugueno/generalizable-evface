#!/usr/bin/env python3
"""Train Tencode plus initial-RGB-frame to RGB reconstruction."""

from train_frame_conditioned_teacher_student import main


if __name__ == "__main__":
    main(default_frame_mode="rgb", default_target_mode="rgb")
