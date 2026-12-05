#!/usr/bin/env python3
"""Train Tencode plus initial-grayscale-frame to grayscale reconstruction."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.teacher_student.train_frame_conditioned_teacher_student import main


if __name__ == "__main__":
    main(default_frame_mode="grayscale", default_target_mode="grayscale")
