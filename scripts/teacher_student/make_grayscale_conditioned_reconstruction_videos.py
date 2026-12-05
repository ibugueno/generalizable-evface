#!/usr/bin/env python3
"""Export Tencode plus initial-grayscale-frame comparisons."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.teacher_student.make_frame_conditioned_reconstruction_videos import main


if __name__ == "__main__":
    main(default_frame_mode="grayscale", default_target_mode="grayscale")
