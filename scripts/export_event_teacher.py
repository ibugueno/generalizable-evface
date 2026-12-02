#!/usr/bin/env python3
"""Export the ViT-Small event encoder from a joint pretraining checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from facial_analysis.event_encoder import ViTSmallEventEncoder, save_event_teacher


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--representation", default="acc")
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu")
    state = payload.get("model", payload)
    encoder_state = {
        key.removeprefix("event_encoder."): value
        for key, value in state.items()
        if key.startswith("event_encoder.")
    }
    if not encoder_state:
        raise SystemExit("checkpoint does not contain event_encoder weights")
    encoder = ViTSmallEventEncoder(image_size=args.image_size)
    encoder.load_state_dict(encoder_state, strict=True)
    save_event_teacher(args.output, encoder, representation=args.representation)
    print(f"saved event teacher to {args.output}")


if __name__ == "__main__":
    main()
