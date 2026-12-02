#!/usr/bin/env python3
"""Create per-clip event | reconstruction | RGB-target comparison videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from facial_analysis.dataset import FacEventReconstructionDataset
from facial_analysis.event_encoder import ViTSmallEventEncoder
from facial_analysis.model import build_rgb_teacher
from facial_analysis.teacher_student import RGBTeacherEventStudent


def _as_image(value: torch.Tensor) -> np.ndarray:
    value = value.detach().float().clamp(0.0, 1.0)
    return (value.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def _label(image: np.ndarray, text: str) -> np.ndarray:
    bar = np.zeros((26, image.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([bar, image], axis=0)


def _safe_name(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_").replace(":", "_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint["config"]
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no GPU is visible")
        torch.cuda.set_device(device)

    teacher = build_rgb_teacher(
        config["teacher_type"],
        checkpoint=config.get("teacher_checkpoint"),
        faceptor_factory=config.get("faceptor_factory"),
        faceptor_mean=tuple(config.get("faceptor_mean", (0.48145466, 0.4578275, 0.40821073))),
        faceptor_std=tuple(config.get("faceptor_std", (0.26862954, 0.26130258, 0.27577711))),
    ).to(device)
    event_channels = 3 if config["representation"] == "tencode" else 1
    event_encoder = ViTSmallEventEncoder(
        image_size=config["image_size"],
        in_channels=event_channels,
        timm_pretrained=False,
    )
    model = RGBTeacherEventStudent(
        teacher,
        event_encoder,
        image_size=config["image_size"],
        decoder_channels=config.get("decoder_channels", 128),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    # Video export only uses the event encoder and RGB decoder. Keeping the
    # frozen Faceptor teacher on GPU would waste memory and does not affect the
    # predictions because no RGB input is passed to model.forward below.
    model.rgb_teacher.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dataset = FacEventReconstructionDataset(
        args.manifest,
        image_size=config["image_size"],
        sequence_length=1,
        representation=config["representation"],
        event_height=config["event_height"],
        event_width=config["event_width"],
        timestamp_unit=config["timestamp_unit"],
        event_layout=config["event_layout"],
        tbr_bins=config["tbr_bins"],
        lads_tau=config["lads_tau"],
        lads_rate_alpha=config["lads_rate_alpha"],
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    writers: dict[str, cv2.VideoWriter] = {}
    counts: dict[str, int] = {}
    fps_by_clip: dict[str, float] = {}

    try:
        with torch.no_grad():
            for batch in tqdm(loader, desc="export comparison videos"):
                events = batch["event"].to(device, non_blocking=True)
                prediction = model(events)["rgb_reconstruction"].cpu()
                for index in range(events.shape[0]):
                    clip_key = str(batch["clip_key"][index])
                    if not clip_key:
                        clip_key = str(batch["sample_id"][index]).rsplit(":", 1)[0]
                    if clip_key not in writers:
                        output_path = args.output_dir / f"{_safe_name(clip_key)}.mp4"
                        width = config["image_size"] * 3
                        height = config["image_size"] + 26
                        writer = cv2.VideoWriter(
                            str(output_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            30.0,
                            (width, height),
                        )
                        if not writer.isOpened():
                            raise RuntimeError(f"could not open output video {output_path}")
                        writers[clip_key] = writer
                        counts[clip_key] = 0
                        fps_by_clip[clip_key] = 30.0
                    event_image = _as_image(batch["event"][index])
                    reconstruction = _as_image(prediction[index])
                    target = _as_image(batch["rgb_target"][index])
                    comparison = np.concatenate([
                        _label(cv2.cvtColor(event_image, cv2.COLOR_RGB2BGR), "events / Tencode"),
                        _label(cv2.cvtColor(reconstruction, cv2.COLOR_RGB2BGR), "reconstruction"),
                        _label(cv2.cvtColor(target, cv2.COLOR_RGB2BGR), "RGB target"),
                    ], axis=1)
                    writers[clip_key].write(comparison)
                    counts[clip_key] += 1
    finally:
        for writer in writers.values():
            writer.release()

    records = []
    for clip_key, count in counts.items():
        records.append({
            "clip_key": clip_key,
            "frames": count,
            "fps": fps_by_clip[clip_key],
            "video": str(args.output_dir / f"{_safe_name(clip_key)}.mp4"),
            "layout": "events_tencode | reconstruction | rgb_target",
        })
    (args.output_dir / "videos.json").write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
