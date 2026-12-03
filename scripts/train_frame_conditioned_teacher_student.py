#!/usr/bin/env python3
"""Train a Faceptor-supervised event reconstructor conditioned on clip start."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from train_teacher_student import (  # noqa: E402
    _load_config,
    _parser,
    _save_checkpoint,
    _seed_everything,
)
from facial_analysis.dataset import FacEventReconstructionDataset  # noqa: E402
from facial_analysis.event_encoder import ViTSmallEventEncoder, save_event_teacher  # noqa: E402
from facial_analysis.frame_conditioned import FrameConditionedTeacherEventStudent  # noqa: E402
from facial_analysis.image_metrics import psnr, ssim  # noqa: E402
from facial_analysis.model import build_rgb_teacher  # noqa: E402


def _grayscale(rgb: torch.Tensor) -> torch.Tensor:
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError(f"expected RGB images [B,3,H,W], got {tuple(rgb.shape)}")
    weights = rgb.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
    return (rgb * weights).sum(dim=1, keepdim=True)


def _convert(value: torch.Tensor, mode: str) -> torch.Tensor:
    return _grayscale(value) if mode == "grayscale" else value


def _evaluate(model, loader, device: torch.device, frame_mode: str, target_mode: str) -> dict[str, float]:
    model.eval()
    totals = {"l1": 0.0, "ssim": 0.0, "psnr": 0.0}
    samples = 0
    with torch.no_grad():
        for batch in loader:
            events = batch["event"].to(device, non_blocking=True)
            initial = _convert(batch["initial_rgb"].to(device, non_blocking=True).float(), frame_mode)
            target = _convert(batch["rgb_target"].to(device, non_blocking=True).float(), target_mode)
            prediction = model(events, initial)["rgb_reconstruction"].float()
            batch_size = events.shape[0]
            totals["l1"] += float(torch.nn.functional.l1_loss(prediction, target).item()) * batch_size
            totals["ssim"] += float(ssim(prediction, target).item()) * batch_size
            totals["psnr"] += float(psnr(prediction, target).item()) * batch_size
            samples += batch_size
    if not samples:
        raise RuntimeError("no samples were available for conditioned evaluation")
    return {name: value / samples for name, value in totals.items()}


def main(default_frame_mode: str | None = None, default_target_mode: str | None = None) -> None:
    parser = _parser()
    parser.description = __doc__
    parser.add_argument("--frame-mode", choices=("grayscale", "rgb"), default=default_frame_mode)
    parser.add_argument("--target-mode", choices=("grayscale", "rgb"), default=default_target_mode)
    args = parser.parse_args()
    config = _load_config(args)
    frame_mode = args.frame_mode or "rgb"
    target_mode = args.target_mode or "rgb"
    config["frame_mode"] = frame_mode
    config["target_mode"] = target_mode
    config["initial_frame_channels"] = 1 if frame_mode == "grayscale" else 3
    config["output_channels"] = 1 if target_mode == "grayscale" else 3
    _seed_everything(config["seed"])

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no GPU is visible")
        torch.cuda.set_device(device)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    config["eval_limit"] = args.eval_limit
    config["eval_manifest"] = config.get("eval_manifest") or config["manifest"]
    (output_dir / "config.json").write_text(json.dumps({**config, "device": str(device)}, indent=2) + "\n")

    dataset = FacEventReconstructionDataset(
        config["manifest"], image_size=config["image_size"], sequence_length=config["sequence_length"],
        representation=config["representation"], event_height=config["event_height"], event_width=config["event_width"],
        timestamp_unit=config["timestamp_unit"], event_layout=config["event_layout"], tbr_bins=config["tbr_bins"],
        lads_tau=config["lads_tau"], lads_rate_alpha=config["lads_rate_alpha"], limit=config["limit"],
        include_initial_frame=True,
    )
    loader = DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=True, num_workers=config["num_workers"],
        pin_memory=device.type == "cuda", persistent_workers=config["num_workers"] > 0,
    )
    evaluation_loader = loader
    if config["eval_manifest"] != config["manifest"] or args.eval_limit is not None:
        evaluation_dataset = FacEventReconstructionDataset(
            config["eval_manifest"], image_size=config["image_size"], sequence_length=config["sequence_length"],
            representation=config["representation"], event_height=config["event_height"],
            event_width=config["event_width"], timestamp_unit=config["timestamp_unit"],
            event_layout=config["event_layout"], tbr_bins=config["tbr_bins"],
            lads_tau=config["lads_tau"], lads_rate_alpha=config["lads_rate_alpha"],
            limit=args.eval_limit, include_initial_frame=True,
        )
        evaluation_loader = DataLoader(
            evaluation_dataset, batch_size=config["batch_size"], shuffle=False,
            num_workers=min(config["num_workers"], 4), pin_memory=device.type == "cuda",
            persistent_workers=config["num_workers"] > 0,
        )

    teacher = build_rgb_teacher(
        config["teacher_type"],
        checkpoint=config["teacher_checkpoint"],
        faceptor_factory=config["faceptor_factory"],
        faceptor_mean=tuple(config["faceptor_mean"]),
        faceptor_std=tuple(config["faceptor_std"]),
    ).to(device)
    event_channels = 3 if config["representation"] == "tencode" else 1
    event_encoder = ViTSmallEventEncoder(
        image_size=config["image_size"],
        in_channels=event_channels,
        timm_pretrained=config["event_timm_pretrained"],
        checkpoint=config["event_checkpoint"],
    )
    model = FrameConditionedTeacherEventStudent(
        teacher,
        event_encoder,
        image_size=config["image_size"],
        decoder_channels=config["decoder_channels"],
        perceptual_loss=config["perceptual_weight"] > 0,
        output_channels=config["output_channels"],
        initial_frame_channels=config["initial_frame_channels"],
    ).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=bool(config["amp"] and device.type == "cuda"))

    start_epoch = 0
    best_ssim = float("-inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        saved_config = checkpoint.get("config", {})
        best_ssim = float(checkpoint.get("best_ssim", saved_config.get("best_ssim", best_ssim)))

    metrics_path = output_dir / "train_metrics.csv"
    write_header = not metrics_path.exists() or start_epoch == 0
    with metrics_path.open("a", newline="") as metrics_handle:
        fields = [
            "epoch", "train_loss", "reconstruction", "ssim_loss", "gradient_loss", "kd", "perceptual",
            "eval_l1", "eval_ssim", "eval_psnr", "samples",
        ]
        writer = csv.DictWriter(metrics_handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        for epoch in range(start_epoch, config["epochs"]):
            model.train()
            totals = {name: 0.0 for name in ("total", "reconstruction", "ssim_loss", "gradient_loss", "kd", "perceptual")}
            samples = 0
            progress = tqdm(loader, desc=f"{frame_mode}->{target_mode} epoch {epoch + 1}/{config['epochs']}")
            for step, batch in enumerate(progress):
                if config["max_steps_per_epoch"] >= 0 and step >= config["max_steps_per_epoch"]:
                    break
                events = batch["event"].to(device, non_blocking=True)
                initial = _convert(batch["initial_rgb"].to(device, non_blocking=True).float(), frame_mode)
                target = _convert(batch["rgb_target"].to(device, non_blocking=True).float(), target_mode)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                    output = model(
                        events,
                        initial,
                        target if (config["use_kd"] or config["perceptual_weight"] > 0) else None,
                    )
                    losses = model.losses(
                        output,
                        target,
                        reconstruction_weight=config["reconstruction_weight"],
                        kd_weight=config["kd_weight"],
                        perceptual_weight=config["perceptual_weight"],
                        ssim_weight=config["ssim_weight"],
                        gradient_weight=config["gradient_weight"],
                        use_reconstruction=config["use_reconstruction"],
                        use_kd=config["use_kd"],
                    )
                scaler.scale(losses["total"]).backward()
                scaler.step(optimizer)
                scaler.update()
                batch_size = events.shape[0]
                samples += batch_size
                for name in totals:
                    totals[name] += float(losses[name].detach()) * batch_size
                progress.set_postfix(loss=f"{float(losses['total'].detach()):.5f}")
            if samples == 0:
                raise RuntimeError("no training batches were processed")
            averages = {name: value / samples for name, value in totals.items()}
            evaluation = _evaluate(model, evaluation_loader, device, frame_mode, target_mode)
            writer.writerow({
                "epoch": epoch,
                "train_loss": averages["total"],
                "reconstruction": averages["reconstruction"],
                "ssim_loss": averages["ssim_loss"],
                "gradient_loss": averages["gradient_loss"],
                "kd": averages["kd"],
                "perceptual": averages["perceptual"],
                "eval_l1": evaluation["l1"],
                "eval_ssim": evaluation["ssim"],
                "eval_psnr": evaluation["psnr"],
                "samples": samples,
            })
            metrics_handle.flush()
            checkpoint_config = {**config, "device": str(device), "best_ssim": best_ssim}
            _save_checkpoint(output_dir / "last.pt", epoch, model, optimizer, scaler, averages["total"], checkpoint_config)
            save_event_teacher(output_dir / "event_teacher.pt", model.event_encoder, representation=config["representation"])
            if evaluation["ssim"] > best_ssim:
                best_ssim = evaluation["ssim"]
                checkpoint_config = {**config, "device": str(device), "best_ssim": best_ssim}
                _save_checkpoint(output_dir / "best.pt", epoch, model, optimizer, scaler, averages["total"], checkpoint_config)
                save_event_teacher(output_dir / "best_event_teacher.pt", model.event_encoder, representation=config["representation"])
            print(
                f"epoch={epoch} loss={averages['total']:.6f} "
                f"{target_mode}={averages['reconstruction']:.6f} ssim={evaluation['ssim']:.4f} "
                f"psnr={evaluation['psnr']:.2f}dB kd={averages['kd']:.6f} samples={samples}"
            )
            target_reached = (
                evaluation["ssim"] >= config["target_ssim"]
                and evaluation["psnr"] >= config["target_psnr"]
                and evaluation["l1"] <= config["target_l1"]
            )
            if target_reached:
                print(
                    "early stop: conditioned reconstruction targets reached "
                    f"(SSIM>={config['target_ssim']}, PSNR>={config['target_psnr']}, "
                    f"L1<={config['target_l1']})"
                )
                break


if __name__ == "__main__":
    main()
