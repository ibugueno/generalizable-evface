#!/usr/bin/env python3
"""Train the causal temporal mono grayscale reconstructor.

Each sample contains a causal stack of Tencode slices and one grayscale frame
from clip frame zero.  The RGB target is used only for supervision and
Faceptor KD; no neighboring RGB frame is provided to the model as input.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from facial_analysis.event_encoder import ViTSmallEventEncoder, save_event_teacher
from facial_analysis.image_metrics import psnr, ssim
from facial_analysis.model import build_rgb_teacher
from facial_analysis.temporal_dataset import TemporalTencodeDataset
from facial_analysis.temporal_frame_conditioned import TemporalEnhancedResidualGrayscaleTeacherEventStudent
from scripts.teacher_student.train_teacher_student import (
    _load_config,
    _parser,
    _save_checkpoint,
    _seed_everything,
)


def _to_grayscale(rgb: torch.Tensor) -> torch.Tensor:
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError(f"expected RGB images [B,3,H,W], got {tuple(rgb.shape)}")
    weights = rgb.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
    return (rgb * weights).sum(dim=1, keepdim=True)


def _evaluate(model, loader, device: torch.device) -> dict[str, float]:
    model.eval()
    totals = {name: 0.0 for name in ("l1", "ssim", "psnr")}
    samples = 0
    with torch.no_grad():
        for batch in loader:
            events = batch["event"].to(device, non_blocking=True)
            initial = _to_grayscale(batch["initial_rgb"].to(device, non_blocking=True).float())
            target = _to_grayscale(batch["rgb_target"].to(device, non_blocking=True).float())
            prediction = model(events, initial)["rgb_reconstruction"].float()
            batch_size = events.shape[0]
            totals["l1"] += float(torch.nn.functional.l1_loss(prediction, target).item()) * batch_size
            totals["ssim"] += float(ssim(prediction, target).item()) * batch_size
            totals["psnr"] += float(psnr(prediction, target).item()) * batch_size
            samples += batch_size
    if not samples:
        raise RuntimeError("no samples were available for temporal evaluation")
    return {name: value / samples for name, value in totals.items()}


def main() -> None:
    parser = _parser()
    parser.description = __doc__
    parser.add_argument("--temporal-slices", type=int, default=None)
    parser.add_argument("--temporal-kernel-size", type=int, default=3)
    parser.add_argument(
        "--residual-scale", type=float, default=None,
        help="maximum absolute residual added to the initial grayscale frame; default: 0.5",
    )
    args = parser.parse_args()
    config = _load_config(args)
    residual_scale = args.residual_scale if args.residual_scale is not None else 0.5
    if residual_scale <= 0:
        raise SystemExit("--residual-scale must be positive")
    if args.temporal_kernel_size <= 0 or args.temporal_kernel_size % 2 == 0:
        raise SystemExit("--temporal-kernel-size must be a positive odd number")

    config["model_type"] = "temporal_enhanced_residual_grayscale"
    config["frame_mode"] = "grayscale"
    config["target_mode"] = "grayscale"
    config["initial_frame_channels"] = 1
    config["output_channels"] = 1
    config["residual_scale"] = residual_scale
    config["temporal_kernel_size"] = args.temporal_kernel_size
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

    dataset = TemporalTencodeDataset(config["manifest"], image_size=config["image_size"], limit=config["limit"])
    if args.temporal_slices is not None and dataset.temporal_slices != args.temporal_slices:
        raise SystemExit(
            f"manifest contains {dataset.temporal_slices} temporal slices, "
            f"but --temporal-slices={args.temporal_slices} was requested"
        )
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
        persistent_workers=config["num_workers"] > 0,
    )
    evaluation_dataset = TemporalTencodeDataset(
        config["eval_manifest"], image_size=config["image_size"], limit=args.eval_limit,
    )
    evaluation_loader = DataLoader(
        evaluation_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=min(config["num_workers"], 4),
        pin_memory=device.type == "cuda",
        persistent_workers=config["num_workers"] > 0,
    )

    teacher = build_rgb_teacher(
        config["teacher_type"],
        checkpoint=config["teacher_checkpoint"],
        faceptor_factory=config["faceptor_factory"],
        faceptor_mean=tuple(config["faceptor_mean"]),
        faceptor_std=tuple(config["faceptor_std"]),
    ).to(device)
    event_encoder = ViTSmallEventEncoder(
        image_size=config["image_size"],
        in_channels=3,
        timm_pretrained=config["event_timm_pretrained"],
        checkpoint=config["event_checkpoint"],
    )
    model = TemporalEnhancedResidualGrayscaleTeacherEventStudent(
        teacher,
        event_encoder,
        image_size=config["image_size"],
        decoder_channels=config["decoder_channels"],
        perceptual_loss=config["perceptual_weight"] > 0,
        residual_scale=residual_scale,
        temporal_kernel_size=args.temporal_kernel_size,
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
        best_ssim = float(checkpoint.get("best_ssim", checkpoint.get("config", {}).get("best_ssim", best_ssim)))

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
            progress = tqdm(loader, desc=f"temporal enhanced grayscale epoch {epoch + 1}/{config['epochs']}")
            for step, batch in enumerate(progress):
                if config["max_steps_per_epoch"] >= 0 and step >= config["max_steps_per_epoch"]:
                    break
                events = batch["event"].to(device, non_blocking=True)
                initial = _to_grayscale(batch["initial_rgb"].to(device, non_blocking=True).float())
                rgb_target = batch["rgb_target"].to(device, non_blocking=True).float()
                target = _to_grayscale(rgb_target)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                    output = model(
                        events,
                        initial,
                        rgb_target if (config["use_kd"] or config["perceptual_weight"] > 0) else None,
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
            evaluation = _evaluate(model, evaluation_loader, device)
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
            save_event_teacher(output_dir / "event_teacher.pt", model.event_encoder, representation="tencode")
            if evaluation["ssim"] > best_ssim:
                best_ssim = evaluation["ssim"]
                checkpoint_config = {**config, "device": str(device), "best_ssim": best_ssim}
                _save_checkpoint(output_dir / "best.pt", epoch, model, optimizer, scaler, averages["total"], checkpoint_config)
                save_event_teacher(output_dir / "best_event_teacher.pt", model.event_encoder, representation="tencode")

            print(
                f"epoch={epoch} loss={averages['total']:.6f} "
                f"gray={averages['reconstruction']:.6f} ssim={evaluation['ssim']:.4f} "
                f"psnr={evaluation['psnr']:.2f}dB kd={averages['kd']:.6f} samples={samples}"
            )
            if (
                evaluation["ssim"] >= config["target_ssim"]
                and evaluation["psnr"] >= config["target_psnr"]
                and evaluation["l1"] <= config["target_l1"]
            ):
                print("early stop: temporal reconstruction targets reached")
                break


if __name__ == "__main__":
    main()
