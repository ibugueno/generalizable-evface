#!/usr/bin/env python3
"""Pretrain an event ViT with RGB reconstruction and Faceptor feature KD."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from facial_analysis.dataset import FacEventReconstructionDataset
from facial_analysis.event_encoder import ViTSmallEventEncoder, save_event_teacher
from facial_analysis.image_metrics import psnr, ssim
from facial_analysis.model import build_rgb_teacher
from facial_analysis.teacher_student import RGBTeacherEventStudent


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest")
    parser.add_argument("--eval-manifest")
    parser.add_argument("--output-dir")
    parser.add_argument("--representation", choices=("acc", "sae", "tbr", "lads", "tencode"))
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--event-height", type=int)
    parser.add_argument("--event-width", type=int)
    parser.add_argument("--timestamp-unit", choices=("s", "ms", "us", "ns"))
    parser.add_argument("--event-layout")
    parser.add_argument("--tbr-bins", type=int)
    parser.add_argument("--lads-tau", type=float)
    parser.add_argument("--lads-rate-alpha", type=float)
    parser.add_argument("--teacher-type", choices=("faceptor", "resnet18", "tiny"))
    parser.add_argument("--teacher-checkpoint")
    parser.add_argument("--faceptor-factory")
    parser.add_argument("--faceptor-mean", nargs=3, type=float)
    parser.add_argument("--faceptor-std", nargs=3, type=float)
    parser.add_argument("--event-checkpoint")
    parser.add_argument("--event-timm-pretrained", action="store_true")
    parser.add_argument("--decoder-channels", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--reconstruction-weight", type=float)
    parser.add_argument("--kd-weight", type=float)
    parser.add_argument("--perceptual-weight", type=float)
    parser.add_argument("--ssim-weight", type=float)
    parser.add_argument("--target-ssim", type=float)
    parser.add_argument("--target-psnr", type=float)
    parser.add_argument("--target-l1", type=float)
    parser.add_argument("--early-stop-patience", type=int)
    parser.add_argument(
        "--eval-limit", type=int,
        help="evaluate metrics on at most this many samples per epoch; default evaluates the full training loader",
    )
    parser.add_argument("--gradient-weight", type=float)
    parser.add_argument("--disable-reconstruction", action="store_true")
    parser.add_argument("--disable-kd", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-steps-per-epoch", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume")
    parser.add_argument("--amp", dest="amp", action="store_true")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=None)
    return parser


def _load_config(args: argparse.Namespace) -> dict:
    source = {}
    if args.config:
        with args.config.open() as handle:
            source = yaml.safe_load(handle) or {}
    merged = dict(source)
    merged.update(source.get("training", {}))
    names = (
        "manifest", "eval_manifest", "output_dir", "representation", "image_size", "sequence_length",
        "event_height", "event_width", "timestamp_unit", "event_layout", "tbr_bins",
        "lads_tau", "lads_rate_alpha", "teacher_type", "teacher_checkpoint",
        "faceptor_factory", "faceptor_mean", "faceptor_std", "event_checkpoint",
        "event_timm_pretrained", "decoder_channels", "epochs", "batch_size",
        "num_workers", "learning_rate", "weight_decay", "reconstruction_weight",
        "kd_weight", "perceptual_weight", "ssim_weight", "target_ssim", "target_psnr",
        "target_l1", "early_stop_patience", "gradient_weight", "limit", "max_steps_per_epoch",
        "seed", "amp",
    )
    values = {}
    for name in names:
        value = getattr(args, name)
        values[name] = value if value is not None and value is not False else merged.get(name)
    defaults = {
        "representation": "acc", "image_size": 224, "sequence_length": 8,
        "event_height": 640, "event_width": 640, "timestamp_unit": "s",
        "event_layout": "txyP", "tbr_bins": 8, "lads_tau": None,
        "lads_rate_alpha": 1.0, "teacher_type": "faceptor", "epochs": 10,
        "batch_size": 1, "num_workers": 4, "learning_rate": 1e-4,
        "weight_decay": 0.05, "reconstruction_weight": 1.0, "kd_weight": 1.0,
        "perceptual_weight": 0.0, "ssim_weight": 0.5, "target_ssim": 0.90,
        "target_psnr": 25.0, "target_l1": 0.05, "early_stop_patience": 3,
        "gradient_weight": 0.1,
        "decoder_channels": 128, "limit": None,
        "max_steps_per_epoch": -1, "seed": 44, "amp": True,
        "faceptor_mean": [0.48145466, 0.4578275, 0.40821073],
        "faceptor_std": [0.26862954, 0.26130258, 0.27577711],
        "event_timm_pretrained": False,
    }
    for key, default in defaults.items():
        if values.get(key) is None:
            values[key] = default
    values["use_reconstruction"] = not args.disable_reconstruction
    values["use_kd"] = not args.disable_kd
    if not values.get("manifest") or not values.get("output_dir"):
        raise SystemExit("--manifest and --output-dir are required (or must be present in --config)")
    if not values["use_reconstruction"] and not values["use_kd"] and values["perceptual_weight"] <= 0 and values["ssim_weight"] <= 0 and values["gradient_weight"] <= 0:
        raise SystemExit("enable reconstruction, SSIM, gradient, KD, or perceptual loss")
    return values


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_checkpoint(path: Path, epoch: int, model, optimizer, scaler, loss: float, config: dict) -> None:
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "train_loss": loss,
        "config": config,
    }, path)


def _evaluate_reconstruction(model, loader, device: torch.device) -> dict[str, float]:
    """Evaluate RGB quality on the same train-only manifest.

    There is intentionally no validation split for this experiment. The
    values are fit diagnostics: useful for deciding whether this proof of
    concept can reconstruct the observed subjects, but not for claiming
    generalization.
    """

    model.eval()
    totals = {"l1": 0.0, "ssim": 0.0, "psnr": 0.0}
    samples = 0
    with torch.no_grad():
        for batch in loader:
            events = batch["event"].to(device, non_blocking=True)
            target = batch["rgb_target"].to(device, non_blocking=True).float()
            prediction = model(events)["rgb_reconstruction"].float()
            batch_size = events.shape[0]
            totals["l1"] += float(torch.nn.functional.l1_loss(prediction, target).item()) * batch_size
            totals["ssim"] += float(ssim(prediction, target).item()) * batch_size
            totals["psnr"] += float(psnr(prediction, target).item()) * batch_size
            samples += batch_size
    if not samples:
        raise RuntimeError("no samples were available for reconstruction evaluation")
    return {name: value / samples for name, value in totals.items()}


def main() -> None:
    args = _parser().parse_args()
    config = _load_config(args)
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
    )
    loader = DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=True, num_workers=config["num_workers"],
        pin_memory=device.type == "cuda", persistent_workers=config["num_workers"] > 0,
    )
    evaluation_loader = loader
    if config["eval_manifest"] != config["manifest"] or args.eval_limit is not None:
        if args.eval_limit is not None and args.eval_limit <= 0:
            raise SystemExit("--eval-limit must be positive when provided")
        evaluation_dataset = FacEventReconstructionDataset(
            config["eval_manifest"], image_size=config["image_size"], sequence_length=config["sequence_length"],
            representation=config["representation"], event_height=config["event_height"],
            event_width=config["event_width"], timestamp_unit=config["timestamp_unit"],
            event_layout=config["event_layout"], tbr_bins=config["tbr_bins"],
            lads_tau=config["lads_tau"], lads_rate_alpha=config["lads_rate_alpha"],
            limit=args.eval_limit,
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
    model = RGBTeacherEventStudent(
        teacher,
        event_encoder,
        image_size=config["image_size"],
        decoder_channels=config["decoder_channels"],
        perceptual_loss=config["perceptual_weight"] > 0,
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
            progress = tqdm(loader, desc=f"epoch {epoch + 1}/{config['epochs']}")
            for step, batch in enumerate(progress):
                if config["max_steps_per_epoch"] >= 0 and step >= config["max_steps_per_epoch"]:
                    break
                events = batch["event"].to(device, non_blocking=True)
                rgb_target = batch["rgb_target"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                    output = model(
                        events,
                        rgb_target if (config["use_kd"] or config["perceptual_weight"] > 0) else None,
                    )
                    losses = model.losses(
                        output,
                        rgb_target,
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
            evaluation = _evaluate_reconstruction(model, evaluation_loader, device)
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
                f"rgb={averages['reconstruction']:.6f} ssim={evaluation['ssim']:.4f} "
                f"psnr={evaluation['psnr']:.2f}dB kd={averages['kd']:.6f} samples={samples}"
            )
            target_reached = (
                evaluation["ssim"] >= config["target_ssim"]
                and evaluation["psnr"] >= config["target_psnr"]
                and evaluation["l1"] <= config["target_l1"]
            )
            if target_reached:
                print(
                    "early stop: reconstruction targets reached "
                    f"(SSIM>={config['target_ssim']}, PSNR>={config['target_psnr']}, "
                    f"L1<={config['target_l1']})"
                )
                break


if __name__ == "__main__":
    main()
