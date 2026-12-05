#!/usr/bin/env python3
"""Create subject-exclusive FacEvent clip manifests before preprocessing.

This stage only scans FacEvent filenames. It does not open videos, read HDF5
events, generate representations, or copy data. The resulting clip manifest is
consumed by ``preprocess_facevent.py`` so each split is generated directly in
its own output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data.split_facevent_manifests import (  # noqa: E402
    SPLITS,
    _assign_subjects,
    _subject_id,
)


def _clip_key(video: Path, root: Path) -> str:
    return str(video.relative_to(root).with_suffix(""))


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else ["clip_key", "subject_id", "split", "video_path", "event_path"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    args = parser.parse_args()

    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if any(ratio < 0 for ratio in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        parser.error("train, validation and test ratios must be non-negative and sum to 1")

    dataset_root = args.dataset_root.resolve()
    videos = sorted(dataset_root.rglob("*_face640.mp4"))
    if not videos:
        raise SystemExit(f"no *_face640.mp4 files found under {dataset_root}")

    clips = []
    missing_events = []
    for video in videos:
        event_path = video.with_name(video.name.replace("_face640.mp4", "_face640_events.h5"))
        if not event_path.is_file():
            missing_events.append(str(event_path))
            continue
        clip_key = _clip_key(video, dataset_root)
        subject_id = _subject_id({"clip_key": clip_key, "sample_id": clip_key})
        clips.append({
            "clip_key": clip_key,
            "subject_id": subject_id,
            "video_path": str(video),
            "event_path": str(event_path),
        })

    if not clips:
        raise SystemExit("no complete MP4/HDF5 FacEvent clip pairs were found")

    subjects = sorted({clip["subject_id"] for clip in clips})
    assignment = _assign_subjects(subjects, ratios, args.seed)
    for clip in clips:
        clip["split"] = assignment[clip["subject_id"]]

    split_root = args.output_root / "splits"
    split_root.mkdir(parents=True, exist_ok=True)
    _write_csv(
        split_root / "subject_split.csv",
        [
            {"subject_id": subject, "split": assignment[subject]}
            for subject in subjects
        ],
    )
    _write_csv(split_root / "clip_split.csv", clips)
    for split in SPLITS:
        _write_csv(split_root / f"{split}.csv", [clip for clip in clips if clip["split"] == split])

    summary = {
        "seed": args.seed,
        "ratios": {split: ratio for split, ratio in zip(SPLITS, ratios)},
        "dataset_root": str(dataset_root),
        "subjects": len(subjects),
        "clips": len(clips),
        "subjects_by_split": dict(Counter(assignment.values())),
        "clips_by_split": dict(Counter(clip["split"] for clip in clips)),
        "missing_event_files": missing_events,
    }
    (split_root / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
