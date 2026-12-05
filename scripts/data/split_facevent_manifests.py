#!/usr/bin/env python3
"""Create exclusive subject-disjoint FacEvent manifests.

The script reads the manifests produced by ``preprocess_facevent.py``, removes
Tencode rows whose preview PNG is smaller than the configured threshold, and
then assigns each subject to exactly one of train/val/test. Raw videos, HDF5
files, event arrays, and PNGs are never deleted.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from facial_analysis.representations import REPRESENTATIONS  # noqa: E402


SPLITS = ("train", "val", "test")
SUBJECT_PATTERN = re.compile(r"(?:^|[/_])(?P<subject>S\d+)(?:[/_]|$)", re.IGNORECASE)


def _subject_id(row: dict[str, str]) -> str:
    candidates = (row.get("subject_id", ""), row.get("clip_key", ""), row.get("sample_id", ""))
    for candidate in candidates:
        match = SUBJECT_PATTERN.search(candidate)
        if match:
            return match.group("subject").upper()
    raise ValueError(
        "could not derive subject ID; expected an S#### token in clip_key or sample_id, "
        f"row={row.get('sample_id', '<unknown>')}"
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str] | None = None) -> None:
    if not rows and not fieldnames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames or list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _manifest_paths(root: Path) -> list[Path]:
    paths = []
    for representation in sorted(REPRESENTATIONS):
        path = root / f"pairs_{representation}.csv"
        if path.is_file():
            paths.append(path)
        path = root / f"reconstruction_manifest_{representation}.csv"
        if path.is_file():
            paths.append(path)
    for name in ("pairs.csv", "reconstruction_manifest.csv"):
        path = root / name
        if path.is_file():
            paths.append(path)
    return paths


def _tencode_png(row: dict[str, str]) -> Path:
    png_path = row.get("png_path", "")
    if png_path:
        return Path(png_path)
    target_path = row.get("target_path", "")
    if not target_path:
        raise ValueError(
            "Tencode row has no target_path, so its PNG size cannot be checked: "
            f"{row.get('sample_id', '<unknown>')}"
        )
    return Path(target_path).with_suffix(".png")


def _filter_rows(rows: list[dict[str, str]], representation: str, minimum_png_bytes: int) -> tuple[list[dict[str, str]], int]:
    if representation != "tencode" or minimum_png_bytes <= 0:
        return rows, 0
    kept = []
    removed = 0
    for row in rows:
        png_path = _tencode_png(row)
        if not png_path.is_file():
            raise FileNotFoundError(
                f"Tencode preview PNG is missing for {row.get('sample_id', '<unknown>')}: {png_path}"
            )
        if png_path.stat().st_size < minimum_png_bytes:
            removed += 1
            continue
        kept.append(row)
    return kept, removed


def _assign_subjects(subjects: list[str], ratios: tuple[float, float, float], seed: int) -> dict[str, str]:
    shuffled = list(sorted(subjects))
    random.Random(seed).shuffle(shuffled)
    requested = [len(shuffled) * ratio for ratio in ratios]
    counts = [int(value) for value in requested]
    for index in sorted(range(3), key=lambda item: requested[item] - counts[item], reverse=True)[: len(shuffled) - sum(counts)]:
        counts[index] += 1
    if len(shuffled) >= 3:
        for index in range(3):
            if ratios[index] > 0 and counts[index] == 0:
                donor = max(range(3), key=lambda item: counts[item])
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[index] += 1
    assignment = {}
    offset = 0
    for split, count in zip(SPLITS, counts):
        for subject in shuffled[offset : offset + count]:
            assignment[subject] = split
        offset += count
    if len(assignment) != len(subjects):
        raise RuntimeError("subject split assignment did not cover every subject")
    return assignment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, help="defaults to --input-root")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--tencode-min-png-bytes", type=int, default=10 * 1024)
    args = parser.parse_args()
    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if any(ratio < 0 for ratio in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        parser.error("train, validation and test ratios must be non-negative and sum to 1")
    if args.tencode_min_png_bytes < 0:
        parser.error("Tencode PNG threshold must be non-negative")

    input_root = args.input_root.resolve()
    output_root = (args.output_root or args.input_root).resolve()
    paths = _manifest_paths(input_root)
    if not paths:
        raise SystemExit(f"no preprocess manifests found under {input_root}")

    loaded: dict[Path, list[dict[str, str]]] = {path: _read_csv(path) for path in paths}
    all_subjects = sorted({_subject_id(row) for rows in loaded.values() for row in rows})
    if not all_subjects:
        raise SystemExit("no subjects found in the manifests")
    assignment = _assign_subjects(all_subjects, ratios, args.seed)

    split_root = output_root / "splits"
    split_root.mkdir(parents=True, exist_ok=True)
    subject_rows = [
        {"subject_id": subject, "split": assignment[subject]}
        for subject in sorted(assignment)
    ]
    _write_csv(split_root / "subject_split.csv", subject_rows)

    summary = {
        "seed": args.seed,
        "ratios": {split: ratio for split, ratio in zip(SPLITS, ratios)},
        "tencode_min_png_bytes": args.tencode_min_png_bytes,
        "subjects": len(all_subjects),
        "subjects_by_split": dict(Counter(assignment.values())),
        "manifests": {},
    }
    for path, original_rows in loaded.items():
        name = path.name
        representation = next((candidate for candidate in REPRESENTATIONS if f"_{candidate}.csv" in name), "")
        rows, removed = _filter_rows(original_rows, representation, args.tencode_min_png_bytes)
        enriched = []
        for row in rows:
            subject = _subject_id(row)
            enriched_row = dict(row)
            enriched_row["subject_id"] = subject
            enriched_row["split"] = assignment[subject]
            enriched.append(enriched_row)
        fieldnames = list(enriched[0]) if enriched else list(original_rows[0]) if original_rows else None
        if fieldnames:
            fieldnames = [field for field in fieldnames if field not in {"subject_id", "split"}]
            fieldnames.extend(["subject_id", "split"])
        _write_csv(output_root / name, enriched, fieldnames=fieldnames)
        for split in SPLITS:
            split_rows = [row for row in enriched if row["split"] == split]
            _write_csv(
                output_root / name.replace(".csv", f"_{split}.csv"),
                split_rows,
                fieldnames=fieldnames,
            )
        summary["manifests"][name] = {
            "rows_before": len(original_rows),
            "tencode_png_rows_removed": removed,
            "rows_after": len(enriched),
            "rows_by_split": dict(Counter(row["split"] for row in enriched)),
        }

    (split_root / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
