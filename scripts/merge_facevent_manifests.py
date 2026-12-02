#!/usr/bin/env python3
"""Merge manifests produced by parallel ``preprocess_facevent.py`` workers."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _write(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--representation", choices=("acc", "sae", "tbr", "lads", "tencode"), required=True)
    args = parser.parse_args()

    input_root = args.input_root.resolve()
    pairs_paths = sorted(input_root.glob(f"pairs_{args.representation}_worker*.csv"))
    reconstruction_paths = sorted(input_root.glob(f"reconstruction_manifest_{args.representation}_worker*.csv"))
    if not pairs_paths or not reconstruction_paths:
        raise SystemExit(f"no worker manifests found under {input_root}")

    pair_fields: list[str] = []
    pair_rows: list[dict[str, str]] = []
    for path in pairs_paths:
        fields, rows = _read(path)
        pair_fields = pair_fields or fields
        pair_rows.extend(rows)

    reconstruction_fields: list[str] = []
    reconstruction_rows: list[dict[str, str]] = []
    for path in reconstruction_paths:
        fields, rows = _read(path)
        reconstruction_fields = reconstruction_fields or fields
        reconstruction_rows.extend(rows)

    _write(input_root / f"pairs_{args.representation}.csv", pair_fields, pair_rows)
    _write(
        input_root / f"reconstruction_manifest_{args.representation}.csv",
        reconstruction_fields,
        reconstruction_rows,
    )
    if args.representation == "tencode":
        _write(input_root / "pairs.csv", pair_fields, pair_rows)
        _write(input_root / "reconstruction_manifest.csv", reconstruction_fields, reconstruction_rows)

    print(
        f"merged {len(pair_rows)} pair rows and {len(reconstruction_rows)} reconstruction rows "
        f"from {len(pairs_paths)} workers"
    )


if __name__ == "__main__":
    main()
