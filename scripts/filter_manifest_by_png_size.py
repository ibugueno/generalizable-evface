#!/usr/bin/env python3
"""Filter a manifest by the size of each sample's representation PNG.

The event target column points to ``.npy`` files. The corresponding preview is
located beside it with the same stem and a ``.png`` suffix. Filtering the
manifest keeps the raw videos and complete representation export intact while
ensuring training never sees excluded RGB/event pairs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-png-bytes", type=int, default=10 * 1024)
    parser.add_argument("--target-column", default="target_path")
    args = parser.parse_args()
    if args.min_png_bytes < 0:
        parser.error("--min-png-bytes must be non-negative")

    with args.manifest.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames
    if not fields:
        raise SystemExit(f"manifest has no header: {args.manifest}")
    if args.target_column not in fields:
        raise SystemExit(f"manifest has no {args.target_column!r} column: {args.manifest}")

    kept = []
    dropped_small = 0
    dropped_missing = 0
    for row in rows:
        target = row.get(args.target_column, "")
        if not target:
            dropped_missing += 1
            continue
        png_path = Path(target).with_suffix(".png")
        if not png_path.is_file():
            dropped_missing += 1
            continue
        if png_path.stat().st_size < args.min_png_bytes:
            dropped_small += 1
            continue
        kept.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)

    report = {
        "input_manifest": str(args.manifest),
        "output_manifest": str(args.output),
        "min_png_bytes": args.min_png_bytes,
        "input_rows": len(rows),
        "kept_rows": len(kept),
        "dropped_small_png": dropped_small,
        "dropped_missing_png_or_target": dropped_missing,
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
