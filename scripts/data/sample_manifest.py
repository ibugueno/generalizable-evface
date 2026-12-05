#!/usr/bin/env python3
"""Create a deterministic per-clip sample of an existing CSV manifest."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--group-column", default="clip_key")
    parser.add_argument(
        "--strategy",
        choices=("random", "prefix"),
        default="random",
        help="sample rows randomly per group, or keep the first contiguous prefix per group",
    )
    args = parser.parse_args()
    if not 0.0 < args.fraction <= 1.0:
        parser.error("fraction must be in (0, 1]")

    with args.input_manifest.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if args.group_column not in fields:
        raise SystemExit(f"manifest has no grouping column {args.group_column!r}")
    if not rows:
        raise SystemExit(f"manifest contains no rows: {args.input_manifest}")

    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row[args.group_column]].append(index)

    selected: set[int] = set()
    rng = random.Random(args.seed)
    for indices in groups.values():
        count = max(1, int(round(len(indices) * args.fraction)))
        if args.strategy == "prefix":
            selected.update(indices[:count])
        else:
            selected.update(rng.sample(indices, min(count, len(indices))))

    sampled_rows = [row for index, row in enumerate(rows) if index in selected]
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.output_manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sampled_rows)

    print(
        f"sampled {len(sampled_rows)} of {len(rows)} rows from {len(groups)} clips "
        f"using fraction={args.fraction} strategy={args.strategy} seed={args.seed}; "
        f"wrote {args.output_manifest}"
    )


if __name__ == "__main__":
    main()
