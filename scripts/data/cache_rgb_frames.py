#!/usr/bin/env python3
"""Cache resized RGB frames and rewrite a FacEvent manifest to use them.

The normal training manifest points to MP4 files. Reading one random frame
from an MP4 for every sample repeatedly opens and seeks the same video, which
can leave the GPU waiting for data. This utility decodes each source video
sequentially once and stores its resized RGB frames in an uncompressed NPY
array. The dataset memory-maps those arrays and reads only the requested
frame(s) during training.
"""

from __future__ import annotations

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from tqdm import tqdm


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def _cache_path(cache_root: Path, source: Path) -> Path:
    """Create a stable cache name without flattening clip directories."""

    # The manifest source paths are usually under one dataset root. Keeping
    # the filename and parent structure makes different clips unambiguous.
    name = source.name
    if name.lower().endswith(".mp4"):
        name = name[:-4]
    relative_parts = list(source.parts[-4:-1]) + [name]
    return cache_root.joinpath(*relative_parts).with_suffix(".npy")


def _cache_video(task: tuple[str, str, int, bool]) -> tuple[str, int, int]:
    source_value, cache_value, image_size, overwrite = task
    source = Path(source_value)
    cache_path = Path(cache_value)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.is_file() and not overwrite:
        try:
            cached = np.load(cache_path, mmap_mode="r", allow_pickle=False)
            if cached.ndim == 4 and cached.shape[1:] == (image_size, image_size, 3):
                return str(source), int(cached.shape[0]), 0
        except (OSError, ValueError):
            pass
        cache_path.unlink(missing_ok=True)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"could not open RGB video {source}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        raise RuntimeError(f"could not determine frame count for {source}")

    temporary_path = cache_path.with_suffix(".tmp.npy")
    temporary_path.unlink(missing_ok=True)
    cache = np.lib.format.open_memmap(
        temporary_path,
        mode="w+",
        dtype=np.uint8,
        shape=(frame_count, image_size, image_size, 3),
    )
    decoded = 0
    try:
        while decoded < frame_count:
            ok, bgr = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            cache[decoded] = cv2.resize(
                rgb, (image_size, image_size), interpolation=cv2.INTER_AREA,
            )
            decoded += 1
        cache.flush()
    finally:
        del cache
        capture.release()

    if decoded != frame_count:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"decoded {decoded} of {frame_count} frames from {source}"
        )
    temporary_path.replace(cache_path)
    return str(source), decoded, decoded


def _read_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _write_manifest(path: Path, fields: list[str], rows: Iterable[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.image_size <= 0 or args.num_workers <= 0:
        parser.error("image size and worker count must be positive")

    manifest = args.manifest.resolve()
    fields, rows = _read_manifest(manifest)
    if "rgb_path" not in fields:
        raise SystemExit(f"manifest has no rgb_path column: {manifest}")
    if not rows:
        raise SystemExit(f"manifest contains no rows: {manifest}")

    source_paths = sorted({
        _resolve(manifest.parent, row["rgb_path"])
        for row in rows
        if row.get("rgb_path")
    })
    if not source_paths:
        raise SystemExit(f"manifest contains no RGB paths: {manifest}")

    args.cache_root.mkdir(parents=True, exist_ok=True)
    tasks = [
        (str(source), str(_cache_path(args.cache_root.resolve(), source)), args.image_size, args.overwrite)
        for source in source_paths
    ]
    created_frames = 0
    with Pool(processes=args.num_workers) as pool:
        results = pool.imap_unordered(_cache_video, tasks)
        for source, frame_count, created in tqdm(results, total=len(tasks), desc="RGB cache clips"):
            created_frames += created
            if frame_count <= 0:
                raise RuntimeError(f"RGB cache is empty for {source}")

    replacements = {
        str(source): str(_cache_path(args.cache_root.resolve(), source).resolve())
        for source in source_paths
    }
    for row in rows:
        source = _resolve(manifest.parent, row["rgb_path"])
        row["rgb_path"] = replacements[str(source)]
    _write_manifest(args.output_manifest.resolve(), fields, rows)
    print(
        f"cached {len(source_paths)} clips, created {created_frames} frames, "
        f"wrote {len(rows)} rows to {args.output_manifest.resolve()}"
    )


if __name__ == "__main__":
    main()
