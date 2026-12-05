"""Dataset for causal temporal Tencode plus one initial grayscale frame."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset import _load_rgb_sequence, _load_target, _prepare_rgb, _resolve


class TemporalTencodeDataset(Dataset):
    """Load a temporal Tencode window and the clip's frame-zero RGB anchor.

    ``event_sequence_paths`` is created by
    ``scripts/data/build_temporal_tencode_manifest.py``.  Empty paths are
    causal left padding and are returned as zero event slices.  The RGB anchor
    is always clip frame zero; the RGB target is the frame synchronized with
    the final Tencode slice.  No neighboring RGB frame is exposed as input.
    """

    def __init__(
        self,
        manifest: str | Path,
        *,
        image_size: int,
        limit: int | None = None,
    ):
        self.manifest = Path(manifest).resolve()
        self.base = self.manifest.parent
        with self.manifest.open(newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if limit is not None and limit >= 0:
            self.rows = self.rows[:limit]
        if not self.rows:
            raise ValueError(f"manifest contains no rows: {self.manifest}")
        if "event_sequence_paths" not in self.rows[0]:
            raise ValueError("manifest has no event_sequence_paths column")
        self.image_size = image_size
        try:
            self.temporal_slices = int(self.rows[0]["event_sequence_length"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("manifest has an invalid event_sequence_length") from exc
        if self.temporal_slices <= 0:
            raise ValueError("event_sequence_length must be positive")

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _number(row: dict[str, str], key: str, default: int = 0) -> int:
        value = row.get(key, "")
        return default if value in (None, "") else int(float(value))

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        paths = json.loads(row["event_sequence_paths"])
        if not isinstance(paths, list) or len(paths) != self.temporal_slices:
            raise ValueError(
                f"row {index} has {len(paths) if isinstance(paths, list) else 'invalid'} "
                f"event paths, expected {self.temporal_slices}"
            )

        loaded: list[np.ndarray | None] = []
        for value in paths:
            if value:
                loaded.append(_load_target(_resolve(self.base, value), self.image_size))
            else:
                loaded.append(None)
        reference = next((value for value in loaded if value is not None), None)
        if reference is None:
            raise ValueError(f"row {index} has no non-empty event path")
        channels = reference.shape[-1]
        zero = np.zeros_like(reference, dtype=np.float32)
        event_arrays = [zero if value is None else value for value in loaded]
        event = torch.from_numpy(np.stack(event_arrays, axis=0).copy()).permute(0, 3, 1, 2).float()

        rgb_value = row.get("rgb_path") or row.get("rgb") or row.get("video_path")
        if not rgb_value:
            raise ValueError("temporal manifest rows require rgb_path")
        rgb_path = _resolve(self.base, rgb_value)
        frame_start = self._number(row, "frame_start", self._number(row, "frame_index", 0))
        target_rgb = _prepare_rgb(
            _load_rgb_sequence(rgb_path, frame_start=frame_start, frame_count=1),
            self.image_size,
            1,
        )[0]
        initial_rgb = _prepare_rgb(
            _load_rgb_sequence(rgb_path, frame_start=0, frame_count=1),
            self.image_size,
            1,
        )[0]
        return {
            "event": event,
            "target": event[-1].clone(),
            "rgb_target": target_rgb,
            "initial_rgb": initial_rgb,
            "sample_id": row.get("sample_id", str(index)),
            "clip_key": row.get("clip_key", ""),
            "frame_index": self._number(row, "frame_index", frame_start),
            "temporal_slices": self.temporal_slices,
        }
