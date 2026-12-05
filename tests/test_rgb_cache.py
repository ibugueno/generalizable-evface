import csv
import tempfile
import unittest
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "PyTorch is provided by the project container")
class RGBCacheTests(unittest.TestCase):
    def test_cache_rewrites_manifest_and_dataset_reads_cached_frame(self):
        from facial_analysis.dataset import FacEventReconstructionDataset
        from scripts.data import cache_rgb_frames

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "clip_face640.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (32, 24))
            for index in range(3):
                writer.write(np.full((24, 32, 3), index * 50, dtype=np.uint8))
            writer.release()
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=["rgb_path", "target_path", "frame_start", "frame_count"],
                )
                writer.writeheader()
                writer.writerow({
                    "rgb_path": str(video), "target_path": str(root / "target.npy"),
                    "frame_start": "1", "frame_count": "1",
                })
            np.save(root / "target.npy", np.zeros((8, 8, 3), dtype=np.float32))
            output_manifest = root / "cached_manifest.csv"
            old_argv = sys.argv
            sys.argv = [
                "cache_rgb_frames.py", "--manifest", str(manifest),
                "--cache-root", str(root / "rgb_cache"),
                "--output-manifest", str(output_manifest),
                "--image-size", "16", "--num-workers", "1",
            ]
            try:
                cache_rgb_frames.main()
            finally:
                sys.argv = old_argv

            with output_manifest.open(newline="") as handle:
                row = next(csv.DictReader(handle))
            cached = Path(row["rgb_path"])
            self.assertTrue(cached.is_file())
            self.assertEqual(np.load(cached, mmap_mode="r").shape, (3, 16, 16, 3))
            dataset = FacEventReconstructionDataset(
                output_manifest, image_size=16, sequence_length=1,
                representation="tencode", event_height=8, event_width=8,
            )
            sample = dataset[0]
            self.assertEqual(tuple(sample["rgb"].shape), (1, 3, 16, 16))
            self.assertGreater(float(sample["rgb_target"].mean()), 0.1)


if __name__ == "__main__":
    unittest.main()
