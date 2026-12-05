import csv
import json
import tempfile
import unittest
from pathlib import Path


class TemporalManifestTests(unittest.TestCase):
    def test_temporal_paths_are_causal_and_left_padded(self):
        from scripts.data.build_temporal_tencode_manifest import build_rows

        rows = [
            {"clip_key": "clip-b", "frame_index": "1", "target_path": "b1.npy"},
            {"clip_key": "clip-a", "frame_index": "2", "target_path": "a2.npy"},
            {"clip_key": "clip-a", "frame_index": "0", "target_path": "a0.npy"},
            {"clip_key": "clip-b", "frame_index": "0", "target_path": "b0.npy"},
        ]

        output = build_rows(rows, group_column="clip_key", temporal_slices=3)
        by_key = {(row["clip_key"], row["frame_index"]): row for row in output}
        self.assertEqual(json.loads(by_key[("clip-a", "0")]["event_sequence_paths"]), ["", "", "a0.npy"])
        self.assertEqual(json.loads(by_key[("clip-a", "2")]["event_sequence_paths"]), ["", "a0.npy", "a2.npy"])
        self.assertEqual(json.loads(by_key[("clip-b", "1")]["event_sequence_paths"]), ["", "b0.npy", "b1.npy"])

    def test_cli_writes_added_columns(self):
        from scripts.data import build_temporal_tencode_manifest

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.csv"
            target = root / "output.csv"
            with source.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["clip_key", "frame_index", "target_path"])
                writer.writeheader()
                writer.writerows([
                    {"clip_key": "clip", "frame_index": "0", "target_path": "zero.npy"},
                ])
            rows = [{"clip_key": "clip", "frame_index": "0", "target_path": "zero.npy"}]
            enriched = build_temporal_tencode_manifest.build_rows(rows, group_column="clip_key", temporal_slices=2)
            self.assertEqual(json.loads(enriched[0]["event_sequence_paths"]), ["", "zero.npy"])


if __name__ == "__main__":
    unittest.main()
