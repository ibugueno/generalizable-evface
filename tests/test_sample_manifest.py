import csv
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1]))


class SampleManifestTests(unittest.TestCase):
    def test_sampling_is_fixed_and_keeps_each_clip(self):
        from scripts.data import sample_manifest

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_manifest = root / "input.csv"
            output_a = root / "a.csv"
            output_b = root / "b.csv"
            rows = [
                {"clip_key": clip, "sample_id": f"{clip}:{frame}"}
                for clip in ("clip-a", "clip-b")
                for frame in range(10)
            ]
            with input_manifest.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            old_argv = sys.argv
            for output in (output_a, output_b):
                sys.argv = [
                    "sample_manifest.py", "--input-manifest", str(input_manifest),
                    "--output-manifest", str(output), "--fraction", "0.1", "--seed", "44",
                ]
                try:
                    sample_manifest.main()
                finally:
                    sys.argv = old_argv

            self.assertEqual(output_a.read_bytes(), output_b.read_bytes())
            with output_a.open(newline="") as handle:
                sampled = list(csv.DictReader(handle))
            self.assertEqual(len(sampled), 2)
            self.assertEqual({row["clip_key"] for row in sampled}, {"clip-a", "clip-b"})

    def test_prefix_sampling_keeps_contiguous_rows_per_clip(self):
        from scripts.data import sample_manifest

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_manifest = root / "input.csv"
            output_manifest = root / "prefix.csv"
            rows = [
                {"clip_key": clip, "frame_index": str(frame), "sample_id": f"{clip}:{frame}"}
                for clip in ("clip-a", "clip-b")
                for frame in range(10)
            ]
            with input_manifest.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            old_argv = sys.argv
            sys.argv = [
                "sample_manifest.py", "--input-manifest", str(input_manifest),
                "--output-manifest", str(output_manifest), "--fraction", "0.3",
                "--strategy", "prefix",
            ]
            try:
                sample_manifest.main()
            finally:
                sys.argv = old_argv

            with output_manifest.open(newline="") as handle:
                sampled = list(csv.DictReader(handle))
            self.assertEqual(
                [(row["clip_key"], row["frame_index"]) for row in sampled],
                [("clip-a", "0"), ("clip-a", "1"), ("clip-a", "2"),
                 ("clip-b", "0"), ("clip-b", "1"), ("clip-b", "2")],
            )


if __name__ == "__main__":
    unittest.main()
