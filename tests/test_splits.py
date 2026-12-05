import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))


class SplitManifestTests(unittest.TestCase):
    def test_parallel_worker_manifests_merge_without_moving_targets(self):
        from scripts.data import merge_facevent_manifests

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fields = ["sample_id", "representation", "subject_id", "split"]
            for worker, subject in enumerate(("S0001", "S0002")):
                with (root / f"pairs_tencode_worker{worker}.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerow({
                        "sample_id": f"{subject}:0",
                        "representation": "tencode",
                        "subject_id": subject,
                        "split": "train",
                    })
                with (root / f"reconstruction_manifest_tencode_worker{worker}.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerow({
                        "sample_id": f"{subject}:0:sequence",
                        "representation": "tencode",
                        "subject_id": subject,
                        "split": "train",
                    })

            old_argv = sys.argv
            sys.argv = [
                "merge_facevent_manifests.py", "--input-root", str(root),
                "--representation", "tencode",
            ]
            try:
                merge_facevent_manifests.main()
            finally:
                sys.argv = old_argv

            with (root / "pairs_tencode.csv").open(newline="") as handle:
                merged = list(csv.DictReader(handle))
            self.assertEqual(len(merged), 2)
            self.assertEqual({row["subject_id"] for row in merged}, {"S0001", "S0002"})

    def test_create_clip_split_before_representation_generation(self):
        from scripts.data import create_facevent_splits

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_root = root / "FacEvent" / "naturalistic" / "train"
            for index, subject in enumerate(("S0001", "S0002", "S0003", "S0004")):
                clip = dataset_root / "0000" / f"{index:04d}"
                clip.mkdir(parents=True)
                video = clip / f"V00_{subject}_I00000001_P0001_face640.mp4"
                video.write_bytes(b"placeholder")
                video.with_name(video.name.replace("_face640.mp4", "_face640_events.h5")).write_bytes(b"placeholder")
            output_root = root / "processed"
            old_argv = sys.argv
            sys.argv = [
                "create_facevent_splits.py", "--dataset-root", str(dataset_root),
                "--output-root", str(output_root), "--seed", "44",
                "--train-ratio", "0.5", "--val-ratio", "0.25", "--test-ratio", "0.25",
            ]
            try:
                create_facevent_splits.main()
            finally:
                sys.argv = old_argv

            with (output_root / "splits" / "clip_split.csv").open(newline="") as handle:
                clips = list(csv.DictReader(handle))
            self.assertEqual(len(clips), 4)
            self.assertEqual({row["subject_id"] for row in clips}, {"S0001", "S0002", "S0003", "S0004"})
            self.assertEqual({row["split"] for row in clips}, {"train", "val", "test"})

    def test_subjects_are_exclusive_and_small_tencode_rows_are_removed(self):
        from scripts.data import split_facevent_manifests

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_root = root / "processed"
            output_root = root / "processed_split"
            input_root.mkdir()
            rows = []
            for index, subject in enumerate(("S0001", "S0002", "S0003", "S0004")):
                target = input_root / f"{subject}.npy"
                target.write_bytes(b"array")
                target.with_suffix(".png").write_bytes(b"x" * (5000 if subject == "S0004" else 12000))
                rows.append({
                    "sample_id": f"0000/0000/V00_{subject}_I00000001_P0001:0:tencode",
                    "clip_key": f"0000/0000/V00_{subject}_I00000001_P0001_face640",
                    "target_path": str(target),
                    "rgb_path": f"{subject}.mp4",
                    "representation": "tencode",
                })
            with (input_root / "pairs_tencode.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            old_argv = sys.argv
            sys.argv = [
                "split_facevent_manifests.py",
                "--input-root", str(input_root),
                "--output-root", str(output_root),
                "--seed", "44",
                "--train-ratio", "0.5",
                "--val-ratio", "0.25",
                "--test-ratio", "0.25",
            ]
            try:
                split_facevent_manifests.main()
            finally:
                sys.argv = old_argv

            with (output_root / "pairs_tencode.csv").open(newline="") as handle:
                enriched = list(csv.DictReader(handle))
            with (output_root / "splits" / "subject_split.csv").open(newline="") as handle:
                subject_rows = list(csv.DictReader(handle))
            summary = json.loads((output_root / "splits" / "split_summary.json").read_text())

            self.assertEqual(len(enriched), 3)
            self.assertEqual(len(subject_rows), 4)
            self.assertEqual(summary["manifests"]["pairs_tencode.csv"]["tencode_png_rows_removed"], 1)
            subjects_by_split = {}
            for row in subject_rows:
                subjects_by_split.setdefault(row["split"], set()).add(row["subject_id"])
            split_values = list(subjects_by_split.values())
            for left_index, left in enumerate(split_values):
                for right in split_values[left_index + 1:]:
                    self.assertTrue(left.isdisjoint(right))
            self.assertTrue(all(row["subject_id"] in subjects_by_split[row["split"]] for row in enriched))
            for split in ("train", "val", "test"):
                self.assertTrue((output_root / f"pairs_tencode_{split}.csv").is_file())


if __name__ == "__main__":
    unittest.main()
