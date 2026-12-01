import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from comind_loader import pipeline


class LoaderPipelineTests(unittest.TestCase):
    def test_vocabulary_uses_train_only_and_ignores_skipped_labels(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "annotations").mkdir()
            rows = [
                {"object_category_level_1": "Blue_Bowl"},
                {"nouns": ["mushroom", "BLUE BOWL"]},
                {"object_category_level_1": "unseen", "skip": True},
            ]
            for filename, label in zip(pipeline.download.ANNOTATIONS, rows):
                (root / "annotations" / filename).write_text(json.dumps({"data": {
                    "train-id": {"000001": label, "000002": None},
                    "test-id": {"000001": {"object_category_level_1": "test-only-object",
                                          "nouns": ["test-only-noun"]}},
                }}))
            vocab = pipeline.build_vocabulary(root, train_ids=["train-id"])
            self.assertIn("blue bowl", vocab["classes"])
            self.assertIn("mushroom", vocab["classes"])
            self.assertNotIn("unseen", vocab["classes"])
            self.assertNotIn("test-only-object", vocab["classes"])
            self.assertNotIn("test-only-noun", vocab["classes"])
            self.assertEqual(len(vocab["classes"]), len(set(vocab["classes"])))
            self.assertEqual(vocab["classes"], sorted(vocab["classes"]))

    def test_configuration_guard(self):
        with TemporaryDirectory() as directory:
            target = Path(directory)
            pipeline.ensure_settings(target, {"backend": "yoloe", "input_size": 960})
            pipeline.ensure_settings(target, {"backend": "yoloe", "input_size": 960})
            with self.assertRaisesRegex(ValueError, "different"):
                pipeline.ensure_settings(target, {"backend": "old", "input_size": 640})

    def test_resume_status_preserves_completed_and_pending(self):
        previous = {"source_split": "train", "seed": 42, "recordings": ["a", "b"],
                    "completed": ["a"], "failed": {"b": {"stage": "graph"}},
                    "needs_review": {"a": {"clock": "unresolved"}}}
        status = pipeline.batch_status(["a", "b", "c"], "train", 42, previous)
        self.assertEqual(status["completed"], ["a"])
        self.assertEqual(status["recordings"], ["a", "b", "c"])
        self.assertEqual(status["pending"], ["b", "c"])
        self.assertIn("a", status["needs_review"])
        with self.assertRaisesRegex(ValueError, "split or seed"):
            pipeline.batch_status(["b"], "test", 42, previous)
        with self.assertRaisesRegex(ValueError, "split or seed"):
            pipeline.batch_status(["b"], "train", 7, previous)

    def test_cli_defaults_to_pilot_and_full_is_explicit(self):
        pilot = pipeline.parse_args(["pilot"])
        self.assertEqual(pilot.sessions, 3)
        self.assertEqual(pilot.pilot_samples, 60)
        self.assertEqual(pilot.weights, "yoloe-11l-seg.pt")
        self.assertEqual(pilot.imgsz, 1280)
        self.assertEqual(pilot.confidence, .10)
        self.assertEqual(pilot.nms_iou, .55)
        self.assertEqual(pilot.max_objects, 50)
        self.assertEqual(pilot.batch_size, 2)
        self.assertEqual(pilot.chunk_seconds, 60)
        self.assertEqual(pilot.split, "train")
        self.assertIsNone(pilot.hf_repo)
        self.assertFalse(pilot.keep_local)
        extract = pipeline.parse_args(["extract", "--sessions", "55", "--hf-repo", "user/comind-sgg"])
        self.assertEqual(extract.sessions, 55)
        self.assertEqual(extract.hf_repo, "user/comind-sgg")
        self.assertFalse(extract.geometry_only)
        for field in ("weights", "imgsz", "confidence", "nms_iou", "max_objects", "batch_size", "chunk_seconds"):
            self.assertEqual(getattr(extract, field), getattr(pilot, field))


if __name__ == "__main__":
    unittest.main()
