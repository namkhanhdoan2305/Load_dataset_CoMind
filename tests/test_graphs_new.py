"""Graph stream unit tests without detector weights or real GPU inference."""

import gzip
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from comind_loader import graphs

try:
    import numpy as np
except ImportError:
    np = None


SETTINGS = {"graph_fps": 5, "tracking_fps": 5, "chunk_seconds": 2,
            "batch_size": 4, "backend": "yoloe_hybrid"}


class FakeVideo:
    def __init__(self, path, tracking_fps):
        self.fps, self.frames = 30, 243
        self.tracking_fps = tracking_fps
        self.samples = (self.frames - 1) * tracking_fps // self.fps + 1

    def read_batch(self, start, stop):
        images = [SimpleNamespace(shape=(1408, 1920, 3), sample=i) for i in range(start, stop)]
        samples = [{"sample_index": i, "source_frame_index": i * self.fps // self.tracking_fps,
                    "time_s": i / self.tracking_fps, "time_us": i * 1_000_000 // self.tracking_fps,
                    "source_pts_us": i * 1_000_000 // self.tracking_fps,
                    "pts_verified": True, "source_width": 1920, "source_height": 1408}
                   for i in range(start, stop)]
        return images, samples

    def close(self):
        pass


class FakePerception:
    def __init__(self, on_batch=None, empty=False):
        self.calls = []
        self.on_batch = on_batch
        self.empty = empty

    def predict_batch(self, images):
        assert all(image.shape == (1408, 1920, 3) for image in images), "Source image resized before inference"
        self.calls.append([image.sample for image in images])
        if self.on_batch:
            self.on_batch()
        output = []
        for image in images:
            i = image.sample
            first = {"box": [100 + i, 100, 180 + i, 180], "class_id": int(i >= 3),
                     "label": "bowl" if i < 3 else "cup", "score": 0.8,
                     "visual_embedding": [1, 0, -0.1], "class_scores": [0.8, 0.2] if i < 3 else [0.2, 0.8]}
            second = {"box": [185 + i, 100, 265 + i, 180], "class_id": 0,
                      "label": "bowl", "score": 0.95,
                      "visual_embedding": [0, 1, -0.1], "class_scores": [0.95, 0.05]}
            detections = [] if self.empty else [second] if i == 2 else (
                [second, first] if i % 2 else [first, second])
            for di, detection in enumerate(detections):
                detection["model_detection_index"] = di
            edges = []
            if len(detections) == 2:
                edges = [{"subject_index": detections.index(first), "object_index": detections.index(second),
                          "relation": "next to", "score": 0.7, "source": "reactpp"}]
            output.append((detections, edges))
        return output


class GeometryAndRecoveryTests(unittest.TestCase):
    def test_geometry_only_edges_are_numeric_not_semantic_claims(self):
        nodes = [{"id": "leader:1", "box": [0, 0, 40, 40]},
                 {"id": "leader:2", "box": [0, 0, 20, 20]},
                 {"id": "leader:3", "box": [90, 90, 100, 100]}]
        edges = graphs.geometry_edges(nodes, 100, 100)
        self.assertEqual(len(edges), 2)
        a, b = edges
        self.assertEqual(a["source"], "geometry")
        self.assertEqual(a["relation"], "spatial_neighbor")
        self.assertAlmostEqual(a["dx"], -0.1)
        self.assertAlmostEqual(a["dy"], -0.1)
        self.assertAlmostEqual(a["center_distance"], math.sqrt(0.02))
        self.assertAlmostEqual(a["iou"], 0.25)
        self.assertAlmostEqual(a["subject_containment"], 0.25)
        self.assertAlmostEqual(a["object_containment"], 1)
        self.assertAlmostEqual(a["subject_object_area_ratio"], 4)
        self.assertAlmostEqual(b["subject_object_area_ratio"], 0.25)
        self.assertNotIn("score", a)

    def test_recovery_without_features_checks_identity_and_removes_orphan(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / "recordings/r/graphs/leader"
            progress = graphs.recover_stream(folder, "identity")
            self.assertFalse(progress["complete"])
            graph = folder / "graphs.jsonl.gz"
            graph.write_bytes(b"interrupted append")
            features = folder / "features"
            features.mkdir()
            orphan = features / "chunk-000000.npy"
            orphan.write_bytes(b"uncommitted")
            with self.assertRaisesRegex(ValueError, "configuration/source changed"):
                graphs.recover_stream(folder, "new_identity")
            self.assertTrue(orphan.exists())
            graphs.recover_stream(folder, "identity")
            self.assertEqual(graph.stat().st_size, 0)
            self.assertFalse(orphan.exists())


class ReaderTests(unittest.TestCase):
    def test_native_frames_seek_only_on_resume_and_check_actual_pts(self):
        constants = SimpleNamespace(CAP_PROP_FPS=1, CAP_PROP_FRAME_COUNT=2, CAP_PROP_POS_FRAMES=3,
                                    CAP_PROP_POS_MSEC=4)
        class Capture:
            def __init__(self, path):
                self.position, self.seeks, self.bad_pts = 0, [], False
            def isOpened(self):
                return True
            def get(self, key):
                return {1: 30, 2: 243, 3: self.position,
                        4: (self.position - 1) / 30 * 1000 + 10 * self.bad_pts}[key]
            def set(self, key, value):
                self.seeks.append(value)
                self.position = value
                return True
            def grab(self):
                self.position += 1
                return True
            def read(self):
                self.position += 1
                return True, SimpleNamespace(shape=(1408, 1920, 3))
            def release(self):
                pass
        constants.VideoCapture = Capture
        with mock.patch.dict("sys.modules", {"cv2": constants}):
            reader = graphs.VideoReader("unused.mp4", 5)
            images, samples = reader.read_batch(10, 14)
            self.assertEqual(reader.capture.seeks, [60])
            self.assertEqual([s["source_frame_index"] for s in samples], [60, 66, 72, 78])
            self.assertEqual([s["source_pts_us"] for s in samples], [2000000, 2200000, 2400000, 2600000])
            self.assertEqual(images[0].shape, (1408, 1920, 3))
            reader.read_batch(14, 16)
            self.assertEqual(reader.capture.seeks, [60])
            reader.capture.bad_pts = True
            with self.assertRaisesRegex(RuntimeError, "CFR"):
                reader.read_batch(16, 17)
            reader.close()


    def test_real_mp4_native_decode_and_seek(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("OpenCV and NumPy required for MP4 test")
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "test.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (96, 64))
            if not writer.isOpened():
                self.skipTest("Local OpenCV build lacks the MP4 encoder")
            try:
                for i in range(42):
                    writer.write(np.full((64, 96, 3), i * 5, dtype=np.uint8))
            finally:
                writer.release()
            reader = graphs.VideoReader(path, 5)
            try:
                self.assertEqual(reader.samples, 7)
                images, samples = reader.read_batch(3, 7)
                self.assertEqual([s["source_frame_index"] for s in samples], [18, 24, 30, 36])
                self.assertEqual([s["source_pts_us"] for s in samples], [600000, 800000, 1000000, 1200000])
                self.assertTrue(all(image.shape == (64, 96, 3) for image in images))
                self.assertLess(abs(float(images[0].mean()) - 90), 8)  # lossy codec
            finally:
                reader.close()


@unittest.skipIf(np is None, "NumPy required for FP16 embedding shards")
class StreamTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.recording = Path(self.temp.name) / "recordings/r"
        self.folder = self.recording / "graphs/leader"

    def extract(self, model, deadline=float("inf"), settings=None):
        return graphs.extract_view("unused.mp4", self.folder, settings or SETTINGS, "hash-video",
                                   "leader", model, deadline, reader_class=FakeVideo)

    def rows(self):
        with gzip.open(self.folder / "graphs.jsonl.gz", "rt") as handle:
            return [json.loads(line) for line in handle]

    def test_exact_grid_detections_and_binary_features(self):
        model = FakePerception()
        progress = self.extract(model)
        self.assertTrue(progress["complete"])
        self.assertEqual(progress["graph_count"], 41)
        self.assertEqual(progress["expected_graph_count"], 41)
        self.assertEqual(progress["node_count"], 81)
        self.assertTrue(all(len(batch) <= SETTINGS["batch_size"] for batch in model.calls))
        self.assertEqual([i for batch in model.calls for i in batch], list(range(41)))
        rows = self.rows()
        self.assertEqual([row["sample_index"] for row in rows], list(range(41)))
        self.assertEqual([row["source_frame_index"] for row in rows], list(range(0, 241, 6)))
        self.assertEqual([row["time_us"] for row in rows], [i * 200000 for i in range(41)])
        self.assertTrue(all(row["image_width"] == 1920 and row["image_height"] == 1408 for row in rows))
        for row in rows:
            features = graphs.read_features(self.recording, row)
            scores = graphs.read_class_scores(self.recording, row)
            self.assertEqual(features.dtype, np.float16)
            self.assertEqual(scores.dtype, np.float16)
            self.assertEqual(features.shape, (len(row["nodes"]), 3))
            self.assertEqual(scores.shape, (len(row["nodes"]), 2))
            for node, feature, score in zip(row["nodes"], features, scores):
                self.assertNotIn("visual_embedding", node)
                self.assertNotIn("class_scores", node)
                self.assertAlmostEqual(float(score[node["class_id"]]), node["score"], places=3)
                self.assertEqual(node["id"], "leader:1" if feature[0] else "leader:2")
            semantic = [edge for edge in row["edges"] if edge["source"] == "reactpp"]
            if row["sample_index"] == 2:
                self.assertEqual([node["id"] for node in row["nodes"]], ["leader:2"])
                self.assertEqual(semantic, [])
            else:
                self.assertEqual(semantic[0]["subject"], "leader:1")
                self.assertEqual(semantic[0]["object"], "leader:2")
        # Appearance + box allows the first track's class change across a gap.
        self.assertEqual(next(node["label"] for node in rows[3]["nodes"] if node["id"] == "leader:1"), "cup")
        graphs.verify_feature_shards(self.folder)
        calls = list(model.calls)
        self.extract(model)
        self.assertEqual(model.calls, calls)

    def test_deadline_flushes_processed_batch_and_resumes_without_duplicate_inference(self):
        clock = [0]
        def tick():
            clock[0] += 1
        first = FakePerception(on_batch=tick)
        with mock.patch.object(graphs.time, "monotonic", side_effect=lambda: clock[0]):
            partial = self.extract(first, deadline=2)
        self.assertFalse(partial["complete"])
        self.assertEqual(partial["next_sample"], 8)
        self.assertEqual(first.calls, [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(len(self.rows()), 8)
        # Simulate crash after append, but before checkpoint publication.
        with (self.folder / "graphs.jsonl.gz").open("ab") as handle:
            handle.write(b"interrupted")
        (self.folder / "features/class-scores-000001.npy").write_bytes(b"uncommitted")
        model = FakePerception()
        status = self.extract(model)
        self.assertTrue(status["complete"])
        self.assertEqual([i for batch in model.calls for i in batch], list(range(8, 41)))
        self.assertEqual([row["sample_index"] for row in self.rows()], list(range(41)))
        self.assertEqual({node["id"] for node in self.rows()[8]["nodes"]}, {"leader:1", "leader:2"})

    def test_committed_corrupt_class_shard_is_rejected(self):
        self.extract(FakePerception())
        shard = self.folder / "features/class-scores-000001.npy"
        with shard.open("r+b") as handle:
            handle.write(b"bad")
        with self.assertRaisesRegex(ValueError, "feature shard hash mismatch"):
            self.extract(FakePerception())

    def test_missing_embedding_shard_is_rejected(self):
        self.extract(FakePerception())
        (self.folder / "features/chunk-000001.npy").unlink()
        with self.assertRaisesRegex(ValueError, "feature shard hash mismatch"):
            self.extract(FakePerception())

    def test_committed_corrupt_graph_is_rejected(self):
        self.extract(FakePerception())
        with (self.folder / "graphs.jsonl.gz").open("r+b") as handle:
            handle.write(b"bad")
        with self.assertRaisesRegex(ValueError, "graph hash mismatch"):
            self.extract(FakePerception())

    def test_empty_detections_have_no_ghosts_and_valid_empty_shards(self):
        progress = self.extract(FakePerception(empty=True))
        self.assertTrue(progress["complete"])
        self.assertEqual(progress["node_count"], 0)
        self.assertEqual(progress["edge_count"], 0)
        self.assertEqual(progress["graph_count"], 41)
        for row in self.rows():
            self.assertEqual(row["nodes"], [])
            self.assertEqual(graphs.read_features(self.recording, row).shape, (0, 0))

    def test_incomplete_batch_does_not_advance_checkpoint(self):
        class Broken(FakePerception):
            def predict_batch(self, images):
                result = super().predict_batch(images)
                return result[:-1] if len(self.calls) == 4 else result
        with self.assertRaisesRegex(ValueError, "incomplete prediction batch"):
            self.extract(Broken())
        progress = json.loads((self.folder / "progress.json").read_text())
        self.assertEqual(progress["next_sample"], 10)
        self.assertEqual(len(self.rows()), 10)
        self.assertTrue(self.extract(FakePerception())["complete"])


    def test_fixed_model_dims_are_visible_even_when_prediction_is_empty(self):
        settings = {**SETTINGS, "model_identity": {"feature_dim": 3, "object_classes": ["bowl", "cup"]}}
        progress = self.extract(FakePerception(empty=True), settings=settings)
        self.assertEqual(progress["feature_dim"], 3)
        self.assertEqual(progress["class_score_dim"], 2)
        first = self.rows()[0]
        self.assertEqual(graphs.read_features(self.recording, first).shape, (0, 3))
        self.assertEqual(graphs.read_class_scores(self.recording, first).shape, (0, 2))

    def test_invalid_candidate_scores_are_rejected_before_commit(self):
        class Broken(FakePerception):
            def predict_batch(self, images):
                result = super().predict_batch(images)
                result[0][0][0]["class_scores"] = [0.1, 0.9]
                return result
        with self.assertRaisesRegex(ValueError, "Invalid class scores"):
            self.extract(Broken())
        progress = json.loads((self.folder / "progress.json").read_text())
        self.assertEqual(progress["next_sample"], 0)
        self.assertEqual(progress["graph_count"], 0)

    def test_tracking_stride_retains_features_for_resume_without_extra_graphs(self):
        settings = {**SETTINGS, "tracking_fps": 10}
        progress = self.extract(FakePerception(), settings=settings)
        self.assertTrue(progress["complete"])
        self.assertEqual(progress["graph_count"], 41)
        self.assertEqual(progress["next_sample"], 81)
        self.assertEqual([row["sample_index"] for row in self.rows()], list(range(0, 81, 2)))
        self.assertGreater(progress["feature_count"], progress["node_count"])

    def test_appearance_distinguishes_crossing_objects(self):
        tracker = graphs.AppearanceTracker()
        def det(box, vector):
            return {"box": box, "class_id": 0, "_appearance": np.array(vector, dtype=np.float16)}
        initial = tracker.update([det([0, 0, 20, 20], [1, 0]), det([15, 0, 35, 20], [0, 1])], 0.0)
        crossed = tracker.update([det([15, 0, 35, 20], [1, 0]), det([0, 0, 20, 20], [0, 1])], 0.2)
        self.assertEqual([t["track_id"] for t in initial], [1, 2])
        self.assertEqual([t["track_id"] for t in crossed], [1, 2])


if __name__ == "__main__":
    unittest.main()
