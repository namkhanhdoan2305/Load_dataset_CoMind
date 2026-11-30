"""Unit + sparse integration fixtures for the pilot (no OpenCV/GPU required)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from comind_loader import pilot


RID = "8ee6c694-38be-4a90-ad5a-75ef4449e972"


def times(start, end):
    return {"start_frame": start, "end_frame": end, "start_time": start / 30, "end_time": end / 30}


def t1(start=7):
    return {**times(start, start + 2),
            "bounding_boxes": [[10, 20, 30, 40], [714, 20, 30, 40]],
            "object_category_level_1": "mushroom"}


def t2(end=7):
    return {**times(end - 2, end), "bbox": [20, 40, 60, 80], "nouns": ["mushroom"]}


def t3(start=7, flow="rtl"):
    return {**times(start, start + 2),
            "bbox": [714 if flow == "rtl" else 10, 20, 30, 40],
            "object_category_level_1": "mushroom", "delivering_flow": flow, "skip": False}


class AnnotationGeometryTests(unittest.TestCase):
    def test_released_formats_map_to_same_local_box(self):
        one = pilot.parse_event("T1", RID, "000007", t1())
        two = pilot.parse_event("T2", RID, "000007", t2())
        three = pilot.parse_event("T3", RID, "000007", t3())
        left_three = pilot.parse_event("T3", RID, "000007", t3(flow="ltr"))
        self.assertEqual([target.view for target in one.targets], ["helper", "leader"])
        self.assertEqual(two.targets[0].view, "helper")
        self.assertEqual(three.targets[0].view, "leader")
        self.assertEqual(left_three.targets[0].view, "helper")
        for event in (one, two, three, left_three):
            for target in event.targets:
                self.assertEqual(target.normalized_xyxy, tuple(v / 704 for v in (10, 20, 40, 60)))
        self.assertEqual(two.frame, two.end_frame)
        self.assertEqual(one.frame, one.start_frame)
        self.assertEqual(three.frame, three.start_frame)

    def test_view_and_geometry_are_explicit(self):
        with self.assertRaisesRegex(ValueError, "divider"):
            pilot.parse_event("T1", RID, "000007", {**t1(), "bounding_boxes": [[700, 20, 30, 40], [714, 20, 30, 40]]})
        with self.assertRaisesRegex(ValueError, "expected leader"):
            pilot.parse_event("T3", RID, "000007", {**t3(), "bbox": [10, 20, 30, 40]})
        with self.assertRaisesRegex(ValueError, "nonpositive"):
            pilot.parse_event("T2", RID, "000007", {**t2(), "bbox": [10, 20, 0, 40]})
        clipped = pilot.parse_event("T2", RID, "000007", {**t2(), "bbox": [-10, 20, 30, 40]}).targets[0]
        self.assertTrue(clipped.clipped)
        self.assertEqual(clipped.normalized_xyxy[0], 0)

    def test_exact_frame_clock_and_causal_floor(self):
        event = pilot.parse_event("T1", RID, "000007", t1())
        pilot.validate_event_clock(event, 30, 20)
        with self.assertRaisesRegex(ValueError, "time/frame mismatch"):
            pilot.validate_event_clock(event, 25, 20)
        with self.assertRaisesRegex(ValueError, "key disagrees"):
            pilot.parse_event("T1", RID, "000008", t1())
        self.assertEqual(pilot.causal_frame(7, 30), (6, .2))
        self.assertEqual(pilot.causal_frame(6, 30), (6, .2))
        self.assertEqual(pilot.causal_frame(0, 30), (0, 0))
        self.assertEqual(pilot.causal_frame(6, 29.97), (5, .2))

    def test_iou_strict_threshold_and_native_normalization(self):
        a = (0, 0, 1, 1)
        b = (0, 0, 1, .5)
        self.assertEqual(pilot.iou(a, b), .5)
        event = pilot.parse_event("T1", RID, "000007", t1())
        row = pilot._base_row(event, event.targets[0], "exact")
        row.update(native_width=1408, native_height=1408)
        norm = pilot.normalize_prediction([20, 40, 80, 120], 1408, 1408)
        pilot._score(row, [({"label": "NOT mushroom", "score": .99}, norm)], 0, 1)
        self.assertEqual(row["best_iou"], 1)
        self.assertTrue(row["hit"])
        self.assertEqual(row["pred_label"], "NOT mushroom")  # class agnostic

    def test_sampling_deterministic_and_balanced(self):
        events = []
        for task, fn in (("T1", t1), ("T2", t2), ("T3", t3)):
            events.extend(pilot.parse_event(task, RID, f"{i:06d}", fn(i)) for i in range(5, 15))
        selection = pilot.sample_events(events, 7, 42)
        self.assertEqual(selection, pilot.sample_events(list(reversed(events)), 7, 42))
        self.assertEqual([e.task for e in selection], ["T1", "T2", "T3", "T1", "T2", "T3", "T1"])
        self.assertEqual(len(set(selection)), 7)


class FakeImage:
    shape = (1408, 1408, 3)

    def __init__(self, view, frame):
        self.view, self.frame = view, frame


class FakeCapture:
    def __init__(self, path):
        self.frame = 0
        self.view = "leader" if "leader" in path else "helper"

    def isOpened(self):
        return True

    def get(self, prop):
        return {1: 30, 2: 20, 3: self.frame, 4: (self.frame - 1) / 30 * 1000}[prop]

    def set(self, prop, frame):
        assert prop == 3
        self.frame = frame
        return True

    def read(self):
        image = FakeImage(self.view, self.frame)
        self.frame += 1
        return True, image

    def release(self):
        pass


class FakeCV2:
    VideoCapture = FakeCapture
    CAP_PROP_FPS = 1
    CAP_PROP_FRAME_COUNT = 2
    CAP_PROP_POS_FRAMES = 3
    CAP_PROP_POS_MSEC = 4


class FakeModel:
    info = {"object_classes": ["OTHER"]}

    def __init__(self):
        self.keys = []

    def predict_batch(self, images):
        results = []
        for image in images:
            self.keys.append((image.view, image.frame))
            if image.view == "leader" and image.frame == 6:
                results.append(None)  # missing graph (must count as a miss)
            else:
                results.append(([{"box": [20, 40, 80, 120], "label": "OTHER",
                                  "score": .9, "class_id": 0, "model_detection_index": 0}], []))
        return results


class PilotIntegrationTest(unittest.TestCase):
    def test_sparse_deduplication_and_missing_graph_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            ann = root / "annotations"
            ann.mkdir(parents=True)
            contents = {"T1": {"000007": t1()}, "T2": {"000007": t2()},
                        "T3": {"000007": t3(), "000009": {"skip": True}, "000010": None,
                               "000011": {**t3(start=11), "bbox": [10, 20, 30, 40]}}}
            for task, name in pilot.FILES.items():
                (ann / name).write_text(json.dumps({"data": {RID: contents[task]}}))
            manifest = {"files": [{"path": f"mp4s/{view}_trimmed_sync.mp4"} for view in ("helper", "leader")]}
            work = Path(tmp) / "work"
            previous = work / RID / "mp4s/helper_trimmed_sync.mp4"
            previous.parent.mkdir(parents=True)
            previous.write_bytes(b"existing")
            model = FakeModel()

            def get_file(man, entry, dest, base_url):
                if not dest.exists():
                    dest.write_bytes(b"new")

            with patch.dict(sys.modules, {"cv2": FakeCV2}), \
                    patch.object(pilot.download, "recording_manifest", return_value=manifest), \
                    patch.object(pilot.download, "download_verified", side_effect=get_file):
                report = pilot.run_pilot(root, work, [RID], model, samples=3, batch_size=2, overlays_per_task=0)
            self.assertEqual(report["annotation_audit"]["T3"]["null_excluded"], 1)
            self.assertEqual(report["annotation_audit"]["T3"]["skip_excluded"], 1)
            self.assertEqual(report["annotation_audit"]["T3"]["invalid_excluded"], 1)
            self.assertEqual(report["sample_events"], 3)
            self.assertEqual(report["diagnostics"]["unique_requested_frames"], 4)
            self.assertEqual(report["diagnostics"]["unique_frames_pts_verified"], 4)
            self.assertEqual(report["diagnostics"]["unique_frames_attempted"], 4)
            self.assertEqual(report["diagnostics"]["unique_frames_inferred"], 3)
            self.assertEqual(len(model.keys), len(set(model.keys)))
            self.assertEqual(report["coverage"]["T1"]["exact"]["hits"], 2)
            self.assertEqual(report["coverage"]["T1"]["causal_5hz"]["evaluated"], 2)
            self.assertEqual(report["coverage"]["T1"]["causal_5hz"]["missing_graph"], 1)
            self.assertEqual(report["coverage"]["T1"]["causal_5hz"]["recall_at_iou_gt_0_5"], .5)
            self.assertEqual(report["T1_pair_coverage"]["exact"]["both_view_recall"], 1)
            self.assertEqual(report["T1_pair_coverage"]["causal_5hz"]["both_view_recall"], 0)
            self.assertEqual(previous.read_bytes(), b"existing")
            self.assertFalse((work / RID / "mp4s/leader_trimmed_sync.mp4").exists())
            self.assertTrue((root / "pilot/examples.csv").is_file())
            self.assertEqual(json.loads((root / "pilot/summary.json").read_text()), report)


if __name__ == "__main__":
    unittest.main()
