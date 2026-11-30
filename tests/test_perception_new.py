"""CPU-only contracts and mocked batching for the new YOLOE loader."""

import importlib.util
import unittest

from comind_loader.perception import (Letterbox, Perception, detection_tensor,
                                       disable_segmentation_head, head_feature_maps, validate_vocabulary)
from comind_loader.semantic import transfer_relations


def node(index, box, label="person"):
    return {"model_detection_index": index, "box": box, "label": label}


def edge(subject, obj, triplet=0.4):
    return {"subject_index": subject, "object_index": obj, "predicate_id": 1,
            "relation": "holding", "score": 0.8, "triplet_score": triplet}


class LetterboxTests(unittest.TestCase):
    def test_wide_image_exact_padding_and_round_trip(self):
        transform = Letterbox.from_shape((240, 640, 3), 960)
        self.assertEqual((transform.resized_width, transform.resized_height), (960, 360))
        self.assertEqual((transform.left, transform.top), (0, 300))
        self.assertEqual(transform.native_box([15, 330, 45, 360]), [10, 20, 30, 40])
        self.assertEqual(transform.model_box([10, 20, 30, 40]), [15, 330, 45, 360])

    def test_rounded_odd_dimensions_round_trip(self):
        for shape in [(845, 617, 3), (617, 845, 3), (1937, 1079, 3)]:
            with self.subTest(shape=shape):
                transform = Letterbox.from_shape(shape, 960)
                corners = [1.3, 2.2, shape[1] - 1.1, shape[0] - 1.5]
                for a, b in zip(transform.native_box(transform.model_box(corners)), corners):
                    self.assertAlmostEqual(a, b)
                self.assertEqual(transform.native_box([-20, -20, 1100, 1100]),
                                 [0, 0, shape[1], shape[0]])

    def test_padding_does_not_create_false_native_box(self):
        transform = Letterbox.from_shape((240, 640, 3), 960)
        self.assertEqual(transform.native_box([15, 0, 45, 120]), [10, 0, 30, 0])


class FakeTensor:
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)

    def __getitem__(self, index):
        b, c, a = index
        assert b == a == slice(None)
        assert isinstance(c, slice) and c.start is None
        return FakeTensor((self.shape[0], c.stop, self.shape[2]))


class HooksTests(unittest.TestCase):
    def test_head_input_references_survive_list_mutation(self):
        maps = [FakeTensor((2, 64, 120, 120)),
                FakeTensor((2, 128, 60, 60)),
                FakeTensor((2, 256, 30, 30)),
                FakeTensor((2, 40, 512))]
        captures = head_feature_maps((maps,), 3)
        old = maps[0]
        maps[0] = FakeTensor((2, 40, 120, 120))
        self.assertIs(captures[0], old)
        self.assertEqual([x.shape[1] for x in captures], [64, 128, 256])

    def test_reject_missing_or_unexpected_feature_maps(self):
        for args in [(), ([],), ([FakeTensor((1, 2, 3))] * 3,)]:
            with self.assertRaisesRegex(RuntimeError, "feature"):
                head_feature_maps(args, 3)

    def test_raw_prediction_ignores_mask_channels_and_prototypes(self):
        prediction = FakeTensor((2, 4 + 40 + 32, 18900))
        proto = FakeTensor((2, 32, 240, 240))
        decoded = detection_tensor(((prediction, proto), ["raw outputs"]), 2, 44, 18900)
        self.assertEqual(decoded.shape, (2, 44, 18900))
        self.assertEqual(detection_tensor((prediction, None), 2, 44, 18900, 32).shape, decoded.shape)
        with self.assertRaisesRegex(RuntimeError, "raw detection tensor"):
            detection_tensor((prediction, None), 2, 44, 18900, 31)

    def test_reject_unexpected_raw_prediction(self):
        for shape in [(2, 18900, 44), (2, 43, 18900), (1, 44, 18900), (2, 44, 300)]:
            with self.assertRaisesRegex(RuntimeError, "raw detection tensor"):
                detection_tensor(FakeTensor(shape), 2, 44, 18900)


class VocabularyTests(unittest.TestCase):
    def test_order_not_sorted_or_deduplicated(self):
        self.assertEqual(validate_vocabulary(["bowl", "person", "coffee mug"]),
                         ["bowl", "person", "coffee mug"])
        for values in ["person", [], [" person"], ["a", "A"], [""]]:
            with self.assertRaises(ValueError):
                validate_vocabulary(values)


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.source = [node(10, [0, 0, 10, 10]), node(4, [20, 20, 40, 40])]
        self.target = [node(0, [20, 20, 40, 40], "tumbler"), node(1, [0, 0, 10, 10])]
        self.edges = [edge(10, 4)]

    def test_transfer_preserves_direction_scores_and_target_ids(self):
        transferred = transfer_relations(self.source, self.edges, self.target)
        self.assertEqual(len(transferred), 1)
        self.assertEqual((transferred[0]["subject_index"], transferred[0]["object_index"]), (1, 0))
        self.assertEqual(transferred[0]["source"], "reactpp")
        self.assertEqual(transferred[0]["score"], 0.8)
        self.assertEqual(transferred[0]["triplet_score"], 0.4)
        self.assertEqual(transferred[0]["subject_match_iou"], 1)

    def test_unmatched_subject_or_object_does_not_create_edge(self):
        self.assertEqual(transfer_relations(self.source, self.edges, self.target[:1]), [])
        self.assertEqual(transfer_relations(self.source, self.edges, []), [])

    def test_ambiguous_same_target_or_source_dropped(self):
        duplicate_target = self.target + [node(2, [0, 0, 10, 10])]
        duplicate_source = self.source + [node(7, [0, 0, 10, 10])]
        self.assertEqual(transfer_relations(self.source, self.edges, duplicate_target), [])
        self.assertEqual(transfer_relations(duplicate_source, self.edges, self.target), [])

    def test_overlap_below_threshold_dropped(self):
        target = [self.target[0], node(1, [0, 0, 6, 6])]
        self.assertEqual(transfer_relations(self.source, self.edges, target), [])

    def test_duplicate_edges_use_highest_triplet_and_self_edges_ignored(self):
        edges = self.edges + [edge(10, 4, .9), edge(10, 10, .95)]
        transferred = transfer_relations(self.source, edges, self.target)
        self.assertEqual(len(transferred), 1)
        self.assertEqual(transferred[0]["triplet_score"], .9)


class BatchTests(unittest.TestCase):
    def test_batches_order_and_semantic_disabled_unchanged_proposals(self):
        model = object.__new__(Perception)
        model.settings = {"batch_size": 2}
        model.semantic = None
        batches = []

        def detections(images):
            batches.append(images)
            return [[dict(node(0, [0, 0, 1, 1]), visual_embedding=[1.0, 0.0],
                          class_scores=[0.7, 0.3], score=0.7, class_id=0, label=image)]
                    for image in images]

        model._predict_chunk = detections
        images = ["a", "b", "c", "d", "e"]
        first = model.predict_batch(images)
        self.assertEqual(batches, [["a", "b"], ["c", "d"], ["e"]])
        self.assertEqual([row[0][0]["label"] for row in first], images)
        self.assertTrue(all(not row[1] for row in first))
        calls = []

        class FakeSemantic:
            def predict(self, image, nodes):
                calls.append((image, nodes[0]["label"]))
                return [{"relation": image}]

        model.semantic = FakeSemantic()
        second = model.predict_batch(images)
        self.assertEqual([row[0] for row in first], [row[0] for row in second])
        self.assertEqual(calls, [(im, im) for im in images])
        self.assertEqual(model.predict_batch([]), [])

    def test_batch_output_size_mismatch_fails(self):
        model = object.__new__(Perception)
        model.settings = {"batch_size": 2}
        model.semantic = None
        model._predict_chunk = lambda images: []
        with self.assertRaisesRegex(RuntimeError, "output count"):
            model.predict_batch(["a"])


@unittest.skipUnless(all(importlib.util.find_spec(n) for n in ("torch", "torchvision", "numpy", "cv2")),
                     "Optional synthetic torch/vision test requires image-model runtime")
class SyntheticTensorTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("ultralytics"), "Requires pinned Ultralytics")
    def test_bbox_only_head_is_identical_to_original_detection_branch(self):
        import torch
        import ultralytics
        from ultralytics.nn.modules.head import YOLOESegment

        head = YOLOESegment(nc=2, nm=4, npr=16, embed=512, with_bn=True,
                           ch=(16, 32, 64)).eval()
        head.stride = torch.tensor([8., 16., 32.])
        maps = [torch.randn(2, 16, 4, 4), torch.randn(2, 32, 2, 2), torch.randn(2, 64, 1, 1)]
        prompt = torch.randn(2, 2, 512)
        mask_calls = []
        handle = head.proto.register_forward_pre_hook(lambda *args: mask_calls.append(True))
        with torch.inference_mode():
            original = head(list(maps), prompt)[0][:, :6]
            disable_segmentation_head(head, ultralytics.__version__)
            bbox_only = head(list(maps), prompt)[0]
        handle.remove()
        self.assertEqual(mask_calls, [True])
        self.assertTrue(torch.equal(original, bbox_only))

    def test_batched_detector_native_coordinates_roi_and_score_vectors(self):
        import numpy as np
        import torch
        import torchvision

        # Synthetic raw detection tensors and known, nonzero feature maps.
        # No downloaded model, actual tensor decoding and ROIAlign behavior.
        model = object.__new__(Perception)
        model.torch, model.ops = torch, torchvision.ops
        model.device, model.dtype = torch.device("cpu"), torch.float32
        model.names = ["person", "bowl"]
        model.settings = {"batch_size": 2, "input_size": 32, "detection_threshold": .2,
                          "nms_iou": .7, "agnostic_nms": True, "max_objects": 80}
        model.channels, model.strides = [1, 1], [8, 16]
        model.semantic = None
        forward_calls = []

        def forward(batch):
            forward_calls.append(tuple(batch.shape))
            # Two identical boxes under different preferred labels: retain
            # one via agnostic NMS and preserve its *entire* raw class vector.
            pred = torch.tensor([
                [16, 16, 8, 8, .8, .1],
                [16, 16, 8, 8, .2, .7],
                [16, 16, 4, 4, .04, .12],
            ]).T.unsqueeze(0).expand(batch.shape[0], -1, -1)
            # Distinct constant descriptors across both batch index and scale.
            maps = (torch.stack([torch.full((1, 4, 4), 3.), torch.full((1, 4, 4), 4.)]),
                    torch.stack([torch.full((1, 2, 2), 4.), torch.full((1, 2, 2), 3.)]))
            return pred, maps

        model._forward = forward
        wide = np.zeros((16, 32, 3), dtype=np.uint8)
        tall = np.zeros((32, 16, 3), dtype=np.uint8)
        results = model.predict_batch([wide, tall])
        self.assertEqual(forward_calls, [(2, 3, 32, 32)])
        self.assertEqual([len(result[0]) for result in results], [1, 1])
        a, b = [row[0][0] for row in results]
        self.assertEqual(a["box"], [12, 4, 20, 12])
        self.assertEqual(b["box"], [4, 12, 12, 20])
        for detection in [a, b]:
            self.assertEqual(detection["model_detection_index"], 0)
            self.assertEqual(detection["class_id"], 0)
            self.assertEqual(detection["label"], "person")
            self.assertAlmostEqual(detection["score"], .8)
            self.assertAlmostEqual(detection["class_scores"][0], .8)
            self.assertAlmostEqual(detection["class_scores"][1], .1)
        for detection, expected in [(a, [.6, .8]), (b, [.8, .6])]:
            for value, target in zip(detection["visual_embedding"], expected):
                self.assertAlmostEqual(value, target, places=6)


if __name__ == "__main__":
    unittest.main()
