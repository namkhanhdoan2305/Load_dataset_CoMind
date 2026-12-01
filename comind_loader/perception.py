"""Frozen text-prompted YOLOE bbox inference and same-forward object features.

The PyTorch YOLOE detection/segmentation head receives a list of multi-scale
neck feature maps (one BCHW tensor per detection scale, followed by or passed
alongside the text prompt embeddings). Capture those inputs before the head
can overwrite the list with predictions. Pool the surviving detection boxes
in letterboxed coordinates over these same feature maps; no second vision
encoder, mask reconstruction, or image/feature files are needed.

Upstream contracts:
https://docs.ultralytics.com/reference/nn/tasks/#ultralytics.nn.tasks.YOLOEModel.predict
https://docs.ultralytics.com/reference/nn/modules/head/#ultralytics.nn.modules.head.YOLOESegment
https://docs.ultralytics.com/reference/models/yolo/model/#ultralytics.models.yolo.model.YOLOE
"""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path


ULTRALYTICS_VERSION = "8.3.159"
# Official Ultralytics assets v8.3.0, checked against the downloaded checkpoint
# and text encoder during the local CPU smoke test.
OFFICIAL_WEIGHTS_SHA256 = {
    "yoloe-11m-seg.pt": "785199b7cc75a5f4041dec15782a4b8a4105e5a34d7ffb287a0a10781724c5bd",
    "yoloe-11l-seg.pt": "a993fb0fc7c8830939ae14e6434a925dd1179428158c2761482eb8a8d8a3699f",
}
TEXT_ENCODER_ASSET = "mobileclip_blt.ts"
TEXT_ENCODER_SHA256 = "a67804d1b0f07b8b9a20c1761ec0847f34660f5fa338ec70e8f3fce68ed95e54"


DEFAULT_SETTINGS = {
    "weights": "yoloe-11l-seg.pt",
    "input_size": 1280,
    "detection_threshold": 0.10,
    "max_objects": 50,
    "batch_size": 2,
    "device": "0",
    "half": True,
    "semantic": True,
    "nms_iou": 0.55,
    "agnostic_nms": True,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Letterbox:
    height: int
    width: int
    size: int
    resized_height: int
    resized_width: int
    left: int
    top: int

    @classmethod
    def from_shape(cls, shape, size):
        height, width = map(int, shape[:2])
        if min(height, width, size) <= 0:
            raise ValueError("Image dimensions and YOLOE input size must be positive")
        gain = min(size / height, size / width)
        nh, nw = max(1, round(height * gain)), max(1, round(width * gain))
        return cls(height, width, size, nh, nw,
                   round((size - nw) / 2 - 0.1), round((size - nh) / 2 - 0.1))

    def native_box(self, box):
        """Invert the *actual* rounded resize and padding, clipping to image bounds."""
        def x(value):
            return max(0.0, min(float(self.width), (value - self.left) * self.width / self.resized_width))

        def y(value):
            return max(0.0, min(float(self.height), (value - self.top) * self.height / self.resized_height))

        x1, y1, x2, y2 = box
        return [x(x1), y(y1), x(x2), y(y2)]

    def model_box(self, box):
        """Map native xyxy into the exact input coordinate system for feature pooling."""
        x1, y1, x2, y2 = box
        sx, sy = self.resized_width / self.width, self.resized_height / self.height
        return [x1 * sx + self.left, y1 * sy + self.top,
                x2 * sx + self.left, y2 * sy + self.top]

    def prepare(self, bgr):
        import cv2
        import numpy as np
        if bgr.shape != (self.height, self.width, 3) or bgr.dtype != np.uint8:
            raise ValueError("YOLOE expects native-resolution uint8 BGR images (H,W,3)")
        resized = cv2.resize(bgr, (self.resized_width, self.resized_height), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(
            resized, self.top, self.size - self.top - self.resized_height,
            self.left, self.size - self.left - self.resized_width,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        # BGR to RGB; the model receives BCHW float /255.
        return np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))


def head_feature_maps(args, count):
    """Freeze the list references (not copies): the detection head replaces its entries."""
    if not args or not isinstance(args[0], (list, tuple)) or len(args[0]) < count:
        raise RuntimeError("YOLOE detection head no longer receives the expected neck feature pyramid")
    maps = tuple(args[0][:count])
    if any(getattr(f, "ndim", None) != 4 for f in maps):
        raise RuntimeError("YOLOE neck feature maps must be BCHW tensors")
    return maps


def detection_tensor(output, batch, channels, anchors, extra_channels=None):
    """Extract the decoded box/class tensor; ignore all mask coefficients/prototypes."""
    # YOLOE-11 segmentation returns (predictions, auxiliary outputs) or
    # ((predictions, prototypes), auxiliary outputs), depending on release.
    while isinstance(output, (tuple, list)) and output:
        output = output[0]
    if (getattr(output, "ndim", None) != 3 or output.shape[0] != batch
            or output.shape[1] < channels or output.shape[2] != anchors
            or (extra_channels is not None and output.shape[1] != channels + extra_channels)):
        raise RuntimeError(f"Unsupported YOLOE raw detection tensor shape: {getattr(output, 'shape', None)}")
    return output[:, :channels, :]


def disable_segmentation_head(head, ultralytics_version):
    """Use the unchanged detection branch, without computing mask coefficients/prototypes.

    In the pinned release, YOLOESegment.forward computes the mask branch
    independently, calls YOLOEDetect.forward(self, x, text) for its boxes
    and scores, then concatenates the mask coefficients. Binding that same
    superclass method bypasses only this unused work. Guard the version
    since later YOLOESegment implementations may override _inference.
    """
    from ultralytics.nn.modules.head import YOLOEDetect, YOLOESegment

    if ultralytics_version != ULTRALYTICS_VERSION:
        raise RuntimeError(f"BBox-only YOLOE head is verified for ultralytics=={ULTRALYTICS_VERSION}; install the pinned version")
    if type(head) is YOLOESegment:
        head.forward = YOLOEDetect.forward.__get__(head, type(head))
    elif type(head) is not YOLOEDetect:
        raise RuntimeError("Unexpected YOLOE head implementation")


def validate_vocabulary(vocabulary):
    if isinstance(vocabulary, (str, bytes)):
        raise ValueError("YOLOE vocabulary must be an ordered sequence of unique names")
    names = list(vocabulary)
    if not names or any(not isinstance(n, str) or not n.strip() or n != n.strip() for n in names):
        raise ValueError("YOLOE vocabulary requires nonempty, trimmed class names")
    if len({n.casefold() for n in names}) != len(names):
        raise ValueError("YOLOE vocabulary contains duplicate names")
    return names


class Perception:
    """Predict batches of in-memory BGR frames with a fixed text vocabulary.

    Each output is (detections, semantic_edges) for exactly one input frame.
    Only current YOLOE detections become nodes; REACT++ may supply relation
    hypotheses about matched objects but never adds nodes.
    """

    def __init__(self, settings, vocabulary):
        import torch
        import ultralytics
        import torchvision
        from ultralytics import YOLOE
        from ultralytics.utils.downloads import attempt_download_asset

        if ultralytics.__version__ != ULTRALYTICS_VERSION:
            raise RuntimeError(f"Install ultralytics=={ULTRALYTICS_VERSION} for the verified bbox-only YOLOE contract")
        self.settings = {**DEFAULT_SETTINGS, **settings}
        self.names = validate_vocabulary(vocabulary)
        size = self.settings["input_size"]
        if type(size) is not int or size <= 0:
            raise ValueError("input_size must be a positive integer")
        for key in ("max_objects", "batch_size"):
            if type(self.settings[key]) is not int or self.settings[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("detection_threshold", "nms_iou"):
            if not 0 <= self.settings[key] <= 1:
                raise ValueError(f"{key} must be between 0 and 1")

        device = str(self.settings["device"])
        if device.isdigit():
            device = f"cuda:{device}"
        if device == "cpu":
            if self.settings["half"] or self.settings["semantic"]:
                raise ValueError("Explicit CPU smoke mode requires half=False and semantic=False")
        elif not device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("YOLOE requires a working CUDA GPU by default; no silent CPU fallback")
        elif device == "cuda":
            device = f"cuda:{torch.cuda.current_device()}"
        self.device = torch.device(device)
        self.torch = torch
        self.ops = torchvision.ops
        self.dtype = torch.float16 if self.settings["half"] else torch.float32

        weight_file = Path(attempt_download_asset(str(self.settings["weights"])))
        if not weight_file.is_file() or weight_file.suffix != ".pt":
            raise RuntimeError("YOLOE requires a downloadable or local .pt checkpoint")
        weight_sha = sha256_file(weight_file)
        expected_sha = self.settings.get(
            "weights_sha256",
            OFFICIAL_WEIGHTS_SHA256.get(str(self.settings["weights"])),
        )
        if expected_sha is not None and weight_sha != expected_sha:
            raise ValueError("YOLOE checkpoint SHA256 differs from the expected weights hash")
        wrapper = YOLOE(str(weight_file))
        self.net = wrapper.model.to(self.device).float().eval()
        self.head = self.net.model[-1]
        if (self.head.__class__.__name__ not in {"YOLOEDetect", "YOLOESegment"}
                or getattr(self.head, "end2end", False) or hasattr(self.head, "lrpc")
                or getattr(self.head, "is_fused", False)):
            raise RuntimeError("Use an unfused, text-prompt YOLOE-11/v8 checkpoint (not prompt-free or YOLO26)")
        self.strides = [int(v) for v in self.head.stride.cpu().tolist()]
        if len(self.strides) != self.head.nl or not self.strides or any(s <= 0 or size % s for s in self.strides):
            raise ValueError("YOLOE input_size must be divisible by every detection-head stride")

        # Check the exact official text encoder asset before get_text_pe loads
        # it. This encoder is used once on class names, never on input images.
        text_sha = sha256_file(attempt_download_asset(TEXT_ENCODER_ASSET))
        if text_sha != TEXT_ENCODER_SHA256:
            raise ValueError("MobileCLIP text encoder SHA256 differs from the verified asset")
        # Text embeddings are computed once, not from per-frame crops or GT.
        with torch.inference_mode():
            prompt = wrapper.get_text_pe(self.names)
            if not torch.isfinite(prompt).all():
                raise RuntimeError("YOLOE text prompt embeddings contain nonfinite values")
            wrapper.set_classes(self.names, prompt)
        if int(self.head.nc) != len(self.names):
            raise RuntimeError("YOLOE head class count disagrees with the fixed vocabulary")
        self.net.to(dtype=self.dtype)
        disable_segmentation_head(self.head, ultralytics.__version__)
        # In some Ultralytics releases .pe is a plain tensor rather than a buffer.
        if isinstance(getattr(self.net, "pe", None), torch.Tensor):
            self.net.pe = self.net.pe.to(device=self.device, dtype=self.dtype)

        # The forward hook runs on the exact head that receives the neck tensors.
        # Keep it active for a single forward only, so stale maps cannot leak.
        self._feature_maps = None
        print(f"YOLOE {self.device} warmup START (one blank tensor, no data saved)", flush=True)
        blank = torch.full((1, 3, size, size), 114 / 255, device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            output, maps = self._forward(blank)
            self.channels = [int(f.shape[1]) for f in maps]
            self.feature_dim = sum(self.channels)
            # Also validate that the ROIAlign kernel works on this GPU build.
            self._pool(maps, [[0, size / 4, size / 4, 3 * size / 4, 3 * size / 4]])
        del blank, output, maps
        self.info = {
            "backend": "yoloe_pytorch",
            "weights": str(self.settings["weights"]),
            "model_sha256": weight_sha,
            "ultralytics_version": str(ultralytics.__version__),
            "text_encoder": {"backend": "mobileclip:blt_text_only", "asset": TEXT_ENCODER_ASSET,
                             "sha256": text_sha, "prompt_dimension": int(prompt.shape[-1])},
            "torch_version": str(torch.__version__),
            "torchvision_version": str(torchvision.__version__),
            "device": str(self.device),
            "half": bool(self.settings["half"]),
            "object_classes": list(self.names),
            "class_names": list(self.names),
            "object_class_index_base": 0,
            "class_scores": {"order": "object_classes", "meaning": "raw_YOLOE_sigmoid_scores_not_softmax_or_calibrated"},
            "input_size": size,
            "preprocessing": "square_centered_letterbox_bgr_to_rgb_uint8_div255_v1",
            "nms": {"iou": self.settings["nms_iou"], "agnostic": self.settings["agnostic_nms"],
                    "score": "highest_class_sigmoid_score",
                    "detection_threshold": self.settings["detection_threshold"],
                    "max_objects": self.settings["max_objects"],
                    "rationale": "class_agnostic_reduces_duplicate_open_vocabulary_proposals"},
            "feature_schema": "yoloe_neck_multiscale_roialign_mean_l2_v1",
            "feature_dim": self.feature_dim,
            "visual_embedding_dim": self.feature_dim,
            "visual_embedding": {
                "source": "pre_forward_inputs_of_final_yoloe_head",
                "neck_layer_indices": list(self.head.f),
                "strides": self.strides,
                "channels": self.channels,
                "dimension": self.feature_dim,
                "pooling": "roi_align_3x3_sampling_ratio_2_aligned_true_spatial_mean",
                "coordinate_system": "letterboxed_xyxy_clipped_to_native_image_region",
                "concat_order": "head_input_order",
                "normalization": "concat_l2",
                "dtype": "float32",
            },
            "segmentation": "mask_branch_bypassed_not_computed_or_stored",
            "relation_classes": [],
            "semantic": None,
        }
        print(f"YOLOE {self.device} warmup DONE: {self.feature_dim}D object features, {len(self.names)} classes", flush=True)

        self.semantic = None
        if self.settings["semantic"]:
            from .semantic import SemanticPerception
            self.semantic = SemanticPerception(self.settings, self.device.index or 0)
            self.info["semantic"] = self.semantic.info
            self.info["relation_classes"] = list(self.semantic.predicates)

    def _capture(self, module, args):
        if self._feature_maps is not None:
            raise RuntimeError("YOLOE detection head invoked multiple times in a single forward")
        self._feature_maps = head_feature_maps(args, module.nl)

    def _forward(self, batch):
        self._feature_maps = None
        handle = self.head.register_forward_pre_hook(self._capture)
        try:
            output = self.net(batch)
            maps = self._feature_maps
            if maps is None:
                raise RuntimeError("YOLOE head feature hook did not fire")
            size = self.settings["input_size"]
            for i, (f, stride) in enumerate(zip(maps, self.strides)):
                if f.shape[0] != batch.shape[0] or tuple(f.shape[2:]) != (size // stride, size // stride):
                    raise RuntimeError(f"Unexpected YOLOE scale {i} shape {tuple(f.shape)} for stride {stride}")
                if f.device != batch.device:
                    raise RuntimeError("YOLOE feature tensors are not on the inference device")
            anchors = sum(int(f.shape[2] * f.shape[3]) for f in maps)
            pred = detection_tensor(output, batch.shape[0], 4 + len(self.names), anchors,
                                    extra_channels=0)
            return pred, maps
        finally:
            handle.remove()
            self._feature_maps = None

    def _pool(self, maps, rois):
        t = self.torch
        if [int(f.shape[1]) for f in maps] != self.channels:
            raise RuntimeError("YOLOE feature channel schema changed")
        if not rois:
            return []
        boxes = t.tensor(rois, device=self.device, dtype=t.float32)
        # Same-forward maps, all proposals pooled together on the GPU. FP32
        # pooling avoids precision/overflow issues in half-precision inference.
        parts = [self.ops.roi_align(f.float(), boxes, output_size=(3, 3), spatial_scale=1.0 / stride,
                                    sampling_ratio=2, aligned=True).mean((2, 3))
                 for f, stride in zip(maps, self.strides)]
        vectors = t.cat(parts, dim=1)
        norms = t.linalg.vector_norm(vectors, dim=1, keepdim=True)
        if not t.isfinite(vectors).all() or not (norms > 0).all() or not t.isfinite(norms).all():
            raise RuntimeError("YOLOE ROI features are nonfinite or zero; refusing invalid embeddings")
        return (vectors / norms).cpu().tolist()

    def _proposals(self, raw):
        """YOLOE decoded xywh + prompt scores -> float32 post-NMS xyxy rows."""
        t = self.torch
        raw = raw.T.float()
        if not t.isfinite(raw).all():
            raise RuntimeError("YOLOE returned nonfinite detection predictions")
        class_predictions = raw[:, 4:]
        if not ((class_predictions >= 0) & (class_predictions <= 1)).all():
            raise RuntimeError("YOLOE returned class sigmoid scores outside [0,1]")
        scores, classes = class_predictions.max(1)
        select = scores >= self.settings["detection_threshold"]
        xywh, scores, classes, class_scores = raw[select, :4], scores[select], classes[select], class_predictions[select]
        if not scores.numel():
            return []
        center, radius = xywh[:, :2], xywh[:, 2:] / 2
        boxes = t.cat((center - radius, center + radius), dim=1)
        valid = (radius > 0).all(dim=1)
        boxes, scores, classes, class_scores = boxes[valid], scores[valid], classes[valid], class_scores[valid]
        if self.settings["agnostic_nms"]:
            keep = self.ops.nms(boxes, scores, self.settings["nms_iou"])
        else:
            keep = self.ops.batched_nms(boxes, scores, classes, self.settings["nms_iou"])
        keep = keep[:self.settings["max_objects"]]
        return t.cat((boxes[keep], scores[keep, None], classes[keep, None].float(),
                      class_scores[keep]), dim=1).cpu().tolist()

    def _predict_chunk(self, images):
        import numpy as np
        t = self.torch
        transforms = [Letterbox.from_shape(im.shape, self.settings["input_size"]) for im in images]
        array = np.stack([transform.prepare(im) for transform, im in zip(transforms, images)])
        with t.inference_mode():
            batch = t.from_numpy(array).to(device=self.device, dtype=self.dtype).div_(255)
            raw, maps = self._forward(batch)
            detections, flat_nodes, rois = [], [], []
            for bi, transform in enumerate(transforms):
                nodes = []
                for x1, y1, x2, y2, score, class_id, *class_scores in self._proposals(raw[bi]):
                    box = transform.native_box((x1, y1, x2, y2))
                    if box[2] <= box[0] or box[3] <= box[1]:
                        continue
                    class_id = int(class_id)
                    if not 0 <= class_id < len(self.names) or not math.isfinite(score):
                        raise RuntimeError("YOLOE returned an invalid detection class or score")
                    node = {"box": box, "class_id": class_id, "label": self.names[class_id],
                            "score": score, "model_detection_index": len(nodes), "class_scores": class_scores}
                    nodes.append(node)
                    flat_nodes.append(node)
                    rois.append([bi, *transform.model_box(box)])
                detections.append(nodes)
            features = self._pool(maps, rois)
            if len(features) != len(flat_nodes):
                raise RuntimeError("YOLOE object feature count disagrees with detections")
            for node, vector in zip(flat_nodes, features):
                node["visual_embedding"] = vector
        return detections

    def predict_batch(self, images):
        """Bound memory by batch_size, preserve source order and native pixel boxes."""
        images = list(images)
        results = []
        for start in range(0, len(images), self.settings["batch_size"]):
            chunk = images[start:start + self.settings["batch_size"]]
            detections = self._predict_chunk(chunk)
            if len(detections) != len(chunk):
                raise RuntimeError("YOLOE output count disagrees with input frames")
            for image, nodes in zip(chunk, detections):
                # Semantic mode is downstream only; cannot change detector proposals.
                edges = self.semantic.predict(image, nodes) if self.semantic is not None else []
                results.append((nodes, edges))
        return results
