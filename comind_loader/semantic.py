"""Optional REACT++ semantic relation hypotheses for current YOLOE nodes.

REACT++ inference contract retained from the old frozen ONNX loader, which
verified against SGG-Benchmark (a6642012e66047c3544bed8784bbf9acdc87411b).
No independent node proposals are exported. Transfer an edge only when both
source endpoints match unambiguously to different current-frame YOLOE boxes.
"""

import json
from .perception import sha256_file


def box_iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1e-9)


MODEL = {"id": "maelic/REACTPlusPlus_PSG",
         "revision": "25aaf1838c3f6cee32f69a43871bab0870af4bea",
         "filename": "yolo12m/react_pp_yolo12m.onnx",
         "sha256": "38c4bdbb7e2a077131ffcbf57af726eb30574318e2344d5b4bfc1d3a48f5b2fe"}

def preprocess(bgr, size):
    """Centered letterbox, BGR→RGB, NCHW float32 /255 (upstream contract)."""
    import cv2
    import numpy as np
    height, width = bgr.shape[:2]
    gain = min(size / height, size / width)
    nw, nh = round(width * gain), round(height * gain)
    left = round((size - nw) / 2 - 0.1)
    right = round((size - nw) / 2 + 0.1)
    top = round((size - nh) / 2 - 0.1)
    bottom = round((size - nh) / 2 + 0.1)
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                               cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255
    return tensor[None], gain, left, top


def decode_predictions(boxes, relations, image_shape, transform, objects, predicates, settings):
    """Validate and retain indices while selecting boxes/relations; keep source scores."""
    import numpy as np
    boxes, relations = np.asarray(boxes), np.asarray(relations)
    if boxes.ndim != 2 or boxes.shape[1] != 6 or relations.ndim != 2 or relations.shape[1] != 5:
        raise ValueError(f"Unexpected REACT++ output shapes: {boxes.shape}, {relations.shape}")
    if not np.isfinite(boxes).all() or not np.isfinite(relations).all():
        raise ValueError("REACT++ output contains nonfinite values")
    for values in (boxes[:, 4], relations[:, :3].reshape(-1)):
        if not np.equal(values, np.floor(values)).all():
            raise ValueError("REACT++ class and endpoint indices must be integers")
    height, width = image_shape[:2]
    gain, left, top = transform
    detections = []
    for index in np.argsort(-boxes[:, 5], kind="stable"):
        x1, y1, x2, y2, class_id, score = map(float, boxes[index])
        class_id = int(class_id)
        if not 1 <= class_id <= len(objects):
            raise ValueError(f"Unknown REACT++ object class ID {class_id}")
        if score < settings["detection_threshold"]:
            continue
        box = [max(0.0, min(width, (x1 - left) / gain)),
               max(0.0, min(height, (y1 - top) / gain)),
               max(0.0, min(width, (x2 - left) / gain)),
               max(0.0, min(height, (y2 - top) / gain))]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        detections.append({"box": box, "class_id": class_id, "label": objects[class_id - 1],
                           "score": score, "model_detection_index": int(index)})
        if len(detections) == settings["max_objects"]:
            break
    kept = {d["model_detection_index"] for d in detections}
    edges = []
    for relation in relations:
        subject, obj, predicate = map(int, relation[:3])
        if not 0 <= subject < len(boxes) or not 0 <= obj < len(boxes):
            raise ValueError("REACT++ relation refers to a missing source detection")
        if not 0 <= predicate < len(predicates):
            raise ValueError(f"Unknown REACT++ predicate ID {predicate}")
        if predicate == 0 or subject == obj or subject not in kept or obj not in kept:
            continue
        if relation[3] < settings["relation_threshold"]:
            continue
        edges.append({"subject_index": subject, "object_index": obj,
                      "relation": predicates[predicate], "predicate_id": predicate,
                      "score": float(relation[4]), "triplet_score": float(relation[3])})
    edges.sort(key=lambda e: e["triplet_score"], reverse=True)
    return detections, edges[:settings["max_relations"]]


def require_cuda_provider(session):
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("REACT++ CUDA provider did not initialize; refusing silent CPU inference. "
                           "Install requirements.txt in a T4 runtime and check CUDA/cuDNN libraries.")


SEMANTIC_DEFAULTS = {
    "input_size": 640,
    "detection_threshold": 0.25,
    "relation_threshold": 0.1,
    "max_objects": 40,
    "max_relations": 100,
    "match_iou": 0.60,
    "match_margin": 0.10,
}


def transfer_relations(source_nodes, source_edges, target_nodes, min_iou=0.60, margin=0.10):
    """One-to-one reciprocal best IoU matching; ambiguous overlaps are not transferred.

    No category matching assumptions between the two vocabularies. Original
    relation and triplet scores remain REACT++ scores (not YOLOE-calibrated).
    Endpoint indices are replaced with YOLOE's current-frame indices.
    """
    if not 0 < min_iou <= 1 or not 0 < margin <= 1:
        raise ValueError("Semantic match IoU and ambiguity margin must be in (0,1]")
    if not source_nodes or not target_nodes:
        return []
    ious = [[box_iou(s["box"], t["box"]) for t in target_nodes] for s in source_nodes]

    def confident_best(scores):
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        best = order[0]
        second = scores[order[1]] if len(order) > 1 else 0.0
        if scores[best] < min_iou or scores[best] - second < margin:
            return None
        return best

    reverse = [confident_best([row[j] for row in ious]) for j in range(len(target_nodes))]
    correspondence = {}
    for i, row in enumerate(ious):
        j = confident_best(row)
        if j is not None and reverse[j] == i:
            correspondence[source_nodes[i]["model_detection_index"]] = (
                target_nodes[j]["model_detection_index"], row[j]
            )

    transferred = {}
    for edge in source_edges:
        src = correspondence.get(edge["subject_index"])
        obj = correspondence.get(edge["object_index"])
        if src is None or obj is None or src[0] == obj[0]:
            continue
        candidate = dict(edge, subject_index=src[0], object_index=obj[0], source="reactpp",
                         subject_match_iou=src[1], object_match_iou=obj[1])
        key = (src[0], obj[0], edge["predicate_id"])
        if key not in transferred or candidate["triplet_score"] > transferred[key]["triplet_score"]:
            transferred[key] = candidate
    return sorted(transferred.values(), key=lambda edge: -edge["triplet_score"])


class SemanticPerception:
    def __init__(self, settings, device_index=0):
        import onnxruntime as ort
        self.settings = {
            **SEMANTIC_DEFAULTS,
            "detection_threshold": settings.get("reactpp_detection_threshold", SEMANTIC_DEFAULTS["detection_threshold"]),
            "relation_threshold": settings.get("relation_threshold", SEMANTIC_DEFAULTS["relation_threshold"]),
            "max_objects": settings.get("reactpp_max_objects", SEMANTIC_DEFAULTS["max_objects"]),
            "max_relations": settings.get("max_relations", SEMANTIC_DEFAULTS["max_relations"]),
            "match_iou": settings.get("semantic_match_iou", SEMANTIC_DEFAULTS["match_iou"]),
            "match_margin": settings.get("semantic_match_margin", SEMANTIC_DEFAULTS["match_margin"]),
        }
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory="")
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime has no CUDA provider; choose a GPU runtime and install requirements.txt")
        model_path = settings.get("reactpp_model_path")
        if model_path is None:
            from huggingface_hub import hf_hub_download
            print(f"Downloading/loading REACT++ YOLO12m ONNX ({MODEL['revision'][:12]})", flush=True)
            model_path = hf_hub_download(MODEL["id"], MODEL["filename"], revision=MODEL["revision"])
        model_sha = sha256_file(model_path)
        if model_sha != MODEL["sha256"]:
            raise ValueError("REACT++ checkpoint SHA256 differs from the verified pinned ONNX model")
        providers = [("CUDAExecutionProvider", {"device_id": device_index}), "CPUExecutionProvider"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
        require_cuda_provider(self.session)
        self.session.disable_fallback()
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].type != "tensor(float)" or len(inputs[0].shape) != 4
                or inputs[0].shape[1:] != [3, 640, 640]
                or isinstance(inputs[0].shape[0], int) and inputs[0].shape[0] != 1):
            raise ValueError(f"Unsupported REACT++ ONNX input: {[(i.name, i.shape, i.type) for i in inputs]}")
        if {out.name for out in outputs} != {"boxes", "rels"}:
            raise ValueError(f"Unsupported REACT++ outputs: {[out.name for out in outputs]}")
        self.input_name = inputs[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        if "obj_classes" not in metadata or "rel_classes" not in metadata:
            raise ValueError("Pinned REACT++ ONNX is missing embedded class names")
        self.objects, self.predicates = json.loads(metadata["obj_classes"]), json.loads(metadata["rel_classes"])
        if not isinstance(self.objects, list) or not isinstance(self.predicates, list) or not self.objects or not self.predicates:
            raise ValueError("Invalid REACT++ vocabulary metadata")
        self.info = {
            "backend": "reactpp_onnx_yolo12m",
            "model": dict(MODEL),
            "onnx_sha256": model_sha,
            "onnxruntime_version": ort.__version__,
            "providers": self.session.get_providers(),
            "object_classes": self.objects,
            "relation_classes": self.predicates,
            "object_class_index_base": 1,
            "relation_background_index": 0,
            "settings": self.settings,
            "association": "same_frame_reciprocal_best_iou_with_ambiguity_margin",
            "score_source": "reactpp_original_scores",
        }
        import numpy as np
        import time
        started = time.monotonic()
        print("REACT++ CUDA warmup START (one blank image; no graph saved)", flush=True)
        self._predict_raw(np.full((640, 640, 3), 114, dtype=np.uint8))
        print(f"REACT++ CUDA warmup DONE, {time.monotonic() - started:.1f}s", flush=True)

    def _predict_raw(self, bgr):
        tensor, gain, left, top = preprocess(bgr, self.settings["input_size"])
        boxes, relations = self.session.run(["boxes", "rels"], {self.input_name: tensor})
        return decode_predictions(boxes, relations, bgr.shape, (gain, left, top),
                                  self.objects, self.predicates, self.settings)

    def predict(self, bgr, target_nodes):
        if not target_nodes:
            return []
        source_nodes, source_edges = self._predict_raw(bgr)
        return transfer_relations(source_nodes, source_edges, target_nodes,
                                  self.settings["match_iou"], self.settings["match_margin"])
