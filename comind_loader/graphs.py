"""Causal view-local graph extraction with native BGR batches and resumable features.

The gzip stream is a sequence of independently compressed members. Each
checkpoint commits its graph byte prefix and FP16 feature shard checksums
together; an interrupted append can be discarded without touching the prefix.
No masks, predictions of unobserved nodes, or semantic claims from boxes.
"""

import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time

from .clock import clock_id, microseconds


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def graph_identity(settings, video_hash, view):
    return fingerprint({"settings": settings, "video_hash": video_hash, "view": view})


def _atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump({k: v for k, v in data.items() if not k.startswith("_")}, handle,
                  separators=(",", ":"), allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _recording(folder):
    folder = Path(folder)
    if folder.parent.name != "graphs":
        raise ValueError("Expected a recording-relative graphs/<view> output directory")
    return folder.parent.parent


def _feature_path(folder, chunk):
    return Path(folder) / "features" / f"chunk-{chunk:06d}.npy"


def _class_score_path(folder, chunk):
    return Path(folder) / "features" / f"class-scores-{chunk:06d}.npy"


def _resolve_feature(recording, reference, view=None):
    reference = Path(reference)
    if reference.is_absolute() or ".." in reference.parts:
        raise ValueError(f"Invalid recording-relative feature path: {reference}")
    if view is not None and reference.parts[:3] != ("graphs", view, "features"):
        raise ValueError(f"Feature reference is outside the graph's view: {reference}")
    return Path(recording) / reference


def _load_array(path, mmap_mode=None):
    import numpy as np
    array = np.load(path, allow_pickle=False, mmap_mode=mmap_mode)
    if array.ndim != 2 or array.dtype != np.float16:
        raise ValueError(f"Invalid FP16 feature shard: {path}")
    return array


def verify_feature_shards(folder, progress=None):
    """Validate every committed shard's exact bytes, FP16 shape, and manifest."""
    folder = Path(folder)
    if progress is None:
        progress = json.loads((folder / "progress.json").read_text(encoding="utf-8"))
    shards = progress["feature_shards"]
    if len(shards) != progress["next_chunk"]:
        raise ValueError(f"Missing committed feature shard entries: {folder}")
    feature_count = 0
    for index, shard in enumerate(shards):
        path = _feature_path(folder, index)
        class_path = _class_score_path(folder, index)
        for file, entry, dim in ((path, shard, progress["feature_dim"]),
                                 (class_path, shard["class_scores"], progress["class_score_dim"])):
            if entry["path"] != file.relative_to(_recording(folder)).as_posix():
                raise ValueError(f"Feature shard manifest path mismatch: {file}")
            if not file.is_file() or file.stat().st_size != entry["bytes"] or _file_hash(file) != entry["sha256"]:
                raise ValueError(f"Committed feature shard hash mismatch or missing file: {file}")
            array = _load_array(file, mmap_mode="r")
            if list(array.shape) != entry["shape"]:
                raise ValueError(f"Feature shard shape mismatch: {file}")
            if array.shape[0] and array.shape[1] != dim:
                raise ValueError(f"Inconsistent feature dimension: {file}")
        if shard["shape"][0] != shard["class_scores"]["shape"][0]:
            raise ValueError(f"Embedding and class-score shard lengths differ: {path}")
        feature_count += shard["shape"][0]
    if feature_count != progress["feature_count"] or feature_count < progress["node_count"]:
        raise ValueError(f"Incorrect feature count in checkpoint: {folder}")
    return shards


def _read_node_array(recording, graph, field, dim):
    import numpy as np
    arrays = {}
    features = []
    for node in graph["nodes"]:
        reference = node[field]
        path = _resolve_feature(recording, reference, graph.get("view"))
        if path not in arrays:
            arrays[path] = _load_array(path, mmap_mode="r")
        index = node["feature_index"]
        if type(index) is not int or not 0 <= index < len(arrays[path]):
            raise ValueError(f"Feature index out of range: {path}:{index}")
        if graph.get(dim) and arrays[path].shape[1] != graph[dim]:
            raise ValueError(f"Feature dimension disagrees with graph metadata: {path}")
        features.append(arrays[path][index])
    if not features:
        return np.empty((0, graph.get(dim) or 0), dtype=np.float16)
    return np.stack(features)


def read_features(recording, graph):
    """Return a float16 visual-embedding matrix in graph['nodes'] order."""
    return _read_node_array(recording, graph, "feature_file", "feature_dim")


def read_class_scores(recording, graph):
    """Return a float16 matrix of raw per-vocabulary sigmoid scores in node order."""
    return _read_node_array(recording, graph, "class_score_file", "class_score_dim")


def recover_stream(folder, identity):
    """Check committed graph/feature bytes, discard only an uncommitted suffix."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint, graph = folder / "progress.json", folder / "graphs.jsonl.gz"
    digest = hashlib.sha256()
    if checkpoint.exists():
        progress = json.loads(checkpoint.read_text(encoding="utf-8"))
        if progress["identity"] != identity:
            raise ValueError(f"Graph configuration/source changed: use a new output directory ({folder})")
    else:
        if graph.exists() and graph.stat().st_size:
            raise ValueError(f"Existing graph without a checkpoint: {graph}")
        progress = {
            "identity": identity, "committed_bytes": 0, "sha256": digest.hexdigest(),
            "next_chunk": 0, "next_sample": 0, "next_id": 1, "carry": [],
            "last_time_s": -1, "graph_count": 0, "node_count": 0, "edge_count": 0,
            "feature_shards": [], "feature_count": 0, "feature_dim": None,
            "class_score_dim": None, "complete": False,
        }
        _atomic_json(checkpoint, progress)
    committed = progress["committed_bytes"]
    if not graph.exists():
        if committed:
            raise ValueError(f"Missing committed graph stream: {graph}")
        graph.touch()
    if type(committed) is not int or not 0 <= committed <= graph.stat().st_size:
        raise ValueError(f"Truncated committed graph stream: {graph}")
    with graph.open("rb") as handle:
        remaining = committed
        while remaining:
            block = handle.read(min(1024 * 1024, remaining))
            if not block:
                raise ValueError(f"Truncated committed graph stream: {graph}")
            digest.update(block)
            remaining -= len(block)
    if digest.hexdigest() != progress["sha256"]:
        raise ValueError(f"Committed graph hash mismatch: {graph}")
    verify_feature_shards(folder, progress)
    if graph.stat().st_size > committed:
        if progress["complete"]:
            raise ValueError(f"Unexpected data after complete graph stream: {graph}")
        with graph.open("r+b") as handle:
            handle.truncate(committed)
            handle.flush()
            os.fsync(handle.fileno())
    # The only file that an in-flight commit could have created: safe to overwrite.
    if not progress["complete"]:
        for orphan in (_feature_path(folder, progress["next_chunk"]),
                       _class_score_path(folder, progress["next_chunk"])):
            orphan.unlink(missing_ok=True)
            orphan.with_suffix(".npy.tmp").unlink(missing_ok=True)
    progress["_hash_state"] = digest
    return progress


def box_iou(a, b):
    intersection = _intersection(a, b)
    return intersection / max(_area(a) + _area(b) - intersection, 1e-9)


def _area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _diag(box):
    return math.hypot(box[2] - box[0], box[3] - box[1])


def _normalize(vector):
    import numpy as np
    vector = np.asarray(vector, dtype=np.float32)
    length = np.linalg.norm(vector)
    return vector / length if length > 0 else vector


class AppearanceTracker:
    """Greedy one-to-one matching with appearance, predicted box and class prior.

    State is causal and view-local. The class is a soft prior because open-
    vocabulary detections may change labels. No ghosts enter a graph when an
    object is absent. Bounded-gap state and feature references survive resume.
    """

    def __init__(self, carry=(), next_id=1, *, max_gap_seconds=1.0,
                 iou_threshold=0.10, appearance_threshold=0.65):
        self.tracks = list(carry)
        self.next_id = next_id
        self.max_gap_seconds = float(max_gap_seconds)
        self.iou_threshold = float(iou_threshold)
        self.appearance_threshold = float(appearance_threshold)
        if not (0 < self.max_gap_seconds < math.inf and
                0 <= self.iou_threshold <= 1 and -1 <= self.appearance_threshold <= 1):
            raise ValueError("Invalid tracker thresholds")

    def update(self, detections, timestamp):
        import numpy as np
        timestamp = float(timestamp)
        active = []
        for track in self.tracks:
            age = timestamp - track["last_detection_s"]
            if age <= 0:
                raise ValueError("Tracker timestamp must follow carried state")
            if age <= self.max_gap_seconds + 1e-9:
                active.append(track)

        appearances = [_normalize(det["_appearance"]) for det in detections]
        similarities = (np.stack(appearances) @ np.stack([t["_appearance"] for t in active]).T
                        if detections and active else None)
        candidates = []
        for ti, track in enumerate(active):
            age = timestamp - track["last_detection_s"]
            predicted = [x + v * age for x, v in zip(track["box"], track["velocity"])]
            if _area(predicted) <= 0:
                predicted = track["box"]
            for di, detection in enumerate(detections):
                box = detection["box"]
                iou = max(box_iou(box, predicted), 0.85 * box_iou(box, track["box"]))
                distance = math.dist(_center(box), _center(predicted)) / max(_diag(box), _diag(predicted), 1.0)
                appearance = max(-1.0, min(1.0, float(similarities[di, ti])))
                # Appearance can bridge motion/no overlap; do not match identical-
                # looking objects at arbitrary distances across the frame.
                if iou < self.iou_threshold and not (appearance >= self.appearance_threshold and distance <= 1.5):
                    continue
                score = (0.55 * max(appearance, 0) + 0.30 * iou
                         + 0.10 / (1 + distance)
                         + 0.05 * (detection["class_id"] == track["class_id"]))
                if score >= 0.25:
                    candidates.append((score, di, ti))

        matched, used = {}, set()
        for _, di, ti in sorted(candidates, key=lambda item: (-item[0], item[1], item[2])):
            if di not in matched and ti not in used:
                matched[di] = ti
                used.add(ti)

        visible = []
        for di, detection in enumerate(detections):
            old = active[matched[di]] if di in matched else None
            if old is None:
                track_id, velocity = self.next_id, [0.0] * 4
                self.next_id += 1
            else:
                track_id = old["track_id"]
                dt = timestamp - old["last_detection_s"]
                velocity = [0.5 * v + 0.5 * (new - previous) / dt for v, new, previous
                            in zip(old["velocity"], detection["box"], old["box"])]
            track = dict(detection, track_id=track_id, velocity=velocity,
                         last_detection_s=timestamp, _appearance=appearances[di])
            visible.append(track)
        self.tracks = visible + [track for ti, track in enumerate(active) if ti not in used]
        return visible

    def carry(self):
        return [{k: v for k, v in track.items() if not k.startswith("_")} for track in self.tracks]


def _restore_tracker(folder, progress, settings):
    import numpy as np
    carry, arrays = [], {}
    shards = {item["path"]: item for item in progress["feature_shards"]}
    seen = set()
    for item in progress["carry"]:
        ref = item["feature_file"]
        track_id = item["track_id"]
        if (ref not in shards or item["class_score_file"] != shards[ref]["class_scores"]["path"]
                or type(track_id) is not int or not 1 <= track_id < progress["next_id"]
                or track_id in seen):
            raise ValueError("Invalid carried track or feature reference in tracker checkpoint")
        seen.add(track_id)
        path = _resolve_feature(_recording(folder), ref, folder.name)
        if path not in arrays:
            arrays[path] = _load_array(path, mmap_mode="r")
        index = item["feature_index"]
        if type(index) is not int or not 0 <= index < len(arrays[path]):
            raise ValueError(f"Invalid feature reference in tracker checkpoint: {path}")
        carry.append(dict(item, _appearance=_normalize(np.asarray(arrays[path][index]))))
    options = settings.get("tracker", {})
    return AppearanceTracker(carry, progress["next_id"],
                             **{k: options[k] for k in ("max_gap_seconds", "iou_threshold",
                                                       "appearance_threshold") if k in options})


def geometry_edges(nodes, width, height, *, neighbors=4, radius=0.35):
    """Directed spatial-neighbor edges; dx/dy = object center minus subject center.

    All spatial coordinates/areas are normalized to source dimensions. These
    are box measurements, NOT estimates of touching/holding/behind semantics.
    """
    centers = [_center(node["box"]) for node in nodes]
    areas = [_area(node["box"]) for node in nodes]
    edges = []
    for i, subject in enumerate(nodes):
        candidates = []
        for j, obj in enumerate(nodes):
            if i == j:
                continue
            dx = (centers[j][0] - centers[i][0]) / width
            dy = (centers[j][1] - centers[i][1]) / height
            distance = math.hypot(dx, dy)
            intersection = _intersection(subject["box"], obj["box"])
            if distance > radius and intersection <= 0:
                continue
            candidates.append((distance, j, dx, dy, intersection))
        for distance, j, dx, dy, intersection in sorted(candidates)[:neighbors]:
            edges.append({
                "subject": subject["id"], "object": nodes[j]["id"],
                "source": "geometry", "relation": "spatial_neighbor",
                "dx": dx, "dy": dy, "center_distance": distance,
                "iou": intersection / (areas[i] + areas[j] - intersection),
                "subject_area_fraction": areas[i] / (width * height),
                "object_area_fraction": areas[j] / (width * height),
                "subject_object_area_ratio": areas[i] / areas[j],
                "subject_containment": intersection / areas[i],
                "object_containment": intersection / areas[j],
            })
    return edges


class VideoReader:
    """Sequentially sample a CFR video; no pre-inference resizing or image files."""

    def __init__(self, path, tracking_fps):
        import cv2
        self.cv2 = cv2
        self.capture = cv2.VideoCapture(str(path))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        raw_frames = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if (not self.capture.isOpened() or not math.isfinite(self.fps)
                or self.fps < tracking_fps or not math.isfinite(raw_frames) or raw_frames <= 0):
            self.capture.release()
            raise ValueError(f"Invalid video metadata or tracking FPS exceeds source FPS: {path}")
        self.frames = int(raw_frames)
        self.tracking_fps = tracking_fps
        self.samples = math.floor((self.frames - 1) * tracking_fps / self.fps + 1e-9) + 1
        self.cursor = 0

    def read_batch(self, start, stop):
        """Decode [start, stop) sampled frames at native size and verify actual PTS."""
        images, metadata = [], []
        if not 0 <= start < stop <= self.samples:
            raise ValueError("Invalid sampled frame interval")
        for sample_index in range(start, stop):
            source_index = math.floor(sample_index * self.fps / self.tracking_fps + 1e-9)
            # On resume jump to the first sample; between batches keep decoding
            # sequentially to avoid repeated expensive random-keyframe seeking.
            if sample_index == start and (source_index < self.cursor or source_index - self.cursor > math.ceil(self.fps / self.tracking_fps)):
                if not self.capture.set(self.cv2.CAP_PROP_POS_FRAMES, source_index):
                    raise RuntimeError(f"Failed to seek source frame {source_index}")
                self.cursor = source_index
            while self.cursor < source_index:
                if not self.capture.grab():
                    raise RuntimeError(f"Failed to skip source frame {self.cursor}")
                self.cursor += 1
            ok, image = self.capture.read()
            if not ok or image is None:
                raise RuntimeError(f"Failed to decode source frame {source_index}")
            self.cursor += 1
            pts_s = self.capture.get(self.cv2.CAP_PROP_POS_MSEC) / 1000
            actual_pos = self.capture.get(self.cv2.CAP_PROP_POS_FRAMES)
            if (not math.isfinite(actual_pos) or abs(actual_pos - (source_index + 1)) > 0.5
                    or not math.isfinite(pts_s) or pts_s < 0
                    or abs(pts_s - source_index / self.fps) > 0.001):
                raise RuntimeError(f"Decoder timestamp/frame disagrees with CFR at frame {source_index}: "
                                   f"PTS={pts_s}s, expected={source_index / self.fps}s; inspect source")
            height, width = image.shape[:2]
            grid_us = round(sample_index * 1_000_000 / self.tracking_fps)
            pts_us = microseconds(pts_s)
            if pts_us > grid_us + 1000:
                raise RuntimeError("Decoded frame would expose a future image on the graph grid")
            images.append(image)
            metadata.append({
                "sample_index": sample_index, "source_frame_index": source_index,
                "time_s": grid_us / 1_000_000, "time_us": grid_us,
                "source_pts_us": pts_us, "pts_verified": True,
                "source_width": width, "source_height": height,
            })
        return images, metadata

    def close(self):
        self.capture.release()


def _validate_settings(settings):
    graph_fps = settings["graph_fps"]
    tracking_fps = settings["tracking_fps"]
    batch_size, chunk_seconds = settings["batch_size"], settings["chunk_seconds"]
    if (any(type(x) is not int or x <= 0 for x in (graph_fps, tracking_fps, batch_size, chunk_seconds))
            or tracking_fps % graph_fps):
        raise ValueError("FPS, batch size and chunk duration must be positive integers; tracking FPS a graph FPS multiple")
    if settings["backend"] not in ("yoloe_hybrid", "yoloe_geometry"):
        raise ValueError(f"Unsupported graph backend: {settings['backend']}")
    neighbors, radius = settings.get("geometry_neighbors", 4), settings.get("geometry_radius", 0.35)
    if type(neighbors) is not int or neighbors < 0 or not math.isfinite(radius) or radius < 0:
        raise ValueError("Invalid geometry neighborhood parameters")
    return tracking_fps // graph_fps


def _model_shape(settings):
    identity = settings.get("model_identity", {})
    dim = identity.get("feature_dim")
    classes = identity.get("object_classes", settings.get("vocabulary", {}).get("classes"))
    if dim is not None and (type(dim) is not int or dim <= 0):
        raise ValueError("Invalid configured visual embedding dimension")
    if classes is not None and (not isinstance(classes, list) or not classes
                                or len(classes) != len(set(classes))):
        raise ValueError("Invalid configured object vocabulary")
    return dim, classes


def _verify_sample(sample, image, sample_index, reader, settings):
    height, width = image.shape[:2]
    expected_us = round(sample_index * 1_000_000 / settings["tracking_fps"])
    frame = math.floor(sample_index * reader.fps / settings["tracking_fps"] + 1e-9)
    if (sample["sample_index"] != sample_index or sample["source_frame_index"] != frame
            or sample["time_us"] != expected_us or microseconds(sample["time_s"]) != expected_us
            or sample["source_width"] != width or sample["source_height"] != height
            or not sample["pts_verified"] or abs(sample["source_pts_us"] - microseconds(frame / reader.fps)) > 1000
            or not 0 <= sample["source_pts_us"] <= expected_us + 1000):
        raise ValueError(f"Invalid sample/time/size contract at sampled frame {sample_index}")


def _prepare_detections(detections, width, height, feature_path, class_path,
                        vectors, scores, feature_dim, class_dim, classes):
    import numpy as np
    prepared, seen = [], set()
    for detection in detections:
        box = [float(value) for value in detection["box"]]
        score = float(detection["score"])
        class_id, model_index = int(detection["class_id"]), int(detection["model_detection_index"])
        if (len(box) != 4 or not all(math.isfinite(value) for value in box) or
                not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height or
                not 0 <= score <= 1 or class_id < 0 or model_index < 0 or model_index in seen or
                class_id != detection["class_id"] or model_index != detection["model_detection_index"] or
                not isinstance(detection["label"], str) or not detection["label"]):
            raise ValueError(f"Invalid/duplicate detection at model index {model_index}")
        embedding = np.asarray(detection["visual_embedding"], dtype=np.float32)
        if (embedding.ndim != 1 or not embedding.size or not np.isfinite(embedding).all()
                or np.max(np.abs(embedding)) > np.finfo(np.float16).max):
            raise ValueError("Invalid visual embedding; expected a finite FP16-representable vector")
        if feature_dim is None:
            feature_dim = embedding.size
        if embedding.size != feature_dim:
            raise ValueError("Visual embedding dimension changed within the graph stream")
        # Normalize for tracking from the *persisted* precision, so interrupted
        # runs reproduce the uninterrupted identity association exactly.
        vector = embedding.astype(np.float16)
        class_scores = np.asarray(detection["class_scores"], dtype=np.float32)
        if (class_scores.ndim != 1 or not class_scores.size or not np.isfinite(class_scores).all()
                or np.any(class_scores < 0) or np.any(class_scores > 1)
                or not 0 <= class_id < class_scores.size
                or not math.isclose(float(class_scores[class_id]), score, abs_tol=1e-6)
                or not math.isclose(float(class_scores.max()), score, abs_tol=1e-6)):
            raise ValueError("Invalid class scores; expected fixed-vocabulary sigmoid scores and score=max(scores)")
        if classes is not None and (class_id >= len(classes) or detection["label"] != classes[class_id]):
            raise ValueError("Detection label disagrees with fixed vocabulary")
        if class_dim is None:
            class_dim = class_scores.size
        if class_scores.size != class_dim:
            raise ValueError("Class-score dimension changed within the graph stream")
        prepared.append({"box": box, "score": score, "class_id": class_id,
                         "label": detection["label"], "model_detection_index": model_index,
                         "feature_file": feature_path, "class_score_file": class_path,
                         "feature_index": len(vectors), "_appearance": vector})
        vectors.append(vector)
        scores.append(class_scores.astype(np.float16))
        seen.add(model_index)
    return prepared, feature_dim, class_dim


def _make_graph(sample, tracks, semantic_edges, view, recording_id, video_hash, settings,
                feature_dim, class_dim):
    ids = {track["model_detection_index"]: f"{view}:{track['track_id']}" for track in tracks}
    nodes = [dict({k: v for k, v in track.items() if not k.startswith("_")},
                  id=ids[track["model_detection_index"]]) for track in tracks]
    edges = geometry_edges(nodes, sample["source_width"], sample["source_height"],
                           neighbors=settings.get("geometry_neighbors", 4),
                           radius=settings.get("geometry_radius", 0.35))
    if semantic_edges and settings["backend"] != "yoloe_hybrid":
        raise ValueError("Geometry-only backend produced semantic predictions")
    for edge in semantic_edges:
        subject, obj = edge["subject_index"], edge["object_index"]
        if subject not in ids or obj not in ids or subject == obj:
            raise ValueError("Semantic prediction refers to an invalid current detection")
        fields = {k: v for k, v in edge.items() if k not in ("subject_index", "object_index", "subject", "object")}
        fields.setdefault("source", "semantic")
        if fields["source"] == "geometry":
            raise ValueError("Learned semantic prediction is mislabeled as geometry")
        edges.append(dict(fields, subject=ids[subject], object=ids[obj]))
    return dict(sample, recording_clock="synced_mp4_relative_seconds",
                recording_id=recording_id, clock_id=clock_id(recording_id), view=view,
                image_width=sample["source_width"], image_height=sample["source_height"],
                backend=settings["backend"], source_video_hash=video_hash,
                source_video_sha256=video_hash,
                sensor_alignment="external_mapping; see recording sensor-clock.json",
                feature_dim=feature_dim, class_score_dim=class_dim, nodes=nodes, edges=edges)


def verify_complete_graph_count(progress, settings, folder):
    stride = _validate_settings(settings)
    expected_samples = math.floor((progress["source_frame_count"] - 1) * settings["tracking_fps"]
                                  / progress["source_fps"] + 1e-9) + 1
    expected = (expected_samples + stride - 1) // stride
    if (progress["graph_count"] != expected or progress["next_sample"] != expected_samples
            or progress.get("expected_graph_count") != expected):
        raise ValueError(f"Incomplete graph coverage in {folder}: {progress['graph_count']}/{expected}")
    return expected


def _write_shard(folder, path, array):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npy.tmp")
    # Hash the serialization before transfer, then verify the persisted bytes
    # once. Avoid a duplicate read of large feature shards from mounted Drive.
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    payload = buffer.getbuffer()
    expected_hash = hashlib.sha256(payload).hexdigest()
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    if _file_hash(path) != expected_hash:
        raise RuntimeError(f"Feature shard write verification failed: {path}")
    return {"path": path.relative_to(_recording(folder)).as_posix(),
            "sha256": expected_hash, "bytes": path.stat().st_size,
            "shape": list(array.shape)}


def _commit_chunk(folder, progress, rows, vectors, scores, tracker, next_sample,
                  feature_dim, class_dim):
    import numpy as np
    path = _feature_path(folder, progress["next_chunk"])
    class_path = _class_score_path(folder, progress["next_chunk"])
    features = np.stack(vectors) if vectors else np.empty((0, feature_dim or 0), dtype=np.float16)
    class_scores = np.stack(scores) if scores else np.empty((0, class_dim or 0), dtype=np.float16)
    if len(features) != len(class_scores):
        raise ValueError("Feature and class-score row count mismatch")
    shard = _write_shard(folder, path, features)
    shard["class_scores"] = _write_shard(folder, class_path, class_scores)

    previous_time = progress["last_time_s"]
    for row in rows:
        if not math.isfinite(row["time_s"]) or row["time_s"] <= previous_time:
            raise ValueError("Graph timestamps must be strictly increasing")
        previous_time = row["time_s"]
        ids = {node["id"] for node in row["nodes"]}
        if len(ids) != len(row["nodes"]):
            raise ValueError("Duplicate graph node")
        for node in row["nodes"]:
            if (node["feature_file"] != shard["path"] or
                    node["class_score_file"] != shard["class_scores"]["path"] or
                    not 0 <= node["feature_index"] < len(features)):
                raise ValueError("Graph node refers to an invalid feature")
        if any(edge["subject"] not in ids or edge["object"] not in ids for edge in row["edges"]):
            raise ValueError("Relation references a missing node")

    body = "".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in rows).encode()
    compressed = gzip.compress(body, compresslevel=3, mtime=0)
    graph = folder / "graphs.jsonl.gz"
    if graph.stat().st_size != progress["committed_bytes"]:
        raise ValueError("Graph stream changed since last checkpoint")
    with graph.open("ab") as handle:
        handle.write(compressed)
        handle.flush()
        os.fsync(handle.fileno())
    with graph.open("rb") as handle:
        handle.seek(progress["committed_bytes"])
        if handle.read() != compressed:
            raise RuntimeError(f"Graph write verification failed: {graph}")
    digest = progress["_hash_state"].copy()
    digest.update(compressed)
    updated = dict(progress, committed_bytes=graph.stat().st_size, sha256=digest.hexdigest(),
                   _hash_state=digest, next_chunk=progress["next_chunk"] + 1,
                   next_sample=next_sample, next_id=tracker.next_id, carry=tracker.carry(),
                   graph_count=progress["graph_count"] + len(rows), last_time_s=previous_time,
                   node_count=progress["node_count"] + sum(len(row["nodes"]) for row in rows),
                   edge_count=progress["edge_count"] + sum(len(row["edges"]) for row in rows),
                   feature_shards=progress["feature_shards"] + [shard],
                   feature_count=progress["feature_count"] + len(features),
                   feature_dim=feature_dim, class_score_dim=class_dim)
    _atomic_json(folder / "progress.json", updated)
    return updated


def extract_view(video, folder, settings, video_hash, view, model, deadline, *,
                 reader_class=VideoReader, recovered_progress=None):
    """Get/resume one recording view, checking budget between native-size batches."""
    folder = Path(folder)
    if folder.name != view:
        raise ValueError("Graph output folder does not match the requested view")
    recording = _recording(folder)
    stride = _validate_settings(settings)
    identity = graph_identity(settings, video_hash, view)
    progress = recovered_progress if recovered_progress is not None else recover_stream(folder, identity)
    if progress["identity"] != identity:
        raise ValueError("Recovered progress does not match requested graph identity")
    if progress["complete"]:
        verify_complete_graph_count(progress, settings, folder)
        return progress
    configured_feature_dim, classes = _model_shape(settings)
    configured_class_dim = len(classes) if classes is not None else None
    for field, configured_dim in (("feature_dim", configured_feature_dim),
                                  ("class_score_dim", configured_class_dim)):
        if configured_dim is not None and progress[field] not in (None, configured_dim):
            raise ValueError(f"Configured model dimension disagrees with checkpoint: {field}")
        if configured_dim is not None:
            progress[field] = configured_dim
    if time.monotonic() >= deadline:
        return progress

    reader = reader_class(video, settings["tracking_fps"])
    try:
        expected_graph_count = (reader.samples + stride - 1) // stride
        for name, value in (("source_fps", reader.fps), ("source_frame_count", reader.frames),
                            ("expected_graph_count", expected_graph_count),
                            ("source_video_hash", video_hash)):
            if name in progress and progress[name] != value:
                raise ValueError(f"Video/graph metadata changed on resume: {name}")
            progress[name] = value
        if not 0 <= progress["next_sample"] <= reader.samples or progress["graph_count"] != (
                progress["next_sample"] + stride - 1) // stride:
            raise ValueError("Checkpoint graph/sample count disagreement")
        progress["timestamp_basis"] = "Canonical session grid; source_pts_us from decoder, CFR validated"
        tracker = _restore_tracker(folder, progress, settings)
        step = settings["tracking_fps"] * settings["chunk_seconds"]
        print(f"{view}: {reader.frames} source frames @ {reader.fps:.3f} FPS, "
              f"{reader.samples} samples; resuming sample {progress['next_sample']}", flush=True)

        while progress["next_sample"] < reader.samples and time.monotonic() < deadline:
            start = cursor = progress["next_sample"]
            end = min(start + step, reader.samples)
            feature_path = _feature_path(folder, progress["next_chunk"]).relative_to(recording).as_posix()
            class_path = _class_score_path(folder, progress["next_chunk"]).relative_to(recording).as_posix()
            rows, vectors, scores = [], [], []
            feature_dim, class_dim = progress["feature_dim"], progress["class_score_dim"]
            chunk_started = time.monotonic()
            while cursor < end and time.monotonic() < deadline:
                stop = min(cursor + settings["batch_size"], end)
                images, samples = reader.read_batch(cursor, stop)
                if len(images) != stop - cursor or len(samples) != len(images):
                    raise ValueError("Video reader returned an incomplete batch")
                for index, (image, sample) in enumerate(zip(images, samples), cursor):
                    _verify_sample(sample, image, index, reader, settings)
                predictions = model.predict_batch(images)
                if len(predictions) != len(samples):
                    raise ValueError("Perception returned an incomplete prediction batch")
                for sample, (detections, semantic_edges) in zip(samples, predictions):
                    prepared, feature_dim, class_dim = _prepare_detections(
                        detections, sample["source_width"], sample["source_height"],
                        feature_path, class_path, vectors, scores, feature_dim, class_dim, classes)
                    tracks = tracker.update(prepared, sample["time_s"])
                    if sample["sample_index"] % stride == 0:
                        rows.append(_make_graph(sample, tracks, semantic_edges, view, recording.name,
                                                video_hash, settings, feature_dim, class_dim))
                cursor = stop
                del images, predictions
            if cursor == start:
                break
            if [row["sample_index"] for row in rows] != [i for i in range(start, cursor) if i % stride == 0]:
                raise ValueError("Graph batch coverage disagrees with requested grid")
            progress = _commit_chunk(folder, progress, rows, vectors, scores, tracker, cursor,
                                     feature_dim, class_dim)
            print(f"{view}: sampled {cursor}/{reader.samples}, {progress['graph_count']} graphs, "
                  f"{progress['node_count']} nodes, {progress['edge_count']} edges "
                  f"({time.monotonic() - chunk_started:.1f}s)", flush=True)

        if progress["next_sample"] == reader.samples:
            verify_complete_graph_count(progress, settings, folder)
            if _file_hash(folder / "graphs.jsonl.gz") != progress["sha256"]:
                raise RuntimeError("Final graph stream hash verification failed")
            verify_feature_shards(folder, progress)
            progress["complete"] = True
            _atomic_json(folder / "progress.json", progress)
        return progress
    finally:
        reader.close()
