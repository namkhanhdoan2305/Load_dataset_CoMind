"""Sparse CoMind box-recall diagnostic; labels are evaluation targets only.

Compare native-coordinate detections at the benchmark frame and on the preceding
causal 5 Hz graph grid. Annotation coordinates come from the released benchmark
canvas (not the detector input resize). No per-event prompts or SGG extraction.
"""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

from . import download, source


FILES = {
    "T1": "dataset_joint_attention_consolidated.json",
    "T2": "dataset_scoia_consolidated.json",
    "T3": "dataset_handover_consolidated.json",
}
MODES = ("exact", "causal_5hz")
GRID_FPS = 5
TIME_TOLERANCE_S = .001


@dataclass(frozen=True)
class BoxTarget:
    view: str
    raw_xywh: tuple
    normalized_xyxy: tuple
    transform: str
    clipped: bool


@dataclass(frozen=True)
class Event:
    task: str
    recording_id: str
    event_id: str
    frame: int
    time_s: float
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    label: str
    targets: tuple


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected finite numeric value")
    return float(value)


def _coordinates(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("bbox must have four xywh coordinates")
    x, y, w, h = tuple(_number(v) for v in box)
    if w <= 0 or h <= 0:
        raise ValueError("bbox has nonpositive extent")
    return x, y, w, h


def target_box(raw, view, side, offset):
    """Explicit xywh canvas -> per-camera normalized xyxy. Clip, never guess."""
    x, y, w, h = _coordinates(raw)
    local = (x - offset, y, x + w - offset, y + h)
    clipped = tuple(max(0.0, min(float(side), v)) for v in local)
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        raise ValueError(f"bbox does not intersect expected {view} canvas")
    return BoxTarget(view, (x, y, w, h), tuple(v / side for v in clipped),
                     f"xywh -> xyxy; x -= {offset}; divide x,y by {side}; scale to native W,H",
                     local != clipped)


def _t1_targets(raw_boxes):
    if not isinstance(raw_boxes, list) or len(raw_boxes) != 2:
        raise ValueError("T1 bounding_boxes must contain two xywh boxes")
    by_view = {}
    for raw in raw_boxes:
        x, y, w, h = _coordinates(raw)
        # The released 1408x704 composite places helper to the left, leader
        # to the right. A box crossing the divider has ambiguous view.
        if x < 704 < x + w:
            raise ValueError("T1 bbox crosses composite view divider")
        view = "helper" if x + w <= 704 else "leader"
        if view in by_view:
            raise ValueError("T1 boxes do not cover distinct views")
        by_view[view] = target_box(raw, view, 704, 0 if view == "helper" else 704)
    return tuple(by_view[view] for view in ("helper", "leader"))


def parse_event(task, recording_id, event_id, label):
    """Parse an actual released benchmark label (null/skip handled by caller)."""
    if not isinstance(label, dict):
        raise ValueError("label must be an object")
    start, end = label["start_frame"], label["end_frame"]
    start_time, end_time = _number(label["start_time"]), _number(label["end_time"])
    if (type(start) is not int or type(end) is not int or start < 0 or end < start
            or start_time < 0 or end_time < start_time):
        raise ValueError("invalid annotation time interval")
    frame, time_s = (end, end_time) if task == "T2" else (start, start_time)
    if not isinstance(event_id, str) or not event_id.isdigit() or int(event_id) != frame:
        raise ValueError("annotation key disagrees with benchmark frame")
    if task == "T1":
        targets = _t1_targets(label["bounding_boxes"])
    elif task == "T2":
        targets = (target_box(label["bbox"], "helper", 1408, 0),)
    elif task == "T3":
        flow = label["delivering_flow"]
        if flow not in ("ltr", "rtl"):
            raise ValueError("unknown T3 delivering_flow")
        if label.get("skip", False) is not False:
            raise ValueError("T3 skip flag must be false for a scored event")
        view = "helper" if flow == "ltr" else "leader"
        targets = (target_box(label["bbox"], view, 704, 0 if view == "helper" else 704),)
    else:
        raise ValueError(f"unknown task {task!r}")
    if task == "T2":
        nouns = label["nouns"]
        if not isinstance(nouns, list) or not nouns or any(not isinstance(n, str) or not n.strip() for n in nouns):
            raise ValueError("T2 nouns must be a nonempty string list")
        category = ", ".join(nouns)
    else:
        category = label["object_category_level_1"]
        if not isinstance(category, str) or not category.strip():
            raise ValueError("missing object_category_level_1")
    return Event(task, recording_id, event_id, frame, time_s,
                 start, end, start_time, end_time, category, targets)


def read_events(root, ids):
    events, audit = [], {}
    for task, filename in FILES.items():
        path = Path(root) / "annotations" / filename
        payload = json.loads(path.read_text(encoding="utf-8"))
        data = payload.get("data")
        if not isinstance(data, dict):
            raise ValueError(f"Unsupported consolidated annotation structure: {path}")
        counts, issues, reasons = Counter(), [], Counter()
        for rid in sorted(ids):
            if rid not in data:
                counts["recordings_absent"] += 1
                continue
            labels = data[rid]
            if not isinstance(labels, dict):
                raise ValueError(f"Expected events dict in {filename}:{rid}")
            counts["recordings_present"] += 1
            for event_id, label in sorted(labels.items()):
                counts["raw_entries"] += 1
                if label is None:
                    counts["null_excluded"] += 1
                    continue
                if task == "T3" and isinstance(label, dict) and label.get("skip") is True:
                    counts["skip_excluded"] += 1
                    continue
                try:
                    event = parse_event(task, rid, event_id, label)
                except (ValueError, TypeError, KeyError, OverflowError) as exc:
                    counts["invalid_excluded"] += 1
                    reasons[str(exc)] += 1
                    if len(issues) < 30:
                        issues.append({"recording_id": rid, "event_id": event_id, "reason": str(exc)})
                    continue
                counts["eligible_events"] += 1
                counts["clipped_boxes"] += sum(target.clipped for target in event.targets)
                events.append(event)
        audit[task] = {"source": filename, "sha256": source.file_digest(path),
                       **{key: counts[key] for key in ("recordings_present", "recordings_absent",
                          "raw_entries", "null_excluded", "skip_excluded", "invalid_excluded",
                          "eligible_events", "clipped_boxes")},
                       "invalid_reason_counts": dict(reasons), "invalid_examples": issues}
    return events, audit


def sample_events(events, count, seed):
    """Stable, approximately task-balanced event sampling, no replacement."""
    if type(count) is not int or count <= 0:
        raise ValueError("samples must be a positive event count")
    pools = {task: sorted((e for e in events if e.task == task),
                          key=lambda e: (e.recording_id, e.event_id)) for task in FILES}
    rng = random.Random(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    selection = []
    while len(selection) < count:
        before = len(selection)
        for pool in pools.values():
            if pool and len(selection) < count:
                selection.append(pool.pop())
        if len(selection) == before:
            break
    return selection


def validate_event_clock(event, fps, frame_count):
    """Reject inconsistent annotation timing rather than shifting it."""
    for frame, time_s in ((event.start_frame, event.start_time),
                          (event.end_frame, event.end_time)):
        if frame > frame_count:  # permit exclusive interval end at video duration
            raise ValueError("annotation interval outside video")
        if abs(frame / fps - time_s) > TIME_TOLERANCE_S:
            raise ValueError(f"annotation time/frame mismatch ({frame}/{fps} != {time_s})")
    if event.frame >= frame_count:
        raise ValueError("annotated benchmark frame outside video")


def causal_frame(source_frame, fps):
    """Same grid convention as extraction: floor(grid_time*source_fps)."""
    if type(source_frame) is not int or source_frame < 0 or not math.isfinite(fps) or fps < GRID_FPS:
        raise ValueError("invalid source frame or FPS")
    index = math.floor(source_frame * GRID_FPS / fps + 1e-9)
    grid_time = index / GRID_FPS
    frame = math.floor(grid_time * fps + 1e-9)
    if frame > source_frame:
        raise ValueError("causal frame is in the future")
    return frame, grid_time


def normalize_prediction(box, width, height):
    if len(box) != 4:
        raise ValueError("prediction must be xyxy")
    vals = tuple(_number(v) for v in box)
    norm = tuple(max(0.0, min(1.0, v / side)) for v, side in zip(vals, (width, height, width, height)))
    if norm[2] <= norm[0] or norm[3] <= norm[1]:
        raise ValueError("prediction has nonpositive extent")
    return norm


def iou(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _base_row(event, target, mode):
    return {"task": event.task, "recording_id": event.recording_id, "event_id": event.event_id,
            "view": target.view, "frame_mode": mode, "source_label": event.label,
            "annotation_frame": event.frame, "annotation_time_s": event.time_s,
            "evaluation_frame": event.frame if mode == "exact" else None,
            "grid_time_s": None, "decoder_pts_s": None, "source_fps": None,
            "native_width": None, "native_height": None,
            "gt_raw_xywh": target.raw_xywh, "gt_norm_xyxy": target.normalized_xyxy,
            "gt_native_xyxy": None, "coordinate_transform": target.transform, "gt_clipped": target.clipped,
            "pred_norm_xyxy": None, "pred_native_xyxy": None, "pred_label": None, "pred_score": None,
            "pred_class_id": None, "model_detection_index": None, "detections": None,
            "invalid_detections": None, "best_iou": 0.0, "hit": False, "status": "pending",
            "reason": "", "overlay": ""}


def _mark(rows, status, reason):
    for row in rows:
        row["status"], row["reason"] = status, str(reason)


def _decode(capture, cv2, frame, fps):
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame):
        raise RuntimeError("decoder cannot seek to requested frame")
    ok, image = capture.read()
    if not ok or image is None:
        raise RuntimeError("decoder failed to read frame")
    actual = capture.get(cv2.CAP_PROP_POS_FRAMES)
    pts = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
    if not math.isfinite(actual) or abs(actual - (frame + 1)) > 0.01:
        raise RuntimeError(f"decoder seek disagrees: requested {frame}, post-read position {actual}")
    if not math.isfinite(pts) or pts < 0 or abs(pts - frame / fps) > TIME_TOLERANCE_S:
        raise RuntimeError(f"decoder PTS disagrees: frame {frame}, PTS {pts}, expected {frame / fps}")
    return image, pts


def _native(box, width, height):
    return tuple(v * side for v, side in zip(box, (width, height, width, height)))


def _normalized_detections(detections, width, height):
    valid, invalid = [], 0
    for det in detections:
        try:
            norm = normalize_prediction(det["box"], width, height)
            valid.append((det, norm))
        except (KeyError, TypeError, ValueError, OverflowError):
            invalid += 1
    return valid, invalid


def _score(row, valid, invalid, total):
    width, height = row["native_width"], row["native_height"]
    row["detections"], row["invalid_detections"] = total, invalid
    row["status"] = "scored"
    if not valid:
        row["reason"] = "no_valid_detections"
        return
    det, norm = max(valid, key=lambda pair: iou(row["gt_norm_xyxy"], pair[1]))
    row.update(pred_norm_xyxy=norm, pred_native_xyxy=_native(norm, width, height),
               pred_label=str(det.get("label", "")), pred_score=float(det.get("score", 0)),
               pred_class_id=str(det.get("class_id", "")),
               model_detection_index=str(det.get("model_detection_index", "")),
               best_iou=iou(row["gt_norm_xyxy"], norm))
    row["hit"] = row["best_iou"] > .5


def _overlay(cv2, image, row, output):
    """Show the actual decoded image, transformed GT and best prediction."""
    height, width = image.shape[:2]
    scale = min(1.0, 800 / max(width, height))
    w, h = round(width * scale), round(height * scale)
    image = cv2.resize(image, (w, h)) if scale < 1 else image.copy()
    # Use a separate header so labels do not obscure image contents.
    lines = [
        f"{row['task']} {row['view']} {row['frame_mode']} | source frame {row['annotation_frame']} -> {row['evaluation_frame']}",
        f"GT: {row['source_label']} | pred: {row['pred_label'] or 'none'} | IoU {row['best_iou']:.3f}",
        f"{row['coordinate_transform']}",
        f"GT raw xywh: {tuple(round(x, 1) for x in row['gt_raw_xywh'])} | native {width} x {height}",
        f"GT green / best pred red | {row['recording_id'][:8]} | {row['status']}",
    ]
    header = 110
    image = cv2.copyMakeBorder(image, header, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))

    def box(coords, color, title):
        if coords is None:
            return
        x1, y1, x2, y2 = _native(coords, w, h)
        p1 = (round(x1), round(y1) + header)
        p2 = (min(w - 1, round(x2)), min(h - 1, round(y2)) + header)
        cv2.rectangle(image, p1, p2, color, 2)
        cv2.putText(image, title, (p1[0], min(header + h - 3, p1[1] + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)

    box(row["gt_norm_xyxy"], (0, 255, 0), "GT")
    box(row["pred_norm_xyxy"], (0, 0, 255), "Pred")
    for i, line in enumerate(lines):
        # Fit long transform labels on small images.
        text_scale = min(.48, (w - 12) / max(1, cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0]))
        cv2.putText(image, line, (6, 18 + i * 20), cv2.FONT_HERSHEY_SIMPLEX,
                    text_scale, (240, 240, 240), 1, cv2.LINE_AA)
    filename = f"{row['task']}_{row['recording_id']}_{row['event_id']}_{row['view']}_{row['frame_mode']}.jpg"
    path = output / "overlays" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"could not write {filename}")
    row["overlay"] = f"overlays/{filename}"


def _process_view(cv2, video, jobs, model, output, batch_size, overlay_events, diagnostics):
    """Decode only unique, requested source frames and score in bounded batches."""
    capture = cv2.VideoCapture(str(video))
    rows = [row for _, row in jobs]
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if (not capture.isOpened() or not math.isfinite(fps) or fps < GRID_FPS
                or not math.isfinite(frames) or frames < 1 or frames != int(frames)):
            raise RuntimeError(f"invalid video metadata: FPS {fps}, frames {frames}")
        requests = defaultdict(list)
        for event, row in jobs:
            row["source_fps"] = fps
            try:
                validate_event_clock(event, fps, int(frames))
                if row["frame_mode"] == "causal_5hz":
                    row["evaluation_frame"], row["grid_time_s"] = causal_frame(event.frame, fps)
            except ValueError as exc:
                _mark([row], "invalid_annotation", exc)
                continue
            requests[row["evaluation_frame"]].append(row)
        diagnostics["unique_requested_frames"] += len(requests)
        queued = []

        def flush():
            if not queued:
                return
            images = [item[0] for item in queued]
            diagnostics["unique_frames_attempted"] += len(images)
            try:
                results = model.predict_batch(images)
                if len(results) != len(images):
                    raise RuntimeError(f"model returned {len(results)} results for {len(images)} frames")
            except Exception as exc:
                results = [None] * len(images)
                error = f"prediction failure: {type(exc).__name__}: {exc}"
            else:
                error = "model result missing"
            for (image, consumers), result in zip(queued, results):
                if result is None:
                    _mark(consumers, "missing_graph", error)
                else:
                    try:
                        detections, _ = result
                        valid, invalid = _normalized_detections(detections, image.shape[1], image.shape[0])
                        for row in consumers:
                            _score(row, valid, invalid, len(detections))
                        diagnostics["unique_frames_inferred"] += 1
                    except Exception as exc:
                        _mark(consumers, "missing_graph", f"malformed prediction: {type(exc).__name__}: {exc}")
                        for row in consumers:
                            row["best_iou"], row["hit"] = 0.0, False
                for row in consumers:
                    if (row["task"], row["recording_id"], row["event_id"]) in overlay_events:
                        try:
                            _overlay(cv2, image, row, output)
                        except Exception as exc:
                            diagnostics["overlay_errors"].append(str(exc))
            queued.clear()

        for frame in sorted(requests):
            consumers = requests[frame]
            try:
                image, pts = _decode(capture, cv2, frame, fps)
                height, width = image.shape[:2]
                if width <= 0 or height <= 0 or width != height:
                    raise RuntimeError(f"annotation canvas is square; unexpected video geometry {width}x{height}")
            except Exception as exc:
                _mark(consumers, "missing_graph", f"{type(exc).__name__}: {exc}")
                continue
            diagnostics["unique_frames_pts_verified"] += 1
            for row in consumers:
                row.update(decoder_pts_s=pts, native_width=width, native_height=height,
                           gt_native_xyxy=_native(row["gt_norm_xyxy"], width, height))
            queued.append((image, consumers))
            if len(queued) >= batch_size:
                flush()
        flush()
    except Exception as exc:
        _mark([row for row in rows if row["status"] == "pending"], "missing_graph",
              f"{type(exc).__name__}: {exc}")
    finally:
        capture.release()


def _metrics(rows):
    valid = [row for row in rows if row["status"] != "invalid_annotation"]
    hits = sum(row["hit"] for row in valid)
    return {"targets": len(rows), "evaluated": len(valid), "invalid_excluded": len(rows) - len(valid),
            "clipped_gt": sum(row["gt_clipped"] for row in rows),
            "hits": hits, "recall_at_iou_gt_0_5": hits / len(valid) if valid else None,
            "mean_best_iou": sum(row["best_iou"] for row in valid) / len(valid) if valid else None,
            "missing_graph": sum(row["status"] == "missing_graph" for row in valid),
            "no_valid_detections": sum(row["reason"] == "no_valid_detections" for row in valid)}


def summarize_rows(rows):
    coverage, pair_coverage = {}, {}
    for task in FILES:
        coverage[task] = {}
        for mode in MODES:
            subset = [row for row in rows if row["task"] == task and row["frame_mode"] == mode]
            coverage[task][mode] = {**_metrics(subset), "by_view": {
                view: _metrics([r for r in subset if r["view"] == view]) for view in ("helper", "leader")}}
    for mode in MODES:
        groups = defaultdict(list)
        for row in rows:
            if row["task"] == "T1" and row["frame_mode"] == mode:
                groups[row["recording_id"], row["event_id"]].append(row)
        valid_pairs = [pair for pair in groups.values()
                       if len(pair) == 2 and {r["view"] for r in pair} == {"helper", "leader"}
                       and all(r["status"] != "invalid_annotation" for r in pair)]
        both = sum(all(r["hit"] for r in pair) for pair in valid_pairs)
        any_hit = sum(any(r["hit"] for r in pair) for pair in valid_pairs)
        pair_coverage[mode] = {
            "pairs": len(groups), "evaluated_pairs": len(valid_pairs),
            "invalid_excluded_pairs": len(groups) - len(valid_pairs),
            "both_hit": both, "any_hit": any_hit, "both_view_recall": both / len(valid_pairs) if valid_pairs else None,
            "any_view_recall": any_hit / len(valid_pairs) if valid_pairs else None,
            "pairs_with_missing_graph": sum(any(r["status"] == "missing_graph" for r in pair) for pair in valid_pairs)}
    return coverage, pair_coverage


def run_pilot(root, work, ids, model, *, samples=60, seed=42, base_url=source.DEFAULT_BASE_URL,
              batch_size=8, overlays_per_task=3):
    """Return a diagnostic report and save pilot/summary.json, examples.csv, overlays.

    samples counts events (not unique decoded frames); 60 balanced events need at
    most 160 unique prediction frames. Images alone are passed to predict_batch;
    the caller must configure the model once with the same fixed vocabulary and
    settings as extraction. No annotations are used as prompts.
    """
    import cv2

    root, work = Path(root), Path(work)
    ids = list(ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected a nonempty list of unique recording IDs")
    if type(batch_size) is not int or batch_size < 1 or type(overlays_per_task) is not int or overlays_per_task < 0:
        raise ValueError("Invalid batch size or overlays_per_task")
    output = root / "pilot"
    output.mkdir(parents=True, exist_ok=True)
    available, audit = read_events(root, ids)
    selected = sample_events(available, samples, seed)
    rows, jobs, overlay_events, overlay_counts = [], defaultdict(lambda: defaultdict(list)), set(), Counter()
    for event in selected:
        if overlay_counts[event.task] < overlays_per_task:
            overlay_events.add((event.task, event.recording_id, event.event_id))
            overlay_counts[event.task] += 1
        for target in event.targets:
            for mode in MODES:
                row = _base_row(event, target, mode)
                rows.append(row)
                jobs[event.recording_id][target.view].append((event, row))
    diagnostics = {"unique_requested_frames": 0, "unique_frames_pts_verified": 0,
                   "unique_frames_attempted": 0, "unique_frames_inferred": 0, "overlay_errors": []}
    for index, (rid, views) in enumerate(sorted(jobs.items()), 1):
        print(f"Pilot {index}/{len(jobs)}: {rid}", flush=True)
        try:
            manifest = download.recording_manifest(rid, base_url, allow_missing=True)
        except Exception as exc:
            _mark([row for pairs in views.values() for _, row in pairs], "missing_graph",
                  f"manifest failure: {type(exc).__name__}: {exc}")
            continue
        entries = {entry["path"]: entry for entry in manifest["files"]}
        for view, pairs in sorted(views.items()):
            relpath = f"mp4s/{view}_trimmed_sync.mp4"
            entry = entries.get(relpath)
            if entry is None:
                _mark([row for _, row in pairs], "missing_graph", f"manifest lacks {relpath}")
                continue
            video = work / rid / relpath
            grouped = root / "recordings" / rid / f"{view}_video" / Path(relpath).name
            if grouped.is_file():
                video = grouped
            part = Path(str(video) + ".part")
            created = not video.exists() and not part.exists()
            try:
                video.parent.mkdir(parents=True, exist_ok=True)
                download.download_verified(manifest, entry, video, base_url)
                _process_view(cv2, video, pairs, model, output, batch_size, overlay_events, diagnostics)
            except Exception as exc:
                _mark([row for _, row in pairs if row["status"] == "pending"], "missing_graph",
                      f"video failure: {type(exc).__name__}: {exc}")
            finally:
                # Never delete files that predated this pilot.
                if created:
                    video.unlink(missing_ok=True)
                    part.unlink(missing_ok=True)
    _mark([row for row in rows if row["status"] == "pending"], "missing_graph", "no prediction generated")
    coverage, pairs = summarize_rows(rows)
    failures = Counter(row["reason"] for row in rows if row["status"] in ("missing_graph", "invalid_annotation"))
    summary = {"purpose": "class-agnostic annotation-box localization diagnostic, not full benchmark accuracy",
               "seed": seed, "recording_ids": ids, "sample_events_requested": samples,
               "sample_events": len(selected), "sample_events_by_task": {
                   task: sum(e.task == task for e in selected) for task in FILES},
               "sample_recordings": sorted(jobs),
               "annotation_audit": audit, "grid_fps": GRID_FPS, "iou_threshold_strict_gt": .5,
               "model_info": getattr(model, "info", None),
               "temporal_caveat": "Causal-frame IoU compares the earlier frame to GT at annotation time; motion may reduce recall.",
               "coverage": coverage, "T1_pair_coverage": pairs, "diagnostics": diagnostics,
               "failure_reason_counts": dict(failures),
               "examples": "examples.csv", "overlays": [row["overlay"] for row in rows if row["overlay"]]}
    fieldnames = list(rows[0]) if rows else list(_base_row(
        Event("T1", "", "", 0, 0, 0, 0, 0, 0, "", ()), BoxTarget("helper", (), (), "", False), "exact"))
    tmp_csv = output / "examples.csv.tmp"
    with tmp_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, tuple)) else value
                             for key, value in row.items()})
    tmp_csv.replace(output / "examples.csv")
    download.write_json_atomic(output / "summary.json", summary)
    print(f"Pilot: {len(selected)} events, {diagnostics['unique_frames_inferred']} unique prediction frames; "
          f"results in {output}", flush=True)
    return summary
