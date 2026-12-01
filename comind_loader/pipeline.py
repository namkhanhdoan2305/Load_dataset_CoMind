"""Download original CoMind recordings and create fresh YOLOE scene graphs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import errno
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

from . import download, source
from .perception import DEFAULT_SETTINGS

CONTEXT_CLASSES = (
    "person", "hand", "table", "countertop", "sink", "cabinet", "drawer",
    "refrigerator", "oven", "stove", "shelf", "floor", "wall", "trash bin",
    "cutting board", "plate", "bowl", "cup", "bottle", "utensil",
)
VIEWS = ("leader", "helper")
VIDEOS = {view: f"mp4s/{view}_trimmed_sync.mp4" for view in VIEWS}


def normalized_label(value):
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().replace("_", " ").lower().split())


def build_vocabulary(target, train_ids=None):
    """Freeze prompts using official training categories and generic scene context."""
    train_ids = set(source.TRAIN_IDS if train_ids is None else train_ids)
    names = set(CONTEXT_CLASSES)
    annotation_hashes = {}
    for filename in download.ANNOTATIONS:
        path = Path(target) / "annotations" / filename
        annotation_hashes[filename] = source.file_digest(path)
        recordings = json.loads(path.read_text(encoding="utf-8"))["data"]
        for rid in train_ids:
            for label in (recordings.get(rid) or {}).values():
                if not isinstance(label, dict) or label.get("skip") is True:
                    continue
                raw = label.get("nouns") if filename == download.ANNOTATIONS[1] else label.get("object_category_level_1")
                for item in raw if isinstance(raw, list) else [raw]:
                    if name := normalized_label(item):
                        names.add(name)
    return {"classes": sorted(names), "class_index_base": 0,
            "source": "official_train_annotations_plus_fixed_scene_context",
            "training_recordings_sha256": hashlib.sha256("\n".join(sorted(train_ids)).encode()).hexdigest(),
            "annotation_sha256": annotation_hashes, "context_classes": list(CONTEXT_CLASSES)}


def ensure_settings(target, settings):
    path = Path(target) / "sgg-settings.json"
    if path.exists():
        if json.loads(path.read_text()) != settings:
            raise ValueError(f"Existing dataset settings are different: {path}. Choose a new output target.")
    else:
        # Do not accept graphs from a preexisting unrelated pipeline.
        if (Path(target) / "recordings").exists() and any(
            (Path(target) / "recordings").glob("*/graphs/*/progress.json")
        ):
            raise ValueError("Graph files exist without YOLOE settings. Choose a new output target.")
        download.write_json_atomic(path, settings)


def batch_status(ids, split, seed, previous=None):
    previous = previous or {}
    if previous and (previous.get("source_split") != split or previous.get("seed") != seed):
        raise ValueError("Existing output uses a different split or seed. Choose another output target.")
    recordings = list(dict.fromkeys([*previous.get("recordings", []), *ids]))
    complete = [rid for rid in previous.get("completed", []) if rid in recordings]
    status = {"recordings": recordings, "source_split": split, "seed": seed,
              "completed": complete, "failed": dict(previous.get("failed", {})),
              "needs_review": dict(previous.get("needs_review", {})),
              "state": "running", "current": None}
    status["pending"] = [rid for rid in recordings if rid not in complete]
    return status


def save_status(target, status):
    status["pending"] = [rid for rid in status["recordings"] if rid not in status["completed"]]
    download.write_json_atomic(Path(target) / "sgg-status.json", status)


def download_annotations(target, base_url):
    manifest = download.annotation_manifest(base_url)
    folder = target / "annotations"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "source-healthcheck.json").write_bytes(manifest["raw"])
    for entry in manifest["files"]:
        dest = download.grouped_destination(target, manifest, entry)
        download.download_verified(manifest, entry, dest, base_url)
    return manifest


def prepare_sources(target, rid, manifest, base_url, deadline):
    """Keep six raw modalities and optional calibration; videos are staged separately."""
    folder = target / "metadata" / rid
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "source-healthcheck.json").write_bytes(manifest["raw"])
    download.write_json_atomic(folder / "selection.json", {
        "files": manifest["files"], "missing_modalities": manifest.get("missing_modalities", []),
        "missing_files": manifest.get("missing_files", []),
        "missing_optional_modalities": manifest.get("missing_optional_modalities", []),
        "hash_algorithm": manifest["hash_algorithm"], "source": base_url,
    })
    if time.monotonic() >= deadline:
        return False
    entries = [entry for entry in manifest["files"] if entry["path"] not in VIDEOS.values()]
    # Only independent small payloads are downloaded concurrently.
    def fetch(entry):
        dest = download.grouped_destination(target, manifest, entry)
        download.download_verified(manifest, entry, dest, base_url)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, entries))
    return True


def download_video(work, rid, manifest, entry, base_url):
    dest = work / rid / entry["path"]
    partial = dest.with_name(dest.name + ".part")
    existing = max((p.stat().st_size if p.is_file() else 0 for p in (dest, partial)))
    free = source.free_space_bytes(work)
    needed = max(0, entry["size"] - existing)
    if free is not None and free < needed + 512 * 2**20:
        raise OSError(errno.ENOSPC, "Insufficient temporary disk space", str(work))
    download.download_verified(manifest, entry, dest, base_url)
    return dest


def completed_recording(target, rid, settings):
    """Check previous commits, including feature shards and synchronized output."""
    from . import graphs

    recording = target / "recordings" / rid
    metadata = target / "metadata" / rid / "source-healthcheck.json"
    manifest_path = recording / "belief_inputs" / "manifest.json"
    if not metadata.is_file() or not manifest_path.is_file():
        return False
    selection_path = metadata.parent / "selection.json"
    if not selection_path.is_file():
        return False
    selection = json.loads(selection_path.read_text())
    entries = {entry["path"]: entry for entry in json.loads(metadata.read_text())["files"]}
    for entry in selection["files"]:
        if entries.get(entry["path"], {}).get("hash") != entry["hash"]:
            return False
        if entry["path"] in VIDEOS.values():
            continue
        path = download.grouped_destination(target, {"url_id": rid}, entry)
        if not path.is_file() or path.stat().st_size != entry["size"] or (
                source.file_digest(path, selection["hash_algorithm"]) != entry["hash"]):
            return False
    manifest = json.loads(manifest_path.read_text())
    from .annotation_timing import KINDS
    for kind, filename in KINDS.items():
        path = recording / "annotations" / filename
        expected = manifest["benchmark_annotation_timing"]["source_sha256"].get(kind)
        if not path.is_file() or source.file_digest(path) != expected:
            return False
    clock_path = recording / "sensor-clock.json"
    sensor_report_path = manifest_path.parent / "sensor_alignment.json"
    if not sensor_report_path.is_file() or not clock_path.is_file():
        return False
    if (source.file_digest(clock_path) !=
            json.loads(sensor_report_path.read_text()).get("clock_mapping_sha256")):
        return False
    timed_events = recording / "annotations" / "timed_events.json"
    if not timed_events.is_file() or source.file_digest(timed_events) != manifest.get("timed_events_sha256"):
        return False
    identities, hashes = {}, {}
    for view in VIEWS:
        folder = recording / "graphs" / view
        if not (folder / "progress.json").is_file() or VIDEOS[view] not in entries:
            return False
        identity = graphs.graph_identity(settings, entries[VIDEOS[view]]["hash"], view)
        progress = graphs.recover_stream(folder, identity)
        if not progress["complete"]:
            return False
        graphs.verify_complete_graph_count(progress, settings, folder)
        identities[view], hashes[view] = progress["identity"], progress["sha256"]
    if manifest.get("source_graph_identity") != identities or manifest.get("source_graph_sha256") != hashes:
        return False
    for file, key in (("steps.jsonl.gz", "steps_sha256"),
                      ("benchmark_labels.jsonl.gz", "benchmark_labels_sha256"),
                      ("speech_events.json", "speech_events_sha256"),
                      ("speech_words.json", "speech_words_sha256"),
                      ("sensor_alignment.json", "sensor_alignment_sha256"),
                      ("speech_alignment.json", "speech_alignment_sha256")):
        path = manifest_path.parent / file
        if not path.is_file() or source.file_digest(path) != manifest.get(key):
            return False
    return True


def extract_recording(args, target, work, rid, settings, model, deadline, status):
    from . import graphs, sensors, sequence

    recording = target / "recordings" / rid
    status["current"] = {"recording_id": rid, "stage": "manifest"}
    save_status(target, status)
    manifest = download.recording_manifest(rid, args.base_url, allow_missing=True)
    entries = {entry["path"]: entry for entry in manifest["files"]}
    if not all(path in entries for path in VIDEOS.values()):
        raise ValueError(f"Missing one of the required synchronized videos for {rid}")
    status["current"]["stage"] = "raw_modalities"
    save_status(target, status)
    if not prepare_sources(target, rid, manifest, args.base_url, deadline):
        return False
    if time.monotonic() >= deadline:
        return False
    status["current"]["stage"] = "sensor_clock"
    save_status(target, status)
    clock = sensors.prepare_clock(recording, manifest, args.base_url, allow_unresolved=True)
    # No guessed sensor offset. The sequence exporter masks unresolved observations.
    empty_views = []
    for view, relpath in VIDEOS.items():
        if time.monotonic() >= deadline:
            return False
        status["current"] = {"recording_id": rid, "stage": "graph", "view": view}
        save_status(target, status)
        entry = entries[relpath]
        folder = recording / "graphs" / view
        identity = graphs.graph_identity(settings, entry["hash"], view)
        recovered = graphs.recover_stream(folder, identity)
        if recovered["complete"]:
            graphs.verify_complete_graph_count(recovered, settings, folder)
            if recovered["node_count"] == 0:
                empty_views.append(view)
            print(f"{rid[:8]} {view}: using verified completed YOLOE graph", flush=True)
            continue
        video = download_video(work, rid, manifest, entry, args.base_url)
        progress = graphs.extract_view(video, folder, settings, entry["hash"], view,
                                       model, deadline, recovered_progress=recovered)
        if not progress["complete"]:
            return False
        if progress["node_count"] == 0:
            empty_views.append(view)
        # A completed view can be resumed without downloading that video again.
        if not args.keep_videos:
            video.unlink(missing_ok=True)
    if time.monotonic() >= deadline:
        return False
    status["current"] = {"recording_id": rid, "stage": "sequence_export"}
    save_status(target, status)
    exported = sequence.export_recording(recording)
    if (not exported["all_modalities_aligned"] or manifest.get("missing_files")
            or clock.get("error") or empty_views):
        status["needs_review"][rid] = {
            "timed_model_inputs_aligned": exported["timed_model_inputs_aligned"],
            "sensor_clock_error": clock.get("error"),
            "missing_files": manifest.get("missing_files", []),
            "empty_graph_views": empty_views,
        }
    else:
        status["needs_review"].pop(rid, None)
    return True


def run_extraction(args, target, work, ids, settings, model, deadline, hf_store=None):
    ensure_settings(target, settings)
    download.write_json_atomic(target / "yoloe-model-info.json", model.info)
    # All labels are supervision records; they are never passed into perception.
    download.split_annotations([{"url_id": rid} for rid in ids], target)

    remote_completed, remote_partial = set(), set()
    if hf_store is not None:
        remote_completed, remote_partial = hf_store.sync_initial_state(target, settings)

    previous_path = target / "sgg-status.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    status = batch_status(ids, args.split, args.seed, previous)
    for rid in ids:
        if rid in remote_completed and rid not in status["completed"]:
            status["completed"].append(rid)
    save_status(target, status)
    if hf_store is not None:
        hf_store.upload_root_metadata(target)

    keep_local = getattr(args, "keep_local", False)
    try:
        for index, rid in enumerate(ids, 1):
            if time.monotonic() >= deadline:
                status["state"] = "budget_reached"
                break
            print(f"\n[{index}/{len(ids)}] {rid}", flush=True)
            status["current"] = {"recording_id": rid, "stage": "resume_verification"}
            save_status(target, status)
            try:
                review_required = args.retry_review and rid in status["needs_review"]
                if rid in remote_completed and not review_required:
                    print(f"Verified on Hugging Face ({hf_store.repo_id}); skipping GPU extraction.", flush=True)
                    status["failed"].pop(rid, None)
                    continue
                if (rid in status["completed"] and not review_required
                        and completed_recording(target, rid, settings)):
                    print("Verified previous output; skipping GPU extraction.", flush=True)
                    status["failed"].pop(rid, None)
                    if hf_store is not None and rid not in remote_completed:
                        hf_store.upload_recording(target, rid, complete=True)
                        remote_completed.add(rid)
                        if not keep_local:
                            shutil.rmtree(target / "recordings" / rid, ignore_errors=True)
                    continue
                if rid in status["completed"]:
                    status["completed"].remove(rid)
                if hf_store is not None and rid in remote_partial and not (target / "recordings" / rid / "graphs").exists():
                    print(f"Restoring partial checkpoint for {rid} from {hf_store.repo_id}...", flush=True)
                    hf_store.restore_partial(target, rid)
                if not extract_recording(args, target, work, rid, settings, model, deadline, status):
                    if hf_store is not None and (target / "recordings" / rid).is_dir():
                        print(f"Uploading partial checkpoint for {rid} to {hf_store.repo_id}...", flush=True)
                        hf_store.upload_recording(target, rid, complete=False)
                        if not keep_local:
                            shutil.rmtree(target / "recordings" / rid, ignore_errors=True)
                    status["state"] = "budget_reached"
                    break
                status["completed"].append(rid)
                status["failed"].pop(rid, None)
                save_status(target, status)
                if hf_store is not None:
                    print(f"Uploading {rid} to Hugging Face ({hf_store.repo_id})...", flush=True)
                    hf_store.upload_recording(target, rid, complete=True)
                    remote_completed.add(rid)
                    if not keep_local:
                        shutil.rmtree(target / "recordings" / rid, ignore_errors=True)
                print(f"COMPLETE {rid}", flush=True)
            except (MemoryError, PermissionError):
                raise
            except Exception as exc:
                if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                    raise
                if rid in status["completed"]:
                    status["completed"].remove(rid)
                status["failed"][rid] = {
                    "stage": (status.get("current") or {}).get("stage"),
                    "view": (status.get("current") or {}).get("view"),
                    "error_type": type(exc).__name__, "error": str(exc),
                }
                print(f"FAILED {rid}: {type(exc).__name__}: {exc}", flush=True)
            finally:
                save_status(target, status)
        if status["state"] == "running":
            status["state"] = ("complete_with_issues" if status["pending"] or status["needs_review"]
                               or status["failed"] else "complete")
        status["current"] = None
    except BaseException as exc:
        status["state"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        status["error_type"] = type(exc).__name__
        status["error"] = str(exc)
        raise
    finally:
        save_status(target, status)
        if hf_store is not None:
            try:
                hf_store.upload_status(target, message=f"Update sgg-status ({status['state']})")
            except Exception as hf_exc:
                print(f"Warning: failed to sync sgg-status.json to HF: {hf_exc}", flush=True)
        print(f"Completed {len(status['completed'])}/{len(status['recordings'])}; "
              f"pending {len(status['pending'])}; review {len(status['needs_review'])}. "
              f"Status: {target / 'sgg-status.json'}", flush=True)
    if not status["completed"] and status["failed"] and status["state"] != "budget_reached":
        raise RuntimeError(f"No recording completed. Inspect {target / 'sgg-status.json'}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "extract"), nargs="?", default="pilot")
    parser.add_argument("--target", default="/kaggle/working/CoMind_YOLOE_L" if Path("/kaggle/working").is_dir()
                        else "data/CoMind_YOLOE_L")
    parser.add_argument("--work-dir", default="/tmp/comind-yoloe-work")
    parser.add_argument("--split", choices=("train", "test", "all"), default="train")
    parser.add_argument("--sessions", type=int, help="Seeded recording count; pilot defaults to 3, extract to the full split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot-samples", type=int, default=60, help="Task-balanced annotation events (T1 has two views)")
    parser.add_argument("--weights", default=DEFAULT_SETTINGS["weights"])
    parser.add_argument("--imgsz", type=int, default=DEFAULT_SETTINGS["input_size"])
    parser.add_argument("--confidence", type=float, default=DEFAULT_SETTINGS["detection_threshold"])
    parser.add_argument("--nms-iou", type=float, default=DEFAULT_SETTINGS["nms_iou"])
    parser.add_argument("--max-objects", type=int, default=DEFAULT_SETTINGS["max_objects"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_SETTINGS["batch_size"])
    parser.add_argument("--chunk-seconds", type=int, default=60)
    parser.add_argument("--device", default="0", help="CUDA device index")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--geometry-only", action="store_true", help="Omit REACT++ semantic edges")
    parser.add_argument("--max-hours", type=float, default=5.)
    parser.add_argument("--keep-videos", action="store_true")
    parser.add_argument("--hf-repo", default=None, help="Optional Hugging Face dataset repo '<owner>/<name>' for resumable sync")
    parser.add_argument("--hf-public", action="store_true", help="Create Hugging Face dataset repo as public (default private)")
    parser.add_argument("--keep-local", action="store_true", help="Keep local recording folders after verified HF upload")
    parser.add_argument("--retry-review", action="store_true", help="Re-export sessions with modality review flags")
    parser.add_argument("--dry-run", action="store_true", help="Read manifests without downloading payloads/model")
    parser.add_argument("--base-url", default=source.DEFAULT_BASE_URL)
    args = parser.parse_args(argv)
    if args.mode == "pilot":
        if args.split != "train":
            parser.error("The detector-design pilot uses training recordings only.")
        if args.sessions is None:
            args.sessions = 3
    for name in ("imgsz", "max_objects", "batch_size", "pilot_samples", "chunk_seconds"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if (not 0 < args.confidence < 1 or not 0 < args.nms_iou <= 1
            or not math.isfinite(args.max_hours) or args.max_hours <= 0):
        parser.error("--confidence must be in (0,1), --nms-iou in (0,1], --max-hours must be positive and finite")
    return args


def main(argv=None):
    args = parse_args(argv)
    ids = download.select_sessions(args.sessions, args.seed, args.split)
    if args.dry_run:
        download.make_plan(ids, args.base_url, allow_missing=True, show_files=True)
        return
    target, work = Path(args.target).resolve(), Path(args.work_dir).resolve()
    if target == work or target.is_relative_to(work) or work.is_relative_to(target):
        raise ValueError("Use separate output and temporary video directories.")
    target.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    hf_store = None
    if args.hf_repo:
        from .hf_sync import HFCheckpointStore
        hf_store = HFCheckpointStore(args.hf_repo, private=not args.hf_public)
        hf_store.ensure_repo()
    deadline = time.monotonic() + args.max_hours * 3600
    source.write_split_files(str(target))
    download_annotations(target, args.base_url)
    vocabulary = build_vocabulary(target)
    from .perception import Perception
    semantic = args.mode == "extract" and not args.geometry_only
    settings = {**DEFAULT_SETTINGS, "schema_version": 3,
                "backend": "yoloe_hybrid" if semantic else "yoloe_geometry",
                "weights": args.weights, "input_size": args.imgsz,
                "batch_size": args.batch_size, "detection_threshold": args.confidence,
                "nms_iou": args.nms_iou, "max_objects": args.max_objects, "device": args.device,
                "half": not (args.fp32 or args.device.lower() == "cpu"), "semantic": semantic,
                "graph_fps": 5, "tracking_fps": 5, "chunk_seconds": args.chunk_seconds,
                "geometry_neighbors": 4, "geometry_radius": .35,
                "vocabulary": vocabulary}
    model = Perception(settings, vocabulary["classes"])
    # Pin checkpoint content, model/library versions and embedding semantics to every resume.
    settings["model_identity"] = model.info
    if args.mode == "pilot":
        from .pilot import run_pilot
        download.write_json_atomic(target / "pilot-vocabulary.json", vocabulary)
        download.write_json_atomic(target / "pilot-settings.json", settings)
        report = run_pilot(target, work, ids, model, samples=args.pilot_samples, seed=args.seed,
                  base_url=args.base_url, batch_size=args.batch_size)
        print(f"Pilot reports: {target / 'pilot'}", flush=True)
        if report["diagnostics"]["unique_frames_inferred"] == 0:
            raise RuntimeError(f"No verified frame was inferred. Inspect {target / 'pilot' / 'summary.json'}")
    else:
        ensure_settings(target, settings)
        download.write_json_atomic(target / "vocabulary.json", vocabulary)
        run_extraction(args, target, work, ids, settings, model, deadline, hf_store=hf_store)


if __name__ == "__main__":
    main()
