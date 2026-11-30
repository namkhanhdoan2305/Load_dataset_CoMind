"""Select exact CoMind payloads and verify resumable downloads."""

import json
import os
from pathlib import Path
import random
import shutil
import time

from . import source

GROUPS = {
    "leader_video": ["mp4s/leader_trimmed_sync.mp4"],
    "helper_video": ["mp4s/helper_trimmed_sync.mp4"],
    "leader_gaze": ["mps_leader_trimmed_vrs/eye_gaze/general_eye_gaze.csv"],
    "leader_hands": ["mps_leader_trimmed_vrs/hand_tracking/hand_tracking_results.csv"],
    "transcripts": ["transcripts/leader_trimmed_sync_transcript.json",
                    "transcripts/helper_trimmed_sync_transcript.json"],
}

OPTIONAL_GROUPS = {
    "leader_calibration": ["mps_leader_trimmed_vrs/slam/online_calibration.jsonl"],
}
ANNOTATIONS = ["dataset_joint_attention_consolidated.json",
               "dataset_scoia_consolidated.json", "dataset_handover_consolidated.json"]


def select_sessions(count=30, seed=42, split="train"):
    """Select a reproducible prefix of an official split; None selects all."""
    splits = {"train": source.TRAIN_IDS, "test": source.TEST_IDS,
              "all": source.TRAIN_IDS + source.TEST_IDS}
    if split not in splits:
        raise ValueError("split must be train, test or all")
    ids = sorted(splits[split])
    if count is None:
        count = len(ids)
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= len(ids):
        raise ValueError(f"Choose between 1 and {len(ids)} {split} sessions")
    random.Random(seed).shuffle(ids)
    return ids[:count]


def retry(operation, attempts=4):
    for attempt in range(attempts):
        try:
            return operation()
        except Exception as exc:
            if attempt == attempts - 1:
                raise
            delay = min(2 ** (attempt + 1), 20)
            # Avoid printing HTTP request details that could contain credentials.
            print(f"{type(exc).__name__}; retrying in {delay}s", flush=True)
            time.sleep(delay)


def annotation_manifest(base_url=source.DEFAULT_BASE_URL):
    manifest = retry(lambda: source.fetch_manifest(
        base_url, "annotations", 60, dest_subpath="annotations"))
    available = {entry["path"] for entry in manifest["files"]}
    if not set(ANNOTATIONS).issubset(available):
        raise ValueError("Required consolidated annotation files are missing from source")
    source.filter_manifest_files([manifest], ANNOTATIONS, [])
    return manifest


def recording_manifest(rid, base_url=source.DEFAULT_BASE_URL, allow_missing=True):
    if not source.UUID_RE.fullmatch(rid):
        raise ValueError(f"Invalid recording ID: {rid!r}")
    manifest = retry(lambda: source.fetch_manifest(base_url, rid, 60))
    available = {entry["path"] for entry in manifest["files"]}
    missing_files = [path for files in GROUPS.values() for path in files if path not in available]
    missing = [name for name, paths in GROUPS.items() if any(p in missing_files for p in paths)]
    missing_optional = [name for name, paths in OPTIONAL_GROUPS.items()
                        if any(p not in available for p in paths)]
    manifest["missing_modalities"] = missing
    manifest["missing_files"] = missing_files
    manifest["missing_optional_modalities"] = missing_optional
    if missing:
        print(f"MISSING {rid}: {', '.join(missing)}", flush=True)
        if not allow_missing:
            raise ValueError("Missing required modalities; set allow_missing=True explicitly")
    patterns = [p for group in (GROUPS | OPTIONAL_GROUPS).values() for p in group]
    source.filter_manifest_files([manifest], patterns, [])
    if not manifest["files"]:
        raise ValueError(f"No selected files for {rid}")
    return manifest


def make_plan(ids, base_url=source.DEFAULT_BASE_URL, allow_missing=False, show_files=False, *, failures=None):
    """Return the exact downloads; collect recording failures when requested."""
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Choose a nonempty list of unique recording IDs")
    plan = []
    for index, rid in enumerate(ids, 1):
        if not source.UUID_RE.fullmatch(rid):
            raise ValueError(f"Invalid recording ID: {rid!r}")
        try:
            man = recording_manifest(rid, base_url, allow_missing)
        except (OSError, ValueError, KeyError, TypeError, source.DownloadError) as exc:
            if failures is None:
                raise
            failures[rid] = {"stage": "manifest", "error_type": type(exc).__name__, "error": str(exc)}
            print(f"FAILED {rid} manifest: {exc}", flush=True)
            continue
        plan.append(man)
        print(f"[{index}/{len(ids)}] {rid}: "
              f"{man['total_size_bytes'] / 1e9:.3f} GB, "
              f"{len(man['files'])} files", flush=True)
        if show_files:
            for entry in man["files"]:
                print(f"  {entry['path']} ({entry['size'] / 1e6:.3f} MB)")
    annotations = annotation_manifest(base_url)
    if show_files:
        for entry in annotations["files"]:
            print(f"  annotations/{entry['path']} ({entry['size'] / 1e6:.3f} MB)")
    plan.insert(0, annotations)
    total = sum(man["total_size_bytes"] for man in plan)
    biggest = max(e["size"] for man in plan for e in man["files"])
    print(f"TOTAL {total / 1e9:.3f} GB ({total / 2**30:.3f} GiB)")
    print(f"Largest temporary file: {biggest / 1e9:.3f} GB")
    return plan


def download_verified(man, entry, dest, base_url):
    dest = Path(dest)
    if not entry.get("hash"):
        raise ValueError(f"Source manifest has no hash for {entry['path']}")
    part = Path(str(dest) + ".part")
    # Interrupted writes may already contain all bytes. Verify them before
    # promotion; a corrupt complete partial must not request Range at EOF.
    if part.exists() and part.stat().st_size >= entry["size"]:
        if (not dest.exists() and part.stat().st_size == entry["size"]
                and source.file_digest(part, man["hash_algorithm"]) == entry["hash"]):
            os.replace(part, dest)
        else:
            part.unlink()
    url = source.build_url(base_url, man["url_id"], entry["path"])
    last_report = time.monotonic()

    def report_progress(delta, absolute):
        nonlocal last_report
        now = time.monotonic()
        if now - last_report >= 20:
            print(f"  {dest.name}: {absolute / 1e9:.3f}/{entry['size'] / 1e9:.3f} GB",
                  flush=True)
            last_report = now

    for attempt in range(2):
        source.download_file(url, str(dest), entry["size"],
                             report_progress, retries=4, timeout=60)
        digest = source.file_digest(dest, man["hash_algorithm"])
        if digest == entry["hash"]:
            return
        dest.unlink()
        if attempt == 1:
            raise RuntimeError(f"Source hash mismatch: {entry['path']}")


def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def grouped_destination(target, man, entry):
    if man["url_id"] == "annotations":
        return Path(target) / "annotations" / entry["path"]
    group = next(name for name, paths in (GROUPS | OPTIONAL_GROUPS).items() if entry["path"] in paths)
    return Path(target) / "recordings" / man["url_id"] / group / Path(entry["path"]).name


def adopt_existing(old, dest, entry, algorithm):
    """Reorganize only a selected payload, checking the copy before removing old bytes."""
    if old == dest:
        return
    for suffix in ("", ".part"):
        previous = Path(str(old) + suffix)
        destination = Path(str(dest) + suffix)
        if not previous.is_file():
            continue
        size = previous.stat().st_size
        if size > entry["size"] or (not suffix and size != entry["size"]):
            continue
        digest = source.file_digest(previous, algorithm)
        if not suffix and entry["hash"] and digest != entry["hash"]:
            continue
        if destination.exists():
            if destination.stat().st_size == size and source.file_digest(destination, algorithm) == digest:
                previous.unlink()
                continue
            if suffix:
                continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        copying = Path(str(destination) + ".migrating")
        shutil.copyfile(previous, copying)
        if copying.stat().st_size != size or source.file_digest(copying, algorithm) != digest:
            raise RuntimeError(f"Reorganization verification failed: {previous}")
        os.replace(copying, destination)
        previous.unlink()
        print(f"REORGANIZED {previous} -> {destination}", flush=True)


def split_annotations(plan, target):
    """Retain official event IDs and values, including null test annotations."""
    names = {"dataset_joint_attention_consolidated.json": "joint_attention.json",
             "dataset_scoia_consolidated.json": "interaction_anticipation.json",
             "dataset_handover_consolidated.json": "handover.json"}
    for original, filename in names.items():
        payload = json.loads((Path(target) / "annotations" / original).read_text())
        if not isinstance(payload.get("data"), dict):
            raise ValueError(f"Unsupported annotation structure: {original}")
        for man in plan:
            rid = man["url_id"]
            if rid == "annotations":
                continue
            data = {"recording_id": rid, "source_file": original,
                    "source_split": ("train" if rid in source.TRAIN_IDS else "test" if rid in source.TEST_IDS else None),
                    "dataset_version": payload.get("dataset_version"),
                    "file_timestamp": payload.get("file_timestamp"),
                    "recording_present_in_source": rid in payload["data"],
                    "data": payload["data"].get(rid, {})}
            write_json_atomic(Path(target) / "recordings" / rid / "annotations" / filename, data)
