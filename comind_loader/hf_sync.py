"""Resumable Hugging Face Hub dataset checkpointing for multi-session extraction."""

import json
import os
from pathlib import Path


def resolve_hf_token(token=None):
    """Resolve Hugging Face write token from argument or environment."""
    resolved = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not resolved or not str(resolved).strip():
        raise RuntimeError(
            "HF_TOKEN is required when --hf-repo is set. Add HF_TOKEN to Kaggle Secrets or export it."
        )
    return str(resolved).strip()


class HFCheckpointStore:
    """Persist verified CoMind recordings and partial chunk progress on Hugging Face Hub."""

    def __init__(self, repo_id, token=None, private=True, api=None):
        if not repo_id or "/" not in repo_id:
            raise ValueError(f"Expected Hugging Face dataset repo '<owner>/<name>', got: {repo_id!r}")
        self.repo_id = repo_id.strip()
        self.private = bool(private)
        if api is None:
            from huggingface_hub import HfApi
            self.token = resolve_hf_token(token)
            self.api = HfApi(token=self.token)
        else:
            self.token = token or os.environ.get("HF_TOKEN") or "test-token"
            self.api = api
        self.repo_files = set()

    def ensure_repo(self):
        self.api.create_repo(
            repo_id=self.repo_id,
            repo_type="dataset",
            private=self.private,
            exist_ok=True,
        )
        self.refresh_files()
        return self.repo_files

    def refresh_files(self):
        files = self.api.list_repo_files(repo_id=self.repo_id, repo_type="dataset")
        self.repo_files = set(files)
        return self.repo_files

    def _download_file(self, filename, local_dir):
        if hasattr(self.api, "hf_hub_download"):
            return Path(self.api.hf_hub_download(
                repo_id=self.repo_id,
                repo_type="dataset",
                filename=filename,
                local_dir=str(local_dir),
                token=self.token,
            ))
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(
            repo_id=self.repo_id,
            repo_type="dataset",
            filename=filename,
            local_dir=str(local_dir),
            token=self.token,
        ))

    def _download_patterns(self, local_dir, allow_patterns):
        if hasattr(self.api, "snapshot_download"):
            self.api.snapshot_download(
                repo_id=self.repo_id,
                repo_type="dataset",
                local_dir=str(local_dir),
                allow_patterns=allow_patterns,
                token=self.token,
            )
            return
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=self.repo_id,
            repo_type="dataset",
            local_dir=str(local_dir),
            allow_patterns=allow_patterns,
            token=self.token,
        )

    def sync_initial_state(self, target, settings):
        """Validate remote settings, pull sgg-status.json, and detect completed/partial sessions."""
        target = Path(target)
        self.ensure_repo()

        if "sgg-settings.json" in self.repo_files:
            from tempfile import TemporaryDirectory
            with TemporaryDirectory() as tmpdir:
                remote_settings_path = self._download_file("sgg-settings.json", tmpdir)
                remote_settings = json.loads(remote_settings_path.read_text(encoding="utf-8"))
            if remote_settings != settings:
                raise ValueError(
                    f"Hugging Face repo {self.repo_id} uses different sgg-settings.json. "
                    "Use matching flags or a new --hf-repo."
                )

        local_status = target / "sgg-status.json"
        if "sgg-status.json" in self.repo_files and not local_status.exists():
            self._download_file("sgg-status.json", target)

        remote_completed = set()
        remote_partial = set()
        for path in self.repo_files:
            parts = path.split("/")
            if len(parts) >= 4 and parts[0] == "recordings":
                rid = parts[1]
                if parts[2:] == ["belief_inputs", "manifest.json"]:
                    remote_completed.add(rid)
                elif parts[2] == "graphs" and parts[-1] == "progress.json":
                    remote_partial.add(rid)
        remote_partial -= remote_completed
        return remote_completed, remote_partial

    def upload_root_metadata(self, target):
        """Upload static settings, vocabulary, splits, and consolidated annotations once."""
        target = Path(target)
        patterns = []
        for name in ("sgg-settings.json", "vocabulary.json", "yoloe-model-info.json", "sgg-status.json"):
            if (target / name).is_file() and name not in self.repo_files:
                patterns.append(name)
        for folder in ("split", "annotations"):
            if (target / folder).is_dir() and not any(f.startswith(f"{folder}/") for f in self.repo_files):
                patterns.append(f"{folder}/**")
        if not patterns:
            return
        self.api.upload_folder(
            folder_path=str(target),
            repo_id=self.repo_id,
            repo_type="dataset",
            allow_patterns=patterns,
            commit_message="Upload extraction settings, vocabulary, and annotations",
        )
        self.refresh_files()

    def restore_partial(self, target, rid):
        """Download partial recording checkpoint & metadata from Hugging Face to resume mid-session."""
        target = Path(target)
        self._download_patterns(
            target,
            allow_patterns=[f"recordings/{rid}/**", f"metadata/{rid}/**"],
        )

    def upload_recording(self, target, rid, complete=True):
        """Atomically commit one recording (completed or partial checkpoint) plus sgg-status.json."""
        target = Path(target)
        patterns = [f"recordings/{rid}/**", f"metadata/{rid}/**"]
        if (target / "sgg-status.json").is_file():
            patterns.append("sgg-status.json")
        state_label = "complete" if complete else "partial checkpoint"
        self.api.upload_folder(
            folder_path=str(target),
            repo_id=self.repo_id,
            repo_type="dataset",
            allow_patterns=patterns,
            commit_message=f"Sync recording {rid} ({state_label})",
        )
        self.refresh_files()
        if complete:
            expected_manifest = f"recordings/{rid}/belief_inputs/manifest.json"
            if expected_manifest not in self.repo_files:
                raise RuntimeError(f"Upload verification failed: {expected_manifest} missing in {self.repo_id}")

    def upload_status(self, target, message="Update sgg-status.json"):
        target = Path(target)
        if not (target / "sgg-status.json").is_file():
            return
        self.api.upload_folder(
            folder_path=str(target),
            repo_id=self.repo_id,
            repo_type="dataset",
            allow_patterns=["sgg-status.json"],
            commit_message=message,
        )
        self.refresh_files()
