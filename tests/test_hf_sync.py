import fnmatch
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from comind_loader.hf_sync import HFCheckpointStore, resolve_hf_token


class _FakeHFApi:
    def __init__(self, remote_root: Path):
        self.remote_root = Path(remote_root)
        self.remote_root.mkdir(parents=True, exist_ok=True)
        self.uploads = []

    def create_repo(self, repo_id, repo_type="dataset", private=True, exist_ok=True):
        self.last_create = (repo_id, repo_type, private, exist_ok)

    def list_repo_files(self, repo_id, repo_type="dataset"):
        return sorted(
            p.relative_to(self.remote_root).as_posix()
            for p in self.remote_root.rglob("*") if p.is_file()
        )

    def hf_hub_download(self, repo_id, repo_type, filename, local_dir, token=None):
        src = self.remote_root / filename
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return str(dst)

    def snapshot_download(self, repo_id, repo_type, local_dir, allow_patterns=None, token=None):
        for rel in self.list_repo_files(repo_id, repo_type):
            if allow_patterns and not any(fnmatch.fnmatch(rel, pat.replace("/**", "/*")) or
                                          rel.startswith(pat.removesuffix("/**") + "/")
                                          for pat in allow_patterns):
                continue
            dst = Path(local_dir) / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.remote_root / rel, dst)

    def upload_folder(self, folder_path, repo_id, repo_type="dataset", allow_patterns=None, commit_message=None):
        folder_path = Path(folder_path)
        self.uploads.append(commit_message)
        for src in folder_path.rglob("*"):
            if not src.is_file():
                continue
            rel = src.relative_to(folder_path).as_posix()
            if allow_patterns:
                matched = any(
                    rel == pat
                    or (pat.endswith("/**") and rel.startswith(pat[:-3] + "/"))
                    or fnmatch.fnmatch(rel, pat)
                    for pat in allow_patterns
                )
                if not matched:
                    continue
            dst = self.remote_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


class HFSyncTests(unittest.TestCase):
    def test_requires_token_unless_explicit(self):
        self.assertEqual(resolve_hf_token("hf_abc"), "hf_abc")

    def test_multi_session_upload_resume_and_partial_restore(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            remote_root = tmp_path / "hf_remote"
            api = _FakeHFApi(remote_root)
            settings = {"weights": "yoloe-11l-seg.pt", "detection_threshold": 0.10}

            # Session 1 (Kaggle run #1): uploads root metadata, 1 completed session, and 1 partial checkpoint
            local1 = tmp_path / "kaggle_run1"
            local1.mkdir()
            (local1 / "sgg-settings.json").write_text(json.dumps(settings))
            (local1 / "vocabulary.json").write_text(json.dumps({"classes": ["plate"]}))
            (local1 / "sgg-status.json").write_text(json.dumps({"completed": ["rec-1"]}))
            (local1 / "annotations").mkdir()
            (local1 / "annotations" / "a.json").write_text("{}")

            # Completed rec-1
            (local1 / "recordings" / "rec-1" / "belief_inputs").mkdir(parents=True)
            (local1 / "recordings" / "rec-1" / "belief_inputs" / "manifest.json").write_text("{}")
            # Partial rec-2
            (local1 / "recordings" / "rec-2" / "graphs" / "leader").mkdir(parents=True)
            (local1 / "recordings" / "rec-2" / "graphs" / "leader" / "progress.json").write_text(json.dumps({"complete": False}))

            store1 = HFCheckpointStore("user/comind-yoloe", token="hf_test", api=api)
            comp1, part1 = store1.sync_initial_state(local1, settings)
            self.assertEqual((comp1, part1), (set(), set()))
            store1.upload_root_metadata(local1)
            store1.upload_recording(local1, "rec-1", complete=True)
            store1.upload_recording(local1, "rec-2", complete=False)

            # Session 2 (fresh Kaggle disk): discovers rec-1 completed & rec-2 partial, restores rec-2
            local2 = tmp_path / "kaggle_run2"
            local2.mkdir()
            store2 = HFCheckpointStore("user/comind-yoloe", token="hf_test", api=api)
            comp2, part2 = store2.sync_initial_state(local2, settings)
            self.assertEqual(comp2, {"rec-1"})
            self.assertEqual(part2, {"rec-2"})
            self.assertTrue((local2 / "sgg-status.json").is_file())

            store2.restore_partial(local2, "rec-2")
            self.assertTrue((local2 / "recordings" / "rec-2" / "graphs" / "leader" / "progress.json").is_file())
            self.assertFalse((local2 / "recordings" / "rec-1").exists())

            # Settings mismatch guard
            with self.assertRaisesRegex(ValueError, "different sgg-settings.json"):
                store2.sync_initial_state(local2, {"weights": "yoloe-11l-seg.pt", "detection_threshold": 0.25})


if __name__ == "__main__":
    unittest.main()
