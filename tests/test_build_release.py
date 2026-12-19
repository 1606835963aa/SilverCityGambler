"""Tests for tools/build_release.py manifest verification and safe ZIP packaging."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import tools.build_release as build_release_mod


class TestBuildRelease(unittest.TestCase):
    def _seed_fake_repo(self, root: Path) -> tuple[Path, Path, Path]:
        (root / "LICENSE").write_text("AGPL-3.0", encoding="utf-8")
        (root / "README.md").write_text("# README", encoding="utf-8")
        (root / "README_EN.md").write_text("# README EN", encoding="utf-8")
        dist_dir = root / "dist"
        app_dir = dist_dir / build_release_mod.APP_NAME
        app_dir.mkdir(parents=True, exist_ok=True)
        exe_path = app_dir / f"{build_release_mod.APP_NAME}.exe"
        exe_path.write_bytes(b"MZ-fake-exe-v1")
        manifest = dist_dir / f"{build_release_mod.APP_NAME}.files.json"
        return dist_dir, app_dir, manifest

    def test_build_release_zip_only_manifest_rejects_modified_untracked_or_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist_dir, app_dir, manifest = self._seed_fake_repo(root)

            with mock.patch.object(build_release_mod, "REPO_ROOT", root):
                # 1. Missing manifest must be rejected
                with self.assertRaises(ValueError):
                    build_release_mod.build_release("v1.0.2", skip_pyinstaller=True)

                # 2. Corrupt JSON manifest must be rejected
                manifest.write_text("{corrupt-json", encoding="utf-8")
                with self.assertRaises(ValueError):
                    build_release_mod.build_release("v1.0.2", skip_pyinstaller=True)

                # 3. Valid manifest succeeds, emits ZIP + SHA256SUMS.txt, and refreshes manifest
                initial_inv = build_release_mod._inventory(app_dir)
                manifest.write_text(json.dumps(initial_inv, indent=2), encoding="utf-8")
                zip_path, sums_path = build_release_mod.build_release("v1.0.2", skip_pyinstaller=True)
                self.assertTrue(zip_path.is_file())
                self.assertTrue(sums_path.is_file())
                refreshed = json.loads(manifest.read_text("utf-8"))
                self.assertIn("LICENSE", refreshed)
                self.assertIn("使用说明.txt", refreshed)
                self.assertIn(f"{build_release_mod.APP_NAME}.exe", refreshed)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    names = set(zf.namelist())
                    self.assertIn(f"{build_release_mod.APP_NAME}/{build_release_mod.APP_NAME}.exe", names)
                    self.assertIn(f"{build_release_mod.APP_NAME}/LICENSE", names)

                # 4. Mutated .exe must be rejected
                exe_path = app_dir / f"{build_release_mod.APP_NAME}.exe"
                orig_bytes = exe_path.read_bytes()
                exe_path.write_bytes(b"MZ-tampered-exe")
                with self.assertRaises(ValueError):
                    build_release_mod.build_release("v1.0.2", skip_pyinstaller=True)
                exe_path.write_bytes(orig_bytes)

                # 5. Untracked runtime files (pending_cards/queue.jsonl or user_cards.json) rejected
                pending = app_dir / "pending_cards" / "queue.jsonl"
                pending.parent.mkdir(parents=True, exist_ok=True)
                pending.write_text('{"id":"x"}\n', encoding="utf-8")
                with self.assertRaises(ValueError):
                    build_release_mod.build_release("v1.0.2", skip_pyinstaller=True)
                pending.unlink()
                pending.parent.rmdir()

                user_cards = app_dir / "user_cards.json"
                user_cards.write_text('{"cards":[]}', encoding="utf-8")
                with self.assertRaises(ValueError):
                    build_release_mod.build_release("v1.0.2", skip_pyinstaller=True)
                user_cards.unlink()

                # 6. Symlink inside app_dir must be rejected (skip cleanly if OS denies symlink privilege)
                outside = root / "secret.txt"
                outside.write_text("private", encoding="utf-8")
                link = app_dir / "leak.txt"
                try:
                    os.symlink(outside, link)
                except OSError:
                    link = None
                if link is not None:
                    try:
                        with self.assertRaises(ValueError) as ctx:
                            build_release_mod.build_release("v1.0.2", skip_pyinstaller=True)
                        self.assertIn("symlink", str(ctx.exception).lower())
                    finally:
                        link.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
