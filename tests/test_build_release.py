"""Tests for tools/build_release.py manifest verification and safe ZIP packaging."""

from __future__ import annotations

import hashlib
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
        manifest = dist_dir / f"{build_release_mod.APP_NAME}.files.json"
        return dist_dir, app_dir, manifest

    def test_build_release_zip_only_manifest_rejects_modified_untracked_or_symlink(self) -> None:
        self.assertIn("Pause", build_release_mod.QUICKSTART_TXT)
        self.assertIn("阿芙小助手", build_release_mod.QUICKSTART_TXT)
        self.assertIn("Alf Assistant", build_release_mod.QUICKSTART_TXT)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist_dir, app_dir, manifest = self._seed_fake_repo(root)

            def _fake_pyinstaller(cmd, **kwargs):
                details = Path(cmd[cmd.index("--version-file") + 1]).read_text(encoding="utf-8")
                self.assertIn("阿芙小助手", details)
                self.assertIn("Alf Assistant", details)
                self.assertIn("(1, 0, 2, 0)", details)
                app_dir.mkdir(parents=True, exist_ok=True)
                (app_dir / f"{build_release_mod.APP_NAME}.exe").write_bytes(b"MZ-fake-exe-v1")
                return mock.MagicMock(returncode=0)

            with mock.patch.object(build_release_mod, "REPO_ROOT", root):
                # 1. Seed pristine bundle + manifest through public full build_release(skip_pyinstaller=False)
                with mock.patch("tools.build_release.subprocess.run", side_effect=_fake_pyinstaller):
                    zip0, sums0 = build_release_mod.build_release("v1.0.2", skip_pyinstaller=False)
                self.assertTrue(zip0.is_file())
                self.assertEqual(zip0.name, "SilverCityGambler-v1.0.2-win64.zip")
                self.assertTrue(manifest.is_file())
                expected_sha0 = hashlib.sha256(zip0.read_bytes()).hexdigest()
                self.assertEqual(sums0.read_text("utf-8").strip(), f"{expected_sha0}  {zip0.name}")

                # 2. Pristine --zip-only succeeds, emits ZIP + exact SHA256SUMS.txt, and refreshes manifest
                zip_path, sums_path = build_release_mod.build_release("v1.0.2", skip_pyinstaller=True)
                self.assertTrue(zip_path.is_file())
                self.assertTrue(sums_path.is_file())
                expected_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
                self.assertEqual(sums_path.read_text("utf-8").strip(), f"{expected_sha}  {zip_path.name}")
                refreshed = json.loads(manifest.read_text("utf-8"))
                self.assertIn("LICENSE", refreshed)
                self.assertIn("使用说明.txt", refreshed)
                self.assertIn(f"{build_release_mod.APP_NAME}.exe", refreshed)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    names = set(zf.namelist())
                    self.assertIn(f"{build_release_mod.APP_NAME}/{build_release_mod.APP_NAME}.exe", names)
                    self.assertIn(f"{build_release_mod.APP_NAME}/LICENSE", names)

                # 3. Missing manifest, corrupt JSON manifest, and non-dict JSON manifest must be rejected
                saved_manifest = manifest.read_text("utf-8")
                manifest.unlink()
                with self.assertRaises(ValueError):
                    build_release_mod.build_release("v1.0.2", skip_pyinstaller=True)

                manifest.write_text("{corrupt-json", encoding="utf-8")
                with self.assertRaises(ValueError):
                    build_release_mod.build_release("v1.0.2", skip_pyinstaller=True)

                manifest.write_text("[]", encoding="utf-8")
                with self.assertRaises(ValueError):
                    build_release_mod.build_release("v1.0.2", skip_pyinstaller=True)
                manifest.write_text(saved_manifest, encoding="utf-8")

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

                # 6. Symlink inside app_dir (and symlinked root) rejected (skip cleanly if OS denies symlink privilege)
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

                # Also verify symlinked app_dir root is rejected via public skip_pyinstaller=True
                real_app = dist_dir / f"{build_release_mod.APP_NAME}_real"
                app_dir.rename(real_app)
                try:
                    os.symlink(real_app, app_dir, target_is_directory=True)
                except OSError:
                    real_app.rename(app_dir)
                else:
                    try:
                        with self.assertRaises(ValueError) as ctx_root:
                            build_release_mod.build_release("v1.0.2", skip_pyinstaller=True)
                        self.assertIn("symlink", str(ctx_root.exception).lower())
                    finally:
                        app_dir.unlink()
                        real_app.rename(app_dir)


if __name__ == "__main__":
    unittest.main()
