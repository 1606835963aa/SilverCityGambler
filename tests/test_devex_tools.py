"""Tests for DevEx tooling: unified verification gate, AST static guards, pre-commit hook, and env snapshot."""

from __future__ import annotations

import ast
import contextlib
import ctypes
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from scarlet_gambit.gui import controller as gui_controller
from scarlet_gambit.runner import input_driver
from tools import check_hygiene
from tools import env_snapshot
from tools import verify_all

REPO_ROOT = Path(__file__).resolve().parent.parent


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )


def _init_temp_git_repo(root: Path) -> None:
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test Bot")
    (root / "scarlet_gambit" / "gui" / "web").mkdir(parents=True, exist_ok=True)
    (root / "scarlet_gambit" / "__init__.py").write_text("__version__ = '0.0.1'\n", encoding="utf-8")
    (root / "scarlet_gambit" / "gui" / "web" / "app.js").write_text("const ready = true;\n", encoding="utf-8")


class TestVerifyAllStaticGuards(unittest.TestCase):
    def test_flags_detached_process_and_hex_literal_in_production_code(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pkg = root / "scarlet_gambit"
            pkg.mkdir(parents=True)
            (pkg / "bad_attr.py").write_text(
                "import subprocess\nsubprocess.Popen(['x'], creationflags=subprocess.DETACHED_PROCESS)\n",
                encoding="utf-8",
            )
            (pkg / "bad_hex_kw.py").write_text(
                "import subprocess\nsubprocess.Popen(['x'], creationflags=0x00000008)\n",
                encoding="utf-8",
            )
            (pkg / "bad_bitor.py").write_text(
                "FLAGS = 0x08000000 | 0x00000008\n",
                encoding="utf-8",
            )
            (pkg / "bad_dict.py").write_text(
                "kw = {}\nkw['creationflags'] = 0x08000000 | 0x00000008\n",
                encoding="utf-8",
            )
            (pkg / "bad_getattr.py").write_text(
                "import subprocess\nval = getattr(subprocess, 'DETACHED_PROCESS', 0)\n",
                encoding="utf-8",
            )
            (pkg / "bad_assign_name.py").write_text(
                "creationflags = 0x00000008\n",
                encoding="utf-8",
            )
            (pkg / "bad_augassign.py").write_text(
                "kw = {'creationflags': 0x08000000}\nkw['creationflags'] |= 0x00000008\n",
                encoding="utf-8",
            )

            issues = verify_all.check_static_guards(root)
            joined = "\n".join(issues)
            for fname in (
                "bad_attr.py",
                "bad_hex_kw.py",
                "bad_bitor.py",
                "bad_dict.py",
                "bad_getattr.py",
                "bad_assign_name.py",
                "bad_augassign.py",
            ):
                self.assertIn(fname, joined, f"Expected {fname} to be flagged; got: {issues}")

    def test_ignores_comments_docstrings_docs_and_tests_for_detached_process(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "scarlet_gambit").mkdir(parents=True)
            (root / "docs").mkdir(parents=True)
            (root / "tests").mkdir(parents=True)

            (root / "scarlet_gambit" / "clean.py").write_text(
                '"""Never use subprocess.DETACHED_PROCESS or 0x00000008 with powershell.exe."""\n'
                "# Comment: subprocess.DETACHED_PROCESS | 0x00000008 is forbidden\n"
                "import subprocess\n"
                "HAND_SIZE = 8\n"
                "SAFE_FLAGS = 0x08000000 | 0x00000200\n"
                "unrelated_mask = HAND_SIZE | 8\n"
                "creationflags = 1 << 27\n"
                "def spawn():\n"
                "    return subprocess.Popen(['x'], creationflags=1 << 27)\n",
                encoding="utf-8",
            )
            (root / "docs" / "WINDOWS_LIVE_FACTS.md").write_text(
                "Do not pass subprocess.DETACHED_PROCESS (0x00000008).\n",
                encoding="utf-8",
            )
            (root / "tests" / "test_guard.py").write_text(
                "flags = 0x08000000\nassert (flags & 0x00000008) == 0\n",
                encoding="utf-8",
            )

            self.assertEqual(verify_all.check_static_guards(root), [])

    def test_flags_sys_executable_without_utf8_in_tests_and_tools(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tests").mkdir(parents=True)
            (root / "tools").mkdir(parents=True)

            (root / "tests" / "test_bad_subproc.py").write_text(
                "import subprocess, sys\n"
                "def run_a(real_popen, script):\n"
                "    real_popen([sys.executable, '-u', str(script)])\n"
                "    cmd = [sys.executable, str(script)]\n"
                "    subprocess.run((sys.executable, '-m', 'unittest'))\n"
                "    late_c = [sys.executable, '-c', 'print(1)', '-X', 'utf8']\n"
                "    late_script_lit = [sys.executable, 'script.py', '-X', 'utf8']\n"
                "    late_script_var = [sys.executable, str(script), '-X', 'utf8']\n"
                "    lower_x = [sys.executable, '-xutf8', '-c', 'pass']\n"
                "    return cmd, late_c, late_script_lit, late_script_var, lower_x\n",
                encoding="utf-8",
            )
            (root / "tools" / "bad_helper.py").write_text(
                "import subprocess, sys\n"
                "subprocess.run([sys.executable, 'tools/check_hygiene.py'])\n",
                encoding="utf-8",
            )

            issues = verify_all.check_static_guards(root)
            test_hits = [msg for msg in issues if "test_bad_subproc.py" in msg]
            tool_hits = [msg for msg in issues if "bad_helper.py" in msg]
            self.assertEqual(len(test_hits), 7, f"Expected 7 violations in test_bad_subproc.py, got: {issues}")
            self.assertEqual(len(tool_hits), 1, f"Expected 1 violation in bad_helper.py, got: {issues}")

    def test_allows_sys_executable_with_utf8_and_passes_on_real_repo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tests").mkdir(parents=True)
            (root / "tools").mkdir(parents=True)

            (root / "tests" / "test_good_subproc.py").write_text(
                "import subprocess, sys\n"
                "def run_ok(real_popen, script):\n"
                "    real_popen([sys.executable, '-X', 'utf8', '-u', str(script)])\n"
                "    cmd = [sys.executable, '-W', 'ignore', '-X', 'utf8', str(script)]\n"
                "    combined = [sys.executable, '-Xutf8', '-c', 'pass']\n"
                "    subprocess.run((sys.executable, '-X', 'utf8', '-m', 'unittest'))\n"
                "    return cmd, combined\n",
                encoding="utf-8",
            )
            (root / "tools" / "good_helper.py").write_text(
                "import subprocess, sys\n"
                "subprocess.run([sys.executable, '-X', 'utf8', 'tools/check_hygiene.py'])\n",
                encoding="utf-8",
            )

            self.assertEqual(verify_all.check_static_guards(root), [])

        self.assertEqual(verify_all.check_static_guards(REPO_ROOT), [])


class TestVerifyAllCli(unittest.TestCase):
    def test_fast_mode_skips_unittest_and_history_but_enforces_fast_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_temp_git_repo(root)

            # Commit 1: plant a historical privacy leak so --check-history WOULD fail if invoked
            secret_file = root / "old_note.txt"
            secret_file.write_text("UID: " + "100" + "9999999\n", encoding="utf-8")
            _git(root, "add", ".")
            _git(root, "commit", "-q", "-m", "initial with leak")

            # Commit 2: remove leak from working tree, and add a deliberately failing unittest
            secret_file.unlink()
            (root / "tests").mkdir(exist_ok=True)
            (root / "tests" / "test_always_fail.py").write_text(
                "import unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_boom(self):\n"
                "        self.fail('should not run in --fast mode')\n",
                encoding="utf-8",
            )
            _git(root, "add", "-A")
            _git(root, "commit", "-q", "-m", "clean working tree")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                rc = verify_all.main(["--fast", "--repo-root", str(root)])
            self.assertEqual(rc, 0, f"Expected --fast to succeed, output:\n{buf.getvalue()}")

            # Stage trailing whitespace -> git diff --cached --check must fail --fast
            (root / "scarlet_gambit" / "gui" / "web" / "app.js").write_text(
                "const ready = true;   \n",
                encoding="utf-8",
            )
            _git(root, "add", "scarlet_gambit/gui/web/app.js")
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2), contextlib.redirect_stderr(buf2):
                rc2 = verify_all.main(["--fast", "--repo-root", str(root)])
            self.assertNotEqual(rc2, 0, "Expected staged trailing whitespace to fail --fast")

            # Clean whitespace but introduce JS syntax error -> node --check must fail --fast
            (root / "scarlet_gambit" / "gui" / "web" / "app.js").write_text(
                "const broken = (;\n",
                encoding="utf-8",
            )
            _git(root, "add", "scarlet_gambit/gui/web/app.js")
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3), contextlib.redirect_stderr(buf3):
                rc3 = verify_all.main(["--fast", "--repo-root", str(root)])
            self.assertNotEqual(rc3, 0, "Expected invalid JS syntax to fail --fast")

    def test_install_hook_writes_portable_hook_and_protects_existing_hook(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_temp_git_repo(root)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                rc = verify_all.main(["--install-hook", "--repo-root", str(root)])
            self.assertEqual(rc, 0, f"Hook install failed:\n{buf.getvalue()}")

            hook_path = root / ".git" / "hooks" / "pre-commit"
            self.assertTrue(hook_path.is_file())
            hook_text = hook_path.read_text(encoding="utf-8")
            self.assertTrue(hook_text.startswith("#!/usr/bin/env sh\n"))
            self.assertIn("tools/verify_all.py --fast", hook_text)
            self.assertIn("sys.version_info >= (3,)", hook_text)
            self.assertEqual(
                check_hygiene.scan_text_content(hook_text, "pre-commit", []),
                [],
                "Generated pre-commit hook must contain zero personal/drive paths",
            )
            if os.name != "nt":
                self.assertTrue(bool(hook_path.stat().st_mode & stat.S_IXUSR))

            # Unrelated existing hook must not be clobbered without --force
            custom_content = "#!/usr/bin/env sh\necho custom-hook\n"
            hook_path.write_text(custom_content, encoding="utf-8")
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2), contextlib.redirect_stderr(buf2):
                rc2 = verify_all.main(["--install-hook", "--repo-root", str(root)])
            self.assertNotEqual(rc2, 0, "Expected --install-hook without --force to refuse clobbering custom hook")
            self.assertEqual(hook_path.read_text(encoding="utf-8"), custom_content)

            # With --force, overwrite succeeds
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3), contextlib.redirect_stderr(buf3):
                rc3 = verify_all.main(["--install-hook", "--force", "--repo-root", str(root)])
            self.assertEqual(rc3, 0, f"Expected --install-hook --force to succeed:\n{buf3.getvalue()}")
            self.assertIn("tools/verify_all.py --fast", hook_path.read_text(encoding="utf-8"))

            # Subdirectory inside a git repo must fail instead of modifying the enclosing repo's hook
            nested = root / "nested_subdir"
            nested.mkdir()
            hook_path.write_text(custom_content, encoding="utf-8")
            buf4 = io.StringIO()
            with contextlib.redirect_stdout(buf4), contextlib.redirect_stderr(buf4):
                rc4 = verify_all.main(["--install-hook", "--force", "--repo-root", str(nested)])
            self.assertNotEqual(rc4, 0, "Expected --install-hook on nested non-root subdir to fail")
            self.assertEqual(hook_path.read_text(encoding="utf-8"), custom_content)

    def test_missing_node_produces_clear_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_temp_git_repo(root)
            _git(root, "add", ".")
            _git(root, "commit", "-q", "-m", "init")

            buf = io.StringIO()
            with mock.patch("shutil.which", return_value=None):
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    rc = verify_all.main(["--fast", "--repo-root", str(root)])
            self.assertNotEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("node", out.lower())
            self.assertNotIn("Traceback", out)

    def test_ci_mode_handles_single_commit_repo_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _init_temp_git_repo(root)
            (root / "tests").mkdir(exist_ok=True)
            (root / "tests" / "__init__.py").write_text("", encoding="utf-8")
            (root / "tests" / "test_smoke.py").write_text(
                "import unittest\n"
                "class Smoke(unittest.TestCase):\n"
                "    def test_ok(self):\n"
                "        self.assertTrue(True)\n",
                encoding="utf-8",
            )
            _git(root, "add", ".")
            _git(root, "commit", "-q", "-m", "initial commit")

            buf = io.StringIO()
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GITHUB_BASE_REF", None)
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    rc = verify_all.main(["--ci", "--repo-root", str(root)])
            self.assertEqual(rc, 0, f"Expected --ci on single-commit repo to pass:\n{buf.getvalue()}")
            self.assertIn("VERIFY_ALL (ci) PASSED", buf.getvalue())


class TestEnvSnapshot(unittest.TestCase):
    def test_collect_env_snapshot_schema_and_zero_privacy_leaks(self) -> None:
        snap = env_snapshot.collect_env_snapshot(raw_paths=False)
        serialized = json.dumps(snap, ensure_ascii=False)
        self.assertEqual(
            check_hygiene.scan_text_content(serialized, "env_snapshot.json", []),
            [],
            f"Redacted env_snapshot leaked privacy pattern: {serialized}",
        )
        for key in ("platform", "python", "is_admin", "game_window", "winrt_ocr"):
            self.assertIn(key, snap)
        for py_key in ("version", "arch", "utf8_mode", "in_venv", "executable"):
            self.assertIn(py_key, snap["python"])
        for win_key in ("found", "ambiguous", "title", "hwnd", "width", "height", "focused", "iconic", "exe"):
            self.assertIn(win_key, snap["game_window"])
        self.assertIn("available", snap["winrt_ocr"])
        self.assertIn("languages", snap["winrt_ocr"])
        self.assertIsInstance(snap["winrt_ocr"]["languages"], list)

    def test_privacy_redaction_collapses_folders_and_strips_uids_unc_and_usernames(self) -> None:
        drive_cn_path = "Z:" + "\\系统内容\\文档\\project\\.venv\\Scripts\\python.exe"
        user_path = "C:" + "\\Users\\" + "Alice\\foo\\bar\\python.exe"
        unc_path = "\\\\fileserver01\\alice\\venv\\python.exe"
        uid_tag_path = "Z:" + "\\logs\\UID" + ": 99887766\\python.exe"
        uid_10_path = "Z:" + "\\run_" + "100" + "9876543\\python.exe"

        self.assertEqual(env_snapshot.redact_path(drive_cn_path), "<drive>/.../Scripts/python.exe")
        self.assertEqual(env_snapshot.redact_path(user_path), "<user-home>/.../bar/python.exe")
        self.assertEqual(env_snapshot.redact_path(unc_path), "//<host>/<share>/.../python.exe")
        self.assertNotIn("99887766", env_snapshot.redact_path(uid_tag_path))
        self.assertNotIn("系统内容", env_snapshot.redact_path(drive_cn_path))
        self.assertNotIn("fileserver01", env_snapshot.redact_path(unc_path))

        for sample in (drive_cn_path, user_path, unc_path, uid_tag_path, uid_10_path):
            redacted = env_snapshot.redact_path(sample)
            self.assertEqual(
                check_hygiene.scan_text_content(redacted, "redacted", []),
                [],
                f"redact_path({sample!r}) -> {redacted!r} still triggered hygiene",
            )
            self.assertNotIn("Alice", redacted)

            with mock.patch.object(sys, "executable", sample):
                snap_safe = env_snapshot.collect_env_snapshot(raw_paths=False)
                snap_raw = env_snapshot.collect_env_snapshot(raw_paths=True)

            self.assertEqual(
                check_hygiene.scan_text_content(json.dumps(snap_safe, ensure_ascii=False), "snap_safe.json", []),
                [],
            )
            self.assertEqual(snap_raw["python"]["executable"], sample)

    def test_non_win32_fallback_skips_powershell_and_win32gui(self) -> None:
        with (
            mock.patch.object(sys, "platform", "linux"),
            mock.patch.dict(sys.modules, {"win32gui": None}),
            mock.patch.object(
                subprocess,
                "run",
                side_effect=AssertionError("powershell.exe must not be invoked on non-win32"),
            ),
        ):
            snap = env_snapshot.collect_env_snapshot(raw_paths=False)

        self.assertFalse(snap["is_admin"])
        self.assertFalse(snap["game_window"]["found"])
        self.assertIsNone(snap["game_window"]["hwnd"])
        self.assertFalse(snap["game_window"]["iconic"])
        self.assertIsNone(snap["game_window"]["exe"])
        self.assertEqual(snap["winrt_ocr"], {"available": False, "languages": []})

    def test_reuses_input_driver_and_controller_seams_via_os_boundaries_on_win32(self) -> None:
        self.assertIs(env_snapshot.detect_game_window, input_driver.detect_game_window)
        self.assertIs(env_snapshot._get_window_exe_name, input_driver._get_window_exe_name)
        self.assertIs(env_snapshot.is_process_admin, gui_controller.is_process_admin)

        def _enum_windows(cb, _param):
            cb(12345, None)

        fake_win32gui = types.SimpleNamespace(
            GetForegroundWindow=lambda: 99999,
            EnumWindows=_enum_windows,
            IsWindowVisible=lambda hwnd: hwnd == 12345,
            GetClassName=lambda hwnd: "UnrealWindow" if hwnd == 12345 else "Other",
            IsIconic=lambda hwnd: hwnd == 12345,
            GetClientRect=lambda hwnd: (0, 0, 0, 0),
            GetWindowText=lambda hwnd: "SilverPalace" if hwnd == 12345 else "",
        )
        fake_win32process = types.SimpleNamespace(
            GetWindowThreadProcessId=lambda hwnd: (1, 4242) if hwnd == 12345 else (0, 0),
        )

        class _FakeKernel32:
            def OpenProcess(self, _access, _inherit, pid):
                return 777 if pid == 4242 else 0

            def QueryFullProcessImageNameW(self, handle, _flags, buf, _len_ref):
                if handle != 777:
                    return 0
                buf.value = "C:\\Program Files\\SilverPalace\\SilverPalace-Win64-Shipping.exe"
                return 1

            def CloseHandle(self, _handle):
                return 1

        fake_windll = types.SimpleNamespace(
            shell32=types.SimpleNamespace(IsUserAnAdmin=lambda: 1),
        )
        fake_proc = subprocess.CompletedProcess(
            args=["powershell.exe"],
            returncode=0,
            stdout="en-US\nzh-Hans-CN\n",
            stderr="",
        )
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.dict(
                sys.modules,
                {"win32gui": fake_win32gui, "win32process": fake_win32process},
            ),
            mock.patch.object(ctypes, "WinDLL", return_value=_FakeKernel32(), create=True),
            mock.patch.object(ctypes, "windll", fake_windll, create=True),
            mock.patch.object(subprocess, "run", return_value=fake_proc),
        ):
            snap = env_snapshot.collect_env_snapshot(raw_paths=False)

        self.assertTrue(snap["is_admin"])
        self.assertTrue(snap["game_window"]["found"])
        self.assertEqual(snap["game_window"]["hwnd"], 12345)
        self.assertTrue(snap["game_window"]["iconic"])
        self.assertEqual(snap["game_window"]["exe"], "silverpalace-win64-shipping.exe")
        self.assertEqual(snap["winrt_ocr"], {"available": True, "languages": ["en-US", "zh-Hans-CN"]})

    def test_win32_isiconic_error_and_ocr_timeout_degrade_cleanly(self) -> None:
        iconic_calls = {"n": 0}

        def _flaky_iconic(_hwnd):
            iconic_calls["n"] += 1
            if iconic_calls["n"] == 1:
                return False
            raise OSError("window closed mid-query")

        def _enum_windows(cb, _param):
            cb(22222, None)

        fake_win32gui = types.SimpleNamespace(
            GetForegroundWindow=lambda: 22222,
            EnumWindows=_enum_windows,
            IsWindowVisible=lambda hwnd: hwnd == 22222,
            GetClassName=lambda hwnd: "UnrealWindow",
            IsIconic=_flaky_iconic,
            GetClientRect=lambda hwnd: (0, 0, 1920, 1080),
            GetWindowText=lambda hwnd: "Silver Palace",
        )
        fake_win32process = types.SimpleNamespace(
            GetWindowThreadProcessId=lambda hwnd: (1, 0),
        )
        fake_windll = types.SimpleNamespace(
            shell32=types.SimpleNamespace(IsUserAnAdmin=lambda: 0),
        )
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch.dict(
                sys.modules,
                {"win32gui": fake_win32gui, "win32process": fake_win32process},
            ),
            mock.patch.object(ctypes, "windll", fake_windll, create=True),
            mock.patch.object(
                subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(cmd=["powershell.exe"], timeout=5.0),
            ),
        ):
            snap = env_snapshot.collect_env_snapshot(raw_paths=False)

        self.assertFalse(snap["is_admin"])
        self.assertTrue(snap["game_window"]["found"])
        self.assertEqual(snap["game_window"]["hwnd"], 22222)
        self.assertFalse(snap["game_window"]["iconic"])
        self.assertEqual(snap["winrt_ocr"], {"available": False, "languages": []})

    def test_cli_compact_outputs_single_line_privacy_safe_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = env_snapshot.main(["--compact"])
        self.assertEqual(rc, 0)
        lines = buf.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        parsed = json.loads(lines[0])
        self.assertIn("python", parsed)
        self.assertEqual(check_hygiene.scan_text_content(lines[0], "stdout", []), [])

    def test_scarlet_gambit_never_imports_tools_package(self) -> None:
        violations: list[str] = []
        for py_file in sorted((REPO_ROOT / "scarlet_gambit").rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "tools" or alias.name.startswith("tools."):
                            violations.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == "tools" or node.module.startswith("tools."):
                        violations.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} imports {node.module}")
        self.assertEqual(violations, [], f"Production package must never import tools.*: {violations}")


if __name__ == "__main__":
    unittest.main()
