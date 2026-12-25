"""Seam tests for Windows Win32InputDriver focus/PID/stop/UIPI guards, PersistentWinRTOcr, and Assistant error handling."""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scarlet_gambit.data_loader import CardDatabase, load_all_locales, load_rules
from scarlet_gambit.gui.controller import GuiController
from scarlet_gambit.runner.assistant import FrameObservation, RunnerConfig, ScarletGambitAssistant
from scarlet_gambit.runner.input_driver import (
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    FailsafeTriggered,
    FakeInputSink,
    Win32InputDriver,
    _INPUT,
    _POINT,
)
from scarlet_gambit.vision.ocr_worker import OcrResult, PersistentWinRTOcr


class _FakeSendInput:
    def __init__(self, on_send):
        self.argtypes = None
        self.restype = None
        self._on_send = on_send

    def __call__(self, count, ptr, size):
        inp = ctypes.cast(ptr, ctypes.POINTER(_INPUT)).contents
        return self._on_send(int(inp.u.mi.dwFlags))


class _FakeWin32Env:
    """OS-boundary fake for user32, win32gui, and win32process used to test real Win32InputDriver."""

    def __init__(
        self,
        *,
        hwnd: int = 100,
        pid: int = 4242,
        title: str = "SilverPalace",
        cls_name: str = "UnrealWindow",
        visible: bool = True,
    ):
        self.hwnd = hwnd
        self.fg_hwnd = hwnd
        self.pid = pid
        self.title = title
        self.cls_name = cls_name
        self.visible = visible
        self.cursor_pos = (500, 500)
        self.send_flags: list[int] = []
        self.set_cursor_calls: list[tuple[int, int]] = []
        self.send_return = 1
        self.set_cursor_return = 1
        self.on_set_cursor = None
        self.raise_in_fg = False
        self.raise_in_class = False
        self.raise_in_client_rect = False

        env = self

        class _User32:
            def __init__(self_u):
                self_u.SendInput = _FakeSendInput(self_u._handle_send)

            def _handle_send(self_u, flag: int) -> int:
                env.send_flags.append(flag)
                return env.send_return

            def GetCursorPos(self_u, ptr) -> int:
                pt = ctypes.cast(ptr, ctypes.POINTER(_POINT)).contents
                pt.x, pt.y = env.cursor_pos
                return 1

            def GetAsyncKeyState(self_u, vk: int) -> int:
                return 0

            def SetCursorPos(self_u, x: int, y: int) -> int:
                env.set_cursor_calls.append((x, y))
                if env.on_set_cursor is not None:
                    env.on_set_cursor(len(env.set_cursor_calls), x, y)
                return env.set_cursor_return

        class _Win32Gui:
            def GetForegroundWindow(self_g) -> int:
                if env.raise_in_fg:
                    raise OSError("GetForegroundWindow failed")
                return env.fg_hwnd

            def IsWindowVisible(self_g, hwnd: int) -> bool:
                return env.visible and hwnd == env.hwnd

            def GetClassName(self_g, hwnd: int) -> str:
                if env.raise_in_class:
                    raise OSError("GetClassName failed")
                return env.cls_name

            def GetWindowText(self_g, hwnd: int) -> str:
                return env.title

            def GetClientRect(self_g, hwnd: int):
                if env.raise_in_client_rect:
                    raise OSError("GetClientRect failed")
                return (0, 0, 1920, 1080)

            def ClientToScreen(self_g, hwnd: int, pt):
                return (0, 0)

        class _Win32Process:
            def GetWindowThreadProcessId(self_p, hwnd: int):
                return (1, env.pid)

        self.user32 = _User32()
        self.win32gui = _Win32Gui()
        self.win32process = _Win32Process()


class TestInputAndOcrHardening(unittest.TestCase):
    def _patch_os(self, env: _FakeWin32Env):
        return (
            mock.patch("scarlet_gambit.runner.input_driver.ctypes.WinDLL", create=True, return_value=env.user32),
            mock.patch.dict(sys.modules, {"win32gui": env.win32gui, "win32process": env.win32process}),
            mock.patch("scarlet_gambit.runner.input_driver.time.sleep", return_value=None),
        )

    def test_unverified_borders_never_receive_input_and_restoring_borders_resumes(self):
        from PIL import Image
        from scarlet_gambit.runner.input_driver import UnsupportedViewport

        env = _FakeWin32Env()
        env.win32gui.GetClientRect = lambda hwnd: (0, 0, 2560, 1600)
        full = Image.new("RGB", (2560, 1600), "#452c34")
        bars = Image.new("RGB", (2560, 1600))
        bars.paste("#452c34", (0, 80, 2560, 1520))
        dll, modules, sleep = self._patch_os(env)
        with dll, modules, sleep, mock.patch("PIL.ImageGrab.grab", return_value=full) as grab:
            driver = Win32InputDriver(100, jitter_px=0)
            with self.assertRaises(UnsupportedViewport):
                driver.click(1204, 968)
            with self.assertRaises(UnsupportedViewport):
                driver.move_to(960, 540)
            with self.assertRaises(UnsupportedViewport):
                driver.drag(340, 278, 340, 343)
            self.assertFalse(env.set_cursor_calls)
            self.assertFalse(env.send_flags)
            grab.return_value = bars
            driver.click(1204, 968)
            self.assertEqual(env.set_cursor_calls, [(1605, 1371)])
            self.assertEqual(env.send_flags, [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP])
            grab.return_value = full
            with self.assertRaises(UnsupportedViewport):
                driver.click(1204, 968)
            self.assertEqual(len(env.send_flags), 2)

    def test_resize_after_pointer_move_discards_click_before_button_down(self):
        from scarlet_gambit.runner.input_driver import FocusLost

        env = _FakeWin32Env()
        def resize(*args):
            env.win32gui.GetClientRect = lambda hwnd: (0, 0, 1600, 900)
        env.on_set_cursor = resize
        dll, modules, sleep = self._patch_os(env)
        with dll, modules, sleep:
            driver = Win32InputDriver(100, jitter_px=0)
            with self.assertRaises(FocusLost):
                driver.click(1204, 968)
            self.assertFalse(env.send_flags)

    def test_stale_capture_cannot_click_a_moved_or_resized_game(self):
        from scarlet_gambit.runner.input_driver import FocusLost
        from scarlet_gambit.vision.coordinates import ViewportTransform

        env = _FakeWin32Env()
        dll, modules, sleep = self._patch_os(env)
        with dll, modules, sleep:
            captured = ViewportTransform(-100, 20, 1920, 1080)
            driver = Win32InputDriver(100, jitter_px=0, viewport_at_capture=lambda: captured)
            with self.assertRaises(FocusLost):
                driver.click(1204, 968)
            captured = ViewportTransform(0, 0, 1600, 900)
            with self.assertRaises(FocusLost):
                driver.drag(340, 278, 340, 343)
            self.assertFalse(env.set_cursor_calls)
            self.assertFalse(env.send_flags)
            captured = ViewportTransform(0, 0, 1920, 1080)
            driver.click(1204, 968)
            self.assertEqual(env.set_cursor_calls, [(1204, 968)])

    def test_stop_event_raises_interrupted_error_not_failsafe_and_releases_drag(self) -> None:
        """Real Win32InputDriver raises InterruptedError (not FailsafeTriggered) on stop_event and always releases drag."""
        env = _FakeWin32Env()
        stop_ev = threading.Event()
        p_dll, p_mods, p_sleep = self._patch_os(env)
        with p_dll, p_mods, p_sleep:
            driver = Win32InputDriver(hwnd=100, jitter_px=0, stop_event=stop_ev)

            # 1. stop_event before click -> InterruptedError (NOT FailsafeTriggered) with 0 clicks
            stop_ev.set()
            with self.assertRaises(InterruptedError) as ctx:
                driver.click(960, 540, reason="should_abort")
            self.assertNotIsInstance(ctx.exception, FailsafeTriggered)
            self.assertEqual(env.send_flags, [])

            # 2. Mid-drag stop_event -> InterruptedError AND releases LEFTUP
            stop_ev.clear()
            env.send_flags.clear()
            env.set_cursor_calls.clear()

            def _trigger_stop_on_step3(call_idx, x, y):
                if call_idx == 3:
                    stop_ev.set()

            env.on_set_cursor = _trigger_stop_on_step3
            with self.assertRaises(InterruptedError) as ctx2:
                driver.drag(100, 200, 100, 400, reason="reorder")
            self.assertNotIsInstance(ctx2.exception, FailsafeTriggered)
            self.assertEqual(env.send_flags, [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP])

            # 3. Mid-drag corner failsafe -> FailsafeTriggered AND releases LEFTUP
            stop_ev.clear()
            env.send_flags.clear()
            env.set_cursor_calls.clear()
            env.cursor_pos = (500, 500)

            def _trigger_corner_on_step3(call_idx, x, y):
                if call_idx == 3:
                    env.cursor_pos = (4, 4)

            env.on_set_cursor = _trigger_corner_on_step3
            with self.assertRaises(FailsafeTriggered):
                driver.drag(100, 200, 100, 400, reason="reorder_corner")
            self.assertEqual(env.send_flags, [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP])

    def test_focus_loss_pid_reuse_and_win32_errors_never_click_and_release_drag(self) -> None:
        """Focus loss, PID reuse, and Win32 errors abort with FocusLost (0 clicks), keep relaxed title, and release drag."""
        from scarlet_gambit.runner.input_driver import FocusLost

        env = _FakeWin32Env(hwnd=100, pid=4242, title="SomeLocalizedTitle", cls_name="UnrealWindow")
        p_dll, p_mods, p_sleep = self._patch_os(env)
        with p_dll, p_mods, p_sleep:
            driver = Win32InputDriver(hwnd=100, jitter_px=0)

            # Relaxed non-standard title with class UnrealWindow and matching PID is focused
            self.assertTrue(driver.is_game_focused())

            # Mid-click focus loss right after SetCursorPos -> FocusLost with 0 mouse clicks
            env.on_set_cursor = lambda idx, x, y: setattr(env, "fg_hwnd", 999)
            with self.assertRaises(FocusLost):
                driver.click(500, 500, reason="mid_click_unfocus")
            self.assertEqual(env.send_flags, [])

            # Restore focus, simulate PID handle reuse -> is_game_focused() is False & click raises FocusLost
            env.on_set_cursor = None
            env.fg_hwnd = 100
            env.pid = 9999
            self.assertFalse(driver.is_game_focused())
            with self.assertRaises(FocusLost):
                driver.click(500, 500, reason="pid_reused")
            self.assertEqual(env.send_flags, [])

            # Win32 OSError in GetForegroundWindow / GetClientRect -> safe False / FocusLost
            env.pid = 4242
            env.raise_in_fg = True
            self.assertFalse(driver.is_game_focused())
            with self.assertRaises(FocusLost):
                driver.click(500, 500, reason="win32_fg_err")
            env.raise_in_fg = False

            env.raise_in_client_rect = True
            with self.assertRaises(FocusLost):
                driver.click(500, 500, reason="win32_rect_err")
            env.raise_in_client_rect = False

            # Mid-drag focus loss -> FocusLost AND releases LEFTUP
            env.send_flags.clear()
            env.set_cursor_calls.clear()
            env.on_set_cursor = lambda idx, x, y: setattr(env, "fg_hwnd", 777) if idx == 3 else None
            with self.assertRaises(FocusLost):
                driver.drag(100, 200, 100, 400, reason="drag_focus_lost")
            self.assertEqual(env.send_flags, [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP])

    def test_uipi_blocked_sendinput_raises_failsafe_with_admin_relaunch_hint(self) -> None:
        """SendInput==0 or SetCursorPos==0 raises FailsafeTriggered mentioning UIPI and 以管理员重启."""
        env = _FakeWin32Env()
        p_dll, p_mods, p_sleep = self._patch_os(env)
        with p_dll, p_mods, p_sleep:
            driver = Win32InputDriver(hwnd=100, jitter_px=0)

            env.send_return = 0
            with self.assertRaises(FailsafeTriggered) as ctx_send:
                driver.click(500, 500, reason="blocked_send")
            msg_send = str(ctx_send.exception)
            self.assertIn("UIPI", msg_send)
            self.assertIn("以管理员重启", msg_send)

            env.send_return = 1
            env.set_cursor_return = 0
            with self.assertRaises(FailsafeTriggered) as ctx_pos:
                driver.click(500, 500, reason="blocked_pos")
            msg_pos = str(ctx_pos.exception)
            self.assertIn("UIPI", msg_pos)
            self.assertIn("以管理员重启", msg_pos)

            # LEFTUP retry succeeds on 2nd attempt; double LEFTUP failure raises UIPI FailsafeTriggered
            env.set_cursor_return = 1
            env.send_flags.clear()
            leftup_attempts = {"n": 0}

            def _flaky_leftup(flag: int) -> int:
                env.send_flags.append(flag)
                if flag == MOUSEEVENTF_LEFTUP:
                    leftup_attempts["n"] += 1
                    return 0 if leftup_attempts["n"] == 1 else 1
                return 1

            env.user32.SendInput._on_send = _flaky_leftup
            driver.click(500, 500, reason="leftup_retry_ok")
            self.assertEqual(env.send_flags, [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_LEFTUP])

            env.send_flags.clear()

            def _always_block_leftup(flag: int) -> int:
                env.send_flags.append(flag)
                return 0 if flag == MOUSEEVENTF_LEFTUP else 1

            env.user32.SendInput._on_send = _always_block_leftup
            with self.assertRaises(FailsafeTriggered) as ctx_up:
                driver.click(500, 500, reason="leftup_double_blocked")
            self.assertIn("UIPI", str(ctx_up.exception))
            self.assertIn("以管理员重启", str(ctx_up.exception))

        # LiveWindowFrameSource.capture_rgb raises FocusLost on empty client rect and Win32 OSError
        from scarlet_gambit.runner.assistant import LiveWindowFrameSource
        from scarlet_gambit.runner.input_driver import FocusLost

        class _EmptyRectGui:
            def GetClientRect(self_g, hwnd):
                return (0, 0, 0, 0)

            def ClientToScreen(self_g, hwnd, pt):
                return (0, 0)

        class _ErrorRectGui:
            def GetClientRect(self_g, hwnd):
                raise OSError("window destroyed")

        src = LiveWindowFrameSource(hwnd=100)
        try:
            with mock.patch.dict(sys.modules, {"win32gui": _EmptyRectGui()}):
                with self.assertRaises(FocusLost):
                    src.capture_rgb()
            with mock.patch.dict(sys.modules, {"win32gui": _ErrorRectGui()}):
                with self.assertRaises(FocusLost):
                    src.capture_rgb()
        finally:
            src.close()

    def test_ocr_worker_timeout_cancel_graceful_close_and_terminate_errors(self) -> None:
        """Real child Python process verifies OCR timeout/recovery, stop_event cancel, graceful quit, DEVNULL stderr, and _terminate errors."""
        worker_code = r"""
import json, sys, time
from pathlib import Path

mode_file = Path(sys.argv[1])
quit_marker = Path(sys.argv[2])
print(json.dumps({"ready": True}, separators=(",", ":")), flush=True)
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    if req.get("cmd") == "quit":
        quit_marker.write_text("quit_ok", encoding="utf-8")
        sys.exit(0)
    mode = mode_file.read_text(encoding="utf-8").strip() if mode_file.exists() else "ok"
    if mode == "hang":
        time.sleep(10.0)
    elif mode == "slow":
        time.sleep(5.0)
    print(json.dumps({
        "ok": True,
        "language": req.get("lang", "zh-Hans-CN"),
        "width": 16,
        "height": 16,
        "ocr_ms": 5,
        "lines": [{"text": "OK_OCR", "words": []}],
    }), flush=True)
"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            script = tmp_path / "fake_ocr_child.py"
            script.write_text(worker_code, encoding="utf-8")
            mode_file = tmp_path / "mode.txt"
            quit_marker = tmp_path / "quit_marker.txt"
            ocr_tmp = tmp_path / "ocr_frames"
            ocr_tmp.mkdir(parents=True, exist_ok=True)
            rgb = np.zeros((16, 16, 3), dtype=np.uint8)

            real_popen = subprocess.Popen
            recorded_kwargs: list[dict] = []
            spawned_procs: list[subprocess.Popen] = []

            def _redirect_popen(cmd, **kwargs):
                recorded_kwargs.append(dict(kwargs))
                proc = real_popen([sys.executable, "-X", "utf8", "-u", str(script), str(mode_file), str(quit_marker)], **kwargs)
                spawned_procs.append(proc)
                return proc

            stop_ev = threading.Event()
            with mock.patch("scarlet_gambit.vision.ocr_worker.subprocess.Popen", side_effect=_redirect_popen):
                ocr = PersistentWinRTOcr(temp_dir=ocr_tmp, stop_event=stop_ev, timeout_s=0.35)
                try:
                    # 1. Hung worker times out with TimeoutError, kills child, cleans temp PNG, next call recovers
                    mode_file.write_text("hang", encoding="utf-8")
                    with self.assertRaises(TimeoutError):
                        ocr.recognize_rgb(rgb)
                    self.assertEqual(list(ocr_tmp.glob("*.png")), [])
                    self.assertIsNotNone(spawned_procs[-1].poll())
                    self.assertEqual(recorded_kwargs[-1].get("stderr"), subprocess.DEVNULL)

                    mode_file.write_text("ok", encoding="utf-8")
                    res = ocr.recognize_rgb(rgb)
                    self.assertEqual(res.lines[0]["text"], "OK_OCR")
                    self.assertEqual(list(ocr_tmp.glob("*.png")), [])

                    # 2. stop_event cancellation raises InterruptedError and cleans temp PNG
                    mode_file.write_text("slow", encoding="utf-8")
                    timer = threading.Timer(0.08, stop_ev.set)
                    timer.start()
                    try:
                        with self.assertRaises(InterruptedError):
                            ocr.recognize_rgb(rgb)
                    finally:
                        timer.cancel()
                    self.assertEqual(list(ocr_tmp.glob("*.png")), [])

                    # 3. Responsive worker receives {"cmd":"quit"} on close() and exits 0 cleanly
                    stop_ev.clear()
                    mode_file.write_text("ok", encoding="utf-8")
                    res2 = ocr.recognize_rgb(rgb)
                    self.assertEqual(res2.lines[0]["text"], "OK_OCR")
                    responsive_proc = spawned_procs[-1]
                    ocr.close()
                    self.assertEqual(quit_marker.read_text(encoding="utf-8"), "quit_ok")
                    self.assertEqual(responsive_proc.returncode, 0)
                finally:
                    ocr.close()

            # 4. Pre-set stop_event short-circuits start()/recognize_file() without spawning Popen
            pre_stop = threading.Event()
            pre_stop.set()
            with mock.patch("scarlet_gambit.vision.ocr_worker.subprocess.Popen") as mock_popen_never:
                ocr_pre = PersistentWinRTOcr(temp_dir=ocr_tmp, stop_event=pre_stop, timeout_s=0.35)
                try:
                    with self.assertRaises(InterruptedError):
                        ocr_pre.recognize_rgb(rgb)
                    self.assertFalse(mock_popen_never.called)
                finally:
                    ocr_pre.close()

            # 5. Public ocr.close() handles PermissionError on kill() + TimeoutExpired on wait() without raising
            import io

            class _StubbornProc:
                def __init__(self_p):
                    self_p.stdin = mock.MagicMock()
                    self_p.stdout = io.StringIO('{"ready":true}\n')

                def poll(self_p):
                    return None

                def kill(self_p):
                    raise PermissionError("access denied")

                def wait(self_p, timeout=None):
                    raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 2)

            with mock.patch("scarlet_gambit.vision.ocr_worker.subprocess.Popen", return_value=_StubbornProc()):
                ocr_stub = PersistentWinRTOcr(temp_dir=ocr_tmp, timeout_s=0.35)
                ocr_stub.start()
                ocr_stub.close()  # Must not raise!

    def test_ocr_rgb_falls_back_to_1440x810_on_zero_line_large_frame_and_rescales_boxes(self) -> None:
        """Large textured 1920x1080 frame with 0 primary lines falls back to 1440x810, rescales word bboxes, propagates fallback errors/timeouts cleanly, and leaks 0 PNGs."""
        worker_code = r"""
import json, struct, sys, time
from pathlib import Path

log_file = Path(sys.argv[1])
mode_file = Path(sys.argv[2])
print(json.dumps({"ready": True}, separators=(",", ":")), flush=True)
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    if req.get("cmd") == "quit":
        sys.exit(0)
    data = Path(req["path"]).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    pw, ph = struct.unpack(">II", data[16:24])
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps([pw, ph]) + "\n")
    mode = mode_file.read_text(encoding="utf-8").strip() if mode_file.exists() else "fallback_hit"
    if (pw, ph) == (1920, 1080):
        resp = {
            "ok": True,
            "language": req.get("lang", "zh-Hans-CN"),
            "width": pw,
            "height": ph,
            "ocr_ms": 200,
            "lines": [],
        }
    elif (pw, ph) == (1440, 810):
        if mode == "fallback_error":
            print(json.dumps({"ok": False, "error": "winrt fallback failure"}), flush=True)
            continue
        if mode == "fallback_timeout":
            time.sleep(5.0)
        if mode == "fallback_hit":
            lines = [{"text": "挑战", "words": [{"text": "挑战", "x": 1200, "y": 702, "w": 60, "h": 24}]}]
        elif mode == "fallback_none_coord":
            lines = [{"text": "挑战", "words": [{"text": "挑战", "x": None, "y": 702, "w": 60, "h": None}]}]
        else:
            lines = []
        resp = {
            "ok": True,
            "language": req.get("lang", "zh-Hans-CN"),
            "width": pw,
            "height": ph,
            "ocr_ms": 75,
            "lines": lines,
        }
    else:
        resp = {
            "ok": True,
            "language": req.get("lang", "zh-Hans-CN"),
            "width": pw,
            "height": ph,
            "ocr_ms": 30,
            "lines": [],
        }
    print(json.dumps(resp, ensure_ascii=False), flush=True)
"""
        # Textured 1920x1080x3 checkerboard (std ~ 127.5 > 50, fast PNG encode)
        yy, xx = np.indices((1080, 1920))
        pattern = (((yy // 16) + (xx // 16)) % 2 * 255).astype(np.uint8)
        rgb = np.stack([pattern, 255 - pattern, pattern], axis=-1)
        self.assertGreater(float(rgb.std()), 50.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            script = tmp_path / "fake_ocr_dims.py"
            script.write_text(worker_code, encoding="utf-8")
            log_file = tmp_path / "seen_dims.jsonl"
            mode_file = tmp_path / "mode.txt"
            ocr_tmp = tmp_path / "ocr_frames"
            ocr_tmp.mkdir(parents=True, exist_ok=True)

            real_popen = subprocess.Popen

            def _redirect_popen(cmd, **kwargs):
                return real_popen([sys.executable, "-X", "utf8", "-u", str(script), str(log_file), str(mode_file)], **kwargs)

            with mock.patch("scarlet_gambit.vision.ocr_worker.subprocess.Popen", side_effect=_redirect_popen):
                with PersistentWinRTOcr(temp_dir=ocr_tmp, timeout_s=0.45) as ocr:
                    # 1. Primary 1920x1080 returns 0 lines -> fallback 1440x810 returns 1 line -> rescaled to 1920x1080
                    mode_file.write_text("fallback_hit", encoding="utf-8")
                    res = ocr.recognize_rgb(rgb)
                    seen = [tuple(json.loads(ln)) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    self.assertEqual(seen, [(1920, 1080), (1440, 810)])
                    self.assertEqual(res.width, 1920)
                    self.assertEqual(res.height, 1080)
                    self.assertEqual(res.ocr_ms, 275)
                    self.assertEqual(len(res.lines), 1)
                    self.assertEqual(res.lines[0]["text"], "挑战")
                    self.assertEqual(
                        res.lines[0]["words"],
                        [{"text": "挑战", "x": 1600, "y": 936, "w": 80, "h": 32}],
                    )
                    self.assertEqual(list(ocr_tmp.glob("*.png")), [])

                    # 2. Both primary and fallback return 0 lines -> still clean with 0 leaked PNGs
                    log_file.write_text("", encoding="utf-8")
                    mode_file.write_text("fallback_empty", encoding="utf-8")
                    res_empty = ocr.recognize_rgb(rgb)
                    seen_empty = [tuple(json.loads(ln)) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    self.assertEqual(seen_empty, [(1920, 1080), (1440, 810)])
                    self.assertEqual(res_empty.width, 1920)
                    self.assertEqual(res_empty.height, 1080)
                    self.assertEqual(res_empty.ocr_ms, 275)
                    self.assertEqual(res_empty.lines, [])
                    self.assertEqual(list(ocr_tmp.glob("*.png")), [])

                    # 3. Null coordinates in fallback words do not raise TypeError
                    mode_file.write_text("fallback_none_coord", encoding="utf-8")
                    res_none = ocr.recognize_rgb(rgb)
                    self.assertEqual(
                        res_none.lines[0]["words"],
                        [{"text": "挑战", "x": None, "y": 936, "w": 80, "h": None}],
                    )
                    self.assertEqual(list(ocr_tmp.glob("*.png")), [])

                    # 4. Fallback RuntimeError propagates cleanly with 0 leaked PNGs
                    mode_file.write_text("fallback_error", encoding="utf-8")
                    with self.assertRaises(RuntimeError):
                        ocr.recognize_rgb(rgb)
                    self.assertEqual(list(ocr_tmp.glob("*.png")), [])

                    # 5. Fallback TimeoutError propagates cleanly with 0 leaked PNGs
                    mode_file.write_text("fallback_timeout", encoding="utf-8")
                    with self.assertRaises(TimeoutError):
                        ocr.recognize_rgb(rgb)
                    self.assertEqual(list(ocr_tmp.glob("*.png")), [])

    def test_ocr_recovers_header_only_reads_without_losing_primary_text(self) -> None:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:, ::2] = 180
        header = [{"text": "iow", "words": [{"x": 223, "y": 59, "w": 35, "h": 20}]},
                  {"text": "scas", "words": [{"x": 111, "y": 55, "w": 66, "h": 22}]}]
        challenge = {"text": "Challenge", "words": [{"x": 1200, "y": 702, "w": 90, "h": 24}]}
        primary = OcrResult("en-US", 1920, 1080, 40, header)
        menu = OcrResult("en-US", 1440, 810, 30, [challenge, {"text": "Secret Trade"}])
        with PersistentWinRTOcr() as worker, mock.patch.object(worker, "_recognize_bgr") as read:
            for count in (1, 2):
                read.side_effect = [OcrResult("en-US", 1920, 1080, 40, header[:count]), menu]
                result = worker.recognize_rgb(frame)
                self.assertEqual(result.lines[0]["text"], "Challenge")
                self.assertEqual(result.lines[0]["words"][0]["y"], 936)
                self.assertEqual(result.ocr_ms, 70)
            read.side_effect = [primary, OcrResult("en-US", 1440, 810, 30, [])]
            self.assertEqual(worker.recognize_rgb(frame).lines, header)
            for lines in ([challenge], [{"text": "Exit"}], [header[0], challenge]):
                read.side_effect = [OcrResult("en-US", 1920, 1080, 40, lines)]
                self.assertEqual(worker.recognize_rgb(frame).lines, lines)

    def test_ocr_rgb_skips_1440x810_fallback_for_blank_small_or_readable_frames(self) -> None:
        """Flat, small and readable frames skip the 1440x810 fallback."""
        worker_code = r"""
import json, struct, sys
from pathlib import Path

log_file = Path(sys.argv[1])
mode_file = Path(sys.argv[2])
print(json.dumps({"ready": True}, separators=(",", ":")), flush=True)
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    if req.get("cmd") == "quit":
        sys.exit(0)
    data = Path(req["path"]).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    pw, ph = struct.unpack(">II", data[16:24])
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps([pw, ph]) + "\n")
    mode = mode_file.read_text(encoding="utf-8").strip() if mode_file.exists() else "empty"
    lines = [{"text": "已有文本", "words": [{"text": "已有文本", "x": 100, "y": 200, "w": 80, "h": 24}]}] if mode == "nonempty" else []
    print(json.dumps({
        "ok": True,
        "language": req.get("lang", "zh-Hans-CN"),
        "width": pw,
        "height": ph,
        "ocr_ms": 40,
        "lines": lines,
    }, ensure_ascii=False), flush=True)
"""
        solid_black = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # Uniform dark gray with subtle variance std == 5.0 <= 12.0
        dark_gray = np.full((1080, 1920, 3), 20, dtype=np.uint8)
        dark_gray[:, ::2, :] = 30
        self.assertLessEqual(float(dark_gray.std()), 12.0)

        yy_s, xx_s = np.indices((600, 800))
        pat_s = (((yy_s // 16) + (xx_s // 16)) % 2 * 255).astype(np.uint8)
        small_textured = np.stack([pat_s, 255 - pat_s, pat_s], axis=-1)
        self.assertGreater(float(small_textured.std()), 50.0)

        yy_l, xx_l = np.indices((1080, 1920))
        pat_l = (((yy_l // 16) + (xx_l // 16)) % 2 * 255).astype(np.uint8)
        large_textured = np.stack([pat_l, 255 - pat_l, pat_l], axis=-1)
        self.assertGreater(float(large_textured.std()), 50.0)

        cases = [
            ("solid_black_1080p", solid_black, "empty", [(1920, 1080)], 0),
            ("dark_gray_low_std_1080p", dark_gray, "empty", [(1920, 1080)], 0),
            ("small_textured_800x600", small_textured, "empty", [(800, 600)], 0),
            ("large_textured_nonempty", large_textured, "nonempty", [(1920, 1080)], 1),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            script = tmp_path / "fake_ocr_skip.py"
            script.write_text(worker_code, encoding="utf-8")
            log_file = tmp_path / "seen_dims.jsonl"
            mode_file = tmp_path / "mode.txt"
            ocr_tmp = tmp_path / "ocr_frames"
            ocr_tmp.mkdir(parents=True, exist_ok=True)

            real_popen = subprocess.Popen

            def _redirect_popen(cmd, **kwargs):
                return real_popen([sys.executable, "-X", "utf8", "-u", str(script), str(log_file), str(mode_file)], **kwargs)

            with mock.patch("scarlet_gambit.vision.ocr_worker.subprocess.Popen", side_effect=_redirect_popen):
                with PersistentWinRTOcr(temp_dir=ocr_tmp, timeout_s=5.0) as ocr:
                    for label, frame, mode, expected_dims, expected_lines in cases:
                        with self.subTest(case=label):
                            log_file.write_text("", encoding="utf-8")
                            mode_file.write_text(mode, encoding="utf-8")
                            res = ocr.recognize_rgb(frame)
                            seen = [tuple(json.loads(ln)) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                            self.assertEqual(seen, expected_dims)
                            self.assertEqual(len(res.lines), expected_lines)
                            self.assertEqual(list(ocr_tmp.glob("*.png")), [])

    def test_assistant_run_handles_stop_interrupted_focus_lost_and_transient_ocr_timeout(self) -> None:
        """Assistant handles InterruptedError without failsafe, FocusLost -> paused_unfocused, and 2 transient OCR timeouts before raising on 3rd."""
        from scarlet_gambit.runner.input_driver import FocusLost

        db = CardDatabase.load()
        rules = load_rules()
        locales = load_all_locales()

        # 1. InterruptedError during run() -> returns 0 with NO failsafe telemetry and NO [FAILSAFE] log
        logs: list[str] = []
        telemetry_events: list[dict] = []

        class _InterruptingSource:
            def capture(self, lang: str) -> FrameObservation:
                raise InterruptedError("Stop requested")

            def close(self) -> None:
                pass

        cfg = RunnerConfig(poll_interval_s=0.01, max_steps=5)
        asst1 = ScarletGambitAssistant(
            cfg,
            _InterruptingSource(),
            FakeInputSink(),
            card_db=db,
            rules=rules,
            locales=locales,
            logger=logs.append,
            on_telemetry=telemetry_events.append,
        )
        rc = asst1.run()
        self.assertEqual(rc, 0)
        self.assertFalse(any("[FAILSAFE]" in m for m in logs))
        self.assertFalse(any(t.get("screen_state") == "failsafe" or t.get("last_outcome") == "failsafe" for t in telemetry_events))

        # 2. FocusLost -> paused_unfocused
        class _FocusLostSource:
            def capture(self, lang: str) -> FrameObservation:
                raise FocusLost("window closed")

            def close(self) -> None:
                pass

        tel2: list[dict] = []
        asst2 = ScarletGambitAssistant(
            cfg,
            _FocusLostSource(),
            FakeInputSink(),
            card_db=db,
            rules=rules,
            locales=locales,
            logger=lambda _: None,
            on_telemetry=tel2.append,
        )
        self.assertEqual(asst2.step_once(), "paused_unfocused")
        self.assertTrue(any(t.get("screen_state") == "paused_unfocused" for t in tel2))

        # 3. 1-2 transient OCR TimeoutErrors retry with [ocr] warning, reset on recovery, 3rd consecutive raises
        seq = [
            TimeoutError("t1"),
            TimeoutError("t2"),
            FrameObservation(frame_rgb=None, ocr_lines=[]),
            TimeoutError("t3"),
            TimeoutError("t4"),
            TimeoutError("t5"),
        ]

        class _SeqSource:
            def __init__(self, items):
                self._items = list(items)

            def capture(self, lang: str) -> FrameObservation:
                nxt = self._items.pop(0)
                if isinstance(nxt, BaseException):
                    raise nxt
                return nxt

            def close(self) -> None:
                pass

        logs3: list[str] = []
        asst3 = ScarletGambitAssistant(
            cfg,
            _SeqSource(seq),
            FakeInputSink(),
            card_db=db,
            rules=rules,
            locales=locales,
            logger=logs3.append,
        )
        self.assertEqual(asst3.step_once(), "ocr_timeout_retry")
        self.assertEqual(asst3.step_once(), "ocr_timeout_retry")
        self.assertTrue(any("[ocr]" in m for m in logs3))
        # Recovery frame resets streak
        self.assertEqual(asst3.step_once(), "unknown")
        # Next 2 consecutive timeouts still retry, 3rd propagates TimeoutError
        self.assertEqual(asst3.step_once(), "ocr_timeout_retry")
        self.assertEqual(asst3.step_once(), "ocr_timeout_retry")
        with self.assertRaises(TimeoutError):
            asst3.step_once()

        # 4. Verify GuiController classifies [ocr] log entries as warning/ocr via public runner_factory logger seam
        logged_ocr = threading.Event()

        def _ocr_log_factory(rcfg, hwnd, logger, on_telemetry, stop_event):
            class _A:
                def run(self_inner):
                    logger("[ocr] OCR 识别超时 (1/2)，已重启工作进程并重试")
                    logged_ocr.set()
                    return 0

            return _A()

        with tempfile.TemporaryDirectory() as tmp:
            ctrl = GuiController(
                enable_hotkeys=False,
                enable_env_monitor=False,
                enable_auto_update_check=False,
                runner_factory=_ocr_log_factory,
                settings_path=Path(tmp) / "settings.json",
                feedback_queue_dir=Path(tmp) / "fb",
            )
            try:
                ctrl.start_runner()
                self.assertTrue(logged_ocr.wait(timeout=2.0))
                deadline = time.monotonic() + 2.0
                while ctrl.is_runner_active() and time.monotonic() < deadline:
                    time.sleep(0.01)
                ocr_logs = [e for e in ctrl.get_state_snapshot()["logs"] if e["tag"] == "ocr"]
                self.assertEqual(len(ocr_logs), 1)
                self.assertEqual(ocr_logs[0]["level"], "warning")
            finally:
                ctrl.shutdown()

    def test_focus_game_window_restores_iconic_verifies_class_and_survives_win32_errors(self) -> None:
        """focus_game_window restores iconic windows, verifies UnrealWindow class, and survives Win32 errors cleanly."""
        from scarlet_gambit.runner import focus_game_window
        from scarlet_gambit.runner.input_driver import SW_RESTORE

        self.assertEqual(SW_RESTORE, 9)

        class _FakeFocusWin32Gui:
            def __init__(self) -> None:
                self.visible: bool = True
                self.cls_name: str = "UnrealWindow"
                self.iconic: bool = False
                self.fg_hwnd: int = 999
                self.set_fg_succeeds: bool = True
                self.raise_in: dict[str, BaseException] = {}
                self.calls: list[tuple] = []

            def _maybe_raise(self, name: str) -> None:
                exc = self.raise_in.get(name)
                if exc is not None:
                    raise exc

            def IsWindowVisible(self, hwnd: int) -> bool:
                self.calls.append(("IsWindowVisible", hwnd))
                self._maybe_raise("IsWindowVisible")
                return self.visible

            def GetClassName(self, hwnd: int) -> str:
                self.calls.append(("GetClassName", hwnd))
                self._maybe_raise("GetClassName")
                return self.cls_name

            def GetWindowText(self, hwnd: int) -> str:
                return "Silver Palace"

            def IsIconic(self, hwnd: int) -> bool:
                self.calls.append(("IsIconic", hwnd))
                self._maybe_raise("IsIconic")
                return self.iconic

            def ShowWindow(self, hwnd: int, cmd: int) -> bool:
                self.calls.append(("ShowWindow", hwnd, cmd))
                self._maybe_raise("ShowWindow")
                self.iconic = False
                return True

            def BringWindowToTop(self, hwnd: int) -> bool:
                self.calls.append(("BringWindowToTop", hwnd))
                self._maybe_raise("BringWindowToTop")
                return True

            def SetForegroundWindow(self, hwnd: int) -> bool:
                self.calls.append(("SetForegroundWindow", hwnd))
                self._maybe_raise("SetForegroundWindow")
                if self.set_fg_succeeds:
                    self.fg_hwnd = hwnd
                return True

            def GetForegroundWindow(self) -> int:
                self.calls.append(("GetForegroundWindow",))
                self._maybe_raise("GetForegroundWindow")
                return self.fg_hwnd

        # 1. Visible non-iconic UnrealWindow: BringWindowToTop + SetForegroundWindow, NO ShowWindow
        gui = _FakeFocusWin32Gui()
        with (
            mock.patch.dict(sys.modules, {"win32gui": gui}),
            mock.patch("scarlet_gambit.runner.input_driver.sys.platform", "win32"),
        ):
            self.assertTrue(focus_game_window(4242))
        self.assertIn(("BringWindowToTop", 4242), gui.calls)
        self.assertIn(("SetForegroundWindow", 4242), gui.calls)
        self.assertFalse(any(c[0] == "ShowWindow" for c in gui.calls))

        # 2. Iconic UnrealWindow: ShowWindow(hwnd, 9) BEFORE BringWindowToTop & SetForegroundWindow
        gui2 = _FakeFocusWin32Gui()
        gui2.iconic = True
        with (
            mock.patch.dict(sys.modules, {"win32gui": gui2}),
            mock.patch("scarlet_gambit.runner.input_driver.sys.platform", "win32"),
        ):
            self.assertTrue(focus_game_window(4242))
        call_names = [c[0] for c in gui2.calls]
        self.assertIn(("ShowWindow", 4242, 9), gui2.calls)
        self.assertLess(call_names.index("ShowWindow"), call_names.index("BringWindowToTop"))
        self.assertLess(call_names.index("ShowWindow"), call_names.index("SetForegroundWindow"))

        # 3. Hidden, wrong-class, or invalid hwnd <= 0 -> False with 0 focus calls
        for label, hwnd, vis, cls_name in (
            ("hidden", 4242, False, "UnrealWindow"),
            ("wrong_class", 4242, True, "Chrome_WidgetWin_1"),
            ("zero_hwnd", 0, True, "UnrealWindow"),
            ("neg_hwnd", -5, True, "UnrealWindow"),
        ):
            with self.subTest(case=label):
                g = _FakeFocusWin32Gui()
                g.visible = vis
                g.cls_name = cls_name
                with (
                    mock.patch.dict(sys.modules, {"win32gui": g}),
                    mock.patch("scarlet_gambit.runner.input_driver.sys.platform", "win32"),
                ):
                    self.assertFalse(focus_game_window(hwnd))
                focus_ops = [c for c in g.calls if c[0] in ("ShowWindow", "BringWindowToTop", "SetForegroundWindow")]
                self.assertEqual(focus_ops, [])

        # 4. SetForegroundWindow raises OSError/pywintypes.error OR leaves another window focused -> False
        gui_fg_err = _FakeFocusWin32Gui()
        gui_fg_err.raise_in["SetForegroundWindow"] = OSError("foreground lock timeout")
        with (
            mock.patch.dict(sys.modules, {"win32gui": gui_fg_err}),
            mock.patch("scarlet_gambit.runner.input_driver.sys.platform", "win32"),
        ):
            self.assertFalse(focus_game_window(4242))

        gui_other_fg = _FakeFocusWin32Gui()
        gui_other_fg.set_fg_succeeds = False
        gui_other_fg.fg_hwnd = 7777
        with (
            mock.patch.dict(sys.modules, {"win32gui": gui_other_fg}),
            mock.patch("scarlet_gambit.runner.input_driver.sys.platform", "win32"),
        ):
            self.assertFalse(focus_game_window(4242))

        try:
            import pywintypes
        except ImportError:
            pywintypes = None
        if pywintypes is not None:
            gui_pywin = _FakeFocusWin32Gui()
            gui_pywin.raise_in["SetForegroundWindow"] = pywintypes.error(0, "SetForegroundWindow", "Denied")
            with (
                mock.patch.dict(sys.modules, {"win32gui": gui_pywin}),
                mock.patch("scarlet_gambit.runner.input_driver.sys.platform", "win32"),
            ):
                self.assertFalse(focus_game_window(4242))

        # 5. BringWindowToTop raises OSError while SetForegroundWindow succeeds -> True
        gui_bwt_err = _FakeFocusWin32Gui()
        gui_bwt_err.raise_in["BringWindowToTop"] = OSError("BringWindowToTop blocked")
        with (
            mock.patch.dict(sys.modules, {"win32gui": gui_bwt_err}),
            mock.patch("scarlet_gambit.runner.input_driver.sys.platform", "win32"),
        ):
            self.assertTrue(focus_game_window(4242))

        # 6. Stale-handle Win32 errors in IsWindowVisible / GetClassName / IsIconic / ShowWindow -> False
        for err_method in ("IsWindowVisible", "GetClassName", "IsIconic", "ShowWindow", "GetForegroundWindow"):
            with self.subTest(stale_err=err_method):
                g_stale = _FakeFocusWin32Gui()
                g_stale.iconic = True
                g_stale.raise_in[err_method] = OSError(f"stale handle in {err_method}")
                with (
                    mock.patch.dict(sys.modules, {"win32gui": g_stale}),
                    mock.patch("scarlet_gambit.runner.input_driver.sys.platform", "win32"),
                ):
                    self.assertFalse(focus_game_window(4242))

        # 7. Non-Windows platform returns False without touching win32gui
        gui_linux = _FakeFocusWin32Gui()
        with (
            mock.patch.dict(sys.modules, {"win32gui": gui_linux}),
            mock.patch("scarlet_gambit.runner.input_driver.sys.platform", "linux"),
        ):
            self.assertFalse(focus_game_window(4242))
        self.assertEqual(gui_linux.calls, [])

        # 8. Already-foreground non-iconic UnrealWindow returns True early without calling SetForegroundWindow
        gui_already_fg = _FakeFocusWin32Gui()
        gui_already_fg.fg_hwnd = 4242
        with (
            mock.patch.dict(sys.modules, {"win32gui": gui_already_fg}),
            mock.patch("scarlet_gambit.runner.input_driver.sys.platform", "win32"),
        ):
            self.assertTrue(focus_game_window(4242))
        self.assertEqual(
            [c for c in gui_already_fg.calls if c[0] in ("ShowWindow", "BringWindowToTop", "SetForegroundWindow")],
            [],
        )

        # 9. SetForegroundWindow raises OSError while GetForegroundWindow() confirms target owns focus -> True
        gui_fg_race = _FakeFocusWin32Gui()
        gui_fg_race.fg_hwnd = 999

        def _err_then_focused_fg() -> int:
            gui_fg_race.calls.append(("GetForegroundWindow",))
            # First call (pre-check) sees another window; second call (post-SetForegroundWindow) sees 4242
            fg_calls = sum(1 for c in gui_fg_race.calls if c[0] == "GetForegroundWindow")
            return 999 if fg_calls == 1 else 4242

        gui_fg_race.GetForegroundWindow = _err_then_focused_fg  # type: ignore[method-assign]
        gui_fg_race.raise_in["SetForegroundWindow"] = OSError("spurious access error")
        with (
            mock.patch.dict(sys.modules, {"win32gui": gui_fg_race}),
            mock.patch("scarlet_gambit.runner.input_driver.sys.platform", "win32"),
        ):
            self.assertTrue(focus_game_window(4242))


if __name__ == "__main__":
    unittest.main()
