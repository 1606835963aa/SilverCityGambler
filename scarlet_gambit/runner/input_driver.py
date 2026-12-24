"""Safe Win32 OS mouse input driver with 16:9 viewport scaling, failsafe, and focus guard."""

from __future__ import annotations

import ctypes
import random
import re
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Literal, Protocol

import numpy as np

from scarlet_gambit.vision.coordinates import ViewportTransform


class FailsafeTriggered(RuntimeError):
    """Raised immediately when the user triggers top-left corner or hotkey failsafe."""


class FocusLost(RuntimeError):
    """Discard the current observation when the target window loses focus or disappears."""


class UnsupportedViewport(RuntimeError):
    """No visible 16:9 play area has been confirmed in this client."""

    def __init__(self, viewport: ViewportTransform):
        self.size = (viewport.client_width, viewport.client_height)
        super().__init__(f"{self.size[0]}×{self.size[1]}")


def _win32_error_types() -> tuple[type[BaseException], ...]:
    try:
        import pywintypes

        return (OSError, pywintypes.error)
    except ImportError:
        return (OSError,)


def game_viewport(hwnd: int) -> ViewportTransform:
    """Shared physical game viewport for capture, pointer movement and clicks."""
    try:
        import win32gui

        cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
        left, top = win32gui.ClientToScreen(hwnd, (cl, ct))
    except _win32_error_types() as exc:
        raise FocusLost(f"Target window unavailable: {exc}") from exc
    if cr <= cl or cb <= ct:
        raise FocusLost("Target window client rect is empty")
    return ViewportTransform(left, top, int(cr - cl), int(cb - ct))


def capture_game_area(hwnd: int, viewport: ViewportTransform) -> np.ndarray:
    """Check the full client before discarding any pixels or trusting the mouse mapping."""
    from PIL import ImageGrab

    try:
        img = ImageGrab.grab(bbox=viewport.client_box, all_screens=True)
    except OSError as exc:
        raise FocusLost(f"Window capture unavailable: {exc}") from exc
    if game_viewport(hwnd) != viewport or img.size != (viewport.client_width, viewport.client_height):
        raise FocusLost("Game window changed during capture")
    rgb = viewport.verified_crop(np.asarray(img, dtype=np.uint8))
    if rgb is None:
        raise UnsupportedViewport(viewport)
    return rgb


class InputSink(Protocol):
    """Abstract input interface so Runner can be tested end-to-end headlessly."""

    def click(self, lx: float, ly: float, reason: str = "") -> None: ...
    def drag(self, lx0: float, ly0: float, lx1: float, ly1: float, reason: str = "") -> None: ...
    def move_to(self, lx: float, ly: float, reason: str = "") -> None: ...
    def sleep(self, seconds: float) -> None: ...
    def check_failsafe(self) -> None: ...
    def is_game_focused(self) -> bool: ...


@dataclass
class RecordedAction:
    kind: str  # click | drag | sleep | move
    coords: tuple[float, ...]
    reason: str = ""


@dataclass
class FakeInputSink:
    """Deterministic headless sink recording every logical & physical click/drag for Seam 2 tests."""

    viewport: ViewportTransform = field(default_factory=lambda: ViewportTransform(0, 0, 1920, 1080))
    focused: bool = True
    failsafe_armed: bool = False
    actions: list[RecordedAction] = field(default_factory=list)
    physical_clicks: list[tuple[int, int]] = field(default_factory=list)

    def check_failsafe(self) -> None:
        if self.failsafe_armed:
            raise FailsafeTriggered("Simulated failsafe triggered")

    def is_game_focused(self) -> bool:
        return self.focused

    def click(self, lx: float, ly: float, reason: str = "") -> None:
        self.check_failsafe()
        px, py = self.viewport.to_physical(lx, ly)
        self.actions.append(RecordedAction("click", (lx, ly), reason))
        self.physical_clicks.append((px, py))

    @contextmanager
    def hold(self, lx: float, ly: float, reason: str = "") -> Iterator[None]:
        self.check_failsafe()
        self.actions.append(RecordedAction("down", (lx, ly), reason))
        try:
            yield
        finally:
            self.actions.append(RecordedAction("up", (lx, ly), reason))

    def drag(self, lx0: float, ly0: float, lx1: float, ly1: float, reason: str = "") -> None:
        self.check_failsafe()
        self.actions.append(RecordedAction("drag", (lx0, ly0, lx1, ly1), reason))

    def move_to(self, lx: float, ly: float, reason: str = "") -> None:
        self.check_failsafe()
        self.actions.append(RecordedAction("move", (lx, ly), reason))

    def sleep(self, seconds: float) -> None:
        self.check_failsafe()
        self.actions.append(RecordedAction("sleep", (seconds,), ""))


# ---------------------------------------------------------------------------
# Live Windows SendInput driver (zero memory reading / zero DLL injection)
# ---------------------------------------------------------------------------

class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("pad", ctypes.c_byte * 32)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("u", _INPUTUNION)]


MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
SW_RESTORE = 9
VK_PAUSE = 0x13
VK_F12 = 0x7B
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

_STRONG_EXE_RE = re.compile(
    r"^silverpalace(?!.*(?:helper|launcher|updater|crash)).*\.exe$",
    re.IGNORECASE,
)
_TITLE_STRONG_RE = re.compile(r"(?:白银之城|白銀之城|silver\s*palace)", re.IGNORECASE)
_TITLE_EXCLUDE_RE = re.compile(r"(?:helper|launcher|updater|crash|editor|助手|启动器|更新)", re.IGNORECASE)
_TITLE_BLOCKLIST_RE = re.compile(
    r"(?:unreal\s*editor|unreal\s*engine|wuthering\s*waves|鸣潮|鳴潮|"
    r"infinity\s*nikki|无限暖暖|palworld|black\s*myth|valorant|fortnite|"
    r"helper|launcher|updater|crash|editor|助手|启动器|更新)",
    re.IGNORECASE,
)


def _get_window_exe_name(hwnd: int) -> str | None:
    """Best-effort lowercase process executable basename for an HWND, or None if unavailable."""
    if sys.platform != "win32":
        return None
    errors = _win32_error_types()
    try:
        import win32process

        _, pid = win32process.GetWindowThreadProcessId(int(hwnd))
        pid_int = int(pid)
        if pid_int <= 0:
            return None
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if isinstance(kernel32, ctypes.CDLL):
            kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.QueryFullProcessImageNameW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_wchar_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            kernel32.QueryFullProcessImageNameW.restype = ctypes.c_int
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_int
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid_int)
        if not handle:
            return None
        try:
            buf_len = ctypes.c_uint32(1024)
            buf = ctypes.create_unicode_buffer(buf_len.value)
            ok = kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len))
            if not ok:
                return None
            raw_path = buf.value.strip()
            if not raw_path:
                return None
            base = re.split(r"[\\/]", raw_path)[-1].lower()
            return base or None
        finally:
            kernel32.CloseHandle(handle)
    except errors + (ImportError, AttributeError, TypeError, ValueError):
        return None


def _classify_unreal_window(
    hwnd: int,
    title: str,
    exe_name: str | None,
) -> Literal["strong", "fallback", "rejected"]:
    """Classify a visible UnrealWindow candidate as strong, localized/empty fallback, or rejected."""
    _ = hwnd
    clean_title = (title or "").strip()
    clean_exe = (exe_name or "").strip().lower()
    if clean_exe:
        if _STRONG_EXE_RE.match(clean_exe) and not _TITLE_EXCLUDE_RE.search(clean_title):
            return "strong"
        return "rejected"
    if _TITLE_BLOCKLIST_RE.search(clean_title):
        return "rejected"
    if _TITLE_STRONG_RE.search(clean_title) and not _TITLE_EXCLUDE_RE.search(clean_title):
        return "strong"
    if clean_title and clean_title.isascii():
        return "rejected"
    return "fallback"


def detect_game_window() -> dict[str, Any]:
    """Share one positive identification rule between the GUI and CLI. Never guess by window size."""
    empty: dict[str, Any] = {
        "found": False,
        "title": "",
        "hwnd": None,
        "width": 0,
        "height": 0,
        "focused": False,
        "ambiguous": False,
    }
    if sys.platform != "win32":
        return empty
    errors = _win32_error_types()
    strong: list[dict[str, Any]] = []
    fallback: list[dict[str, Any]] = []
    rejected: list[int] = []

    def visit(hwnd: int, _: object) -> bool:
        try:
            if not win32gui.IsWindowVisible(hwnd) or win32gui.GetClassName(hwnd) != "UnrealWindow":
                return True
            iconic = bool(getattr(win32gui, "IsIconic", lambda _: False)(hwnd))
            if iconic:
                width, height = 0, 0
            else:
                get_rect = getattr(win32gui, "GetClientRect", None) or getattr(win32gui, "GetWindowRect", None)
                if get_rect is None:
                    return True
                left, top, right, bottom = get_rect(hwnd)
                width = int(right - left)
                height = int(bottom - top)
                if width <= 0 or height <= 0:
                    return True
            title = (win32gui.GetWindowText(hwnd) or "").strip()
            tier = _classify_unreal_window(int(hwnd), title, _get_window_exe_name(int(hwnd)))
            if tier == "rejected":
                rejected.append(int(hwnd))
                return True
            entry = {
                "found": True,
                "title": title or "SilverPalace",
                "hwnd": int(hwnd),
                "width": width,
                "height": height,
                "focused": (not iconic) and (int(hwnd) == foreground),
                "ambiguous": False,
            }
            if tier == "strong":
                strong.append(entry)
            else:
                fallback.append(entry)
        except errors:
            pass  # A window may disappear during enumeration.
        return True

    try:
        import win32gui

        foreground = int(win32gui.GetForegroundWindow() or 0)
        win32gui.EnumWindows(visit, None)
    except errors + (ImportError,):
        return empty

    if strong:
        if len(strong) == 1:
            return strong[0]
        focused = next((w for w in strong if w["focused"]), None)
        return focused if focused is not None else {**empty, "ambiguous": True}
    if not rejected:
        if len(fallback) == 1:
            return fallback[0]
        if len(fallback) > 1:
            focused = next((w for w in fallback if w["focused"]), None)
            return focused if focused is not None else {**empty, "ambiguous": True}
    return empty


def focus_game_window(hwnd: int) -> bool:
    """Bring a visible Silver Palace (UnrealWindow) window to the foreground once on Live start.

    Restores minimized windows via SW_RESTORE (9) before focusing, and returns True only when
    GetForegroundWindow() confirms the target window owns foreground focus.
    """
    if sys.platform != "win32":
        return False
    try:
        target = int(hwnd)
    except (TypeError, ValueError):
        return False
    if target <= 0:
        return False
    win32_errors = _win32_error_types()
    try:
        import win32gui
    except ImportError:
        return False
    try:
        if not win32gui.IsWindowVisible(target):
            return False
        if win32gui.GetClassName(target) != "UnrealWindow":
            return False
        title = (win32gui.GetWindowText(target) or "").strip()
        if _classify_unreal_window(target, title, _get_window_exe_name(target)) == "rejected":
            return False
        iconic = bool(win32gui.IsIconic(target))
        if not iconic and int(win32gui.GetForegroundWindow()) == target:
            return True
        if iconic:
            win32gui.ShowWindow(target, SW_RESTORE)
    except win32_errors:
        return False
    try:
        win32gui.BringWindowToTop(target)
    except win32_errors:
        pass
    try:
        win32gui.SetForegroundWindow(target)
    except win32_errors:
        pass
    try:
        return int(win32gui.GetForegroundWindow()) == target
    except win32_errors:
        return False


class Win32InputDriver:
    """Sends OS-level mouse clicks & drags scaled to any 16:9 game client rect with failsafe."""

    def __init__(
        self,
        hwnd: int,
        jitter_px: int = 3,
        corner_failsafe_px: int = 12,
        dry_run: bool = False,
        stop_event: threading.Event | None = None,
        viewport_at_capture: Callable[[], ViewportTransform | None] | None = None,
    ):
        self.hwnd = int(hwnd)
        self.viewport_at_capture = viewport_at_capture
        self.stop_event = stop_event
        self.pid: int = 0
        try:
            import win32process

            _, pid = win32process.GetWindowThreadProcessId(self.hwnd)
            self.pid = int(pid)
        except _win32_error_types() + (ImportError,):
            self.pid = 0
        self.jitter_px = jitter_px
        self.corner_failsafe_px = corner_failsafe_px
        self.dry_run = dry_run
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(_INPUT), ctypes.c_int]
        self._user32.SendInput.restype = ctypes.c_uint
        self._rng = random.Random()
        self.blocked_inputs: int = 0

    def get_viewport(self) -> ViewportTransform:
        vp = game_viewport(self.hwnd)
        if self.viewport_at_capture is not None and self.viewport_at_capture() != vp:
            raise FocusLost("Game window changed after recognition")
        if not vp.native:
            capture_game_area(self.hwnd, vp)
        return vp

    def check_failsafe(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise InterruptedError("Stop requested")
        pt = _POINT()
        if self._user32.GetCursorPos(ctypes.byref(pt)):
            if pt.x <= self.corner_failsafe_px and pt.y <= self.corner_failsafe_px:
                raise FailsafeTriggered(f"Mouse moved to top-left corner ({pt.x}, {pt.y})")
        if (self._user32.GetAsyncKeyState(VK_F12) & 0x8000) or (self._user32.GetAsyncKeyState(VK_PAUSE) & 0x8000):
            raise FailsafeTriggered("Emergency hotkey (F12 / Pause) pressed")

    def is_game_focused(self) -> bool:
        win32_errors = _win32_error_types()
        try:
            import win32gui
            import win32process

            if int(win32gui.GetForegroundWindow()) != int(self.hwnd):
                return False
            if not win32gui.IsWindowVisible(self.hwnd):
                return False
            if win32gui.GetClassName(self.hwnd) != "UnrealWindow":
                return False
            _, cur_pid = win32process.GetWindowThreadProcessId(self.hwnd)
            if self.pid <= 0 or int(cur_pid) != self.pid:
                return False
            return True
        except win32_errors:
            return False

    def _guard(self) -> None:
        self.check_failsafe()
        if not self.is_game_focused():
            raise FocusLost("Game window lost focus")

    def _move(self, x: int, y: int) -> None:
        self._guard()
        if not self._user32.SetCursorPos(x, y):
            raise FailsafeTriggered("SetCursorPos blocked (UIPI — 请尝试点击「以管理员重启」)")

    def _press(self, viewport: ViewportTransform) -> None:
        if self.get_viewport() != viewport:
            raise FocusLost("Game window changed before mouse down")
        self._guard()
        if not self._send_mouse_flag(MOUSEEVENTF_LEFTDOWN):
            raise FailsafeTriggered("SendInput blocked mouse down (UIPI — 请尝试点击「以管理员重启」)")

    def _release(self) -> None:
        # A stop request or focus change must never suppress LEFTUP.
        if not self._send_mouse_flag(MOUSEEVENTF_LEFTUP) and not self._send_mouse_flag(MOUSEEVENTF_LEFTUP):
            raise FailsafeTriggered("SendInput blocked mouse up (UIPI — 请尝试点击「以管理员重启」)")

    def _send_mouse_flag(self, flag: int) -> bool:
        inp = _INPUT(type=0, u=_INPUTUNION(mi=_MOUSEINPUT(0, 0, 0, flag, 0, None)))
        sent = int(self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)))
        if sent == 0:
            self.blocked_inputs += 1
            return False
        return True

    @contextmanager
    def hold(self, lx: float, ly: float, reason: str = "") -> Iterator[None]:
        """Allow a visually controlled press across captures, always paired with mouse up."""
        self.check_failsafe()
        if self.dry_run:
            yield
            return
        viewport = self.get_viewport()
        self._move(*viewport.to_physical(lx, ly))
        self._press(viewport)
        try:
            yield
        finally:
            self._release()

    def click(self, lx: float, ly: float, reason: str = "") -> None:
        self.check_failsafe()
        if self.dry_run:
            return
        self._guard()
        vp = self.get_viewport()
        jx = self._rng.randint(-self.jitter_px, self.jitter_px) if self.jitter_px > 0 else 0
        jy = self._rng.randint(-self.jitter_px, self.jitter_px) if self.jitter_px > 0 else 0
        px, py = vp.to_physical(lx, ly)
        px += jx
        py += jy
        self._move(px, py)
        time.sleep(self._rng.uniform(0.035, 0.07))
        self._press(vp)
        try:
            time.sleep(self._rng.uniform(0.03, 0.06))
        finally:
            self._release()
        time.sleep(self._rng.uniform(0.04, 0.08))

    def move_to(self, lx: float, ly: float, reason: str = "") -> None:
        """Move cursor to a neutral safe position without clicking (drops hovered card zoom)."""
        self.check_failsafe()
        if self.dry_run:
            return
        self._guard()
        vp = self.get_viewport()
        px, py = vp.to_physical(lx, ly)
        self._move(px, py)

    def drag(self, lx0: float, ly0: float, lx1: float, ly1: float, reason: str = "") -> None:
        """Smoothly drag an Informant slot vertically to reorder top-to-bottom resolution."""
        self.check_failsafe()
        if self.dry_run:
            return
        self._guard()
        vp = self.get_viewport()
        px0, py0 = vp.to_physical(lx0, ly0)
        px1, py1 = vp.to_physical(lx1, ly1)
        self._move(px0, py0)
        time.sleep(0.06)
        self._press(vp)
        try:
            time.sleep(0.06)
            steps = 10
            for s in range(1, steps + 1):
                if game_viewport(self.hwnd) != vp:
                    raise FocusLost("Game window changed during drag")
                ix = int(round(px0 + (px1 - px0) * s / steps))
                iy = int(round(py0 + (py1 - py0) * s / steps))
                self._move(ix, iy)
                time.sleep(0.025)
        finally:
            self._release()
        time.sleep(0.08)

    def sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check_failsafe()
            time.sleep(min(0.1, max(0.01, end - time.monotonic())))
