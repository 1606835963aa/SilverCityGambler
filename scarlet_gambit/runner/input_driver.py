"""Safe Win32 OS mouse input driver with 16:9 viewport scaling, failsafe, and focus guard."""

from __future__ import annotations

import ctypes
import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

from scarlet_gambit.vision.coordinates import ViewportTransform


class FailsafeTriggered(RuntimeError):
    """Raised immediately when the user triggers top-left corner or hotkey failsafe."""


class FocusLost(RuntimeError):
    """Discard the current observation when the target loses focus."""


def is_game_window(hwnd: int) -> bool:
    import win32gui

    return (
        win32gui.IsWindowVisible(hwnd)
        and win32gui.GetClassName(hwnd) == "UnrealWindow"
        and re.match(r"^(?:Silver\s*Palace|白银之城|白銀之城)(?:$|[\s(:（【\[\-])",
                     win32gui.GetWindowText(hwnd).strip(), re.IGNORECASE) is not None
    )


def find_game_window() -> int:
    """Never substitute another Unreal title or arbitrarily choose between instances."""
    import win32gui

    matches = []

    def collect(hwnd, _):
        if is_game_window(hwnd):
            matches.append(hwnd)
        return True

    win32gui.EnumWindows(collect, None)
    if len(matches) != 1:
        raise RuntimeError("Expected one visible Silver Palace window, found %d" % len(matches))
    return matches[0]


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
VK_PAUSE = 0x13
VK_F12 = 0x7B


class Win32InputDriver:
    """Sends OS-level mouse clicks & drags scaled to any 16:9 game client rect with failsafe."""

    def __init__(
        self,
        hwnd: int,
        jitter_px: int = 3,
        corner_failsafe_px: int = 12,
        dry_run: bool = False,
        stop_event: threading.Event | None = None,
    ):
        import win32process

        self.hwnd = hwnd
        self.pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        self.stop_event = stop_event
        self.jitter_px = jitter_px
        self.corner_failsafe_px = corner_failsafe_px
        self.dry_run = dry_run
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(_INPUT), ctypes.c_int]
        self._user32.SendInput.restype = ctypes.c_uint
        self._rng = random.Random()
        self.blocked_inputs: int = 0

    def get_viewport(self) -> ViewportTransform:
        import win32gui

        cl, ct, cr, cb = win32gui.GetClientRect(self.hwnd)
        left, top = win32gui.ClientToScreen(self.hwnd, (cl, ct))
        return ViewportTransform(left, top, cr - cl, cb - ct)

    def check_failsafe(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise FailsafeTriggered("Stop requested")
        pt = _POINT()
        if self._user32.GetCursorPos(ctypes.byref(pt)):
            if pt.x <= self.corner_failsafe_px and pt.y <= self.corner_failsafe_px:
                raise FailsafeTriggered(f"Mouse moved to top-left corner ({pt.x}, {pt.y})")
        if (self._user32.GetAsyncKeyState(VK_F12) & 0x8000) or (self._user32.GetAsyncKeyState(VK_PAUSE) & 0x8000):
            raise FailsafeTriggered("Emergency hotkey (F12 / Pause) pressed")

    def is_game_focused(self) -> bool:
        import win32gui

        import win32process

        return (win32gui.GetForegroundWindow() == self.hwnd and is_game_window(self.hwnd)
                and win32process.GetWindowThreadProcessId(self.hwnd)[1] == self.pid)

    def _guard(self) -> None:
        self.check_failsafe()
        if not self.is_game_focused():
            raise FocusLost()

    def _move(self, x: int, y: int) -> None:
        self._guard()
        if not self._user32.SetCursorPos(x, y):
            raise FailsafeTriggered("SetCursorPos failed")

    def _press(self) -> None:
        self._guard()
        if not self._send_mouse_flag(MOUSEEVENTF_LEFTDOWN):
            raise FailsafeTriggered("SendInput blocked mouse down")

    def _release(self) -> None:
        # A stop request or focus change must never suppress LEFTUP.
        if not self._send_mouse_flag(MOUSEEVENTF_LEFTUP) and not self._send_mouse_flag(MOUSEEVENTF_LEFTUP):
            raise FailsafeTriggered("SendInput blocked mouse up")

    def _send_mouse_flag(self, flag: int) -> bool:
        inp = _INPUT(type=0, u=_INPUTUNION(mi=_MOUSEINPUT(0, 0, 0, flag, 0, None)))
        sent = int(self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)))
        if sent == 0:
            self.blocked_inputs += 1
            return False
        return True

    def click(self, lx: float, ly: float, reason: str = "") -> None:
        self.check_failsafe()
        vp = self.get_viewport()
        jx = self._rng.randint(-self.jitter_px, self.jitter_px) if self.jitter_px > 0 else 0
        jy = self._rng.randint(-self.jitter_px, self.jitter_px) if self.jitter_px > 0 else 0
        px, py = vp.to_physical(lx, ly)
        px += jx
        py += jy
        if self.dry_run:
            return
        self._move(px, py)
        time.sleep(self._rng.uniform(0.035, 0.07))
        self._press()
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
        vp = self.get_viewport()
        px, py = vp.to_physical(lx, ly)
        self._move(px, py)

    def drag(self, lx0: float, ly0: float, lx1: float, ly1: float, reason: str = "") -> None:
        """Smoothly drag an Informant slot vertically to reorder top-to-bottom resolution."""
        self.check_failsafe()
        vp = self.get_viewport()
        px0, py0 = vp.to_physical(lx0, ly0)
        px1, py1 = vp.to_physical(lx1, ly1)
        if self.dry_run:
            return
        self._move(px0, py0)
        time.sleep(0.06)
        self._press()
        try:
            time.sleep(0.06)
            steps = 10
            for s in range(1, steps + 1):
                ix = round(px0 + (px1 - px0) * s / steps)
                iy = round(py0 + (py1 - py0) * s / steps)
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
