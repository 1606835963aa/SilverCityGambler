"""Native desktop window launcher (pywebview + Edge WebView2) with automatic browser fallback."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import inspect
import os
import sys
import tempfile
import time
import webbrowser
from pathlib import Path
from typing import Any

from scarlet_gambit.runner.assistant import _enable_dpi_awareness
from .controller import GuiController, is_process_admin
from .server import WEB_DIR, LocalGuiServer


def _webview_storage_dir() -> Path:
    """Return an isolated per-privilege WebView2 cache dir so Admin & Standard runs never collide."""
    base = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "ScarletGambit"
    suffix = "webview2_admin" if is_process_admin() else "webview2_user"
    target = base / suffix
    target.mkdir(parents=True, exist_ok=True)
    return target


class WindowBridge:
    """JS-to-Python bridge exposed as window.pywebview.api inside the native desktop shell.

    IMPORTANT: Keep the webview.Window reference in a private attribute (`_window`) so
    pywebview's `inject_pywebview()` reflection never recurses into Window properties
    (which would deadlock waiting for `_pywebviewready`).
    """

    def __init__(self) -> None:
        self._window: Any = None
        self._saved_geometry: tuple[int, int, int, int] = (1200, 780, 120, 80)
        self._is_mini: bool = False

    def _attach(self, window: Any) -> None:
        self._window = window

    def _win32_hwnd_and_scale(self) -> tuple[int | None, float]:
        if sys.platform != "win32" or self._window is None:
            return None, 1.0
        try:
            native = getattr(self._window, "native", None)
            if native is None:
                from webview.platforms.winforms import BrowserView

                native = BrowserView.instances.get(self._window.uid)
            if native is not None:
                handle = native.Handle
                hwnd = int(handle.ToInt64()) if hasattr(handle, "ToInt64") else int(handle.ToInt32())
                scale = float(getattr(native, "_scale", 1.0) or 1.0)
                return hwnd, scale
        except Exception:
            pass
        return None, 1.0

    def set_mini_mode(self, enabled: bool) -> dict[str, Any]:
        win = self._window
        if win is None:
            return {"ok": False, "error": "window_not_ready"}
        want = bool(enabled)
        if want == self._is_mini:
            return {"ok": True, "mini": self._is_mini}

        hwnd, scale = self._win32_hwnd_and_scale()
        if hwnd is not None:
            # Atomic, thread-safe 64-bit Win32 SetWindowPos (avoids WinForms cross-thread Form.TopMost deadlock)
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            set_pos = user32.SetWindowPos
            set_pos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT]
            set_pos.restype = wt.BOOL
            get_rect = user32.GetWindowRect
            get_rect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
            get_rect.restype = wt.BOOL

            HWND_TOPMOST = wt.HWND(-1)
            HWND_NOTOPMOST = wt.HWND(-2)
            SWP_NOMOVE = 0x0002
            SWP_SHOWWINDOW = 0x0040
            if want:
                rect = wt.RECT()
                if get_rect(wt.HWND(hwnd), ctypes.byref(rect)):
                    self._saved_geometry = (
                        max(int(920 * scale), rect.right - rect.left),
                        max(int(620 * scale), rect.bottom - rect.top),
                        int(rect.left),
                        int(rect.top),
                    )
                mw = int(round(420 * scale))
                mh = int(round(112 * scale))
                set_pos(wt.HWND(hwnd), HWND_TOPMOST, 0, 0, mw, mh, SWP_NOMOVE | SWP_SHOWWINDOW)
                self._is_mini = True
            else:
                w, h, x, y = self._saved_geometry
                set_pos(wt.HWND(hwnd), HWND_NOTOPMOST, int(x), int(y), int(w), int(h), SWP_SHOWWINDOW)
                self._is_mini = False
            return {"ok": True, "mini": self._is_mini}

        if want:
            try:
                self._saved_geometry = (
                    max(920, int(win.width or 1200)),
                    max(620, int(win.height or 780)),
                    int(win.x or 120),
                    int(win.y or 80),
                )
            except Exception:
                self._saved_geometry = (1200, 780, 120, 80)
            win.on_top = True
            win.resize(420, 112)
            self._is_mini = True
        else:
            win.on_top = False
            w, h, x, y = self._saved_geometry
            win.resize(w, h)
            try:
                win.move(x, y)
            except Exception:
                pass
            self._is_mini = False
        return {"ok": True, "mini": self._is_mini}

    def get_window_mode(self) -> dict[str, Any]:
        return {"mini": self._is_mini, "desktop": self._window is not None}


def _serve_in_browser(server: LocalGuiServer, open_browser: bool) -> int:
    print(f"GUI_READY_URL={server.url}", flush=True)
    if open_browser:
        webbrowser.open(server.url)
        print(f"Scarlet Gambit GUI running in browser at {server.url} (Press Ctrl+C to quit).", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0


def _apply_window_icon(bridge: WindowBridge) -> None:
    """Apply assets/app_icon.ico to the native Win32 window titlebar & taskbar when available."""
    if sys.platform != "win32":
        return
    ico_path = Path(__file__).resolve().parent.parent.parent / "assets" / "app_icon.ico"
    if not ico_path.is_file():
        return
    hwnd, _ = bridge._win32_hwnd_and_scale()
    if hwnd is None:
        return
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        load_image = user32.LoadImageW
        load_image.argtypes = [wt.HINSTANCE, wt.LPCWSTR, wt.UINT, ctypes.c_int, ctypes.c_int, wt.UINT]
        load_image.restype = wt.HANDLE
        send_msg = user32.SendMessageW
        send_msg.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        send_msg.restype = wt.LPARAM
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        WM_SETICON = 0x0080
        h_small = load_image(None, str(ico_path), IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
        h_big = load_image(None, str(ico_path), IMAGE_ICON, 48, 48, LR_LOADFROMFILE)
        if h_small:
            send_msg(wt.HWND(hwnd), WM_SETICON, 0, int(h_small))
        if h_big:
            send_msg(wt.HWND(hwnd), WM_SETICON, 1, int(h_big))
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scarlet Gambit Modern Apple-Style Desktop GUI.")
    parser.add_argument("--web", action="store_true", help="Open in default web browser instead of native desktop window.")
    parser.add_argument("--no-window", action="store_true", help="Start local HTTP server only without opening any window/browser.")
    parser.add_argument("--port", type=int, default=0, help="Localhost port (0 = auto ephemeral port).")
    args = parser.parse_args(argv)

    _enable_dpi_awareness()
    bridge = WindowBridge()
    controller = GuiController(
        enable_hotkeys=not args.no_window,
        enable_env_monitor=True,
    )

    def _close_desktop_window() -> None:
        if bridge._window is not None:
            try:
                bridge._window.destroy()
            except Exception:
                pass

    server = LocalGuiServer(
        controller,
        host="127.0.0.1",
        port=args.port,
        on_request_exit=_close_desktop_window,
    )
    url = server.start()

    try:
        if args.no_window:
            return _serve_in_browser(server, open_browser=False)
        if args.web:
            return _serve_in_browser(server, open_browser=True)

        try:
            import webview
        except ImportError:
            print("[info] pywebview is not installed; falling back to local browser mode.", flush=True)
            return _serve_in_browser(server, open_browser=True)

        try:
            window = webview.create_window(
                title="白银城赌神 · 红藤秘弈控制中心",
                url=url,
                js_api=bridge,
                width=1200,
                height=780,
                min_size=(360, 80),
                resizable=True,
                background_color="#F5F5F7",
                text_select=True,
            )
            bridge._attach(window)
            window.events.shown += lambda: _apply_window_icon(bridge)
            window.events.closed += lambda: controller.shutdown()
            storage_dir = _webview_storage_dir()
            window_options = {}
            if sys.platform == "win32" and "icon" in inspect.signature(webview.start).parameters:
                window_options["icon"] = str(WEB_DIR / "logo.ico")
            webview.start(
                private_mode=False,
                storage_path=str(storage_dir),
                gui="edgechromium" if sys.platform == "win32" else None,
                **window_options,
            )
            return 0
        except Exception as exc:
            print(f"[warn] Native WebView2 window failed ({exc}); falling back to browser mode.", flush=True)
            return _serve_in_browser(server, open_browser=True)
    finally:
        controller.shutdown()
        server.stop()


if __name__ == "__main__":
    sys.exit(main())
