#!/usr/bin/env python3
"""Read-only, privacy-safe environment diagnostics snapshot for SilverCityGambler.

Prints a JSON report of platform, Python runtime, admin elevation status, live Silver Palace
window state (reusing `scarlet_gambit.runner.input_driver`), and Windows WinRT OCR languages.
Drive letters and user home segments are redacted by default so output can be pasted safely
into bug reports or agent logs without leaking personal paths.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scarlet_gambit.gui.controller import is_process_admin
from scarlet_gambit.runner.input_driver import _get_window_exe_name, detect_game_window

_WIN_USER_HOME_RE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/]+", re.IGNORECASE)
_WIN_DRIVE_PREFIX_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]+")
_POSIX_USER_HOME_RE = re.compile(r"(/(?:home|Users)/)[^/]+")
_WIN_HOSTNAME_RE = re.compile(r"\b(?:DESKTOP|LAPTOP|WIN)-(?=[A-Z0-9]*\d)[A-Z0-9]{5,}\b", re.IGNORECASE)
_UID_10DIGIT_RE = re.compile(r"(?<!\d)100\d{7}(?!\d)")

_WINRT_OCR_QUERY_CMD = (
    "$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]; "
    "[Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag }"
)


def redact_path(path_str: str) -> str:
    """Redact local drive letters, usernames, hostnames, and UID-like numbers from a path string."""
    if not path_str:
        return ""
    out = _WIN_USER_HOME_RE.sub("<drive>:/Users/<user>", str(path_str))
    out = _WIN_DRIVE_PREFIX_RE.sub("<drive>:/", out)
    out = out.replace("\\", "/")
    out = _POSIX_USER_HOME_RE.sub(r"\1<user>", out)
    out = _WIN_HOSTNAME_RE.sub("<host>", out)
    out = _UID_10DIGIT_RE.sub("<uid>", out)
    return out


def _collect_game_window() -> dict[str, Any]:
    empty: dict[str, Any] = {
        "found": False,
        "ambiguous": False,
        "title": "",
        "hwnd": None,
        "width": 0,
        "height": 0,
        "focused": False,
        "iconic": False,
        "exe": None,
    }
    if sys.platform != "win32":
        return empty

    info = detect_game_window()
    hwnd = info.get("hwnd")
    iconic = False
    exe: str | None = None
    if hwnd is not None:
        try:
            import win32gui

            iconic = bool(win32gui.IsIconic(int(hwnd)))
        except Exception:
            iconic = False
        exe = _get_window_exe_name(int(hwnd))

    return {
        "found": bool(info.get("found", False)),
        "ambiguous": bool(info.get("ambiguous", False)),
        "title": str(info.get("title", "") or ""),
        "hwnd": int(hwnd) if hwnd is not None else None,
        "width": int(info.get("width", 0) or 0),
        "height": int(info.get("height", 0) or 0),
        "focused": bool(info.get("focused", False)),
        "iconic": iconic,
        "exe": exe,
    }


def _collect_winrt_ocr(timeout_s: float = 5.0) -> dict[str, Any]:
    if sys.platform != "win32":
        return {"available": False, "languages": []}

    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        _WINRT_OCR_QUERY_CMD,
    ]
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout_s,
        "check": False,
    }
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if create_no_window:
        kwargs["creationflags"] = create_no_window

    try:
        proc = subprocess.run(cmd, **kwargs)
    except (OSError, subprocess.SubprocessError):
        return {"available": False, "languages": []}

    if proc.returncode != 0:
        return {"available": False, "languages": []}

    languages = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    return {"available": bool(languages), "languages": languages}


def collect_env_snapshot(*, raw_paths: bool = False) -> dict[str, Any]:
    """Collect a read-only JSON-serializable snapshot of the current runtime environment."""
    exe_str = sys.executable if raw_paths else redact_path(sys.executable)
    return {
        "platform": platform.platform(),
        "python": {
            "version": platform.python_version(),
            "arch": f"{struct.calcsize('P') * 8}bit",
            "utf8_mode": bool(getattr(sys.flags, "utf8_mode", 0)),
            "in_venv": bool(sys.prefix != sys.base_prefix),
            "executable": exe_str,
        },
        "is_admin": bool(is_process_admin()) if sys.platform == "win32" else False,
        "game_window": _collect_game_window(),
        "winrt_ocr": _collect_winrt_ocr(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print read-only privacy-safe environment diagnostics as JSON.")
    parser.add_argument(
        "--raw-paths",
        action="store_true",
        help="Include unredacted local paths (do NOT paste raw output into public issues).",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit single-line compact JSON instead of pretty-printed JSON.",
    )
    args = parser.parse_args(argv)

    snap = collect_env_snapshot(raw_paths=args.raw_paths)
    if args.compact:
        print(json.dumps(snap, ensure_ascii=False, separators=(",", ":")))
    else:
        print(json.dumps(snap, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
