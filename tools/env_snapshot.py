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

_WIN_USER_HOME_PREFIX_RE = re.compile(r"^[A-Za-z]:/Users/[^/]+(?:/(.*))?$", re.IGNORECASE)
_POSIX_USER_HOME_PREFIX_RE = re.compile(r"^/(?:home|Users)/[^/]+(?:/(.*))?$")
_WIN_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:(?:/(.*))?$")
_EMBEDDED_WIN_USER_HOME_RE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/]+", re.IGNORECASE)
_EMBEDDED_WIN_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[D-Z]:[\\/]+")
_WIN_HOSTNAME_RE = re.compile(r"\b(?:DESKTOP|LAPTOP|WIN)-(?=[A-Z0-9]*\d)[A-Z0-9]{5,}\b", re.IGNORECASE)
_UID_TAG_RE = re.compile(r"UID\s*[:：]\s*\d{6,12}", re.IGNORECASE)
_UID_10DIGIT_RE = re.compile(r"(?<!\d)100\d{7}(?!\d)")

_WINRT_OCR_QUERY_CMD = (
    "$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]; "
    "[Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag }"
)


def _sanitize_privacy_tokens(text: str) -> str:
    out = _UID_TAG_RE.sub("UID: <uid>", text)
    out = _UID_10DIGIT_RE.sub("<uid>", out)
    out = _WIN_HOSTNAME_RE.sub("<host>", out)
    out = _EMBEDDED_WIN_USER_HOME_RE.sub("<user-home>", out)
    out = _EMBEDDED_WIN_DRIVE_RE.sub("<drive>/", out)
    return out


def _collapse_tail(prefix: str, tail: list[str], *, keep_parent_when_deep: bool = True) -> str:
    if not tail:
        return prefix
    if len(tail) == 1:
        return f"{prefix}/{tail[0]}"
    if keep_parent_when_deep and len(tail) > 2 and tail[-2].isascii():
        return f"{prefix}/.../{tail[-2]}/{tail[-1]}"
    return f"{prefix}/.../{tail[-1]}"


def redact_path(path_str: str) -> str:
    """Redact local drive letters, usernames, UNC hosts/shares, intermediate folders, and UID tokens."""
    if not path_str:
        return ""
    raw = str(path_str)
    is_unc = raw.startswith("\\\\") or raw.startswith("//")
    norm = re.sub(r"/+", "/", raw.replace("\\", "/"))

    if is_unc:
        segs = [s for s in norm.lstrip("/").split("/") if s]
        if len(segs) >= 2:
            out = _collapse_tail("//<host>/<share>", segs[2:], keep_parent_when_deep=False)
        elif len(segs) == 1:
            out = "//<host>"
        else:
            out = "//<host>"
        return _sanitize_privacy_tokens(out)

    home_match = _WIN_USER_HOME_PREFIX_RE.match(norm) or _POSIX_USER_HOME_PREFIX_RE.match(norm)
    if home_match:
        rest = home_match.group(1) or ""
        tail = [s for s in rest.split("/") if s]
        return _sanitize_privacy_tokens(_collapse_tail("<user-home>", tail, keep_parent_when_deep=True))

    drive_match = _WIN_DRIVE_PREFIX_RE.match(norm)
    if drive_match:
        rest = drive_match.group(1) or ""
        tail = [s for s in rest.split("/") if s]
        return _sanitize_privacy_tokens(_collapse_tail("<drive>", tail, keep_parent_when_deep=True))

    if norm.startswith("/"):
        segs = [s for s in norm.lstrip("/").split("/") if s]
        if len(segs) > 2 and segs[-2].isascii():
            return _sanitize_privacy_tokens(f"/.../{segs[-2]}/{segs[-1]}")
        if len(segs) == 2:
            return _sanitize_privacy_tokens(f"/.../{segs[-1]}")
        return _sanitize_privacy_tokens(norm)

    return _sanitize_privacy_tokens(norm)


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
