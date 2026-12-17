"""Unified resource and writable-data path resolution for both source and frozen (PyInstaller) runs."""

from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def bundle_root() -> Path:
    """Read-only bundled resources root (`sys._MEIPASS` when frozen, repo root in source mode)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if is_frozen() and meipass:
        return Path(meipass).resolve()
    return Path(__file__).resolve().parent.parent


def app_root() -> Path:
    """Directory beside the executable when frozen (writable user data), or repo root in source mode."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resource_path(*parts: str) -> Path:
    """Resolve a bundled resource, preferring an override placed beside the executable when present."""
    candidate = app_root().joinpath(*parts)
    if candidate.exists():
        return candidate
    return bundle_root().joinpath(*parts)
