"""Persistent unified application settings stored outside WebView2 privilege-isolated profiles.

Because `scarlet_gambit.gui.app` isolates Edge WebView2 storage into `webview2_user` and
`webview2_admin`, storing app-level preferences in `%LOCALAPPDATA%\\ScarletGambit\\settings.json`
guarantees that preferences (such as first-run welcome state, opt-in anomaly collection, and
update mirror settings) remain consistent across standard and elevated runs.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

APP_DATA_DIR_NAME = "ScarletGambit"
SETTINGS_FILENAME = "settings.json"

DEFAULT_SETTINGS: dict[str, Any] = {
    "welcome_star_shown": False,
    "feedback_collect_enabled": False,
    "feedback_upload_endpoint": "",
    "auto_check_updates": True,
    "update_mirror_prefix": "",
}


def default_app_data_dir() -> Path:
    """Return the shared per-user writable data directory (`%LOCALAPPDATA%\\ScarletGambit`)."""
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    return Path(base) / APP_DATA_DIR_NAME


def default_settings_path() -> Path:
    """Return the default unified settings JSON path."""
    return default_app_data_dir() / SETTINGS_FILENAME


def _validate_https_url(
    raw: Any,
    *,
    field_name: str,
    disallow_query_fragment: bool = False,
) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = raw.strip()
    if not cleaned:
        return ""
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError(f"{field_name} must not contain whitespace or control characters")
    if "\\" in cleaned:
        raise ValueError(f"{field_name} must not contain backslashes")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError(f"{field_name} must start with https:// and include a valid hostname")
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field_name} must not contain credentials or '@'")
    if disallow_query_fragment and (parsed.query or parsed.fragment):
        raise ValueError(f"{field_name} must not contain query or fragment")
    return cleaned


def validate_mirror_prefix(prefix: Any) -> str:
    """Validate an optional HTTPS update mirror prefix.

    Empty string disables mirroring. Non-empty strings MUST be valid `https://` URLs
    with a real hostname and no credentials, whitespace, backslashes, query, or fragment.
    """
    return _validate_https_url(prefix, field_name="update_mirror_prefix", disallow_query_fragment=True)


def _validate_upload_endpoint(endpoint: Any) -> str:
    return _validate_https_url(endpoint, field_name="feedback_upload_endpoint", disallow_query_fragment=False)


def _normalize_loaded_settings(raw: Any) -> dict[str, Any]:
    out = dict(DEFAULT_SETTINGS)
    if not isinstance(raw, dict):
        return out
    if "welcome_star_shown" in raw:
        out["welcome_star_shown"] = bool(raw["welcome_star_shown"])
    if "feedback_collect_enabled" in raw:
        out["feedback_collect_enabled"] = bool(raw["feedback_collect_enabled"])
    if "auto_check_updates" in raw:
        out["auto_check_updates"] = bool(raw["auto_check_updates"])
    if "update_mirror_prefix" in raw:
        try:
            out["update_mirror_prefix"] = validate_mirror_prefix(raw["update_mirror_prefix"])
        except ValueError:
            out["update_mirror_prefix"] = ""
    if "feedback_upload_endpoint" in raw:
        try:
            out["feedback_upload_endpoint"] = _validate_upload_endpoint(raw["feedback_upload_endpoint"])
        except ValueError:
            out["feedback_upload_endpoint"] = ""
    return out


class SettingsStore:
    """Thread-safe, atomic JSON settings store with resilient recovery from corrupt files."""

    def __init__(self, path: Path | None = None):
        self.path: Path = Path(path) if path is not None else default_settings_path()
        self._lock = threading.RLock()
        self._data: dict[str, Any] = self._load_locked()

    def _load_locked(self) -> dict[str, Any]:
        if not self.path.is_file():
            return dict(DEFAULT_SETTINGS)
        try:
            raw_text = self.path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except (OSError, json.JSONDecodeError, ValueError):
            return dict(DEFAULT_SETTINGS)
        return _normalize_loaded_settings(parsed)

    def _atomic_write_locked(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        tmp_path: Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(
                prefix=".settings_",
                suffix=".tmp",
                dir=str(self.path.parent),
            )
            tmp_path = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            # Brief retry handles transient Windows AV / cross-process handle locks cleanly.
            last_exc: OSError | None = None
            for attempt in range(4):
                try:
                    os.replace(str(tmp_path), str(self.path))
                    tmp_path = None
                    last_exc = None
                    break
                except PermissionError as exc:
                    last_exc = exc
                    if attempt < 3:
                        time.sleep(0.02 * (attempt + 1))
            if last_exc is not None:
                raise last_exc
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def reload(self) -> dict[str, Any]:
        """Re-read settings from disk under lock (picks up edits from elevated/sibling runs)."""
        with self._lock:
            self._data = self._load_locked()
            return dict(self._data)

    def get_all(self) -> dict[str, Any]:
        """Return a shallow copy of all current settings."""
        with self._lock:
            return dict(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Validate, merge, and atomically persist a settings patch."""
        if not isinstance(patch, dict):
            raise ValueError("Settings patch must be a dict")
        with self._lock:
            # Merge on top of latest disk state so standard & admin processes never clobber each other
            merged = self._load_locked()
            changed = False
            if "welcome_star_shown" in patch:
                val = bool(patch["welcome_star_shown"])
                if merged["welcome_star_shown"] != val:
                    changed = True
                merged["welcome_star_shown"] = val
            if "feedback_collect_enabled" in patch:
                val = bool(patch["feedback_collect_enabled"])
                if merged["feedback_collect_enabled"] != val:
                    changed = True
                merged["feedback_collect_enabled"] = val
            if "auto_check_updates" in patch:
                val = bool(patch["auto_check_updates"])
                if merged["auto_check_updates"] != val:
                    changed = True
                merged["auto_check_updates"] = val
            if "update_mirror_prefix" in patch:
                val = validate_mirror_prefix(patch["update_mirror_prefix"])
                if merged["update_mirror_prefix"] != val:
                    changed = True
                merged["update_mirror_prefix"] = val
            if "feedback_upload_endpoint" in patch:
                val = _validate_upload_endpoint(patch["feedback_upload_endpoint"])
                if merged["feedback_upload_endpoint"] != val:
                    changed = True
                merged["feedback_upload_endpoint"] = val

            if changed or not self.path.is_file():
                self._atomic_write_locked(merged)
            self._data = merged
            return dict(self._data)

    def set(self, key: str, value: Any) -> dict[str, Any]:
        return self.update({key: value})
