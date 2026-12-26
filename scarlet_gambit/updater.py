"""Safe in-app GitHub Releases auto-updater with mandatory SHA-256 verification and Zip Slip defense."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable

from scarlet_gambit import __version__
from scarlet_gambit.paths import is_frozen
from scarlet_gambit.settings_store import validate_mirror_prefix

from scarlet_gambit.repository import GITHUB_REPO, GITHUB_REPO_PATHS, LATEST_RELEASE_API

DEFAULT_RELEASES_API_URL = LATEST_RELEASE_API
RELEASES_PAGE_URL = f"https://github.com/{GITHUB_REPO}/releases"
TRUSTED_DOWNLOAD_PREFIXES = tuple(f"https://github.com/{repo}/releases/download/" for repo in GITHUB_REPO_PATHS)
APP_NAME = "SilverCityGambler"
CHECK_TIMEOUT_S = 4.0
DOWNLOAD_TIMEOUT_S = 30.0
MAX_HTTP_GET_BYTES = 2 * 1024 * 1024       # 2 MiB cap for API / SHA256SUMS.txt
MAX_DOWNLOAD_ZIP_BYTES = 512 * 1024 * 1024  # 512 MiB cap for portable ZIP

ZIP_ASSET_RE = re.compile(r"^SilverCityGambler-[A-Za-z0-9._-]+-win64\.zip\Z", re.IGNORECASE)
CHECKSUM_ASSET_NAME = "SHA256SUMS.txt"
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}\Z")
_SEMVER_RE = re.compile(
    r"^\s*[vV]?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:\.(\d+))?(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?\s*\Z"
)

# Windows silent detached handoff flags (NEVER combine DETACHED_PROCESS with powershell.exe:
# DETACHED_PROCESS breaks PowerShell's console host init and exits 0 without running -File!)
_WIN_CREATE_NO_WINDOW = 0x08000000
_WIN_CREATE_NEW_PROCESS_GROUP = 0x00000200


class HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject any HTTP redirect that attempts to downgrade from HTTPS to a non-HTTPS scheme."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        parsed = urllib.parse.urlsplit(str(newurl or ""))
        if parsed.scheme.lower() != "https" or not parsed.hostname:
            raise urllib.error.URLError(f"Insecure non-HTTPS redirect blocked: {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_HTTPS_OPENER = urllib.request.build_opener(HttpsOnlyRedirectHandler())


def default_update_root() -> Path:
    """Return `%TEMP%\\SilverCityGambler_update`."""
    return Path(tempfile.gettempdir()) / f"{APP_NAME}_update"


def is_trusted_release_download_url(url: Any) -> bool:
    """Validate that a release asset/checksum URL belongs strictly to the official GitHub Releases path."""
    if not isinstance(url, str):
        return False
    cleaned = url.strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned) or "\\" in cleaned:
        return False
    if not cleaned.startswith(TRUSTED_DOWNLOAD_PREFIXES):
        return False
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() != "https" or parsed.netloc.lower() != "github.com":
        return False
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        return False
    for seg in parsed.path.split("/"):
        decoded_seg = seg
        for _ in range(5):
            nxt = urllib.parse.unquote(decoded_seg)
            if nxt == decoded_seg:
                break
            decoded_seg = nxt
        if decoded_seg in (".", "..") or "/" in decoded_seg or "\\" in decoded_seg:
            return False
    return True


def parse_semver(version_str: str) -> tuple[int, int, int, int, int, tuple[tuple[int, Any], ...]] | None:
    """Parse a semantic version string (e.g. `v1.0.1`, `1.0.4.1`, `1.2.0-rc.1`) into a comparable tuple.

    Returns None if unparseable. Supports an optional 4th numeric hotfix segment (defaulting to 0).
    Stable releases sort strictly greater than pre-releases of the same numeric version:
    `1.0.4.1` > `1.0.4` > `1.0.4-rc.1` > `1.0.3`.
    """
    if not isinstance(version_str, str):
        return None
    m = _SEMVER_RE.match(version_str)
    if not m:
        return None
    major = int(m.group(1))
    minor = int(m.group(2) or 0)
    patch = int(m.group(3) or 0)
    hotfix = int(m.group(4) or 0)
    prerelease = m.group(5)
    if not prerelease:
        return (major, minor, patch, hotfix, 1, ())
    parts: list[tuple[int, Any]] = []
    for tok in prerelease.split("."):
        if tok.isdigit():
            parts.append((0, int(tok)))
        else:
            parts.append((1, tok.lower()))
    return (major, minor, patch, hotfix, 0, tuple(parts))


def is_newer_version(latest: str, current: str) -> bool:
    """Return True strictly when `latest` parses as a newer semver than `current`."""
    p_latest = parse_semver(latest)
    p_current = parse_semver(current)
    if p_latest is None or p_current is None:
        return False
    return p_latest > p_current


def build_mirrored_url(url: str, mirror_prefix: str = "") -> str:
    """Apply a validated HTTPS mirror prefix to a GitHub download URL (or return direct URL)."""
    prefix = validate_mirror_prefix(mirror_prefix)
    if not prefix:
        return url
    return f"{prefix.rstrip('/')}/{url}"


def parse_sha256sums(content: str, expected_filename: str) -> str | None:
    """Parse a standard `SHA256SUMS.txt` file and return the 64-hex SHA-256 for `expected_filename`."""
    if not content or not expected_filename:
        return None
    target_name = Path(expected_filename).name
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, fname_raw = parts[0].strip(), parts[1].strip()
        if not _SHA256_HEX_RE.match(digest):
            continue
        if fname_raw.startswith("*"):
            fname_raw = fname_raw[1:].strip()
        norm_name = fname_raw.replace("\\", "/")
        if norm_name.startswith("./"):
            norm_name = norm_name[2:]
        if norm_name == target_name:
            return digest.lower()
    return None


def _parse_api_sha256_digest(raw_digest: Any) -> str:
    if not isinstance(raw_digest, str):
        return ""
    cleaned = raw_digest.strip()
    if cleaned.lower().startswith("sha256:"):
        cand = cleaned.split(":", 1)[1].strip()
        if _SHA256_HEX_RE.match(cand):
            return cand.lower()
    return ""


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def validate_zip_entries(zip_path: Path, target_dir: Path) -> list[str]:
    """Validate every entry in `zip_path` against Zip Slip, absolute paths, and symlinks."""
    resolved_root = target_dir.resolve()
    names: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if not name or "\x00" in name:
                raise ValueError(f"Unsafe zip entry name: {name!r}")
            # Reject Unix symlinks (S_IFLNK = 0o120000)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ValueError(f"Unsafe symlink entry in zip: {name!r}")

            win_p = PureWindowsPath(name)
            pos_p = PurePosixPath(name)
            if (
                win_p.is_absolute()
                or pos_p.is_absolute()
                or bool(win_p.drive)
                or name.startswith(("/", "\\"))
                or ".." in win_p.parts
                or ".." in pos_p.parts
            ):
                raise ValueError(f"Unsafe zip entry path (Zip Slip blocked): {name!r}")

            dest = (resolved_root / name).resolve()
            try:
                dest.relative_to(resolved_root)
            except ValueError as exc:
                raise ValueError(f"Zip entry escapes staging directory (Zip Slip blocked): {name!r}") from exc
            names.append(name)
    if not names:
        raise ValueError("Zip archive is empty")
    return names


def _safe_version_dirname(version: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", str(version or "")).strip("._")
    return cleaned or "release"


def _ps_b64_expr(value: str) -> str:
    """Encode an arbitrary path as UTF-8 Base64 so PS 5.1 quotes/smart-quotes/brackets can NEVER inject."""
    b64 = base64.b64encode(value.encode("utf-8")).decode("ascii")
    return f"[System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{b64}'))"


def build_apply_powershell_script(
    *,
    pid: int,
    source_dir: Path,
    target_dir: Path,
    stage_root: Path,
    exe_name: str = f"{APP_NAME}.exe",
) -> str:
    """Generate the self-deleting external PowerShell update handoff script.

    Hardened for Windows PowerShell 5.1:
      - All paths decoded from UTF-8 Base64 (immune to ASCII/Unicode smart-quote injection & Chinese paths)
      - Verifies target PID actually exited before touching files (exits code 2 if still running)
      - Explicit .NET recursive file copy (immune to [] wildcard & Copy-Item directory nesting bugs)
      - Automatic backup & rollback if copying fails mid-way
      - Uses -LiteralPath for Unblock-File & cleanup
    """
    exe_path = target_dir / exe_name
    return (
        "$ErrorActionPreference = 'Stop'\n"
        f"$TargetPid = {int(pid)}\n"
        f"$SourceDir = {_ps_b64_expr(str(source_dir))}\n"
        f"$TargetDir = {_ps_b64_expr(str(target_dir))}\n"
        f"$StageRoot = {_ps_b64_expr(str(stage_root))}\n"
        f"$ExePath = {_ps_b64_expr(str(exe_path))}\n"
        "$BackupDir = [System.IO.Path]::Combine($StageRoot, 'backup')\n"
        "\n"
        "# 1. Wait for current process to exit cleanly (up to 15 seconds); abort if still running\n"
        "$deadline = (Get-Date).AddSeconds(15)\n"
        "while ((Get-Date) -lt $deadline) {\n"
        "    if (-not (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue)) { break }\n"
        "    Start-Sleep -Milliseconds 300\n"
        "}\n"
        "if (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue) { exit 2 }\n"
        "Start-Sleep -Milliseconds 400\n"
        "\n"
        "# 2. Back up existing target files before overwriting so mid-copy failure rolls back cleanly\n"
        "$srcRoot = $SourceDir.TrimEnd('\\', '/')\n"
        "$srcFiles = @([System.IO.Directory]::GetFiles($SourceDir, '*', [System.IO.SearchOption]::AllDirectories))\n"
        "if ($srcFiles.Count -eq 0) { exit 1 }\n"
        "[System.IO.Directory]::CreateDirectory($BackupDir) | Out-Null\n"
        "$backedUp = New-Object 'System.Collections.Generic.List[string]'\n"
        "$backedUpOk = $false\n"
        "for ($bakAttempt = 1; $bakAttempt -le 3; $bakAttempt++) {\n"
        "    try {\n"
        "        $backedUp.Clear()\n"
        "        foreach ($srcFile in $srcFiles) {\n"
        "            $rel = $srcFile.Substring($srcRoot.Length).TrimStart('\\', '/')\n"
        "            $dstFile = [System.IO.Path]::Combine($TargetDir, $rel)\n"
        "            if ([System.IO.File]::Exists($dstFile)) {\n"
        "                $bakFile = [System.IO.Path]::Combine($BackupDir, $rel)\n"
        "                $bakParent = [System.IO.Path]::GetDirectoryName($bakFile)\n"
        "                if ($bakParent) { [System.IO.Directory]::CreateDirectory($bakParent) | Out-Null }\n"
        "                [System.IO.File]::Copy($dstFile, $bakFile, $true)\n"
        "                $backedUp.Add($rel)\n"
        "            }\n"
        "        }\n"
        "        $backedUpOk = $true\n"
        "        break\n"
        "    } catch {\n"
        "        Start-Sleep -Milliseconds (300 * $bakAttempt)\n"
        "    }\n"
        "}\n"
        "if (-not $backedUpOk) {\n"
        "    if ([System.IO.File]::Exists($ExePath)) {\n"
        "        Start-Process -FilePath $ExePath -WorkingDirectory $TargetDir\n"
        "    }\n"
        "    exit 1\n"
        "}\n"
        "\n"
        "# 3. Explicit .NET recursive file copy (immune to PowerShell [] wildcard & folder nesting bugs)\n"
        "$copied = $false\n"
        "for ($attempt = 1; $attempt -le 5; $attempt++) {\n"
        "    try {\n"
        "        foreach ($srcFile in $srcFiles) {\n"
        "            $rel = $srcFile.Substring($srcRoot.Length).TrimStart('\\', '/')\n"
        "            $dstFile = [System.IO.Path]::Combine($TargetDir, $rel)\n"
        "            $dstParent = [System.IO.Path]::GetDirectoryName($dstFile)\n"
        "            if ($dstParent) { [System.IO.Directory]::CreateDirectory($dstParent) | Out-Null }\n"
        "            [System.IO.File]::Copy($srcFile, $dstFile, $true)\n"
        "        }\n"
        "        $copied = $true\n"
        "        break\n"
        "    } catch {\n"
        "        Start-Sleep -Milliseconds (500 * $attempt)\n"
        "    }\n"
        "}\n"
        "\n"
        "if (-not $copied) {\n"
        "    foreach ($rel in $backedUp) {\n"
        "        try {\n"
        "            $bakFile = [System.IO.Path]::Combine($BackupDir, $rel)\n"
        "            $dstFile = [System.IO.Path]::Combine($TargetDir, $rel)\n"
        "            $dstParent = [System.IO.Path]::GetDirectoryName($dstFile)\n"
        "            if ($dstParent) { [System.IO.Directory]::CreateDirectory($dstParent) | Out-Null }\n"
        "            if ([System.IO.File]::Exists($bakFile)) {\n"
        "                [System.IO.File]::Copy($bakFile, $dstFile, $true)\n"
        "            }\n"
        "        } catch { }\n"
        "    }\n"
        "    if ([System.IO.File]::Exists($ExePath)) {\n"
        "        Start-Process -FilePath $ExePath -WorkingDirectory $TargetDir\n"
        "    }\n"
        "    exit 1\n"
        "}\n"
        "\n"
        "# 4. Clear Mark-of-the-Web safely using -LiteralPath\n"
        "Get-ChildItem -LiteralPath $TargetDir -Recurse -File -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue\n"
        "\n"
        "# 5. Relaunch updated application\n"
        "if ([System.IO.File]::Exists($ExePath)) {\n"
        "    Start-Process -FilePath $ExePath -WorkingDirectory $TargetDir\n"
        "}\n"
        "\n"
        "# 6. Clean up staging files and delete this script\n"
        "Remove-Item -LiteralPath $StageRoot -Recurse -Force -ErrorAction SilentlyContinue\n"
        "$self = $MyInvocation.MyCommand.Path\n"
        "if ($self) { Remove-Item -LiteralPath $self -Force -ErrorAction SilentlyContinue }\n"
    )


def _default_http_get(url: str, timeout_s: float, headers: dict[str, str]) -> bytes:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Only https:// URLs are permitted: {url!r}")
    req = urllib.request.Request(url, headers=headers, method="GET")
    with _HTTPS_OPENER.open(req, timeout=timeout_s) as resp:
        data = resp.read(MAX_HTTP_GET_BYTES + 1)
        if len(data) > MAX_HTTP_GET_BYTES:
            raise ValueError("HTTP response exceeded 2 MiB safety cap")
        return data


def _default_http_stream(url: str, timeout_s: float, headers: dict[str, str]) -> Any:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Only https:// URLs are permitted: {url!r}")
    req = urllib.request.Request(url, headers=headers, method="GET")
    return _HTTPS_OPENER.open(req, timeout=timeout_s)


class AppUpdater:
    """Thread-safe GitHub Releases updater with mandatory SHA-256 verification and detached handoff."""

    def __init__(
        self,
        *,
        current_version: str = __version__,
        api_url: str = DEFAULT_RELEASES_API_URL,
        update_root: Path | None = None,
        http_get: Callable[[str, float, dict[str, str]], bytes] | None = None,
        http_stream: Callable[[str, float, dict[str, str]], Any] | None = None,
        on_state_change: Callable[[dict[str, Any]], None] | None = None,
        is_frozen_fn: Callable[[], bool] | None = None,
        app_dir_fn: Callable[[], Path] | None = None,
        spawn_process_fn: Callable[..., Any] | None = None,
    ):
        self.current_version: str = str(current_version or __version__)
        self.api_url: str = str(api_url)
        self.update_root: Path = Path(update_root) if update_root is not None else default_update_root()
        self._http_get = http_get or _default_http_get
        self._http_stream = http_stream or _default_http_stream
        self._on_state_change = on_state_change
        self._is_frozen_fn = is_frozen_fn or is_frozen
        self._app_dir_fn = app_dir_fn or (lambda: Path(sys.executable).resolve().parent)
        self._spawn_process_fn = spawn_process_fn

        self._lock = threading.RLock()
        self._download_thread: threading.Thread | None = None
        self._cancel_event: threading.Event = threading.Event()
        self._verified_zip_path: Path | None = None
        self._verified_sha256: str = ""
        self._expected_api_digest: str = ""

        self._state: dict[str, Any] = {
            "state": "idle",
            "status": "idle",
            "current_version": self.current_version,
            "latest_version": "",
            "release_notes": "",
            "html_url": RELEASES_PAGE_URL,
            "asset_name": "",
            "asset_url": "",
            "asset_size": 0,
            "checksum_url": "",
            "bytes_downloaded": 0,
            "total_bytes": 0,
            "percent": 0,
            "error_message": "",
            "fallback_hint": "",
            "mirror_used": "",
            "checked_at": "",
            "is_frozen": bool(self._is_frozen_fn()),
        }

    def _headers(self, *, accept_json: bool = False) -> dict[str, str]:
        hdrs = {"User-Agent": f"{APP_NAME}/{self.current_version}"}
        if accept_json:
            hdrs["Accept"] = "application/vnd.github+json"
        return hdrs

    def _emit_state(self) -> None:
        if self._on_state_change is None:
            return
        try:
            self._on_state_change(self.get_status())
        except Exception:
            pass

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            snap["is_frozen"] = bool(self._is_frozen_fn())
            return snap

    # ------------------------------------------------------------------
    # Step 1: Version Check
    # ------------------------------------------------------------------

    def check_for_update(self, *, timeout_s: float = CHECK_TIMEOUT_S) -> dict[str, Any]:
        """Query GitHub Releases latest endpoint with a short 4s timeout (never raises)."""
        with self._lock:
            if self._state["state"] in ("downloading", "verifying", "installing"):
                return self.get_status()
            self._state["state"] = "checking"
            self._state["error_message"] = ""
            self._state["fallback_hint"] = ""
        self._emit_state()

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            raw_bytes = self._http_get(self.api_url, float(timeout_s), self._headers(accept_json=True))
            payload = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Unexpected GitHub release payload")
        except Exception as exc:
            err_msg = f"检查更新失败：{exc}"
            with self._lock:
                self._state.update(
                    {
                        "state": "error",
                        "status": "error",
                        "error_message": err_msg,
                        "checked_at": now_iso,
                    }
                )
                result = dict(self._state)
            self._emit_state()
            return result

        tag_name = str(payload.get("tag_name") or "").strip()
        html_url = str(payload.get("html_url") or RELEASES_PAGE_URL).strip() or RELEASES_PAGE_URL
        release_notes = str(payload.get("body") or "").strip()
        assets = payload.get("assets") or []

        zip_asset: dict[str, Any] | None = None
        checksum_asset: dict[str, Any] | None = None
        for asset in assets:
            if not isinstance(asset, dict):
                continue
            aname = str(asset.get("name") or "").strip()
            if zip_asset is None and ZIP_ASSET_RE.match(aname):
                zip_asset = asset
            elif checksum_asset is None and aname == CHECKSUM_ASSET_NAME:
                checksum_asset = asset

        newer = is_newer_version(tag_name, self.current_version)
        status = "update_available" if newer else "up_to_date"
        ui_state = "available" if newer else "up_to_date"
        api_digest = _parse_api_sha256_digest(zip_asset.get("digest")) if zip_asset else ""

        with self._lock:
            if tag_name != self._state.get("latest_version"):
                self._verified_zip_path = None
                self._verified_sha256 = ""
            self._expected_api_digest = api_digest
            self._state.update(
                {
                    "state": ui_state,
                    "status": status,
                    "latest_version": tag_name,
                    "release_notes": release_notes,
                    "html_url": html_url,
                    "asset_name": str(zip_asset.get("name") or "") if zip_asset else "",
                    "asset_url": str(zip_asset.get("browser_download_url") or "") if zip_asset else "",
                    "asset_size": int(zip_asset.get("size") or 0) if zip_asset else 0,
                    "checksum_url": str(checksum_asset.get("browser_download_url") or "") if checksum_asset else "",
                    "bytes_downloaded": 0,
                    "total_bytes": int(zip_asset.get("size") or 0) if zip_asset else 0,
                    "percent": 0,
                    "error_message": "",
                    "fallback_hint": "",
                    "checked_at": now_iso,
                }
            )
            result = dict(self._state)
        self._emit_state()
        return result

    def check_for_update_async(self, *, timeout_s: float = CHECK_TIMEOUT_S) -> threading.Thread:
        th = threading.Thread(
            target=self.check_for_update,
            kwargs={"timeout_s": timeout_s},
            name="sg-update-check",
            daemon=True,
        )
        th.start()
        return th

    # ------------------------------------------------------------------
    # Step 2: Background Download + Mandatory SHA-256 + Zip Slip Check
    # ------------------------------------------------------------------

    def start_download(self, *, mirror_prefix: str = "") -> dict[str, Any]:
        """Start background download & mandatory SHA-256 verification of the latest portable ZIP."""
        try:
            norm_mirror = validate_mirror_prefix(mirror_prefix)
        except ValueError as exc:
            return {"ok": False, "error": "invalid_mirror_prefix", "message": str(exc), "update": self.get_status()}

        with self._lock:
            if self._state["state"] == "installing":
                return {
                    "ok": False,
                    "error": "installing",
                    "message": "正在应用更新并重启，无法开始新的下载。",
                    "update": self.get_status(),
                }
            if self._download_thread is not None and self._download_thread.is_alive():
                return {"ok": True, "already_running": True, "update": self.get_status()}

            asset_url = str(self._state.get("asset_url") or "").strip()
            asset_name = str(self._state.get("asset_name") or "").strip()
            checksum_url = str(self._state.get("checksum_url") or "").strip()
            latest_ver = str(self._state.get("latest_version") or "").strip()
            expected_size = int(self._state.get("asset_size") or 0)
            expected_api_digest = self._expected_api_digest

            if not asset_url or not asset_name or not ZIP_ASSET_RE.match(asset_name):
                self._state["state"] = "error"
                self._state["error_message"] = "未找到兼容的 Windows 便携版更新包（SilverCityGambler-*-win64.zip）"
                snap = self.get_status()
                self._emit_state()
                return {"ok": False, "error": "missing_asset", "message": snap["error_message"], "update": snap}

            if not checksum_url:
                self._state["state"] = "error"
                self._state["error_message"] = "发布页面缺少 SHA256SUMS.txt 校验文件，已拒绝未校验下载"
                snap = self.get_status()
                self._emit_state()
                return {"ok": False, "error": "missing_checksum", "message": snap["error_message"], "update": snap}

            if not is_trusted_release_download_url(asset_url) or not is_trusted_release_download_url(checksum_url):
                self._state["state"] = "error"
                self._state["error_message"] = "更新包或校验文件下载地址不在官方 GitHub Releases 路径下，已拒绝下载"
                snap = self.get_status()
                self._emit_state()
                return {"ok": False, "error": "untrusted_asset_url", "message": snap["error_message"], "update": snap}

            self._cancel_event = threading.Event()
            self._verified_zip_path = None
            self._verified_sha256 = ""
            self._state.update(
                {
                    "state": "downloading",
                    "bytes_downloaded": 0,
                    "total_bytes": expected_size,
                    "percent": 0,
                    "error_message": "",
                    "fallback_hint": "",
                    "mirror_used": norm_mirror,
                }
            )
            cancel_ev = self._cancel_event

            th = threading.Thread(
                target=self._download_and_verify_worker,
                args=(
                    latest_ver,
                    asset_name,
                    asset_url,
                    checksum_url,
                    expected_size,
                    expected_api_digest,
                    norm_mirror,
                    cancel_ev,
                ),
                name="sg-update-download",
                daemon=True,
            )
            self._download_thread = th

        self._emit_state()
        th.start()
        return {"ok": True, "update": self.get_status()}

    def wait_for_download(self, timeout_s: float = 10.0) -> None:
        """Join the active download worker thread (primarily for deterministic unit tests)."""
        th = self._download_thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout_s)

    def cancel_download(self) -> dict[str, Any]:
        with self._lock:
            self._cancel_event.set()
            if self._state["state"] in ("downloading", "verifying"):
                self._state["state"] = "cancelled"
                self._state["error_message"] = ""
        self._emit_state()
        return {"ok": True, "update": self.get_status()}

    def _fetch_checksum_text(self, checksum_url: str, mirror_prefix: str) -> str:
        """Fetch SHA256SUMS.txt direct from GitHub first; fallback to mirror only if direct fails."""
        try:
            sums_bytes = self._http_get(checksum_url, DOWNLOAD_TIMEOUT_S, self._headers())
            return sums_bytes.decode("utf-8", errors="replace")
        except Exception:
            if not mirror_prefix:
                raise
            mirrored = build_mirrored_url(checksum_url, mirror_prefix)
            sums_bytes = self._http_get(mirrored, DOWNLOAD_TIMEOUT_S, self._headers())
            return sums_bytes.decode("utf-8", errors="replace")

    def _download_and_verify_worker(
        self,
        latest_ver: str,
        asset_name: str,
        asset_url: str,
        checksum_url: str,
        expected_size: int,
        expected_api_digest: str,
        mirror_prefix: str,
        cancel_ev: threading.Event,
    ) -> None:
        safe_ver = _safe_version_dirname(latest_ver)
        ver_dir = (self.update_root / safe_ver).resolve()
        try:
            ver_dir.relative_to(self.update_root.resolve())
        except ValueError:
            self._fail_download("非法的版本目录路径", mirror_prefix=mirror_prefix)
            return

        ver_dir.mkdir(parents=True, exist_ok=True)
        safe_asset_name = Path(asset_name).name
        part_path = ver_dir / f"{safe_asset_name}.part"
        zip_path = ver_dir / safe_asset_name
        sums_path = ver_dir / CHECKSUM_ASSET_NAME

        dl_zip_url = build_mirrored_url(asset_url, mirror_prefix)

        try:
            # 1. Stream-download ZIP with live progress, 512 MiB cap, and cancellation support
            resp = self._http_stream(dl_zip_url, DOWNLOAD_TIMEOUT_S, self._headers())
            try:
                content_len = 0
                hdrs = getattr(resp, "headers", None)
                if hdrs is not None and hasattr(hdrs, "get"):
                    try:
                        content_len = int(hdrs.get("Content-Length") or 0)
                    except (TypeError, ValueError):
                        content_len = 0
                if content_len > MAX_DOWNLOAD_ZIP_BYTES:
                    raise ValueError("Update archive exceeds 512 MiB safety limit")
                total = content_len or expected_size
                downloaded = 0
                last_pct = -1

                with part_path.open("wb") as out_fh:
                    while True:
                        if cancel_ev.is_set():
                            out_fh.close()
                            part_path.unlink(missing_ok=True)
                            with self._lock:
                                self._state["state"] = "cancelled"
                                self._state["error_message"] = ""
                            self._emit_state()
                            return
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        downloaded += len(chunk)
                        if downloaded > MAX_DOWNLOAD_ZIP_BYTES:
                            out_fh.close()
                            part_path.unlink(missing_ok=True)
                            raise ValueError("Update archive exceeded 512 MiB safety limit during download")
                        out_fh.write(chunk)
                        pct = int(min(100, round((downloaded / total) * 100))) if total > 0 else 0
                        if pct != last_pct or downloaded == total:
                            last_pct = pct
                            with self._lock:
                                self._state["bytes_downloaded"] = downloaded
                                self._state["total_bytes"] = total or downloaded
                                self._state["percent"] = pct
                            self._emit_state()
            finally:
                close_fn = getattr(resp, "close", None)
                if callable(close_fn):
                    close_fn()

            if cancel_ev.is_set():
                part_path.unlink(missing_ok=True)
                with self._lock:
                    self._state["state"] = "cancelled"
                self._emit_state()
                return

            os.replace(str(part_path), str(zip_path))

            # 2. Mandatory SHA-256 verification (direct from GitHub first; cross-checked with API digest)
            with self._lock:
                if cancel_ev.is_set() or self._state["state"] == "cancelled":
                    zip_path.unlink(missing_ok=True)
                    self._state["state"] = "cancelled"
                    self._emit_state()
                    return
                self._state["state"] = "verifying"
                self._state["percent"] = 100
            self._emit_state()

            sums_text = self._fetch_checksum_text(checksum_url, mirror_prefix)

            if cancel_ev.is_set():
                zip_path.unlink(missing_ok=True)
                with self._lock:
                    self._state["state"] = "cancelled"
                    self._state["error_message"] = ""
                self._emit_state()
                return

            sums_path.write_text(sums_text, encoding="utf-8")

            expected_digest = parse_sha256sums(sums_text, safe_asset_name)
            if not expected_digest:
                zip_path.unlink(missing_ok=True)
                self._fail_download(
                    f"SHA256SUMS.txt 缺少或无法解析 {safe_asset_name} 的校验值，已删除文件并拒绝安装",
                    mirror_prefix=mirror_prefix,
                )
                return

            actual_digest = compute_sha256(zip_path)
            if not hmac.compare_digest(actual_digest, expected_digest):
                zip_path.unlink(missing_ok=True)
                self._fail_download(
                    "更新包 SHA-256 校验不匹配！为确保安全已删除损坏文件并拒绝安装",
                    mirror_prefix=mirror_prefix,
                )
                return

            if expected_api_digest and not hmac.compare_digest(actual_digest, expected_api_digest):
                zip_path.unlink(missing_ok=True)
                self._fail_download(
                    "更新包 SHA-256 与 GitHub Releases 元数据摘要不一致，已删除文件并拒绝安装",
                    mirror_prefix=mirror_prefix,
                )
                return

            # 3. Validate ZIP archive integrity & Zip Slip defense BEFORE marking ready
            try:
                validate_zip_entries(zip_path, ver_dir / "staging")
            except (zipfile.BadZipFile, ValueError) as exc:
                zip_path.unlink(missing_ok=True)
                self._fail_download(f"更新包安全校验失败：{exc}", mirror_prefix=mirror_prefix)
                return

            with self._lock:
                if cancel_ev.is_set() or self._state["state"] == "cancelled":
                    zip_path.unlink(missing_ok=True)
                    self._verified_zip_path = None
                    self._verified_sha256 = ""
                    self._state["state"] = "cancelled"
                    self._state["error_message"] = ""
                    self._emit_state()
                    return
                self._verified_zip_path = zip_path
                self._verified_sha256 = actual_digest
                self._state["state"] = "ready_to_install"
                self._state["percent"] = 100
                self._state["error_message"] = ""
            self._emit_state()
        except Exception as exc:
            part_path.unlink(missing_ok=True)
            zip_path.unlink(missing_ok=True)
            if cancel_ev.is_set():
                with self._lock:
                    self._state["state"] = "cancelled"
                    self._state["error_message"] = ""
                self._emit_state()
            else:
                self._fail_download(f"下载或校验更新失败：{exc}", mirror_prefix=mirror_prefix)
        finally:
            with self._lock:
                self._download_thread = None

    def _fail_download(self, message: str, *, mirror_prefix: str = "") -> None:
        hint = ""
        if mirror_prefix:
            hint = "提示：当前使用了镜像加速前缀，可清空镜像地址直连 GitHub 或点击「手动下载」。"
        with self._lock:
            self._verified_zip_path = None
            self._verified_sha256 = ""
            self._state["state"] = "error"
            self._state["error_message"] = message
            self._state["fallback_hint"] = hint
        self._emit_state()

    # ------------------------------------------------------------------
    # Step 3: Safe External Handoff Install
    # ------------------------------------------------------------------

    @staticmethod
    def _check_dir_writable(target_dir: Path) -> bool:
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            probe = target_dir / f".sg_update_probe_{os.getpid()}.tmp"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return True
        except OSError:
            return False

    def _revert_installing_to_ready(self) -> None:
        with self._lock:
            if self._state["state"] == "installing":
                self._state["state"] = "ready_to_install"
        self._emit_state()

    def apply_downloaded_update(
        self,
        *,
        is_runner_active: bool = False,
        on_request_exit: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Extract verified update, spawn detached PowerShell updater script, and request clean exit."""
        if is_runner_active:
            return {
                "ok": False,
                "error": "runner_active",
                "message": "挂机助手正在运行中，请先停止运行后再安装更新。",
            }

        if not self._is_frozen_fn():
            return {
                "ok": False,
                "error": "dev_source_mode",
                "message": "当前处于源码运行模式：请通过 `git pull` 更新源码，或点击「手动下载」获取 Windows 便携版 ZIP。",
            }

        # Atomically claim the `installing` state under lock so concurrent clicks cannot race
        with self._lock:
            cur_state = self._state["state"]
            if cur_state == "installing":
                return {
                    "ok": False,
                    "error": "already_installing",
                    "message": "更新程序已在启动中，请勿重复点击。",
                }
            zip_path = self._verified_zip_path
            expected_sha = self._verified_sha256
            if cur_state != "ready_to_install" or zip_path is None or not zip_path.is_file() or not expected_sha:
                return {
                    "ok": False,
                    "error": "not_ready",
                    "message": "尚未完成更新包下载与 SHA-256 校验，请先下载更新。",
                }
            self._state["state"] = "installing"
            self._state["error_message"] = ""
        self._emit_state()

        # Defense in depth: re-verify SHA-256 right before extraction
        if not hmac.compare_digest(compute_sha256(zip_path), expected_sha):
            zip_path.unlink(missing_ok=True)
            self._fail_download("安装前二次 SHA-256 校验失败，已删除文件并拒绝安装")
            return {
                "ok": False,
                "error": "checksum_mismatch",
                "message": "安装前二次 SHA-256 校验失败，已拒绝安装。",
            }

        target_dir = self._app_dir_fn().resolve()
        if not self._check_dir_writable(target_dir):
            self._revert_installing_to_ready()
            return {
                "ok": False,
                "error": "dir_not_writable",
                "message": f"应用目录无写入权限（{target_dir}）。请将软件移至非受保护目录，或以管理员身份重启后再更新。",
            }

        stage_root = zip_path.parent.resolve()
        staging_dir = stage_root / "staging"
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            validate_zip_entries(zip_path, staging_dir)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(staging_dir)
        except Exception as exc:
            shutil.rmtree(staging_dir, ignore_errors=True)
            self._revert_installing_to_ready()
            return {
                "ok": False,
                "error": "extract_failed",
                "message": f"解压更新包失败：{exc}",
            }

        nested_app_dir = staging_dir / APP_NAME
        source_dir = nested_app_dir if nested_app_dir.is_dir() else staging_dir
        if not (source_dir / f"{APP_NAME}.exe").is_file():
            shutil.rmtree(staging_dir, ignore_errors=True)
            self._revert_installing_to_ready()
            return {
                "ok": False,
                "error": "invalid_package_layout",
                "message": f"更新包内缺少 {APP_NAME}.exe，已中止安装以保护现有文件。",
            }

        script_path = self.update_root / "update_apply.ps1"
        script_content = build_apply_powershell_script(
            pid=os.getpid(),
            source_dir=source_dir,
            target_dir=target_dir,
            stage_root=stage_root,
        )

        cmd = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script_path),
        ]
        spawn_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }
        if sys.platform == "win32":
            spawn_kwargs["creationflags"] = _WIN_CREATE_NO_WINDOW | _WIN_CREATE_NEW_PROCESS_GROUP

        try:
            # UTF-8 with BOM ensures Windows PowerShell 5.1 reads the script cleanly
            script_path.write_text(script_content, encoding="utf-8-sig")
            if self._spawn_process_fn is not None:
                self._spawn_process_fn(cmd, **spawn_kwargs)
            else:
                subprocess.Popen(cmd, **spawn_kwargs)
        except Exception as exc:
            self._revert_installing_to_ready()
            return {
                "ok": False,
                "error": "spawn_failed",
                "message": f"启动外部更新脚本失败：{exc}",
            }

        if on_request_exit is not None:
            on_request_exit()

        return {
            "ok": True,
            "script_path": str(script_path),
            "target_dir": str(target_dir),
            "message": "已启动安全更新程序，软件即将关闭并自动重启到新版本。",
        }
