"""Headless black-box instant replay recorder with bounded ring buffer and strict UID redaction."""

from __future__ import annotations

import collections
import json
import math
import os
import re
import shutil
import stat
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from scarlet_gambit.feedback.collector import (
    UID_REDACT_BOX_1080P,
    _line_overlaps_uid_region,
    redact_fullscreen_uid,
    scrub_metadata,
    scrub_uid_text,
)
from scarlet_gambit.paths import app_root
from scarlet_gambit.runner.input_driver import InputSink, RecordedAction

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}

DEFAULT_WINDOW_SECONDS = 240.0
DEFAULT_MAX_FRAMES = 900
DEFAULT_MAX_DUMPS = 5
MAX_WINDOW_SECONDS = 3600.0
MAX_REPLAY_FRAMES = 3600
MAX_REPLAY_DUMPS = 50
DEFAULT_REPLAY_WIDTH = 960
DEFAULT_REPLAY_HEIGHT = 540
DEFAULT_REPLAY_FPS = 2.0


def _parse_bool_flag(raw: str | None) -> bool | None:
    if raw is None:
        return None
    norm = str(raw).strip().lower()
    if norm in _TRUTHY:
        return True
    if norm in _FALSY:
        return False
    return None


def _parse_positive_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


def _parse_positive_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    try:
        val = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


@dataclass
class ReplayConfig:
    """Configuration for the headless black-box replay ring buffer (defaults OFF)."""

    enabled: bool = False
    window_seconds: float = DEFAULT_WINDOW_SECONDS
    max_frames: int = DEFAULT_MAX_FRAMES
    max_dumps: int = DEFAULT_MAX_DUMPS
    always_dump: bool = False
    output_dir: Path = field(default_factory=lambda: app_root() / "tmp" / "replays")
    width: int = DEFAULT_REPLAY_WIDTH
    height: int = DEFAULT_REPLAY_HEIGHT
    fps: float = DEFAULT_REPLAY_FPS

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ReplayConfig":
        src = os.environ if env is None else env
        explicit_flag = _parse_bool_flag(src.get("SCARLET_GAMBIT_REPLAY"))
        sec_override = _parse_positive_float(src.get("SCARLET_GAMBIT_REPLAY_SEC"))
        always_flag = _parse_bool_flag(src.get("SCARLET_GAMBIT_REPLAY_ALWAYS"))
        max_dumps_override = _parse_positive_int(src.get("SCARLET_GAMBIT_REPLAY_MAX_DUMPS"))
        max_frames_override = _parse_positive_int(src.get("SCARLET_GAMBIT_REPLAY_MAX_FRAMES"))
        dir_raw = str(src.get("SCARLET_GAMBIT_REPLAY_DIR") or "").strip()

        if explicit_flag is False:
            enabled = False
        elif explicit_flag is True:
            enabled = True
        else:
            enabled = sec_override is not None

        window_seconds = (
            min(MAX_WINDOW_SECONDS, sec_override) if sec_override is not None else DEFAULT_WINDOW_SECONDS
        )
        max_dumps = min(MAX_REPLAY_DUMPS, max_dumps_override) if max_dumps_override is not None else DEFAULT_MAX_DUMPS
        max_frames = (
            min(MAX_REPLAY_FRAMES, max_frames_override) if max_frames_override is not None else DEFAULT_MAX_FRAMES
        )
        always_dump = bool(always_flag) if always_flag is not None else False
        output_dir = Path(dir_raw) if dir_raw else (app_root() / "tmp" / "replays")

        return cls(
            enabled=enabled,
            window_seconds=window_seconds,
            max_frames=max_frames,
            max_dumps=max_dumps,
            always_dump=always_dump,
            output_dir=output_dir,
        )


def resolve_cli_replay_config(
    replay_seconds: float | None = None,
    replay_dir: str | Path | None = None,
    replay_always: bool = False,
    *,
    env: Mapping[str, str] | None = None,
) -> ReplayConfig:
    """Build ReplayConfig from environment variables and apply explicit CLI overrides."""
    cfg = ReplayConfig.from_env(env)
    if replay_seconds is not None:
        try:
            sec_val = float(replay_seconds)
        except (TypeError, ValueError):
            sec_val = float("nan")
        if math.isfinite(sec_val):
            if sec_val > 0.0:
                cfg.enabled = True
                cfg.window_seconds = min(MAX_WINDOW_SECONDS, sec_val)
            else:
                cfg.enabled = False
    cfg.window_seconds = min(MAX_WINDOW_SECONDS, max(0.0, float(cfg.window_seconds)))
    cfg.max_frames = min(MAX_REPLAY_FRAMES, max(1, int(cfg.max_frames)))
    cfg.max_dumps = min(MAX_REPLAY_DUMPS, max(1, int(cfg.max_dumps)))
    if replay_dir is not None and str(replay_dir).strip():
        cfg.output_dir = Path(str(replay_dir).strip())
    if replay_always:
        cfg.always_dump = True
        if replay_seconds is None and not cfg.enabled:
            cfg.enabled = True
    return cfg


class RecordingInputSink:
    """Thin InputSink wrapper that captures succeeded click/drag actions per assistant tick."""

    def __init__(self, inner: InputSink):
        self._inner = inner
        self._lock = threading.RLock()
        self._tick_actions: list[RecordedAction] = []

    def begin_tick(self) -> None:
        with self._lock:
            self._tick_actions.clear()

    def consume_tick_actions(self) -> list[RecordedAction]:
        with self._lock:
            acts = list(self._tick_actions)
            self._tick_actions.clear()
            return acts

    def click(self, lx: float, ly: float, reason: str = "") -> None:
        self._inner.click(lx, ly, reason=reason)
        with self._lock:
            self._tick_actions.append(RecordedAction("click", (float(lx), float(ly)), reason))

    def drag(self, lx0: float, ly0: float, lx1: float, ly1: float, reason: str = "") -> None:
        self._inner.drag(lx0, ly0, lx1, ly1, reason=reason)
        with self._lock:
            self._tick_actions.append(
                RecordedAction("drag", (float(lx0), float(ly0), float(lx1), float(ly1)), reason)
            )

    def move_to(self, lx: float, ly: float, reason: str = "") -> None:
        move_fn = getattr(self._inner, "move_to", None)
        if callable(move_fn):
            move_fn(lx, ly, reason=reason)

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)

    def check_failsafe(self) -> None:
        self._inner.check_failsafe()

    def is_game_focused(self) -> bool:
        return bool(self._inner.is_game_focused())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


_UNSAFE_REASON_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MANAGED_DUMP_DIR_RE = re.compile(r"^\d{8}_\d{6}_")
_REPLAY_FORMAT = "SilverCityGambler.replay"
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_IO_REPARSE_TAG_SYMLINK = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)
_IO_REPARSE_TAG_MOUNT_POINT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)


def _is_reparse_link(info: Any) -> bool:
    """True for symlinks and NTFS mount points/junctions; False for cloud placeholders like OneDrive."""
    if stat.S_ISLNK(info.st_mode):
        return True
    if getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT:
        tag = getattr(info, "st_reparse_tag", None)
        if tag is None:
            return True
        return tag in (_IO_REPARSE_TAG_SYMLINK, _IO_REPARSE_TAG_MOUNT_POINT)
    return False


def _is_managed_dump(path: Path) -> bool:
    """Never prune unmarked, legacy, or symlink/junction directories in a user-selected replay root."""
    if not _MANAGED_DUMP_DIR_RE.match(path.name):
        return False
    try:
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or _is_reparse_link(info):
            return False
        summary_path = path / "summary.json"
        timeline = path / "timeline.jsonl"
        for child in (summary_path, timeline):
            cinfo = child.lstat()
            if not stat.S_ISREG(cinfo.st_mode) or _is_reparse_link(cinfo):
                return False
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(summary, dict)
        and summary.get("format") == _REPLAY_FORMAT
        and summary.get("schema_version") == 1
    )


def _json_dumps_safe(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        scrub_metadata(obj),
        ensure_ascii=False,
        indent=indent,
        default=lambda val: scrub_uid_text(str(val)),
    )


def _sanitize_reason(reason: str) -> str:
    cleaned = _UNSAFE_REASON_RE.sub("_", str(reason or "").strip().lower()).strip("_")
    return (cleaned[:48] or "event")


def _ascii_safe(text: str, max_len: int = 96) -> str:
    cleaned = "".join(ch if 32 <= ord(ch) < 127 else " " for ch in str(text or ""))
    collapsed = " ".join(cleaned.split())
    return collapsed[:max_len]


def _uid_box_for_size(width: int, height: int) -> tuple[int, int, int, int]:
    ux0, uy0, ux1, uy1 = UID_REDACT_BOX_1080P
    x0 = max(0, int(ux0 * width // 1920))
    y0 = max(0, int(uy0 * height // 1080))
    x1 = min(width, int(math.ceil(ux1 * width / 1920.0)))
    y1 = min(height, int(math.ceil(uy1 * height / 1080.0)))
    return x0, y0, x1, y1


def _zero_uid_region_inplace(bgr: np.ndarray) -> None:
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = _uid_box_for_size(w, h)
    bgr[y0:y1, x0:x1] = 0


def _encode_redacted_frame_jpeg(frame_rgb: np.ndarray, width: int, height: int) -> bytes | None:
    if frame_rgb is None or frame_rgb.size == 0:
        return None
    redacted_rgb = redact_fullscreen_uid(frame_rgb)
    resized_rgb = cv2.resize(redacted_rgb, (width, height), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR)
    _zero_uid_region_inplace(bgr)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return None
    return buf.tobytes()


def _render_tick_frame(
    tick: "_BufferedTick",
    idx: int,
    elapsed_s: float,
    width: int,
    height: int,
) -> np.ndarray:
    canvas: np.ndarray | None = None
    if tick.frame_jpeg:
        arr = np.frombuffer(tick.frame_jpeg, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if decoded is not None and decoded.shape[:2] == (height, width):
            canvas = decoded
    if canvas is None:
        canvas = np.full((height, width, 3), (20, 20, 24), dtype=np.uint8)

    # Top ASCII HUD header bar (never touches bottom-left UID region)
    cv2.rectangle(canvas, (0, 0), (width, 28), (16, 16, 20), -1)
    hud_label = _ascii_safe(
        f"#{idx:04d} +{elapsed_s:5.1f}s R{tick.round_num}/{tick.total_rounds} "
        f"{tick.screen_state} -> {tick.outcome or 'ok'}"
    )
    cv2.putText(
        canvas,
        hud_label,
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 235, 240),
        1,
        cv2.LINE_AA,
    )
    if not tick.frame_jpeg:
        cv2.putText(
            canvas,
            "NO FRAME",
            (max(10, width - 108), 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (150, 155, 170),
            1,
            cv2.LINE_AA,
        )

    sx = width / 1920.0
    sy = height / 1080.0
    for act in tick.actions:
        kind = str(act.get("kind") or "")
        coords = act.get("coords") or []
        reason_ascii = _ascii_safe(str(act.get("reason") or ""), max_len=36)
        if kind == "click" and len(coords) >= 2:
            cx = max(0, min(width - 1, int(round(float(coords[0]) * sx))))
            cy = max(0, min(height - 1, int(round(float(coords[1]) * sy))))
            cv2.circle(canvas, (cx, cy), 14, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 4, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.line(canvas, (max(0, cx - 20), cy), (min(width - 1, cx + 20), cy), (0, 0, 255), 2, cv2.LINE_AA)
            cv2.line(canvas, (cx, max(0, cy - 20)), (cx, min(height - 1, cy + 20)), (0, 0, 255), 2, cv2.LINE_AA)
            if reason_ascii:
                tx = min(max(8, cx + 18), max(8, width - 220))
                ty = max(42, min(height - 42, cy - 8))
                cv2.putText(canvas, reason_ascii, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 80, 255), 1, cv2.LINE_AA)
        elif kind == "drag" and len(coords) >= 4:
            x0 = max(0, min(width - 1, int(round(float(coords[0]) * sx))))
            y0 = max(0, min(height - 1, int(round(float(coords[1]) * sy))))
            x1 = max(0, min(width - 1, int(round(float(coords[2]) * sx))))
            y1 = max(0, min(height - 1, int(round(float(coords[3]) * sy))))
            cv2.arrowedLine(canvas, (x0, y0), (x1, y1), (255, 255, 0), 4, cv2.LINE_AA, tipLength=0.16)
            cv2.circle(canvas, (x0, y0), 6, (255, 255, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, (x1, y1), 5, (255, 255, 0), -1, cv2.LINE_AA)
            if reason_ascii:
                tx = min(max(8, max(x0, x1) + 12), max(8, width - 220))
                ty = max(42, min(height - 42, (y0 + y1) // 2))
                cv2.putText(canvas, reason_ascii, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 80), 1, cv2.LINE_AA)

    # Post-overlay safety pass: guarantee bottom-left UID region stays pure black
    _zero_uid_region_inplace(canvas)
    return canvas


def _summarize_ocr_scrubbed(ocr_lines: Sequence[dict[str, Any]] | None, max_chars: int = 320) -> str:
    if not ocr_lines:
        return ""
    parts: list[str] = []
    for ln in ocr_lines:
        if not isinstance(ln, dict):
            continue
        if _line_overlaps_uid_region(ln):
            continue
        txt = (ln.get("text") or "").strip()
        if txt:
            parts.append(scrub_uid_text(txt))
    joined = scrub_uid_text(" | ".join(parts))
    if len(joined) > max_chars:
        return joined[: max_chars - 1] + "…"
    return joined


def _serialize_actions(actions: Sequence[Any] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for act in actions or ():
        if isinstance(act, RecordedAction):
            out.append(
                {
                    "kind": str(act.kind),
                    "coords": [round(float(c), 2) for c in act.coords],
                    "reason": scrub_uid_text(str(act.reason or "")),
                }
            )
        elif isinstance(act, dict):
            coords = act.get("coords") or ()
            out.append(
                {
                    "kind": str(act.get("kind") or ""),
                    "coords": [round(float(c), 2) for c in coords],
                    "reason": scrub_uid_text(str(act.get("reason") or "")),
                }
            )
    return out


@dataclass
class _BufferedTick:
    monotonic_s: float
    ts_utc: str
    screen_state: str
    outcome: str
    round_num: int
    total_rounds: int
    opponent_id: str
    difficulty: str
    locale: str
    score_current: int | None
    score_target: int | None
    plays_left: int | None
    discards_left: int | None
    clues: int | None
    ocr_summary: str
    actions: list[dict[str, Any]]
    decision: dict[str, Any] | None
    extra: dict[str, Any]
    frame_jpeg: bytes | None = None


class ReplayRecorder:
    """Bounded in-memory black-box ring buffer that dumps redacted replays on demand."""

    def __init__(
        self,
        config: ReplayConfig | None = None,
        *,
        clock: Callable[[], float] | None = None,
        video_writer_factory: Callable[[Path, float, tuple[int, int]], Any] | None = None,
    ):
        self.config: ReplayConfig = config or ReplayConfig()
        self._clock: Callable[[], float] = clock or time.monotonic
        self._video_writer_factory = video_writer_factory
        self._lock = threading.RLock()
        self._ticks: collections.deque[_BufferedTick] = collections.deque()

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def __len__(self) -> int:
        with self._lock:
            return len(self._ticks)

    def _evict_locked(self, now_s: float) -> None:
        cutoff = now_s - max(0.0, float(self.config.window_seconds))
        while self._ticks and self._ticks[0].monotonic_s < cutoff:
            self._ticks.popleft()
        max_frames = max(1, int(self.config.max_frames))
        while len(self._ticks) > max_frames:
            self._ticks.popleft()

    def record_tick(
        self,
        *,
        frame_rgb: np.ndarray | None = None,
        ocr_lines: Sequence[dict[str, Any]] | None = None,
        screen_state: str = "unknown",
        outcome: str = "",
        round_num: int = 0,
        total_rounds: int = 0,
        opponent_id: str = "",
        difficulty: str = "",
        locale: str = "",
        score_current: int | None = None,
        score_target: int | None = None,
        plays_left: int | None = None,
        discards_left: int | None = None,
        clues: int | None = None,
        actions: Sequence[Any] | None = None,
        decision: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled:
            return
        try:
            now_s = float(self._clock())
            ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            frame_jpeg = (
                _encode_redacted_frame_jpeg(frame_rgb, int(self.config.width), int(self.config.height))
                if frame_rgb is not None
                else None
            )
            tick = _BufferedTick(
                monotonic_s=now_s,
                ts_utc=ts_utc,
                screen_state=str(screen_state or "unknown"),
                outcome=str(outcome or ""),
                round_num=int(round_num or 0),
                total_rounds=int(total_rounds or 0),
                opponent_id=str(opponent_id or ""),
                difficulty=str(difficulty or ""),
                locale=str(locale or ""),
                score_current=score_current,
                score_target=score_target,
                plays_left=plays_left,
                discards_left=discards_left,
                clues=clues,
                ocr_summary=_summarize_ocr_scrubbed(ocr_lines),
                actions=_serialize_actions(actions),
                decision=scrub_metadata(dict(decision)) if isinstance(decision, dict) else None,
                extra=scrub_metadata(dict(extra)) if isinstance(extra, dict) else {},
                frame_jpeg=frame_jpeg,
            )
            with self._lock:
                self._ticks.append(tick)
                self._evict_locked(now_s)
        except Exception:
            return

    def _allocate_dump_dir(self, reason_slug: str) -> Path:
        base_dir = Path(self.config.output_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = f"{stamp}_{reason_slug}"
        suffix_re = re.compile(rf"^{re.escape(prefix)}_(\d{{2,}})$")
        max_suffix = -1
        has_base = False
        for entry in base_dir.iterdir():
            name = entry.name
            if name == prefix:
                has_base = True
                max_suffix = max(max_suffix, 0)
            else:
                m = suffix_re.match(name)
                if m:
                    max_suffix = max(max_suffix, int(m.group(1)))

        if not has_base and max_suffix < 0:
            candidate = base_dir / prefix
            try:
                candidate.mkdir(parents=False, exist_ok=False)
                return candidate
            except FileExistsError:
                max_suffix = 0
        start = max(1, max_suffix + 1)
        for suffix in range(start, start + 100):
            alt = base_dir / f"{prefix}_{suffix:02d}"
            try:
                alt.mkdir(parents=False, exist_ok=False)
                return alt
            except FileExistsError:
                continue
        raise OSError("Unable to allocate unique replay dump directory")

    def _open_video_writer(self, mp4_path: Path, fps: float, size: tuple[int, int]) -> Any:
        if self._video_writer_factory is not None:
            return self._video_writer_factory(mp4_path, fps, size)
        for fourcc_name in ("mp4v", "avc1"):
            writer = cv2.VideoWriter(
                str(mp4_path),
                cv2.VideoWriter_fourcc(*fourcc_name),
                fps,
                size,
            )
            if writer is not None and writer.isOpened():
                return writer
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
        return None

    def _write_video_or_fallback(
        self,
        dump_dir: Path,
        ticks: list[_BufferedTick],
        t0: float,
        reason_slug: str,
    ) -> tuple[str | None, str | None, str | None]:
        if not ticks:
            return None, None, None
        width = int(self.config.width)
        height = int(self.config.height)
        fps = max(0.5, float(self.config.fps))

        mp4_path = dump_dir / "replay.mp4"
        writer = None
        mp4_ok = False
        try:
            writer = self._open_video_writer(mp4_path, fps, (width, height))
            if writer is not None and writer.isOpened():
                for idx, tk in enumerate(ticks):
                    frame = _render_tick_frame(tk, idx, max(0.0, tk.monotonic_s - t0), width, height)
                    writer.write(frame)
                writer.release()
                writer = None
                mp4_ok = mp4_path.is_file() and mp4_path.stat().st_size > 0
        except Exception:
            mp4_ok = False
        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass

        if mp4_ok:
            return "replay.mp4", None, None

        try:
            mp4_path.unlink(missing_ok=True)
        except OSError:
            pass

        frames_dir = dump_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        manifest_frames: list[dict[str, Any]] = []
        for idx, tk in enumerate(ticks):
            frame = _render_tick_frame(tk, idx, max(0.0, tk.monotonic_s - t0), width, height)
            fname = f"frame_{idx:04d}.jpg"
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok:
                (frames_dir / fname).write_bytes(buf.tobytes())
            manifest_frames.append(
                {
                    "index": idx,
                    "file": f"frames/{fname}",
                    "monotonic_s": round(tk.monotonic_s, 4),
                    "screen_state": tk.screen_state,
                    "outcome": tk.outcome,
                }
            )
        manifest = {
            "schema_version": 1,
            "reason": reason_slug,
            "frame_count": len(ticks),
            "resolution": [width, height],
            "frames": manifest_frames,
        }
        (dump_dir / "manifest.json").write_text(
            _json_dumps_safe(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        return None, "frames", "manifest.json"

    def _prune_old_dumps(self, *, keep_dir: Path | None = None) -> None:
        base_dir = Path(self.config.output_dir)
        max_dumps = max(1, int(self.config.max_dumps))
        try:
            candidates = [p for p in base_dir.iterdir() if _is_managed_dump(p)]
        except OSError:
            return
        candidates.sort(key=lambda p: p.name)
        excess = len(candidates) - max_dumps
        if excess <= 0:
            return
        removable = [p for p in candidates if keep_dir is None or p != keep_dir]
        for oldest in removable[:excess]:
            if _is_managed_dump(oldest):
                shutil.rmtree(oldest, ignore_errors=True)

    def dump(self, reason: str, *, meta: dict[str, Any] | None = None) -> Path | None:
        if not self.enabled:
            return None
        dump_dir: Path | None = None
        try:
            with self._lock:
                ticks = list(self._ticks)
            reason_slug = _sanitize_reason(reason)
            dump_dir = self._allocate_dump_dir(reason_slug)
            t0 = ticks[0].monotonic_s if ticks else 0.0
            timeline_rows: list[str] = []
            for idx, tk in enumerate(ticks):
                row = {
                    "index": idx,
                    "ts_utc": tk.ts_utc,
                    "monotonic_s": round(tk.monotonic_s, 4),
                    "elapsed_s": round(max(0.0, tk.monotonic_s - t0), 4),
                    "screen_state": tk.screen_state,
                    "outcome": tk.outcome,
                    "round_num": tk.round_num,
                    "total_rounds": tk.total_rounds,
                    "opponent_id": tk.opponent_id,
                    "difficulty": tk.difficulty,
                    "locale": tk.locale,
                    "score_current": tk.score_current,
                    "score_target": tk.score_target,
                    "plays_left": tk.plays_left,
                    "discards_left": tk.discards_left,
                    "clues": tk.clues,
                    "has_frame": tk.frame_jpeg is not None,
                    "ocr_summary": tk.ocr_summary,
                    "actions": tk.actions,
                    "decision": tk.decision,
                    "extra": tk.extra,
                }
                timeline_rows.append(_json_dumps_safe(row))
            (dump_dir / "timeline.jsonl").write_text(
                ("\n".join(timeline_rows) + "\n") if timeline_rows else "",
                encoding="utf-8",
            )
            video_path, fallback_frames_dir, manifest_path = self._write_video_or_fallback(
                dump_dir,
                ticks,
                t0,
                reason_slug,
            )
            duration_s = round(max(0.0, ticks[-1].monotonic_s - ticks[0].monotonic_s), 3) if len(ticks) >= 2 else 0.0
            summary = {
                "format": _REPLAY_FORMAT,
                "schema_version": 1,
                "reason": reason_slug,
                "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "frame_count": len(ticks),
                "duration_s": duration_s,
                "fps": float(self.config.fps),
                "resolution": [int(self.config.width), int(self.config.height)],
                "video_path": video_path,
                "fallback_frames_dir": fallback_frames_dir,
                "timeline_path": "timeline.jsonl",
                "manifest_path": manifest_path,
                "uid_redacted": True,
                "meta": dict(meta or {}),
            }
            (dump_dir / "summary.json").write_text(
                _json_dumps_safe(summary, indent=2) + "\n",
                encoding="utf-8",
            )
            self._prune_old_dumps(keep_dir=dump_dir)
            return dump_dir
        except Exception:
            if dump_dir is not None:
                shutil.rmtree(dump_dir, ignore_errors=True)
            return None
