"""Persistent WinRT OCR worker client with automatic restart and clean temp-file cleanup."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scarlet_gambit.paths import resource_path

PS1_PATH = resource_path("scarlet_gambit", "vision", "ocr_worker.ps1")


@dataclass(frozen=True)
class OcrWord:
    text: str
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class OcrLine:
    text: str
    words: tuple[OcrWord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "words": [{"text": w.text, "x": w.x, "y": w.y, "w": w.w, "h": w.h} for w in self.words],
        }


@dataclass(frozen=True)
class OcrResult:
    language: str
    width: int
    height: int
    ocr_ms: int
    lines: list[dict[str, Any]]


class PersistentWinRTOcr:
    """Maintains a single warm PowerShell WinRT OCR process (~50-90ms/frame vs ~800ms cold start)."""

    def __init__(self, default_lang: str = "zh-Hans-CN", temp_dir: Path | None = None):
        self.default_lang = default_lang
        self._proc: subprocess.Popen[str] | None = None
        self._owns_temp_dir = temp_dir is None
        self._temp_dir = temp_dir or Path(tempfile.mkdtemp(prefix="scarlet_gambit_ocr_"))
        self._temp_dir.mkdir(parents=True, exist_ok=True)
        self._shot_counter = 0

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(PS1_PATH),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert self._proc.stdout is not None
        ready = self._proc.stdout.readline()
        if not ready or '"ready":true' not in ready:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            self.close()
            raise RuntimeError(f"OCR worker failed to initialize: {stderr.strip()}")

    def recognize_file(self, image_path: Path | str, lang: str | None = None) -> OcrResult:
        self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req = json.dumps({"path": str(Path(image_path).resolve()), "lang": lang or self.default_lang}, ensure_ascii=False)
        try:
            self._proc.stdin.write(req + "\n")
            self._proc.stdin.flush()
            resp_raw = self._proc.stdout.readline()
        except OSError:
            # Restart once on broken pipe
            self.close()
            self.start()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(req + "\n")
            self._proc.stdin.flush()
            resp_raw = self._proc.stdout.readline()

        if not resp_raw:
            raise RuntimeError("OCR worker returned empty response")
        data = json.loads(resp_raw)
        if not data.get("ok"):
            raise RuntimeError(f"WinRT OCR error: {data.get('error')}")
        return OcrResult(
            language=str(data.get("language", self.default_lang)),
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
            ocr_ms=int(data.get("ocr_ms", 0)),
            lines=list(data.get("lines", [])),
        )

    def recognize_rgb(self, rgb: np.ndarray, lang: str | None = None) -> OcrResult:
        """Write frame to controlled temp file, OCR it via warm worker, and delete temp file immediately."""
        self._shot_counter += 1
        tmp_png = self._temp_dir / f"frame_{os.getpid()}_{self._shot_counter}.png"
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("Failed to encode frame to PNG for OCR")
        tmp_png.write_bytes(buf.tobytes())
        try:
            return self.recognize_file(tmp_png, lang=lang)
        finally:
            try:
                tmp_png.unlink(missing_ok=True)
            except OSError:
                pass

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin:
                    self._proc.stdin.write('{"cmd":"quit"}\n')
                    self._proc.stdin.flush()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            finally:
                self._proc = None
        if self._owns_temp_dir and self._temp_dir.exists():
            for child in self._temp_dir.glob("*"):
                try:
                    child.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                self._temp_dir.rmdir()
            except OSError:
                pass

    def __enter__(self) -> "PersistentWinRTOcr":
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
