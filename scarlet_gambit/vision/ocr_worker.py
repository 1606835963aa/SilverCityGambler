"""Persistent WinRT OCR worker client with automatic restart and clean temp-file cleanup."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import tempfile
import threading
import time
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

    def __init__(self, default_lang: str = "zh-Hans-CN", temp_dir: Path | None = None,
                 *, stop_event: threading.Event | None = None, timeout_s: float = 15.0):
        self._stop_event = stop_event
        self._timeout_s = timeout_s
        self._responses: queue.Queue[str]
        self.default_lang = default_lang
        self._proc: subprocess.Popen[str] | None = None
        self._owns_temp_dir = temp_dir is None
        self._temp_dir = temp_dir or Path(tempfile.mkdtemp(prefix="scarlet_gambit_ocr_"))
        self._temp_dir.mkdir(parents=True, exist_ok=True)
        self._shot_counter = 0

    def _read_response(self) -> str:
        deadline = time.monotonic() + self._timeout_s
        while True:
            if self._stop_event is not None and self._stop_event.is_set():
                self._terminate()
                raise InterruptedError("OCR cancelled")
            left = deadline - time.monotonic()
            if left <= 0:
                self._terminate()
                raise TimeoutError("WinRT OCR worker timed out")
            try:
                return self._responses.get(timeout=min(left, 0.1))
            except queue.Empty:
                continue

    def _terminate(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=2)
        if proc.stdin:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._terminate()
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
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert self._proc.stdout is not None
        stream = self._proc.stdout
        responses = self._responses = queue.Queue()

        def read_lines() -> None:
            try:
                with stream:
                    for line in stream:
                        responses.put(line)
            finally:
                responses.put("")

        threading.Thread(target=read_lines, name="sg-ocr-reader", daemon=True).start()
        if '"ready":true' not in self._read_response():
            self._terminate()
            raise RuntimeError("OCR worker failed to initialize")

    def recognize_file(self, image_path: Path | str, lang: str | None = None) -> OcrResult:
        self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req = json.dumps({"path": str(Path(image_path).resolve()), "lang": lang or self.default_lang}, ensure_ascii=False)
        try:
            self._proc.stdin.write(req + "\n")
            self._proc.stdin.flush()
        except OSError:
            # Restart once on broken pipe
            self._terminate()
            self.start()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(req + "\n")
            self._proc.stdin.flush()
        resp_raw = self._read_response()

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
        self._terminate()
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
