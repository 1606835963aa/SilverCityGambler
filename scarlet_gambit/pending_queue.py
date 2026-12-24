"""Shared JSONL storage for live capture, GUI review and the card ingestion tool."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator


_thread_lock = threading.Lock()


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    # Lock a stable sibling because a status update replaces the queue file itself.
    path.parent.mkdir(parents=True, exist_ok=True)
    with _thread_lock, path.with_name(path.name + ".lock").open("a+b") as lock:
        locked = False
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                locked = True
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX)
                locked = True
            yield
        finally:
            if locked:
                try:
                    if os.name == "nt":
                        import msvcrt

                        lock.seek(0)
                        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(lock, fcntl.LOCK_UN)
                except OSError:
                    pass


def _decode(line: bytes) -> dict[str, Any] | None:
    if line.startswith(b"\xef\xbb\xbf"):
        line = line[3:]
    try:
        item = json.loads(line)
    except ValueError:
        return None
    return item if isinstance(item, dict) else None


def _encode(record: dict[str, Any]) -> bytes:
    return (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")


def _read_unlocked(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("rb") as src:
            return [item for line in src if (item := _decode(line)) is not None]
    except OSError:
        return []


def read_queue(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        with _locked(path):
            try:
                with path.open("rb") as src:
                    return [item for line in src if (item := _decode(line)) is not None]
            except FileNotFoundError:
                return []
    except OSError:
        return _read_unlocked(path)


def append_record(
    path: Path, record: dict[str, Any], *, skip_if: Callable[[dict[str, Any]], bool] | None = None,
) -> bool:
    """Check for captures added by other writers under the same lock as the append."""
    data = _encode(record)
    with _locked(path), path.open("a+b") as dst:
        if skip_if is not None:
            dst.seek(0)
            if any(skip_if(item) for line in dst if (item := _decode(line)) is not None):
                return False
        dst.seek(0, os.SEEK_END)
        if dst.tell():
            dst.seek(-1, os.SEEK_END)
            if dst.read(1) != b"\n":
                data = b"\n" + data
            dst.seek(0, os.SEEK_END)
        dst.write(data)
        return True


def update_queue_status(path: Path, ids: set[str], status: str) -> bool:
    """Apply just the requested transitions to the latest queue, retaining all other bytes."""
    if not ids or not path.exists():
        return False
    with _locked(path):
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return False
        lines = raw.splitlines(keepends=True)
        changed = False
        for index, line in enumerate(lines):
            item = _decode(line)
            if item is None or not isinstance(item.get("id"), str) or item["id"] not in ids:
                continue
            # A concurrent successful ingest takes precedence over an old dismiss request.
            if status == "dismissed" and item.get("status", item.get("状态")) in ("ingested", "已入库"):
                continue
            item["status"] = status
            lines[index] = _encode(item)
            changed = True
        if not changed:
            return False

        temp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False)
        try:
            with temp:
                temp.writelines(lines)
            max_attempts = 6 if os.name == "nt" else 1
            for attempt in range(max_attempts):
                try:
                    os.replace(temp.name, path)
                    break
                except OSError as exc:
                    transient = isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32)
                    if not transient or attempt + 1 >= max_attempts:
                        raise
                    time.sleep(0.01 * (attempt + 1))
        finally:
            try:
                Path(temp.name).unlink(missing_ok=True)
            except OSError:
                pass
        return True
