"""Shared JSONL storage for live capture, GUI review and the card ingestion tool."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


_thread_lock = threading.Lock()


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    # Lock a stable sibling because a status update replaces the queue file itself.
    path.parent.mkdir(parents=True, exist_ok=True)
    with _thread_lock, path.with_name(path.name + ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        # Closing the file releases the OS lock, including on exceptions.
        yield


def _decode(line: bytes) -> dict[str, Any] | None:
    try:
        item = json.loads(line)
    except ValueError:
        return None
    return item if isinstance(item, dict) else None


def _encode(record: dict[str, Any]) -> bytes:
    return (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")


def read_queue(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with _locked(path), path.open("rb") as src:
        return [item for line in src if (item := _decode(line)) is not None]


def append_record(path: Path, record: dict[str, Any]) -> None:
    data = _encode(record)
    with _locked(path), path.open("a+b") as dst:
        if dst.tell():
            dst.seek(-1, os.SEEK_END)
            if dst.read(1) != b"\n":
                data = b"\n" + data
        dst.write(data)


def update_queue_status(path: Path, ids: set[str], status: str) -> bool:
    """Apply just the requested transitions to the latest queue, retaining all other bytes."""
    if not ids or not path.exists():
        return False
    with _locked(path):
        lines = path.read_bytes().splitlines(keepends=True)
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
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)
        return True
