#!/usr/bin/env python3
"""Repository privacy, binary bloat, and data-contract hygiene gate.

Scans tracked working-tree files (and optionally full Git history) to prevent
accidental leaks of personal game UIDs, Windows hostnames/user paths, local
drive paths, or unredacted full-resolution game screenshots before publishing.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent

# Structural regexes (intentionally contain zero personal literals)
PRIVACY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "GAME_UID_TAG",
        re.compile(r"UID\s*[:：]\s*(?!0{6,12}\b|1234567890\b|<uid>)\d{6,12}", re.IGNORECASE),
    ),
    (
        "GAME_UID_10DIGIT",
        re.compile(r"(?<!\d)100\d{7}(?!\d)"),
    ),
    (
        "WINDOWS_HOSTNAME",
        re.compile(r"\b(?:DESKTOP|LAPTOP|WIN)-(?=[A-Z0-9]*\d)[A-Z0-9]{5,}\b", re.IGNORECASE),
    ),
    (
        "WINDOWS_USER_HOME",
        re.compile(
            r"[A-Za-z]:[\\/]+Users[\\/]+(?!<user>|example|username|your_user|user\b)[A-Za-z0-9._-]+",
            re.IGNORECASE,
        ),
    ),
    (
        "LOCAL_ABS_DRIVE_PATH",
        re.compile(
            r"(?<![A-Za-z0-9_])[D-Z]:[\\/]+(?:[A-Za-z0-9_\u4e00-\u9fff.-]+[\\/]?){1,}",
        ),
    ),
]

BINARY_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}
MAX_TRACKED_IMAGE_BYTES = 100 * 1024  # 100 KiB
MAX_TRACKED_BLOB_BYTES = 2 * 1024 * 1024  # 2 MiB

TEXT_SCAN_SKIP_EXTS = {
    ".npz",
    ".npy",
    ".pyc",
    ".pyo",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
    ".zip",
    ".gz",
    ".ico",
    ".exe",
    ".dll",
}


def _git_lines(args: list[str], cwd: Path = REPO_ROOT) -> list[str]:
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [line for line in proc.stdout.splitlines() if line.strip()]


def _iter_working_files(repo_root: Path, tracked_only: bool) -> Iterable[Path]:
    if tracked_only:
        rel_paths = _git_lines(["ls-files"], cwd=repo_root)
        # Also include newly created untracked non-ignored files so pre-commit checks catch them
        untracked = _git_lines(["ls-files", "--others", "--exclude-standard"], cwd=repo_root)
        seen: set[str] = set()
        for rel in rel_paths + untracked:
            if rel in seen:
                continue
            seen.add(rel)
            p = repo_root / rel
            if p.is_file():
                yield p
        return

    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__", "tmp", ".venv", "venv"}]
        for fn in filenames:
            yield Path(dirpath) / fn


def scan_text_content(
    content: str,
    label: str,
    extra_patterns: list[tuple[str, re.Pattern[str]]],
) -> list[str]:
    issues: list[str] = []
    all_patterns = PRIVACY_PATTERNS + extra_patterns
    for lineno, line in enumerate(content.splitlines(), start=1):
        for rule_name, rx in all_patterns:
            m = rx.search(line)
            if m:
                snippet = m.group(0)
                if len(snippet) > 48:
                    snippet = snippet[:45] + "..."
                issues.append(f"[PRIVACY:{rule_name}] {label}:{lineno} matched `{snippet}`")
    return issues


def check_working_tree(
    repo_root: Path = REPO_ROOT,
    tracked_only: bool = True,
    extra_patterns: list[tuple[str, re.Pattern[str]]] | None = None,
) -> list[str]:
    issues: list[str] = []
    extra = extra_patterns or []
    for path in _iter_working_files(repo_root, tracked_only=tracked_only):
        rel = path.relative_to(repo_root).as_posix()
        ext = path.suffix.lower()
        size = path.stat().st_size

        if ext in BINARY_IMAGE_EXTS:
            # Allow a dedicated project brand logo up to 512 KiB while keeping all other images strictly <= 100 KiB
            limit = 512 * 1024 if rel.startswith("assets/logo.") else MAX_TRACKED_IMAGE_BYTES
            if size > limit or "截图" in rel or "screenshot" in rel.lower():
                issues.append(
                    f"[BINARY:IMAGE] {rel} ({size / 1024:.1f} KiB) should not be tracked in the public repo"
                )
            continue

        if size > MAX_TRACKED_BLOB_BYTES:
            issues.append(f"[BINARY:LARGE] {rel} ({size / (1024 * 1024):.2f} MiB) exceeds 2 MiB limit")

        if ext in TEXT_SCAN_SKIP_EXTS:
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            issues.append(f"[IO] Could not read {rel}: {exc}")
            continue
        issues.extend(scan_text_content(text, rel, extra))
    return issues


def check_git_history(
    repo_root: Path = REPO_ROOT,
    extra_patterns: list[tuple[str, re.Pattern[str]]] | None = None,
) -> list[str]:
    """Scan all reachable git commits & objects for oversized images or privacy leaks."""
    issues: list[str] = []
    extra = extra_patterns or []

    # 1. Check all publishable historical objects (branches, tags, HEAD; skip local IDE shadow refs)
    rev_lines = _git_lines(["rev-list", "--objects", "--branches", "--tags", "HEAD"], cwd=repo_root)
    oid_to_path: dict[str, str] = {}
    for line in rev_lines:
        parts = line.split(" ", 1)
        if len(parts) == 2:
            oid_to_path[parts[0]] = parts[1]

    if oid_to_path:
        proc = subprocess.run(
            ["git", "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
            input="\n".join(oid_to_path.keys()) + "\n",
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) != 3:
                continue
            oid, otype, osize_s = parts
            if otype != "blob":
                continue
            osize = int(osize_s)
            path_str = oid_to_path.get(oid, oid)
            ext = Path(path_str).suffix.lower()
            limit = 512 * 1024 if path_str.startswith("assets/logo.") else MAX_TRACKED_IMAGE_BYTES
            if ext in BINARY_IMAGE_EXTS and (osize > limit or "截图" in path_str):
                issues.append(
                    f"[HISTORY:IMAGE] {path_str} ({osize / 1024:.1f} KiB, blob {oid[:8]}) exists in Git history"
                )
            elif osize > MAX_TRACKED_BLOB_BYTES:
                issues.append(
                    f"[HISTORY:LARGE] {path_str} ({osize / (1024 * 1024):.2f} MiB, blob {oid[:8]}) exists in Git history"
                )
            elif ext not in TEXT_SCAN_SKIP_EXTS and osize <= MAX_TRACKED_BLOB_BYTES:
                blob_proc = subprocess.run(
                    ["git", "cat-file", "-p", oid],
                    cwd=str(repo_root),
                    capture_output=True,
                    check=False,
                )
                if blob_proc.returncode == 0:
                    text = blob_proc.stdout.decode("utf-8", errors="ignore")
                    hits = scan_text_content(text, f"git:{oid[:8]}:{path_str}", extra)
                    if hits:
                        issues.extend(hits[:3])
                        if len(hits) > 3:
                            issues.append(
                                f"[HISTORY:MORE] git:{oid[:8]}:{path_str} had {len(hits) - 3} more privacy matches"
                            )
    return issues


def check_data_contracts(repo_root: Path = REPO_ROOT) -> list[str]:
    """Validate V2 card database schema and locale parity when present."""
    issues: list[str] = []
    cards_path = repo_root / "data" / "cards.json"
    if cards_path.exists():
        try:
            payload = json.loads(cards_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return [f"[SCHEMA] Invalid JSON in data/cards.json: {exc}"]

        if payload.get("schema_version") != 2:
            issues.append(f"[SCHEMA] data/cards.json expected schema_version=2, got {payload.get('schema_version')}")
        cards = payload.get("cards", [])
        if not isinstance(cards, list) or not cards:
            issues.append("[SCHEMA] data/cards.json `cards` must be a non-empty list")
        else:
            valid_cats = {"informant", "lager", "seal", "other"}
            valid_rarities = {"common", "uncommon", "rare", "epic", "supreme", "legendary", "none"}
            seen_ids: set[str] = set()
            for idx, card in enumerate(cards):
                cid = card.get("id")
                if not cid or not isinstance(cid, str):
                    issues.append(f"[SCHEMA] cards[{idx}] missing string id")
                elif cid in seen_ids:
                    issues.append(f"[SCHEMA] duplicate card id: {cid}")
                else:
                    seen_ids.add(cid)

                if card.get("category") not in valid_cats:
                    issues.append(f"[SCHEMA] {cid}: invalid category {card.get('category')!r}")
                if card.get("rarity") not in valid_rarities:
                    issues.append(f"[SCHEMA] {cid}: invalid rarity {card.get('rarity')!r}")
                name = card.get("name")
                if not isinstance(name, dict) or (not name.get("en") and not name.get("zh")):
                    issues.append(f"[SCHEMA] {cid}: name must contain at least en or zh")
                confirmed = card.get("confirmed")
                if not isinstance(confirmed, dict) or "en" not in confirmed or "zh" not in confirmed:
                    issues.append(f"[SCHEMA] {cid}: missing confirmed.{{en,zh}} flags")

    locales_dir = repo_root / "locales"
    zh_path = locales_dir / "zh_CN.json"
    en_path = locales_dir / "en_US.json"
    if zh_path.exists() and en_path.exists():
        zh = json.loads(zh_path.read_text(encoding="utf-8"))
        en = json.loads(en_path.read_text(encoding="utf-8"))

        def flatten_keys(obj: dict, prefix: str = "") -> set[str]:
            out: set[str] = set()
            for k, v in obj.items():
                key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    out |= flatten_keys(v, key)
                else:
                    out.add(key)
            return out

        zh_keys = flatten_keys(zh)
        en_keys = flatten_keys(en)
        missing_en = sorted(zh_keys - en_keys)
        missing_zh = sorted(en_keys - zh_keys)
        if missing_en:
            issues.append(f"[LOCALE] en_US.json missing keys: {missing_en}")
        if missing_zh:
            issues.append(f"[LOCALE] zh_CN.json missing keys: {missing_zh}")

    return issues


def _load_extra_patterns() -> list[tuple[str, re.Pattern[str]]]:
    raw = os.environ.get("HYGIENE_EXTRA_PATTERNS", "").strip()
    if not raw:
        return []
    out: list[tuple[str, re.Pattern[str]]] = []
    for idx, token in enumerate(raw.split("|")):
        token = token.strip()
        if token:
            out.append((f"EXTRA_{idx}", re.compile(re.escape(token), re.IGNORECASE)))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check repo privacy, binary hygiene, and data contracts.")
    parser.add_argument("--check-history", action="store_true", help="Also scan entire Git commit history.")
    parser.add_argument("--all-files", action="store_true", help="Scan ignored files too (excluding .git/tmp).")
    parser.add_argument("--max-print", type=int, default=60, help="Maximum issues to print.")
    args = parser.parse_args(argv)

    extra = _load_extra_patterns()
    issues: list[str] = []
    issues.extend(check_working_tree(REPO_ROOT, tracked_only=not args.all_files, extra_patterns=extra))
    issues.extend(check_data_contracts(REPO_ROOT))
    if args.check_history:
        issues.extend(check_git_history(REPO_ROOT, extra_patterns=extra))

    if issues:
        print(f"HYGIENE CHECK FAILED: {len(issues)} issue(s) found.")
        for line in issues[: args.max_print]:
            print("  -", line)
        if len(issues) > args.max_print:
            print(f"  ... and {len(issues) - args.max_print} more.")
        return 1

    print("HYGIENE CHECK PASSED: zero privacy leaks, zero oversized tracked images, schemas valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
