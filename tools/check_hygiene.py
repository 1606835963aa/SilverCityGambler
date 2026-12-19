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


def _check_card_icons_contract(
    repo_root: Path,
    cards_by_id: dict[str, str] | None,
    cards_exists: bool,
) -> list[str]:
    """Validate 1-to-1 sync between data/card_icons/*.png, card_icons_index.json, card_icons.npz, and cards.json."""
    icons_dir = repo_root / "data" / "card_icons"
    index_path = repo_root / "data" / "templates" / "card_icons_index.json"
    npz_path = repo_root / "data" / "templates" / "card_icons.npz"

    if not (icons_dir.exists() or index_path.exists() or npz_path.exists()):
        return []

    issues: list[str] = []
    if not icons_dir.is_dir():
        issues.append("[SCHEMA] data/card_icons directory is missing")
    if not index_path.is_file():
        issues.append("[SCHEMA] data/templates/card_icons_index.json is missing")
    if not npz_path.is_file():
        issues.append("[SCHEMA] data/templates/card_icons.npz is missing")

    png_stems: set[str] | None = (
        {p.stem for p in icons_dir.glob("*.png") if p.is_file()} if icons_dir.is_dir() else None
    )

    index_ids: list[str] | None = None
    index_categories: list[str] | None = None
    if index_path.is_file():
        try:
            index_raw = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception as exc:
            issues.append(f"[SCHEMA] Invalid JSON in data/templates/card_icons_index.json: {exc}")
            index_raw = None

        if index_raw is not None:
            if not isinstance(index_raw, list):
                issues.append("[SCHEMA] data/templates/card_icons_index.json must be a list of objects")
            else:
                parsed_ids: list[str] = []
                parsed_cats: list[str] = []
                seen_index_ids: set[str] = set()
                for idx, entry in enumerate(index_raw):
                    if not isinstance(entry, dict):
                        issues.append(f"[SCHEMA] card_icons_index[{idx}] must be an object")
                        continue
                    cid = entry.get("id")
                    cat = entry.get("category")
                    icon = entry.get("icon")
                    if not isinstance(cid, str) or not cid.strip():
                        issues.append(f"[SCHEMA] card_icons_index[{idx}] missing non-empty string id")
                        continue
                    if cid in seen_index_ids:
                        issues.append(f"[SCHEMA] card_icons_index duplicate id: {cid}")
                    else:
                        seen_index_ids.add(cid)
                    if not isinstance(cat, str) or not cat.strip():
                        issues.append(f"[SCHEMA] card_icons_index[{idx}] ({cid}) missing non-empty string category")
                        cat = ""
                    expected_icon = f"data/card_icons/{cid}.png"
                    if not isinstance(icon, str) or icon.replace("\\", "/") != expected_icon:
                        issues.append(
                            f"[SCHEMA] card_icons_index[{idx}] ({cid}) icon {icon!r} must match {expected_icon!r}"
                        )
                    parsed_ids.append(cid)
                    parsed_cats.append(cat)
                index_ids = parsed_ids
                index_categories = parsed_cats

    npz_ids: list[str] | None = None
    npz_categories: list[str] | None = None
    if npz_path.is_file():
        try:
            import numpy as np
        except ImportError:
            issues.append("[SCHEMA] numpy is required to validate data/templates/card_icons.npz")
            np = None

        if np is not None:
            try:
                with np.load(npz_path, allow_pickle=False) as npz:
                    required_keys = ("card_ids", "categories", "features")
                    missing_keys = [k for k in required_keys if k not in npz.files]
                    if missing_keys:
                        issues.append(
                            f"[SCHEMA] data/templates/card_icons.npz missing required array(s): {missing_keys}"
                        )
                    else:
                        card_ids_arr = npz["card_ids"]
                        categories_arr = npz["categories"]
                        features_arr = npz["features"]
                        if card_ids_arr.ndim != 1 or categories_arr.ndim != 1 or features_arr.ndim < 1:
                            issues.append(
                                "[SCHEMA] card_icons.npz arrays have invalid dimensions: "
                                f"card_ids={card_ids_arr.shape}, categories={categories_arr.shape}, "
                                f"features={features_arr.shape}"
                            )
                        else:
                            npz_ids = [str(x) for x in card_ids_arr.tolist()]
                            npz_categories = [str(x) for x in categories_arr.tolist()]
                            feat_count = int(features_arr.shape[0])
                            if not (len(npz_ids) == len(npz_categories) == feat_count):
                                issues.append(
                                    "[SCHEMA] card_icons.npz length/shape mismatch: "
                                    f"len(card_ids)={len(npz_ids)}, len(categories)={len(npz_categories)}, "
                                    f"features.shape[0]={feat_count}"
                                )
                            if len(set(npz_ids)) != len(npz_ids):
                                issues.append("[SCHEMA] card_icons.npz contains duplicate card_ids")
            except Exception as exc:
                issues.append(f"[SCHEMA] Could not load data/templates/card_icons.npz: {exc}")

    if png_stems is not None and index_ids is not None:
        index_id_set = set(index_ids)
        missing_pngs = sorted(index_id_set - png_stems)
        extra_pngs = sorted(png_stems - index_id_set)
        if missing_pngs:
            issues.append(
                f"[SCHEMA] card_icons_index.json references missing PNG(s) in data/card_icons/: {missing_pngs}"
            )
        if extra_pngs:
            issues.append(f"[SCHEMA] unindexed PNG(s) in data/card_icons/: {extra_pngs}")

    if png_stems is not None and npz_ids is not None:
        npz_id_set = set(npz_ids)
        missing_in_npz = sorted(png_stems - npz_id_set)
        extra_in_npz = sorted(npz_id_set - png_stems)
        if missing_in_npz:
            issues.append(f"[SCHEMA] data/card_icons PNG(s) missing from card_icons.npz: {missing_in_npz}")
        if extra_in_npz:
            issues.append(f"[SCHEMA] card_icons.npz references missing PNG(s) in data/card_icons/: {extra_in_npz}")

    if index_ids is not None and npz_ids is not None:
        if set(index_ids) != set(npz_ids):
            only_index = sorted(set(index_ids) - set(npz_ids))
            only_npz = sorted(set(npz_ids) - set(index_ids))
            if only_index:
                issues.append(f"[SCHEMA] card_icons IDs present in index but missing in npz: {only_index}")
            if only_npz:
                issues.append(f"[SCHEMA] card_icons IDs present in npz but missing in index: {only_npz}")
        elif index_ids != npz_ids:
            issues.append("[SCHEMA] card_icons_index.json and card_icons.npz card_ids order mismatch")

        if index_categories is not None and npz_categories is not None and index_categories != npz_categories:
            issues.append("[SCHEMA] card_icons_index.json and card_icons.npz categories mismatch")

    if cards_by_id is None:
        if not cards_exists:
            issues.append("[SCHEMA] data/cards.json is required to validate card_icons IDs and categories")
    else:
        checked_pairs: set[tuple[str, str]] = set()
        if index_ids is not None and index_categories is not None:
            for cid, cat in zip(index_ids, index_categories):
                checked_pairs.add((cid, cat))
                if cid not in cards_by_id:
                    issues.append(f"[SCHEMA] card_icons_index.json id {cid!r} not found in data/cards.json")
                elif cat and cards_by_id[cid] != cat:
                    issues.append(
                        f"[SCHEMA] card_icons_index.json {cid!r} category {cat!r} "
                        f"mismatches data/cards.json ({cards_by_id[cid]!r})"
                    )
        if npz_ids is not None and npz_categories is not None:
            for cid, cat in zip(npz_ids, npz_categories):
                if (cid, cat) in checked_pairs:
                    continue
                if cid not in cards_by_id:
                    issues.append(f"[SCHEMA] card_icons.npz id {cid!r} not found in data/cards.json")
                elif cards_by_id[cid] != cat:
                    issues.append(
                        f"[SCHEMA] card_icons.npz {cid!r} category {cat!r} "
                        f"mismatches data/cards.json ({cards_by_id[cid]!r})"
                    )

    return issues


def check_data_contracts(repo_root: Path = REPO_ROOT) -> list[str]:
    """Validate V2 card database schema, card_icons sync, and locale parity when present."""
    issues: list[str] = []
    cards_path = repo_root / "data" / "cards.json"
    cards_by_id: dict[str, str] | None = None
    if cards_path.exists():
        cards_parsed = False
        payload: object = None
        try:
            payload = json.loads(cards_path.read_text(encoding="utf-8"))
            cards_parsed = True
        except Exception as exc:
            issues.append(f"[SCHEMA] Invalid JSON in data/cards.json: {exc}")

        if cards_parsed and not isinstance(payload, dict):
            issues.append("[SCHEMA] data/cards.json must be a JSON object")
        elif isinstance(payload, dict):
            if payload.get("schema_version") != 2:
                issues.append(
                    f"[SCHEMA] data/cards.json expected schema_version=2, got {payload.get('schema_version')}"
                )
            cards = payload.get("cards", [])
            if not isinstance(cards, list) or not cards:
                issues.append("[SCHEMA] data/cards.json `cards` must be a non-empty list")
            else:
                valid_cats = {"informant", "lager", "seal", "other"}
                valid_rarities = {"common", "uncommon", "rare", "epic", "supreme", "legendary", "none"}
                seen_ids: set[str] = set()
                cards_by_id = {}
                for idx, card in enumerate(cards):
                    cid = card.get("id")
                    if not cid or not isinstance(cid, str):
                        issues.append(f"[SCHEMA] cards[{idx}] missing string id")
                    elif cid in seen_ids:
                        issues.append(f"[SCHEMA] duplicate card id: {cid}")
                    else:
                        seen_ids.add(cid)
                        cards_by_id[cid] = str(card.get("category", ""))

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

    issues.extend(_check_card_icons_contract(repo_root, cards_by_id, cards_path.exists()))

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
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root to scan.")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    extra = _load_extra_patterns()
    issues: list[str] = []
    issues.extend(check_working_tree(repo_root, tracked_only=not args.all_files, extra_patterns=extra))
    issues.extend(check_data_contracts(repo_root))
    if args.check_history:
        issues.extend(check_git_history(repo_root, extra_patterns=extra))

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
