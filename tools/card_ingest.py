#!/usr/bin/env python3
"""Bilingual V2 unknown card queue -> template -> idempotent merge tool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scarlet_gambit.data_loader import CardDatabase, CardDef, DEFAULT_CARDS_PATH

DEFAULT_QUEUE_PATH = REPO_ROOT / "pending_cards" / "queue.jsonl"
DEFAULT_REVIEW_PATH = REPO_ROOT / "pending_cards" / "review.json"


def _load_queue(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _save_queue(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    path.write_text((text + "\n") if text else "", encoding="utf-8")


def cmd_list(queue_path: Path) -> int:
    records = _load_queue(queue_path)
    pending = [r for r in records if r.get("status", r.get("状态")) in ("pending", "待识别")]
    print(f"Queue: {queue_path} | total={len(records)} pending={len(pending)}")
    for r in pending:
        name = r.get("name_guess") or r.get("名称猜测") or "(empty)"
        cat = r.get("category_hint") or r.get("候选类别") or "unknown"
        price = r.get("price", r.get("价格"))
        print(f"  - {r.get('id')} | {name} | cat={cat} | price={price}")
    return 0


def cmd_template(queue_path: Path, out_path: Path) -> int:
    records = _load_queue(queue_path)
    pending = [r for r in records if r.get("status", r.get("状态")) in ("pending", "待识别")]
    template_items = []
    for r in pending:
        template_items.append(
            {
                "queue_id": r["id"],
                "id": "",
                "category": r.get("category_hint") or "informant",
                "rarity": "common",
                "base_price": r.get("price"),
                "name": {"en": "", "zh": r.get("name_guess") or r.get("名称猜测") or ""},
                "ocr_aliases": {"zh": [], "en": []},
                "effect_text": {"en": "", "zh": r.get("effect_ocr") or r.get("OCR原文") or ""},
                "upgrade_hand_type": None,
                "effects": [],
                "confirmed": {"en": False, "zh": False},
                "notes": f"Ingested from {r['id']}",
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"items": template_items}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(template_items)} pending template item(s) to {out_path}")
    return 0


def cmd_apply(review_path: Path, queue_path: Path, cards_path: Path) -> int:
    db = CardDatabase.load(cards_path)
    payload = json.loads(review_path.read_text(encoding="utf-8"))
    items = payload.get("items", []) if isinstance(payload, dict) else payload
    stats = {"inserted": 0, "updated": 0, "unchanged": 0, "skipped": 0}
    applied_qids: set[str] = set()

    for raw in items:
        cid = (raw.get("id") or "").strip()
        if not cid:
            stats["skipped"] += 1
            continue
        card = CardDef(
            id=cid,
            category=raw.get("category", "informant"),
            rarity=raw.get("rarity", "none"),
            base_price=raw.get("base_price"),
            name=dict(raw.get("name", {})),
            ocr_aliases={
                "zh": list(raw.get("ocr_aliases", {}).get("zh", [])),
                "en": list(raw.get("ocr_aliases", {}).get("en", [])),
            },
            effect_text=dict(raw.get("effect_text", {})),
            upgrade_hand_type=raw.get("upgrade_hand_type"),
            effects=list(raw.get("effects", [])),
            confirmed=dict(raw.get("confirmed", {"en": False, "zh": False})),
            notes=raw.get("notes", ""),
        )
        res = db.upsert(card)
        stats[res] += 1
        if raw.get("queue_id"):
            applied_qids.add(raw["queue_id"])

    db.save(cards_path)
    if queue_path.exists() and applied_qids:
        records = _load_queue(queue_path)
        for r in records:
            if r.get("id") in applied_qids:
                r["status"] = "ingested"
        _save_queue(queue_path, records)

    print(f"Applied review to {cards_path}: {stats}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage unknown card queue and V2 bilingual ingestion.")
    parser.add_argument("--cards", type=Path, default=DEFAULT_CARDS_PATH)
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE_PATH)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p_tpl = sub.add_parser("template")
    p_tpl.add_argument("--out", type=Path, default=DEFAULT_REVIEW_PATH)
    p_app = sub.add_parser("apply")
    p_app.add_argument("review_file", type=Path, nargs="?", default=DEFAULT_REVIEW_PATH)

    args = parser.parse_args(argv)
    if args.cmd == "list":
        return cmd_list(args.queue)
    if args.cmd == "template":
        return cmd_template(args.queue, args.out)
    if args.cmd == "apply":
        return cmd_apply(args.review_file, args.queue, args.cards)
    return 1


if __name__ == "__main__":
    sys.exit(main())
