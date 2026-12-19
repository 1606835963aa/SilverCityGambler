"""Keep portable GUI edits outside the replaceable application bundle."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from scarlet_gambit.data_loader import CardDatabase, CardDef


def _changes(card: CardDef, base: CardDef | None) -> dict[str, Any]:
    if base is None:
        return card.to_dict()
    fields = {}
    for key in ("category", "rarity", "base_price", "upgrade_hand_type", "notes"):
        if getattr(card, key) != getattr(base, key):
            fields[key] = getattr(card, key)
    for key in ("name", "effect_text", "confirmed"):
        original = getattr(base, key)
        diff = {k: v for k, v in getattr(card, key).items() if v != original.get(k)}
        if diff:
            fields[key] = diff
    aliases = {
        lang: [v for v in values if v not in base.ocr_aliases.get(lang, [])]
        for lang, values in card.ocr_aliases.items()
    }
    if any(aliases.values()):
        fields["ocr_aliases"] = aliases
    return fields


class PortableCards:
    def __init__(self, base: Path, user_dir: Path):
        self.base = base
        self.edits = user_dir / "user_cards.json"
        self.legacy = user_dir / "cards-v1.0.1.json"

    def _save(self, edits: dict) -> None:
        tmp = self.edits.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(edits, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.edits)

    def _read(self, db: CardDatabase) -> dict:
        if self.edits.is_file():
            return json.loads(self.edits.read_text(encoding="utf-8"))
        if not self.legacy.is_file():
            return {}
        # The old updater overwrote its own database. Import a pre-upgrade
        # copy once, retaining the original for recovery.
        old = CardDatabase.load(self.legacy)
        edits = {c.id: delta for c in old.cards if (delta := _changes(c, db.get(c.id)))}
        self._save(edits)
        return edits

    def save_card(self, card: CardDef) -> None:
        db = CardDatabase.load(self.base)
        edits = self._read(db)
        edits[card.id] = _changes(card, db.get(card.id))
        self._save(edits)

    def load(self) -> CardDatabase:
        db = CardDatabase.load(self.base)
        for cid, fields in self._read(db).items():
            official = db.get(cid)
            if not official:
                if "id" in fields:  # New user card, not a patch for a retired card
                    db.upsert(CardDef(**fields))
                continue
            patch = {k: v for k, v in fields.items() if k not in ("id", "effects")}
            for key in ("name", "effect_text", "confirmed"):
                if key in patch:
                    patch[key] = {**getattr(official, key), **patch[key]}
            if "ocr_aliases" in patch:
                patch["ocr_aliases"] = {
                    lang: list(dict.fromkeys(official.ocr_aliases.get(lang, []) + patch["ocr_aliases"].get(lang, [])))
                    for lang in ("zh", "en")
                }
            db.upsert(replace(official, **patch))
        return db
