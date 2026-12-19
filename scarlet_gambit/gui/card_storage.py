"""Keep portable GUI card edits outside the replaceable application bundle."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

from scarlet_gambit.data_loader import CardDatabase, CardDef

logger = logging.getLogger(__name__)

_VALID_CATEGORIES = frozenset({"informant", "lager", "seal"})


def _valid_category(value: Any) -> bool:
    return isinstance(value, str) and value in _VALID_CATEGORIES


def _clean_alias_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    return [str(v).strip() for v in raw if isinstance(v, str) and v.strip()]


def _changes(card: CardDef, base: CardDef | None) -> dict[str, Any]:
    if base is None:
        return card.to_dict()
    fields: dict[str, Any] = {}
    for key in ("category", "rarity", "base_price", "upgrade_hand_type", "notes"):
        val = getattr(card, key)
        if val != getattr(base, key) and val not in (None, ""):
            fields[key] = val
    for key in ("name", "effect_text"):
        original = getattr(base, key) or {}
        diff = {
            k: v
            for k, v in (getattr(card, key) or {}).items()
            if isinstance(v, str) and v.strip() and v != original.get(k)
        }
        if diff:
            fields[key] = diff
    conf_orig = base.confirmed or {}
    conf_diff = {
        k: True
        for k, v in (card.confirmed or {}).items()
        if bool(v) and not bool(conf_orig.get(k))
    }
    if conf_diff:
        fields["confirmed"] = conf_diff
    aliases = {
        lang: [
            v
            for v in _clean_alias_list(values)
            if v not in (base.ocr_aliases.get(lang) or [])
        ]
        for lang, values in (card.ocr_aliases or {}).items()
        if lang in ("zh", "en")
    }
    if any(aliases.values()):
        fields["ocr_aliases"] = aliases
    return fields


def _legacy_changes(card: CardDef, base: CardDef | None) -> dict[str, Any]:
    """Extract only additive/supplemental differences from a legacy full-DB backup.

    Official non-empty fields in the upgraded base ALWAYS win over stale v1.0.1 values.
    """
    if base is None:
        return card.to_dict()
    fields: dict[str, Any] = {}
    if base.base_price is None and card.base_price is not None:
        fields["base_price"] = card.base_price
    if not str(base.rarity or "").strip() and str(card.rarity or "").strip():
        fields["rarity"] = card.rarity
    if not base.upgrade_hand_type and card.upgrade_hand_type:
        fields["upgrade_hand_type"] = card.upgrade_hand_type
    if not str(base.notes or "").strip() and str(card.notes or "").strip():
        fields["notes"] = card.notes
    for key in ("name", "effect_text"):
        original = getattr(base, key) or {}
        diff = {
            k: v.strip()
            for k, v in (getattr(card, key) or {}).items()
            if isinstance(v, str) and v.strip() and not str(original.get(k) or "").strip()
        }
        if diff:
            fields[key] = diff
    conf_orig = base.confirmed or {}
    conf_diff = {
        k: True
        for k, v in (card.confirmed or {}).items()
        if bool(v) and not bool(conf_orig.get(k))
    }
    if conf_diff:
        fields["confirmed"] = conf_diff
    aliases = {
        lang: [
            v
            for v in _clean_alias_list(values)
            if v not in (base.ocr_aliases.get(lang) or [])
        ]
        for lang, values in (card.ocr_aliases or {}).items()
        if lang in ("zh", "en")
    }
    if any(aliases.values()):
        fields["ocr_aliases"] = aliases
    return fields


def _build_custom_card(cid: str, fields: dict[str, Any]) -> CardDef | None:
    raw_id = str(fields.get("id") or "").strip()
    if not raw_id or raw_id != cid:
        return None
    category = str(fields.get("category") or "").strip()
    if category not in _VALID_CATEGORIES:
        return None
    rarity = str(fields.get("rarity") or ("none" if category != "informant" else "common")).strip()
    raw_price = fields.get("base_price")
    base_price: int | None = None
    if raw_price is not None:
        if isinstance(raw_price, bool) or not isinstance(raw_price, int):
            return None
        base_price = raw_price

    raw_name = fields.get("name")
    if raw_name is not None and not isinstance(raw_name, dict):
        return None
    name_dict = raw_name or {}
    name = {
        "en": str(name_dict.get("en") or ""),
        "zh": str(name_dict.get("zh") or ""),
    }

    raw_eff_txt = fields.get("effect_text")
    if raw_eff_txt is not None and not isinstance(raw_eff_txt, dict):
        return None
    eff_dict = raw_eff_txt or {}
    effect_text = {
        "en": str(eff_dict.get("en") or ""),
        "zh": str(eff_dict.get("zh") or ""),
    }

    raw_aliases = fields.get("ocr_aliases")
    if raw_aliases is not None and not isinstance(raw_aliases, dict):
        return None
    aliases_dict = raw_aliases or {}
    ocr_aliases = {
        "zh": _clean_alias_list(aliases_dict.get("zh")),
        "en": _clean_alias_list(aliases_dict.get("en")),
    }

    raw_conf = fields.get("confirmed")
    if raw_conf is not None and not isinstance(raw_conf, dict):
        return None
    conf_dict = raw_conf or {}
    confirmed = {
        "en": bool(conf_dict.get("en")),
        "zh": bool(conf_dict.get("zh")),
    }

    raw_uht = fields.get("upgrade_hand_type")
    upgrade_hand_type = str(raw_uht).strip() if isinstance(raw_uht, str) and raw_uht.strip() else None

    raw_effects = fields.get("effects")
    effects = [e for e in raw_effects if isinstance(e, dict)] if isinstance(raw_effects, list) else []
    notes = str(fields.get("notes") or "")

    return CardDef(
        id=raw_id,
        category=category,
        rarity=rarity,
        base_price=base_price,
        name=name,
        ocr_aliases=ocr_aliases,
        effect_text=effect_text,
        upgrade_hand_type=upgrade_hand_type,
        effects=effects,
        confirmed=confirmed,
        notes=notes,
    )


def _merge_with_official(official: CardDef, fields: dict[str, Any]) -> CardDef:
    """Merge a user overlay into an official card without erasing official metadata."""
    is_promoted = "id" in fields
    raw_name = fields.get("name") if isinstance(fields.get("name"), dict) else {}
    raw_eff_txt = fields.get("effect_text") if isinstance(fields.get("effect_text"), dict) else {}
    raw_conf = fields.get("confirmed") if isinstance(fields.get("confirmed"), dict) else {}
    raw_aliases = fields.get("ocr_aliases") if isinstance(fields.get("ocr_aliases"), dict) else {}

    merged_aliases = {
        lang: list(
            dict.fromkeys(
                [*(official.ocr_aliases.get(lang) or []), *_clean_alias_list(raw_aliases.get(lang))]
            )
        )
        for lang in ("zh", "en")
    }
    merged_confirmed = {
        lang: bool(official.confirmed.get(lang)) or bool(raw_conf.get(lang))
        for lang in ("en", "zh")
    }

    if is_promoted:
        # Official promotion protection: official non-empty fields ALWAYS win;
        # user data only fills missing official locales and unions ocr_aliases.
        merged_name = {
            lang: (
                official.name.get(lang)
                if str(official.name.get(lang) or "").strip()
                else (str(raw_name.get(lang)).strip() if isinstance(raw_name.get(lang), str) else "")
            )
            for lang in ("en", "zh")
        }
        merged_effect_text = {
            lang: (
                official.effect_text.get(lang)
                if str(official.effect_text.get(lang) or "").strip()
                else (str(raw_eff_txt.get(lang)).strip() if isinstance(raw_eff_txt.get(lang), str) else "")
            )
            for lang in ("en", "zh")
        }
        rarity = official.rarity or (
            str(fields.get("rarity")).strip()
            if isinstance(fields.get("rarity"), str) and str(fields.get("rarity")).strip()
            else official.rarity
        )
        raw_price = fields.get("base_price")
        base_price = (
            official.base_price
            if official.base_price is not None
            else (raw_price if isinstance(raw_price, int) and not isinstance(raw_price, bool) else None)
        )
        raw_uht = fields.get("upgrade_hand_type")
        upgrade_hand_type = official.upgrade_hand_type or (
            raw_uht.strip() if isinstance(raw_uht, str) and raw_uht.strip() else None
        )
        notes = official.notes or (str(fields.get("notes") or "") if isinstance(fields.get("notes"), str) else "")
        return replace(
            official,
            rarity=rarity,
            base_price=base_price,
            name=merged_name,
            ocr_aliases=merged_aliases,
            effect_text=merged_effect_text,
            upgrade_hand_type=upgrade_hand_type,
            effects=list(official.effects),
            confirmed=merged_confirmed,
            notes=notes,
        )

    # Sparse patch against an existing official card: only non-empty valid fields override
    category = fields.get("category")
    if not _valid_category(category):
        category = official.category
    raw_rarity = fields.get("rarity")
    rarity = raw_rarity.strip() if isinstance(raw_rarity, str) and raw_rarity.strip() else official.rarity
    raw_price = fields.get("base_price")
    base_price = (
        raw_price
        if isinstance(raw_price, int) and not isinstance(raw_price, bool)
        else official.base_price
    )
    raw_uht = fields.get("upgrade_hand_type")
    upgrade_hand_type = (
        raw_uht.strip() if isinstance(raw_uht, str) and raw_uht.strip() else official.upgrade_hand_type
    )
    raw_notes = fields.get("notes")
    notes = raw_notes if isinstance(raw_notes, str) and raw_notes.strip() else official.notes
    merged_name = {
        lang: (
            str(raw_name.get(lang)).strip()
            if isinstance(raw_name.get(lang), str) and str(raw_name.get(lang)).strip()
            else str(official.name.get(lang) or "")
        )
        for lang in ("en", "zh")
    }
    merged_effect_text = {
        lang: (
            str(raw_eff_txt.get(lang)).strip()
            if isinstance(raw_eff_txt.get(lang), str) and str(raw_eff_txt.get(lang)).strip()
            else str(official.effect_text.get(lang) or "")
        )
        for lang in ("en", "zh")
    }
    return replace(
        official,
        category=category,
        rarity=rarity,
        base_price=base_price,
        name=merged_name,
        ocr_aliases=merged_aliases,
        effect_text=merged_effect_text,
        upgrade_hand_type=upgrade_hand_type,
        effects=list(official.effects),
        confirmed=merged_confirmed,
        notes=notes,
    )


class CardStorageReadError(Exception):
    """The overlay cannot be loaded safely for a read-modify-write."""


class PortableCards:
    """Stores user card edits beside the portable EXE and safely merges with official cards.json."""

    def __init__(self, base: Path, user_dir: Path):
        self.base = Path(base)
        self.user_dir = Path(user_dir)
        self.edits = self.user_dir / "user_cards.json"
        self.legacy = self.user_dir / "cards-v1.0.1.json"
        self.last_warnings: list[str] = []

    def _warn(self, message: str) -> None:
        logger.warning(message)
        self.last_warnings.append(message)

    def _save(self, edits: dict[str, Any]) -> None:
        self.edits.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.edits.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(edits, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.edits)

    def _read(self, db: CardDatabase) -> dict[str, Any] | None:
        """Only a missing file is an empty overlay. None means read-only fallback."""
        self.last_warnings = []
        try:
            data = json.loads(self.edits.read_text(encoding="utf-8"))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            self._warn(f"便携卡库 {self.edits.name} 无法读取（{exc}），已只读回退到内置卡库")
            return None
        else:
            if not isinstance(data, dict):
                self._warn(f"便携卡库 {self.edits.name} 格式无效（根节点须为对象），已只读回退到内置卡库")
                return None
            return data
        if not self.legacy.is_file():
            return {}
        # The old updater overwrote its own database. Import a pre-upgrade
        # copy once, retaining the original for recovery.
        try:
            old = CardDatabase.load(self.legacy)
            edits = {c.id: delta for c in old.cards if (delta := _legacy_changes(c, db.get(c.id)))}
            self._save(edits)
            return edits
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self._warn(f"旧版卡库备份 {self.legacy.name} 导入失败（{exc}），已跳过并保留原文件")
            return None

    def save_card(self, card: CardDef) -> None:
        db = CardDatabase.load(self.base)
        edits = self._read(db)
        if edits is None:
            raise CardStorageReadError(f"{self.last_warnings[-1]}。请先备份并修复原文件后再录入。")
        delta = _changes(card, db.get(card.id))
        if delta:
            edits[card.id] = delta
        else:
            edits.pop(card.id, None)
        self._save(edits)

    def load(self) -> CardDatabase:
        db = CardDatabase.load(self.base)
        edits = self._read(db) or {}
        for cid, fields in edits.items():
            if not isinstance(cid, str) or not cid.strip() or not isinstance(fields, dict):
                self._warn(f"便携卡库跳过格式异常的条目: {cid!r}")
                continue
            official = db.get(cid)
            if official is None:
                if "id" in fields:
                    custom = _build_custom_card(cid, fields)
                    if custom is not None:
                        db.upsert(custom)
                    else:
                        self._warn(f"便携卡库跳过无效自定义卡牌条目: {cid!r}")
                continue
            if "category" in fields and not _valid_category(fields["category"]):
                self._warn(f"便携卡库忽略无效分类，沿用内置分类: {cid!r}")
            db.upsert(_merge_with_official(official, fields))
        return db
