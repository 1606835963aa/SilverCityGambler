"""Single Source of Truth loader for rules, bilingual locales, V2 cards, and unknown queue."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from scarlet_gambit.paths import resource_path
from scarlet_gambit.pending_queue import append_record, read_queue

REPO_ROOT = resource_path()
DATA_DIR = resource_path("data")
LOCALES_DIR = resource_path("locales")
DEFAULT_CARDS_PATH = DATA_DIR / "cards.json"
DEFAULT_RULES_PATH = DATA_DIR / "rules.json"


def normalize_text(text: str) -> str:
    """Strip whitespace and common OCR noise punctuation for robust name matching."""
    if not text:
        return ""
    cleaned = re.sub(r"[\s《》<>〈〉\[\]【】()（）\-—_·.,:;!?，。：；！？\"'`~|\\/]+", "", text)
    return cleaned.strip().lower()


def compute_effect_fingerprint(text: str) -> str:
    """Normalize effect body text for duplicate detection across 3D frame jitter."""
    if not text:
        return ""
    # Strip trailing purchase button OCR or dynamic counters ("当前传闻+0")
    s = re.sub(r"\|\s*购买按钮.*", "", text)
    s = re.sub(r"当前(?:传闻|可信度)[^\s，。;；]*", "", s)
    s = re.sub(r"火漆印章\s*\d+/\d+", "", s)
    # Normalize common WinRT OCR confusions on game UI font
    s = s.replace("传闾", "传闻").replace("传园", "传闻").replace("契枳", "契机").replace("旬含", "包含")
    s = s.replace("％", "%").replace("×", "x").replace("X", "x")
    s = re.sub(r"[+十f](?=\d)", "+", s)
    s = normalize_text(s)
    return s


def text_bigram_similarity(a: str, b: str) -> float:
    """Jaccard similarity over character bigrams (robust to single-char OCR typos)."""
    fa, fb = compute_effect_fingerprint(a), compute_effect_fingerprint(b)
    if not fa or not fb:
        return 0.0
    if fa == fb:
        return 1.0
    if len(fa) < 2 or len(fb) < 2:
        return 1.0 if fa == fb else 0.0
    sa = {fa[i : i + 2] for i in range(len(fa) - 1)}
    sb = {fb[i : i + 2] for i in range(len(fb) - 1)}
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Bitwise Hamming distance between two equal-length hex hash strings."""
    if not h1 or not h2 or len(h1) != len(h2):
        return 999
    try:
        return (int(h1, 16) ^ int(h2, 16)).bit_count()
    except ValueError:
        return 999


@dataclass(frozen=True)
class LocalePack:
    locale: str
    ocr_language: str
    game_title: str
    categories: dict[str, str]
    suits: dict[str, str]
    rarities: dict[str, list[str]]
    editions: dict[str, list[str]]
    hand_types: dict[str, list[str]]
    ui: dict[str, list[str]]

    @property
    def all_rarity_tokens(self) -> set[str]:
        tokens: set[str] = set()
        for words in self.rarities.values():
            for w in words:
                tokens.add(normalize_text(w))
        return tokens

    def detect_rarity(self, text: str) -> str | None:
        norm = normalize_text(text)
        if not norm:
            return None
        for rarity_key, words in self.rarities.items():
            for w in words:
                if normalize_text(w) and normalize_text(w) in norm:
                    return rarity_key
        return None

    def detect_editions(self, text: str) -> list[str]:
        norm = normalize_text(text)
        found: list[str] = []
        for ed_key, words in self.editions.items():
            for w in words:
                if normalize_text(w) and normalize_text(w) in norm:
                    if ed_key not in found:
                        found.append(ed_key)
        return found

    def detect_hand_type(self, text: str) -> str | None:
        norm = normalize_text(text)
        if not norm:
            return None
        # Check longer aliases first so "同花顺" matches before "同花"
        pairs: list[tuple[str, str]] = []
        for hkey, words in self.hand_types.items():
            for w in words:
                pairs.append((normalize_text(w), hkey))
        pairs.sort(key=lambda item: len(item[0]), reverse=True)
        for token, hkey in pairs:
            if token and token in norm:
                return hkey
        return None


def load_rules(path: Path = DEFAULT_RULES_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def opponent_name_zh(rules: dict[str, Any], opponent_id: str | None) -> str:
    opponent = rules.get("opponents", {}).get(opponent_id, {})
    return opponent.get("name", {}).get("zh") or opponent_id or "未识别"


@lru_cache(maxsize=1)
def edition_markups() -> dict[str, int]:
    return {name: int(spec["price_markup"]) for name, spec in load_rules()["editions"].items()
            if spec.get("price_markup", 0) > 0}


def load_locale(locale: str = "zh_CN", locales_dir: Path = LOCALES_DIR) -> LocalePack:
    path = locales_dir / f"{locale}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return LocalePack(
        locale=raw["locale"],
        ocr_language=raw["ocr_language"],
        game_title=raw["game_title"],
        categories=raw["categories"],
        suits=raw["suits"],
        rarities=raw["rarities"],
        editions=raw["editions"],
        hand_types=raw["hand_types"],
        ui=raw["ui"],
    )


def load_all_locales(locales_dir: Path = LOCALES_DIR) -> dict[str, LocalePack]:
    out: dict[str, LocalePack] = {}
    for p in sorted(locales_dir.glob("*.json")):
        pack = load_locale(p.stem, locales_dir=locales_dir)
        out[pack.locale] = pack
    return out


@dataclass
class CardDef:
    id: str
    category: str
    rarity: str
    base_price: int | None
    name: dict[str, str]
    ocr_aliases: dict[str, list[str]]
    effect_text: dict[str, str]
    upgrade_hand_type: str | None
    effects: list[dict[str, Any]]
    confirmed: dict[str, bool]
    notes: str = ""

    @property
    def requires_observation(self) -> bool:
        """A visible counter or deck change cannot be projected as a guaranteed benefit."""
        return any(effect.get("requires_observation") or effect.get("trigger") == "on_card_added"
                   for effect in self.effects)

    def display_name(self, lang: str = "zh") -> str:
        primary = self.name.get(lang, "")
        if primary:
            return primary
        fallback = "en" if lang == "zh" else "zh"
        return self.name.get(fallback, self.id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "rarity": self.rarity,
            "base_price": self.base_price,
            "name": dict(self.name),
            "ocr_aliases": {k: list(v) for k, v in self.ocr_aliases.items()},
            "effect_text": dict(self.effect_text),
            "upgrade_hand_type": self.upgrade_hand_type,
            "effects": list(self.effects),
            "confirmed": dict(self.confirmed),
            "notes": self.notes,
        }


class CardDatabase:
    """In-memory bilingual V2 card registry with exact, alias, effect, and fuzzy lookup."""

    def __init__(self, cards: list[CardDef]):
        self.cards: list[CardDef] = list(cards)
        self.by_id: dict[str, CardDef] = {}
        self._exact_index: dict[str, CardDef] = {}
        self._alias_index: dict[str, CardDef] = {}
        self._rebuild_indices()

    def _rebuild_indices(self) -> None:
        self.by_id.clear()
        self._exact_index.clear()
        self._alias_index.clear()
        for card in self.cards:
            self.by_id[card.id] = card
            for lang in ("zh", "en"):
                nm = normalize_text(card.name.get(lang, ""))
                if nm:
                    self._exact_index[nm] = card
                for alias in card.ocr_aliases.get(lang, []):
                    na = normalize_text(alias)
                    if na:
                        self._alias_index[na] = card

    @classmethod
    def load(cls, path: Path = DEFAULT_CARDS_PATH) -> "CardDatabase":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != 2:
            raise ValueError(f"Expected schema_version=2 in {path}, got {raw.get('schema_version')}")
        cards: list[CardDef] = []
        for entry in raw.get("cards", []):
            cards.append(
                CardDef(
                    id=entry["id"],
                    category=entry["category"],
                    rarity=entry.get("rarity", "none"),
                    base_price=entry.get("base_price"),
                    name=dict(entry.get("name", {})),
                    ocr_aliases={
                        "zh": list(entry.get("ocr_aliases", {}).get("zh", [])),
                        "en": list(entry.get("ocr_aliases", {}).get("en", [])),
                    },
                    effect_text=dict(entry.get("effect_text", {})),
                    upgrade_hand_type=entry.get("upgrade_hand_type"),
                    effects=list(entry.get("effects", [])),
                    confirmed=dict(entry.get("confirmed", {"en": False, "zh": False})),
                    notes=entry.get("notes", ""),
                )
            )
        return cls(cards)

    def save(self, path: Path = DEFAULT_CARDS_PATH) -> None:
        payload = {
            "schema_version": 2,
            "description": (
                "Scarlet Gambit bilingual master card database (v2). Static card definitions only; "
                "runtime editions (Fear/Cunning/Delight/Fated) and dynamic scaling counters live on runtime instances."
            ),
            "cards": [c.to_dict() for c in self.cards],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def get(self, card_id: str) -> CardDef | None:
        return self.by_id.get(card_id)

    def register_dynamic(self, card: CardDef) -> CardDef:
        """Register an auto-parsed runtime CardDef in memory without mutating static cards.json."""
        existing = self.by_id.get(card.id)
        if existing is not None:
            return existing
        self.by_id[card.id] = card
        return card

    def by_category(self, category: str) -> list[CardDef]:
        return [c for c in self.cards if c.category == category]

    def lookup_exact(self, raw_name: str) -> CardDef | None:
        """Match only a registered title or its explicit OCR alias."""
        name = normalize_text(raw_name)
        return self._exact_index.get(name) or self._alias_index.get(name)

    def is_known_shop_capture(self, title: str, category: str, first_line: str = "") -> bool:
        """Filter review captures only. An identified title is not evidence that an offer is safe to buy."""
        known = self.lookup_exact(title)
        if known is not None:
            return category in ("unknown", known.category)
        if category not in ("unknown", "lager"):
            return False

        # A tooltip can obscure the title or push a complete upgrade rule into the title band.
        # Different lagers share numeric bonuses, so require the hand type and both bonuses.
        heading = normalize_text(title)
        rule = normalize_text(first_line)
        if not heading and not rule:
            return False
        for card in self.by_category("lager"):
            for lang, text in card.effect_text.items():
                expected = normalize_text(text)
                if not expected:
                    continue
                if heading == expected:
                    return True
                name = normalize_text(card.name.get(lang, ""))
                if rule == expected and (not heading or (name and heading.endswith(name) and len(heading) == len(name) + 1)):
                    return True
        return False

    def lookup(
        self,
        raw_name: str,
        effect_text: str = "",
        category_hint: str | None = None,
        fuzzy_cutoff: float = 0.80,
    ) -> CardDef | None:
        """Resolve a card name (zh or en) using exact -> alias -> conservative fuzzy -> effect text fallback."""
        norm = normalize_text(raw_name)
        if norm:
            if exact := self.lookup_exact(raw_name):
                return exact

            # Conservative fuzzy match against names & aliases (avoid short 2-char false matches)
            if len(norm) >= 3:
                pool = list(self._exact_index.keys()) + list(self._alias_index.keys())
                matches = difflib.get_close_matches(norm, pool, n=1, cutoff=fuzzy_cutoff)
                if matches:
                    cand = self._exact_index.get(matches[0]) or self._alias_index.get(matches[0])
                    if cand is not None and (category_hint is None or cand.category == category_hint):
                        return cand

        # Fallback: high-confidence effect text match (handles dropped 2-char white headings like 机遇/威慑!)
        if effect_text:
            best_card: CardDef | None = None
            best_sim = 0.0
            for card in self.cards:
                if category_hint and category_hint != "unknown" and card.category != category_hint:
                    continue
                for lang in ("zh", "en"):
                    ref = card.effect_text.get(lang, "")
                    if not ref:
                        continue
                    sim = text_bigram_similarity(effect_text, ref)
                    if sim > best_sim:
                        best_sim = sim
                        best_card = card
            if best_card is not None and best_sim >= 0.62:
                return best_card

        return None

    def upsert(self, card: CardDef) -> str:
        """Idempotently insert or merge a CardDef by id. Returns 'inserted' | 'updated' | 'unchanged'."""
        existing = self.by_id.get(card.id)
        if existing is None:
            self.cards.append(card)
            self._rebuild_indices()
            return "inserted"
        if existing.to_dict() == card.to_dict():
            return "unchanged"
        idx = self.cards.index(existing)
        self.cards[idx] = card
        self._rebuild_indices()
        return "updated"


@dataclass
class UnknownQueueDeduper:
    """Multi-level deduplicator for unknown shop cards in live 3D UI.

    Prevents duplicate captures when short titles fail OCR or 3D backgrounds jitter:
      1. Normalized non-empty title guess
      2. Normalized effect text bigram similarity >= 0.72
      3. Perceptual color hash Hamming distance <= 10
      4. In-session (round, slot_index) cache
    """

    queue_path: Path
    entries: list[dict[str, Any]] = field(default_factory=list)
    _session_slots: set[tuple[int, int]] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.entries.extend(read_queue(self.queue_path))

    def reset_shop_session(self) -> None:
        self._session_slots.clear()

    @staticmethod
    def _matches(item: dict[str, Any], name: str, effect_text: str, color_phash: str) -> bool:
        # Reviewed records also identify cards when the same shop item reappears.
        if name and name == normalize_text(item.get("name_guess") or item.get("名称猜测") or ""):
            return True
        previous = item.get("effect_ocr") or item.get("OCR原文") or ""
        if effect_text and previous and text_bigram_similarity(effect_text, previous) >= 0.72:
            return True
        return hamming_distance_hex(color_phash, item.get("color_phash", "")) <= 10

    def is_duplicate(
        self,
        name_guess: str,
        effect_text: str,
        color_phash: str = "",
        round_num: int = 0,
        slot_index: int = -1,
    ) -> bool:
        if slot_index >= 0 and (round_num, slot_index) in self._session_slots:
            return True

        norm_name = normalize_text(name_guess)
        return any(self._matches(item, norm_name, effect_text, color_phash) for item in self.entries)

    def enqueue(
        self,
        *,
        name_guess: str,
        category_hint: str,
        price: int | None,
        effect_ocr: str,
        color_phash: str = "",
        round_num: int = 0,
        slot_index: int = -1,
        card_image_rel: str = "",
        locale: str = "zh_CN",
    ) -> dict[str, Any] | None:
        if self.is_duplicate(name_guess, effect_ocr, color_phash, round_num, slot_index):
            return None

        uid_src = f"{name_guess}|{compute_effect_fingerprint(effect_ocr)}|{color_phash}"
        short_id = hashlib.sha256(uid_src.encode("utf-8")).hexdigest()[:8]
        record = {
            "id": f"unk-{short_id}",
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "locale": locale,
            "round": round_num,
            "slot_index": slot_index,
            "name_guess": name_guess,
            "category_hint": category_hint,
            "price": price,
            "effect_ocr": effect_ocr,
            "color_phash": color_phash,
            "card_image_rel": card_image_rel,
            "status": "pending",
        }
        name = normalize_text(name_guess)
        if not append_record(
            self.queue_path, record, skip_if=lambda item: self._matches(item, name, effect_ocr, color_phash)
        ):
            self.entries = read_queue(self.queue_path)
            return None
        self.entries.append(record)
        if slot_index >= 0:
            self._session_slots.add((round_num, slot_index))
        return record
