#!/usr/bin/env python3
"""Builds data/templates/glyphs.npz, data/card_icons/*.png, and data/templates/card_icons.npz.

Extracts compact, zero-UID card artwork icons from local pending captures and local shop
screenshots (ignored by Git) so the hybrid vision matcher can identify cards visually
even when OCR drops short titles or runs on an untranslated locale.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scarlet_gambit.data_loader import CardDatabase
from scarlet_gambit.vision.cards_vision import load_rgb_image, normalize_to_logical_1080p
from scarlet_gambit.vision.coordinates import SHOP_PORTRAIT_REL, SHOP_SLOT_BOXES
from scarlet_gambit.vision.shop_vision import (
    CardIconBank,
    HudDigitBank,
    _extract_icon_feature,
    _normalize_hud_digit,
    classify_card_border_category,
)

LEGACY_TEMPLATES_DIR = REPO_ROOT / "自动化" / "templates"
TARGET_TEMPLATES_DIR = REPO_ROOT / "data" / "templates"
CARD_ICONS_DIR = REPO_ROOT / "data" / "card_icons"

# Verified mapping from local pending *_card.png screenshots to canonical v2 card IDs
PENDING_CARD_SOURCES: list[tuple[str, str]] = [
    ("inf_rhythm_crown", "数据库/待识别/截图/20261217_154349_c01ff808_card.png"),
    ("inf_radiation", "数据库/待识别/截图/20261217_154509_679f8493_card.png"),
    ("seal_data_leak", "数据库/待识别/截图/20261217_154509_7a4e418a_card.png"),
    ("inf_bloodline_crown", "数据库/待识别/截图/20261217_155013_2d8ef439_card.png"),
    ("seal_opportunity", "数据库/待识别/截图/20261217_155013_e79ae39a_card.png"),
    ("inf_asceticism", "数据库/待识别/截图/20261217_155051_d842fbb2_card.png"),
    ("lager_five_moons", "数据库/待识别/截图/20261217_155051_49bdca60_card.png"),
    ("inf_betrayer", "数据库/待识别/截图/20261217_155216_2b91c396_card.png"),
    ("inf_debut", "数据库/待识别/截图/20261217_155216_2a40cafa_card.png"),
    ("inf_complete_set", "数据库/待识别/截图/20261217_155301_fb0a1073_card.png"),
    ("seal_empowerment", "数据库/待识别/截图/20261217_155301_71756015_card.png"),
    ("inf_unicorn_crown", "数据库/待识别/截图/20261217_155409_3fb81672_card.png"),
    ("seal_offering", "数据库/待识别/截图/20261217_155623_a74cc469_card.png"),
    ("seal_verdant_growth", "数据库/待识别/截图/20261217_155657_e3facb84_card.png"),
    ("inf_higher_education", "数据库/待识别/截图/20261217_155737_5e95838e_card.png"),
    ("inf_gemini_chips_crown", "数据库/待识别/截图/20261217_155737_471683af_card.png"),
    ("inf_succession_crown", "数据库/待识别/截图/20261217_155851_41a7e674_card.png"),
    ("inf_shared_joy_crown", "数据库/待识别/截图/20261217_155931_4792b5a9_card.png"),
    ("inf_discarded_crown", "数据库/待识别/截图/20261217_160109_739a5720_card.png"),
    ("inf_favor_crown", "数据库/待识别/截图/20261217_160211_b6f82d7f_card.png"),
    ("seal_deterrence", "数据库/待识别/截图/20261217_160307_c0bc0365_card.png"),
]

# Verified slots from full shop screenshots in 记录/截图/ (zero UID in cropped card portrait!)
SHOP_SLOT_SOURCES: list[tuple[str, str, int]] = [
    ("inf_frost_crown", "记录/截图/020_回合3商店_8线索.png", 0),
    ("lager_golden", "记录/截图/020_回合3商店_8线索.png", 2),
    ("seal_moonlight_fervour", "记录/截图/020_回合3商店_8线索.png", 3),
    ("inf_heir_crown", "记录/截图/045_回合7商店_14线索.png", 0),
    ("inf_triad_crown", "记录/截图/045_回合7商店_14线索.png", 1),
    ("lager_triple_brew", "记录/截图/045_回合7商店_14线索.png", 2),
    ("seal_decay", "记录/截图/045_回合7商店_14线索.png", 3),
    ("inf_bandit", "记录/截图/006_回合1商店.png", 0),
    ("inf_multitude_crown", "记录/截图/006_回合1商店.png", 1),
    ("lager_unity", "记录/截图/006_回合1商店.png", 2),
    ("seal_ascension", "记录/截图/006_回合1商店.png", 3),
    ("inf_public_trust_crown", "记录/截图/014_回合2商店_7线索.png", 0),
    ("inf_crescent_crown", "记录/截图/014_回合2商店_7线索.png", 1),
    ("lager_quadra", "记录/截图/014_回合2商店_7线索.png", 2),
    ("seal_pretense", "记录/截图/014_回合2商店_7线索.png", 3),
    ("inf_gale_crown", "记录/截图/027_回合4商店_9线索.png", 0),
    ("inf_last_stand", "记录/截图/027_回合4商店_9线索.png", 1),
    ("inf_encore", "记录/截图/035_回合5商店_7线索.png", 0),
    ("inf_wax_collector", "记录/截图/035_回合5商店_7线索.png", 1),
    ("inf_bijection_crown", "记录/截图/040_回合6商店_11线索.png", 0),
    ("lager_solo", "记录/截图/040_回合6商店_11线索.png", 1),
    ("lager_ambrosia", "记录/截图/040_回合6商店_11线索.png", 2),
    ("seal_spout_wings", "记录/截图/040_回合6商店_11线索.png", 3),
]


def _save_png(rgb: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise RuntimeError(f"Failed to encode {out_path}")
    out_path.write_bytes(buf.tobytes())


def migrate_glyph_templates() -> None:
    TARGET_TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    for src_name, dst_name in [("glyphs.npz", "glyphs.npz"), ("index.json", "glyphs_index.json")]:
        src = LEGACY_TEMPLATES_DIR / src_name
        dst = TARGET_TEMPLATES_DIR / dst_name
        if src.exists():
            shutil.copy2(src, dst)
            print(f"Copied {src.relative_to(REPO_ROOT)} -> {dst.relative_to(REPO_ROOT)}")


def _crop_portrait_from_pending_card(card_rgb: np.ndarray) -> np.ndarray:
    h, w = card_rgb.shape[:2]
    # Exact 1px alignment with SHOP_PORTRAIT_REL (131x191):
    # Legacy left-col crop started at x=420 (w=575) -> frame starts at x=451-420=31
    # Legacy right-col crop started at x=975 (w=540) -> frame starts at x=991-975=16
    # Legacy top-row crop started at y=282 (h=218) -> frame starts at y=286-282=4
    # Legacy bottom-row crop started at y=497 (h=221) -> frame starts at y=508-497=11
    x0 = 31 if w >= 560 else 16
    y0 = 11 if h >= 220 else 4
    return card_rgb[y0 : min(h, y0 + 191), x0 : min(w, x0 + 131)]


def _crop_portrait_from_full_shop(full_rgb: np.ndarray, slot_idx: int) -> np.ndarray:
    rgb = normalize_to_logical_1080p(full_rgb)
    sx0, sy0, _, _ = SHOP_SLOT_BOXES[slot_idx]
    px0, py0, px1, py1 = SHOP_PORTRAIT_REL
    return rgb[sy0 + py0 : sy0 + py1, sx0 + px0 : sx0 + px1]


def _save_icon_bank(bank: CardIconBank, folder: Path) -> None:
    bank.save(folder / "card_icons.npz")
    metadata = [
        {"id": cid, "category": category, "icon": f"data/card_icons/{cid}.png"}
        for cid, category in zip(bank.card_ids, bank.categories)
    ]
    (folder / "card_icons_index.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def add_reviewed_slot(db: CardDatabase, card_id: str, source: Path, data: Path) -> None:
    """Register one confirmed shop-slot capture for all languages. Retain no text or source path."""
    card = db.get(card_id)
    if not card or card not in db.cards or not card_id.isascii() or not card_id.replace("_", "").isalnum():
        raise ValueError("Expected a catalog card ID")
    icons, templates = data / "card_icons", data / "templates"
    dest = icons / f"{card_id}.png"
    bank = CardIconBank.load(templates / "card_icons.npz")
    existing = set(bank.card_ids) if bank else set()
    if card_id in existing or dest.exists():
        raise ValueError("This card already has a portrait")
    if existing != {path.stem for path in icons.glob("*.png")}:
        raise ValueError("Check existing icons and bank before adding artwork")
    rgb = load_rgb_image(source)
    left, top, right, bottom = SHOP_SLOT_BOXES[0]
    if rgb.shape[:2] != (bottom-top, right-left):
        raise ValueError("Expected a single uncropped shop slot, not an entire screenshot")
    x, y, x1, y1 = SHOP_PORTRAIT_REL
    portrait = rgb[y:y1, x:x1]
    if classify_card_border_category(portrait) != card.category:
        raise ValueError("Portrait frame and catalog category differ")
    thumb = cv2.resize(portrait, (96, 128), interpolation=cv2.INTER_AREA)
    features = dict(zip(bank.card_ids, bank.features)) if bank else {}
    features[card_id] = _extract_icon_feature(thumb)
    ids = sorted(features)
    updated = CardIconBank(np.stack([features[i] for i in ids]), ids, [db.get(i).category for i in ids])
    match = updated.match(portrait)
    if not match or not match["ok"] or match["card_id"] != card_id:
        raise ValueError("Portrait is ambiguous or duplicates another card")
    _save_png(thumb, dest)
    _save_icon_bank(updated, templates)


def build_card_icon_bank() -> int:
    db = CardDatabase.load()
    CARD_ICONS_DIR.mkdir(parents=True, exist_ok=True)
    features: list[np.ndarray] = []
    card_ids: list[str] = []
    categories: list[str] = []
    saved_ids: set[str] = set()

    def register(card_id: str, portrait_rgb: np.ndarray) -> None:
        cdef = db.get(card_id)
        if not cdef:
            print(f"  [WARN] unknown card_id {card_id}, skipping")
            return
        if card_id in saved_ids:
            return
        # Save compact 96x128 RGB portrait thumbnail (~15-25 KiB, zero UID!)
        thumb = cv2.resize(portrait_rgb, (96, 128), interpolation=cv2.INTER_AREA)
        _save_png(thumb, CARD_ICONS_DIR / f"{card_id}.png")
        features.append(_extract_icon_feature(portrait_rgb))
        card_ids.append(card_id)
        categories.append(cdef.category)
        saved_ids.add(card_id)

    for cid, rel in PENDING_CARD_SOURCES:
        p = REPO_ROOT / rel
        if not p.is_file() or p.stat().st_size < 8:
            continue
        rgb = load_rgb_image(p)
        register(cid, _crop_portrait_from_pending_card(rgb))

    # Load from existing full shop screenshots if present locally
    for cid, rel, slot_idx in SHOP_SLOT_SOURCES:
        if cid in saved_ids:
            continue
        p = REPO_ROOT / rel
        if not p.exists():
            continue
        rgb = load_rgb_image(p)
        register(cid, _crop_portrait_from_full_shop(rgb, slot_idx))

    # Also support rebuilding directly from data/card_icons/*.png when local raw screenshots aren't present
    for png in sorted(CARD_ICONS_DIR.glob("*.png")):
        cid = png.stem
        if cid in saved_ids:
            continue
        cdef = db.get(cid)
        if not cdef:
            continue
        rgb = load_rgb_image(png)
        features.append(_extract_icon_feature(rgb))
        card_ids.append(cid)
        categories.append(cdef.category)
        saved_ids.add(cid)

    if features:
        bank = CardIconBank(np.stack(features, axis=0), card_ids, categories)
        _save_icon_bank(bank, TARGET_TEMPLATES_DIR)
        print(f"Built card icon bank: {len(card_ids)} unique card artwork icons -> data/templates/card_icons.npz")
    return len(card_ids)


HUD_DIGIT_SOURCES: list[tuple[str, str]] = [
    ("记录/截图/006_回合1商店.png", "25"),
    ("记录/截图/007_回合1商店_买强盗后.png", "16"),
    ("记录/截图/008_回合1商店_买同心拉格后_10线索.png", "10"),
    ("记录/截图/014_回合2商店_7线索.png", "7"),
    ("记录/截图/020_回合3商店_8线索.png", "8"),
    ("记录/截图/027_回合4商店_9线索.png", "9"),
    ("记录/截图/028_回合4商店_买最后一战后_3线索.png", "3"),
    ("记录/截图/029_回合4商店_买升格后_0线索.png", "0"),
    ("记录/截图/040_回合6商店_11线索.png", "11"),
    ("记录/截图/045_回合7商店_14线索.png", "14"),
]


def build_hud_digits_bank() -> int:
    features: list[np.ndarray] = []
    labels: list[str] = []
    for rel, expected in HUD_DIGIT_SOURCES:
        p = REPO_ROOT / rel
        if not p.exists():
            continue
        rgb = normalize_to_logical_1080p(load_rgb_image(p))
        roi = rgb[42:82, 340:465]
        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        mask = (gray > 140).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        comps = []
        for j in range(1, n):
            cx, cy, cw, ch, area = stats[j]
            if 12 <= ch <= 22 and 4 <= cw <= 18 and area >= 25:
                comps.append((int(cx), int(cy), int(cw), int(ch)))
        comps.sort(key=lambda c: c[0])
        if len(comps) != len(expected):
            continue
        for (cx, cy, cw, ch), digit in zip(comps, expected):
            features.append(_normalize_hud_digit(mask[cy : cy + ch, cx : cx + cw]))
            labels.append(digit)
    if features:
        bank = HudDigitBank(np.stack(features, axis=0), labels)
        bank.save(TARGET_TEMPLATES_DIR / "hud_digits.npz")
        print(f"Built HUD digit bank: {len(labels)} samples covering {sorted(set(labels))} -> data/templates/hud_digits.npz")
    return len(labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add-reviewed-slot", nargs=2, metavar=("CARD_ID", "SLOT_PNG"),
                        help="Add one reviewed catalog portrait from a local shop slot")
    args = parser.parse_args()
    if args.add_reviewed_slot:
        cid, source_path = args.add_reviewed_slot
        add_reviewed_slot(CardDatabase.load(), cid, Path(source_path), REPO_ROOT / "data")
        print(f"Registered artwork for {cid}")
    else:
        migrate_glyph_templates()
        build_card_icon_bank()
        build_hud_digits_bank()
