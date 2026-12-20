"""Shop card border classification, RGB artwork icon matching, color pHash, and bilingual slot parsing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scarlet_gambit.data_loader import CardDatabase, LocalePack, normalize_text
from scarlet_gambit.engine.models import OwnedInformant, ShopOffer
from .cards_vision import normalize_to_logical_1080p
from .generic_card_parser import parse_generic_card
from .coordinates import (
    SHOP_PORTRAIT_REL,
    SHOP_PRICE_BTN_REL,
    SHOP_RARITY_REL,
    SHOP_SLOT_BOXES,
    SHOP_TITLE_REL,
    get_informant_slot_center,
)

from scarlet_gambit.paths import resource_path

REPO_ROOT = resource_path()
DEFAULT_ICON_BANK_PATH = resource_path("data", "templates", "card_icons.npz")
DEFAULT_HUD_DIGITS_PATH = resource_path("data", "templates", "hud_digits.npz")

ICON_W = 48
ICON_H = 64
HUD_DIGIT_W = 14
HUD_DIGIT_H = 18

SOLD_OUT_MARKERS = (
    "暂无道具",
    "暫无道具",
    "已售罄",
    "售罄",
    "soldout",
    "noitems",
    "unavailable",
)


def _normalize_hud_digit(bin_patch: np.ndarray) -> np.ndarray:
    h, w = bin_patch.shape[:2]
    nw = max(1, min(HUD_DIGIT_W, int(round(w * HUD_DIGIT_H / float(max(1, h))))))
    resized = cv2.resize((bin_patch > 0).astype(np.uint8) * 255, (nw, HUD_DIGIT_H), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((HUD_DIGIT_H, HUD_DIGIT_W), dtype=np.float32)
    ox = (HUD_DIGIT_W - nw) // 2
    canvas[:, ox : ox + nw] = resized.astype(np.float32) / 255.0
    return canvas


class HudDigitBank:
    """Pure visual 0-9 digit reader for HUD clue balance (immune to WinRT dropping single digits)."""

    def __init__(self, features: np.ndarray, labels: list[str]):
        self.features = np.asarray(features, dtype=np.float32)
        self.labels = [str(x) for x in labels]

    @classmethod
    def load(cls, path: Path = DEFAULT_HUD_DIGITS_PATH) -> "HudDigitBank | None":
        if not path.exists():
            return None
        z = np.load(str(path), allow_pickle=False)
        return cls(z["features"], [str(x) for x in z["labels"]])

    def save(self, path: Path = DEFAULT_HUD_DIGITS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(path),
            features=self.features.astype(np.float32),
            labels=np.array(self.labels),
        )

    def read_number_in_roi(
        self,
        rgb1080: np.ndarray,
        roi_box: tuple[int, int, int, int],
        threshold: int = 140,
        max_rmse: float = 0.36,
        min_h: int = 12,
        max_h: int = 26,
    ) -> int | None:
        if len(self.labels) == 0:
            return None
        x0, y0, x1, y1 = roi_box
        patch = rgb1080[y0:y1, x0:x1]
        if patch.size == 0:
            return None
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        mask = (gray > threshold).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        comps: list[tuple[int, int, int, int]] = []
        for j in range(1, n):
            cx, cy, cw, ch, area = stats[j]
            if min_h <= ch <= max_h and 4 <= cw <= 20 and area >= 25:
                comps.append((int(cx), int(cy), int(cw), int(ch)))
        if not comps:
            return None
        comps.sort(key=lambda c: c[0])
        # Keep only the first contiguous digit group (avoid grabbing unrelated icons far to the right)
        group = [comps[0]]
        for c in comps[1:]:
            prev = group[-1]
            if c[0] - (prev[0] + prev[2]) <= 10 and abs(c[1] - prev[1]) <= 4:
                group.append(c)
            else:
                break

        digits: list[str] = []
        for cx, cy, cw, ch in group:
            feat = _normalize_hud_digit(mask[cy : cy + ch, cx : cx + cw])
            dists = np.sqrt(np.mean((self.features - feat) ** 2, axis=(1, 2)))
            best_i = int(np.argmin(dists))
            if float(dists[best_i]) > max_rmse:
                return None
            digits.append(self.labels[best_i])
        try:
            return int("".join(digits))
        except ValueError:
            return None


def read_clue_balance_visual(
    frame_rgb: np.ndarray | None,
    digit_bank: HudDigitBank | None,
) -> int | None:
    """Read top-left clue balance directly from pixels (works for 0..999 across shop & in-game)."""
    if frame_rgb is None or digit_bank is None:
        return None
    rgb1080 = normalize_to_logical_1080p(frame_rgb)
    return digit_bank.read_number_in_roi(rgb1080, (340, 42, 465, 82))


def read_victory_clue_gain_visual(
    frame_rgb: np.ndarray | None,
    digit_bank: HudDigitBank | None,
) -> int | None:
    """Read total clue gain digit(s) on the right side of the victory / finale_choice panel."""
    if frame_rgb is None or digit_bank is None:
        return None
    rgb1080 = normalize_to_logical_1080p(frame_rgb)
    val = digit_bank.read_number_in_roi(rgb1080, (1540, 435, 1680, 485), threshold=145, max_rmse=0.45, min_h=14, max_h=28)
    if val is not None and 1 <= val <= 40:
        return val
    return None


def classify_card_border_category(portrait_rgb: np.ndarray) -> str:
    """Classify shop card category purely from portrait frame border color (language-agnostic).

    Calibrated on real shop cards:
      - Silver border (high low-saturation ratio, 0 red, 0 gold) -> 'informant'
      - Gold border   (gold_ratio >= 0.18, low red)             -> 'lager'
      - Red border    (red_ratio  >= 0.18, low gold)            -> 'seal'
    """
    if portrait_rgb is None or portrait_rgb.size == 0:
        return "unknown"
    h, w = portrait_rgb.shape[:2]
    if h < 40 or w < 40:
        return "unknown"

    t = max(8, int(h * 0.11))
    b = max(8, int(h * 0.11))
    lx = max(4, int(w * 0.10))
    rx = max(lx + 1, int(w * 0.90))
    top_strip = portrait_rgb[2 : 2 + t, lx:rx]
    bot_strip = portrait_rgb[max(0, h - b - 4) : max(1, h - 4), lx:rx]
    strip = np.concatenate([top_strip.reshape(-1, 3), bot_strip.reshape(-1, 3)], axis=0)
    hsv = cv2.cvtColor(strip.reshape(1, -1, 3), cv2.COLOR_RGB2HSV)[0]
    bright = hsv[hsv[:, 2] > 80]
    if len(bright) < 20:
        return "unknown"

    H, S = bright[:, 0], bright[:, 1]
    red_r = float((((H >= 155) | (H <= 12)) & (S > 85)).mean())
    gold_r = float(((H >= 14) & (H <= 38) & (S > 65)).mean())
    silv_r = float((S < 45).mean())

    if red_r >= 0.18 and red_r > gold_r * 1.5:
        return "seal"
    if gold_r >= 0.18 and gold_r > red_r * 1.5:
        return "lager"
    if silv_r >= 0.65 and red_r < 0.10 and gold_r < 0.10:
        return "informant"
    return "unknown"


def compute_color_phash(rgb: np.ndarray) -> str:
    """Compute a 64-bit color-sensitive perceptual hash (32-bit luma dHash + 32-bit chroma hash)."""
    if rgb is None or rgb.size == 0:
        return ""
    small = cv2.resize(rgb, (9, 8), interpolation=cv2.INTER_AREA)
    ycrcb = cv2.cvtColor(small, cv2.COLOR_RGB2YCrCb)
    y = ycrcb[:, :, 0]
    # 32-bit horizontal gradient on top/bottom sampled rows + 32-bit Cr/Cb color quadrant sign
    bits = 0
    bit_i = 0
    # 4x8 = 32 luma gradient bits
    for r in range(0, 8, 2):
        for c in range(8):
            if int(y[r, c + 1]) > int(y[r, c]):
                bits |= 1 << bit_i
            bit_i += 1
    # 16 Cr + 16 Cb bits on 4x4 downsampled grid
    c4 = cv2.resize(rgb, (4, 4), interpolation=cv2.INTER_AREA)
    c4_ycc = cv2.cvtColor(c4, cv2.COLOR_RGB2YCrCb)
    for ch in (1, 2):
        plane = c4_ycc[:, :, ch]
        med = float(np.median(plane))
        for r in range(4):
            for c in range(4):
                if float(plane[r, c]) > med:
                    bits |= 1 << bit_i
                bit_i += 1
    return f"{bits:016x}"


def _extract_icon_feature(portrait_rgb: np.ndarray) -> np.ndarray:
    """Extract normalized 48x64 RGB artwork feature focused on inner art (avoiding outer glow jitter)."""
    h, w = portrait_rgb.shape[:2]
    # Trim 10% outer margin to reduce 3D table background bleed
    x0, x1 = int(w * 0.08), int(w * 0.92)
    y0, y1 = int(h * 0.08), int(h * 0.92)
    inner = portrait_rgb[y0:y1, x0:x1]
    if inner.size == 0:
        inner = portrait_rgb
    resized = cv2.resize(inner, (ICON_W, ICON_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return resized


class CardIconBank:
    """Visual card artwork template matcher (distinguishes cards & colored crown gems even when OCR drops titles)."""

    def __init__(self, features: np.ndarray, card_ids: list[str], categories: list[str]):
        self.features = np.asarray(features, dtype=np.float32)  # shape (N, ICON_H, ICON_W, 3)
        self.card_ids = [str(x) for x in card_ids]
        self.categories = [str(x) for x in categories]

    @classmethod
    def load(cls, path: Path = DEFAULT_ICON_BANK_PATH) -> "CardIconBank | None":
        if not path.exists():
            return None
        z = np.load(str(path), allow_pickle=False)
        return cls(z["features"], [str(x) for x in z["card_ids"]], [str(x) for x in z["categories"]])

    def save(self, path: Path = DEFAULT_ICON_BANK_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(path),
            features=self.features.astype(np.float32),
            card_ids=np.array(self.card_ids),
            categories=np.array(self.categories),
        )

    def match(
        self,
        portrait_rgb: np.ndarray,
        category_hint: str | None = None,
        max_rmse: float = 0.14,
        min_margin: float = 0.015,
    ) -> dict[str, Any] | None:
        """Match cropped portrait RGB against icon bank using RGB RMSE (sensitive to gem colors!)."""
        if len(self.card_ids) == 0:
            return None
        feat = _extract_icon_feature(portrait_rgb)
        best_id, best_d = None, float("inf")
        second_id, second_d = None, float("inf")

        for i, cid in enumerate(self.card_ids):
            if category_hint and category_hint != "unknown" and self.categories[i] != category_hint:
                continue
            diff = feat - self.features[i]
            # Weight color channel differences heavily so red/gold/purple/blue crown gems stand out
            rmse = float(np.sqrt(np.mean(diff * diff)))
            if rmse < best_d:
                if best_id is not None and best_id != cid:
                    second_id, second_d = best_id, best_d
                best_id, best_d = cid, rmse
            elif cid != best_id and rmse < second_d:
                second_id, second_d = cid, rmse

        if best_id is None:
            return None
        margin = second_d - best_d if second_id is not None else 1.0
        ok = bool(best_d <= max_rmse and margin >= min_margin)
        return {
            "card_id": best_id,
            "rmse": best_d,
            "second_id": second_id,
            "margin": margin,
            "ok": ok,
        }


def prepare_upscaled_ocr_crop(rgb: np.ndarray, scale: int = 2) -> np.ndarray:
    """Upscale & mildly sharpen a cropped UI region (titles/prices/clues) for higher WinRT OCR accuracy."""
    if rgb is None or rgb.size == 0:
        return rgb
    h, w = rgb.shape[:2]
    up = cv2.resize(rgb, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    # Mild unsharp mask to crisp white text on dark background
    blur = cv2.GaussianBlur(up, (0, 0), 1.0)
    sharp = cv2.addWeighted(up, 1.35, blur, -0.35, 0)
    return sharp


def _line_center(line: dict[str, Any]) -> tuple[float, float, float, float]:
    words = line.get("words") or []
    if words:
        xs = [w["x"] for w in words]
        ys = [w["y"] for w in words]
        x2s = [w["x"] + w["w"] for w in words]
        y2s = [w["y"] + w["h"] for w in words]
        x0, y0, x1, y1 = min(xs), min(ys), max(x2s), max(y2s)
        return (x0 + x1) / 2.0, (y0 + y1) / 2.0, float(x0), float(y0)
    return float(line.get("cx", 0)), float(line.get("cy", 0)), float(line.get("x", 0)), float(line.get("y", 0))


def _extract_price_from_button_text(text: str) -> int | None:
    """Parse shop button price robustly (handles OCR noise like '杰1了购头' -> 11 or '杰5》购头' -> 5)."""
    if not text:
        return None
    cleaned = text.replace("了", "1").replace("I", "1").replace("l", "1").replace("O", "0").replace("o", "0")
    # Remove known button word characters before scanning digits
    cleaned = re.sub(r"[购买头入PurchaseBuy|｜》>《<，,。.杰]+", " ", cleaned)
    nums = [int(m) for m in re.findall(r"\d+", cleaned)]
    # Valid shop item prices in Scarlet Gambit are 1..30
    valid = [n for n in nums if 1 <= n <= 30]
    if valid:
        # Prefer 2-digit or first valid token; guard against leading '0' OCR artifact like '03' -> 3
        return valid[0]
    return None


def _is_rarity_or_noise_line(text: str, locales: list[LocalePack]) -> bool:
    norm = normalize_text(text)
    if not norm:
        return True
    for loc in locales:
        if loc.detect_rarity(text) is not None and len(norm) <= 8:
            return True
        for prefix in loc.ui.get("seal_counter_prefix", []):
            if normalize_text(prefix) in norm:
                return True
        for buy_word in loc.ui.get("purchase", []):
            if normalize_text(buy_word) in norm and len(norm) <= 10:
                return True
    # Pure punctuation / digits / OCR icon noise like "《0一"
    if re.fullmatch(r"[0-9一二oO《》<>]+", norm):
        return True
    return False


def parse_shop_offers(
    ocr_lines: list[dict[str, Any]],
    card_db: CardDatabase,
    locales: list[LocalePack],
    frame_rgb: np.ndarray | None = None,
    icon_bank: CardIconBank | None = None,
) -> list[ShopOffer]:
    """Parse the 4 shop slots using hybrid OCR + border color + optional RGB artwork matching.

    Fixes legacy shop bugs:
      - Restricts title extraction strictly to the left title column (avoids right-aligned rarity tags)
      - Recognizes all rarities including '至高' / 'Supreme' and strips '《0一普通' noise
      - Extracts Editions (Fear/Cunning/Delight/Fated) cleanly onto ShopOffer
      - Uses border color + RGB artwork icon matcher + effect-text fallback when 2-char titles drop
    """
    rgb1080 = normalize_to_logical_1080p(frame_rgb) if frame_rgb is not None else None
    offers: list[ShopOffer] = []

    for slot_idx, (sx0, sy0, sx1, sy1) in enumerate(SHOP_SLOT_BOXES):
        slot_lines: list[tuple[float, float, float, float, str]] = []
        for ln in ocr_lines:
            txt = (ln.get("text") or "").strip()
            if not txt:
                continue
            cx, cy, x0, y0 = _line_center(ln)
            if sx0 - 10 <= cx <= sx1 + 10 and sy0 - 10 <= cy <= sy1 + 15:
                slot_lines.append((cx, cy, x0, y0, txt))

        # Portrait visual cues (border category + RGB icon matcher)
        border_cat = "unknown"
        icon_match: dict[str, Any] | None = None
        if rgb1080 is not None:
            px0, py0, px1, py1 = SHOP_PORTRAIT_REL
            portrait = rgb1080[sy0 + py0 : sy0 + py1, sx0 + px0 : sx0 + px1]
            border_cat = classify_card_border_category(portrait)
            if icon_bank is not None:
                icon_match = icon_bank.match(portrait, category_hint=border_cat if border_cat != "unknown" else None)

        # Partition OCR lines into title column, button region, and effect body
        tx0, ty0, tx1, ty1 = SHOP_TITLE_REL
        bx0, by0, bx1, by1 = SHOP_PRICE_BTN_REL

        title_candidates: list[tuple[float, str]] = []
        button_texts: list[str] = []
        body_texts: list[str] = []

        for cx, cy, x0, y0, txt in sorted(slot_lines, key=lambda item: (item[3], item[2])):
            rel_x = x0 - sx0
            rel_cx = cx - sx0
            rel_cy = cy - sy0

            if rel_cy >= by0 - 8 and rel_cx >= bx0 - 40:
                button_texts.append(txt)
                continue

            if _is_rarity_or_noise_line(txt, locales):
                continue

            # Title strictly in the left column & top band of text pane
            if rel_cy <= ty1 + 12 and rel_x <= tx1 - 20 and rel_cx <= tx1 + 25:
                # Strip leading OCR bullets like "》三位之冠"
                clean_title = re.sub(r"^[》>《<·•\-\s]+", "", txt).strip()
                if clean_title:
                    title_candidates.append((rel_cy, clean_title))
                continue

            body_texts.append(txt)

        if not title_candidates and not body_texts and not button_texts and border_cat == "unknown":
            # Slot is empty / sold out
            offers.append(
                ShopOffer(slot_index=slot_idx, card_id=None, category="unknown", price=0, sold_out=True)
            )
            continue

        # Explicit sold-out detection ("暂无道具" / "暫无道具" / "Sold Out" or empty slot with no button & no card frame)
        joined_slot_norm = normalize_text(" ".join([t for _, t in title_candidates] + body_texts + button_texts))
        sold_out_confirmed = any(mk in joined_slot_norm for mk in SOLD_OUT_MARKERS)
        if sold_out_confirmed or (
            not button_texts and border_cat == "unknown" and rgb1080 is not None
        ):
            offers.append(
                ShopOffer(
                    slot_index=slot_idx,
                    card_id=None,
                    category="unknown",
                    price=0,
                    sold_out=True,
                    sold_out_confirmed=sold_out_confirmed,
                )
            )
            continue

        # Check sold-out: no purchase button text and no price
        price = None
        for bt in button_texts:
            price = _extract_price_from_button_text(bt)
            if price is not None:
                break

        raw_title = title_candidates[0][1] if title_candidates else ""
        if len(title_candidates) > 1:
            # Never drop the first effect-body line if its y sits near the bottom of the title band
            body_texts = [t for _, t in title_candidates[1:]] + body_texts
        # Guard: if title accidentally got glued with rarity like "辐射 《0一普通", strip right part
        for loc in locales:
            for rwords in loc.rarities.values():
                for rw in rwords:
                    if rw in raw_title and len(raw_title) > len(rw):
                        raw_title = re.sub(rf"[《<0-9一\-—\s]*{re.escape(rw)}.*$", "", raw_title).strip()

        full_body = " ".join(body_texts)
        full_slot_text = " ".join([raw_title, full_body])

        # Resolve card identity BEFORE edition description fallbacks so Wax Seals don't false-trigger edition tags
        # 1. Exact/alias/fuzzy lookup on title + effect text
        card_def = card_db.lookup(
            raw_title,
            effect_text=full_body,
            category_hint=border_cat if border_cat != "unknown" else None,
        )
        # 2. If OCR missed title or failed lookup, use RGB artwork icon bank!
        if card_def is None and icon_match and icon_match["ok"]:
            card_def = card_db.get(icon_match["card_id"])
        # 3. Generic bilingual rule compiler: auto-parse unseen cards directly from effect text
        if card_def is None and full_body:
            det_rarity = "common"
            for loc in locales:
                r = loc.detect_rarity(full_slot_text)
                if r:
                    det_rarity = r
                    break
            dyn_card = parse_generic_card(
                raw_name=raw_title,
                effect_body=full_body,
                category_hint=border_cat,
                price=price,
                rarity=det_rarity,
                locales=locales,
            )
            if dyn_card is not None:
                card_def = card_db.register_dynamic(dyn_card)

        category = card_def.category if card_def else border_cat
        if category == "unknown":
            # Text heuristic fallback when no frame image is supplied (OCR-only offline tests)
            if any(k in full_slot_text for k in ("拉格", "Lager")):
                category = "lager"
            elif any(
                k in full_slot_text
                for k in ("印记", "转换为", "摧毁最多", "选定传闻", "Insignia", "Convert", "Destroy")
            ) or ("selected card" in full_slot_text.lower()):
                category = "seal"
            elif any(k in full_slot_text for k in ("之冠", "知情者", "Crown", "Informant")):
                category = "informant"

        # Detect editions & Fated tag across all locales (+ description fallbacks when WinRT drops colored keywords)
        editions: list[str] = []
        for loc in locales:
            for ed in loc.detect_editions(full_slot_text):
                if ed not in editions:
                    editions.append(ed)

        slot_norm = normalize_text(full_slot_text)
        body_compact = re.sub(r"\s+", "", full_body)
        fated = "fated" in editions
        if not fated and (
            any(
                k in slot_norm
                for k in (
                    "无法卖出或摧毁",
                    "无法卖出",
                    "无氵去卖出",
                    "卖出或摧毁",
                    "卖出或港毁",
                    "cannotbesold",
                    "cannotbedestroyed",
                )
            )
            or ("卖出" in slot_norm and ("摧毁" in slot_norm or "港毁" in slot_norm or "无" in slot_norm))
        ):
            fated = True

        if "ecstatic" not in editions and (
            any(
                k in slot_norm
                for k in ("知情者上限+1", "知情者数量上限+1", "informantslot", "+1informantslot")
            )
            or bool(re.search(r"知情者(?:数量)?上限[+十]\s*1", body_compact))
        ):
            editions.append("ecstatic")

        if category != "seal":
            if "delight" not in editions and (
                "愉悦" in slot_norm
                or bool(re.search(r"[:：]\s*[×xX]\s*1\.5\s*可信度", body_compact))
            ):
                editions.append("delight")
            if "cunning" not in editions and (
                "狡猾" in slot_norm
                or bool(re.search(r"[:：]\s*[+十]\s*10\s*可信度", body_compact))
            ):
                editions.append("cunning")
            if "fear" not in editions and (
                "恐惧" in slot_norm
                or bool(re.search(r"[:：]\s*(?:传[闻闾园][+十]\s*50|[+十]\s*50\s*传[闻闾园])", body_compact))
            ):
                editions.append("fear")

        scoring_edition = next(
            (e for e in ("ecstatic", "delight", "cunning", "fear") if e in editions),
            None,
        )
        if category == "seal":
            # Wax Seals cannot carry Informant editions or Fated tags (e.g. Pretense's own effect mentions '狡猾')
            scoring_edition = None
            fated = False

        # Price sanity validation against known base_price + edition markup
        if card_def is not None and card_def.base_price is not None:
            markup = {"fear": 2, "cunning": 3, "delight": 5, "ecstatic": 5}.get(scoring_edition or "", 0)
            expected_price = card_def.base_price + markup
            if price is None:
                price = expected_price
            elif expected_price >= 8 and price <= 2:
                # Guard against 2-digit OCR truncation (e.g., "11" misread as "1" on 孤行之冠!)
                price = expected_price

        if price is None:
            price = 3 if category in ("lager", "seal") else 5

        sold_out = (not button_texts) and (not raw_title) and (not body_texts)
        offers.append(
            ShopOffer(
                slot_index=slot_idx,
                card_id=card_def.id if card_def else None,
                category=category,
                price=price,
                edition=scoring_edition,
                fated=fated,
                raw_name=raw_title or (card_def.display_name("zh") if card_def else ""),
                sold_out=sold_out,
            )
        )

    return offers


# Vertical offset between shop left-bar (y=278) and in-game combat left-bar (y=193)
_COMBAT_INFORMANT_Y_OFFSET = -85

_RX_CUR_MUL_MULT = re.compile(
    r"(?:当前可信度|current\s*integrity|current\s*mult)[^\d×xX*+]*[×xX*]\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RX_CUR_ADD_MULT = re.compile(
    r"(?:当前可信度|current\s*integrity|current\s*mult)[^\d+]*[+十]\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RX_CUR_ADD_CHIPS = re.compile(
    r"(?:当前传[闻闾园]|current\s*rumor|current\s*chips?)[^\d+]*[+十]\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def detect_fated_informant_slots(
    frame_rgb: np.ndarray | None,
    total_owned: int,
    *,
    in_shop: bool = True,
) -> dict[int, bool]:
    """Visually detect the purple hourglass Fated badge beside each owned Informant slot (<1ms).

    Calibrated on live 1080p frames (both shop and combat):
      - Non-fated slot patch (x=254..284, cy-20..cy+20): white <= 0.02, purple == 0.00
      - Fated hourglass badge: white ~ 0.09, purple ~ 0.21..0.27, bright ~ 0.17..0.21
    """
    if frame_rgb is None or total_owned <= 0:
        return {}
    rgb1080 = normalize_to_logical_1080p(frame_rgb)
    h, w = rgb1080.shape[:2]
    if h < 600 or w < 400:
        return {}
    hsv = cv2.cvtColor(rgb1080, cv2.COLOR_RGB2HSV)
    y_shift = 0 if in_shop else _COMBAT_INFORMANT_Y_OFFSET
    out: dict[int, bool] = {}
    for idx in range(total_owned):
        center = get_informant_slot_center(idx, total_owned)
        if center is None:
            continue
        cy = center[1] + y_shift
        y0, y1 = max(0, cy - 20), min(h, cy + 20)
        x0, x1 = 254, 284
        if y1 <= y0 or x1 <= x0:
            continue
        patch = hsv[y0:y1, x0:x1]
        white_r = float(((patch[:, :, 1] < 60) & (patch[:, :, 2] > 180)).mean())
        purple_r = float(
            (
                (patch[:, :, 0] >= 125)
                & (patch[:, :, 0] <= 170)
                & (patch[:, :, 1] >= 25)
                & (patch[:, :, 2] >= 55)
            ).mean()
        )
        bright_r = float((patch[:, :, 2] > 140).mean())
        out[idx] = bool(white_r >= 0.045 and purple_r >= 0.10 and bright_r >= 0.08)
    return out


def parse_informant_popup(
    ocr_lines: list[dict[str, Any]],
    card_db: CardDatabase,
    locales: list[LocalePack],
) -> OwnedInformant | None:
    """Parse an owned Informant's live detail popup (name, rules, edition, Fated, and current stacks)."""
    if not ocr_lines:
        return None
    positioned: list[tuple[float, str]] = []
    for ln in ocr_lines:
        txt = str(ln.get("text") or "").strip()
        if not txt:
            continue
        words = ln.get("words") or []
        if words:
            cy = sum(float(w.get("y", 0)) + float(w.get("h", 0)) * 0.5 for w in words) / len(words)
        else:
            cy = 0.0
        positioned.append((cy, txt))
    if not positioned:
        return None
    positioned.sort(key=lambda t: t[0])

    # Drop sell pill text ("出售" / "Sell" / lone digits) that may sit at the top edge
    cleaned: list[str] = []
    for _, txt in positioned:
        norm = normalize_text(txt)
        if not norm or norm in ("出售", "sell") or re.fullmatch(r"\d+", norm):
            continue
        cleaned.append(txt)
    if not cleaned:
        return None

    raw_title = ""
    body_lines: list[str] = []
    for txt in cleaned:
        if _is_rarity_or_noise_line(txt, locales):
            continue
        if not raw_title:
            raw_title = txt
        else:
            body_lines.append(txt)

    if not raw_title:
        return None

    full_body = " ".join(body_lines)
    full_text = " ".join([raw_title, full_body])
    card_def = card_db.lookup(raw_title, effect_text=full_body, category_hint="informant")
    if card_def is None and full_body:
        det_rarity = "common"
        for loc in locales:
            r = loc.detect_rarity(full_text)
            if r:
                det_rarity = r
                break
        dyn = parse_generic_card(
            raw_name=raw_title,
            effect_body=full_body,
            category_hint="informant",
            price=None,
            rarity=det_rarity,
            locales=locales,
        )
        if dyn is not None:
            card_def = card_db.register_dynamic(dyn)
    if card_def is None:
        return None

    # Editions & Fated detection
    editions: list[str] = []
    for loc in locales:
        for ed in loc.detect_editions(full_text):
            if ed not in editions:
                editions.append(ed)
    slot_norm = normalize_text(full_text)
    body_compact = re.sub(r"\s+", "", full_body)
    fated = "fated" in editions or any(
        k in slot_norm
        for k in ("无法卖出或摧毁", "无法卖出", "cannotbesold", "cannotbedestroyed")
    )
    if "ecstatic" not in editions and (
        "知情者上限+1" in slot_norm or "informantslot" in slot_norm
    ):
        editions.append("ecstatic")
    if "delight" not in editions and (
        "愉悦" in slot_norm or bool(re.search(r"[:：]\s*[×xX]\s*1\.5\s*可信度", body_compact))
    ):
        editions.append("delight")
    if "cunning" not in editions and (
        "狡猾" in slot_norm or bool(re.search(r"[:：]\s*[+十]\s*10\s*可信度", body_compact))
    ):
        editions.append("cunning")
    if "fear" not in editions and (
        "恐惧" in slot_norm or bool(re.search(r"[:：]\s*(?:传[闻闾园][+十]\s*50|[+十]\s*50\s*传[闻闾园])", body_compact))
    ):
        editions.append("fear")
    scoring_edition = next((e for e in ("ecstatic", "delight", "cunning", "fear") if e in editions), None)

    # Current live scaled stacks (e.g. "当前传闻 +45", "当前可信度 +16", "当前可信度 ×1.6")
    scaled_chips = 0.0
    scaled_mult = 0.0
    scaled_mul_mult = 1.0
    m_mul = _RX_CUR_MUL_MULT.search(full_body)
    if m_mul:
        try:
            scaled_mul_mult = max(1.0, float(m_mul.group(1)))
        except ValueError:
            pass
    else:
        m_add_m = _RX_CUR_ADD_MULT.search(full_body)
        if m_add_m:
            try:
                scaled_mult = max(0.0, float(m_add_m.group(1)))
            except ValueError:
                pass
    m_add_c = _RX_CUR_ADD_CHIPS.search(full_body)
    if m_add_c:
        try:
            scaled_chips = max(0.0, float(m_add_c.group(1)))
        except ValueError:
            pass

    return OwnedInformant(
        card_id=card_def.id,
        edition=scoring_edition,
        fated=fated,
        scaled_chips=scaled_chips,
        scaled_mult=scaled_mult,
        scaled_mul_mult=scaled_mul_mult,
        buy_price=int(card_def.base_price or 4),
    )
