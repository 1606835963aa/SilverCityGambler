"""Shop card border classification, RGB artwork icon matching, color pHash, and bilingual slot parsing."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scarlet_gambit.data_loader import CardDatabase, CardDef, LocalePack, edition_markups, load_rules, normalize_text
from scarlet_gambit.engine.models import OwnedInformant, ShopOffer
from scarlet_gambit.engine.growth import GrowthRule, growth_rule
from .cards_vision import normalize_to_logical_1080p
from .generic_card_parser import normalize_rule, parse_generic_card, rule_metadata
from .coordinates import (
    MAX_INFORMANT_SLOTS,
    SHOP_PORTRAIT_REL,
    SHOP_PRICE_BTN_REL,
    SHOP_PRICE_DIGITS_REL,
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
        return self._read_mask(mask, min_h, max_h, max_rmse)

    def read_shop_price(self, rgb1080: np.ndarray, sx: int, sy: int) -> int | None:
        """Read only the numeric part of a price, including red unaffordable prices."""
        x0, y0, x1, y1 = SHOP_PRICE_DIGITS_REL
        crop = rgb1080[sy + y0:sy + y1, sx + x0:sx + x1]
        if not self.labels or not crop.size:
            return None
        red, green, blue = cv2.split(crop.astype(np.int16))
        disabled = (red > 100) & (red - green > 28) & (green > blue)
        light = crop.min(axis=2)

        def read(threshold: int) -> int | None:
            mask = (light > threshold) | disabled
            return self._read_mask(mask.astype(np.uint8), 11, 19, 0.40, require_complete=True)

        price = read(135)
        if price is not None or not _purchase_visible(rgb1080, sx, sy):
            return price
        # Resampling can thin strokes. Require agreement across brightness levels.
        lower = [value for cutoff in (130, 125, 115, 105) if (value := read(cutoff)) is not None]
        return lower[0] if len(lower) >= 2 and len(set(lower)) == 1 else None

    def _read_mask(
        self, mask: np.ndarray, min_h: int, max_h: int, max_rmse: float, *, require_complete: bool = False
    ) -> int | None:
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        comps: list[tuple[int, int, int, int]] = []
        ignored_area = 0
        for j in range(1, n):
            cx, cy, cw, ch, area = stats[j]
            if min_h <= ch <= max_h and 4 <= cw <= 20 and area >= 25:
                comps.append((int(cx), int(cy), int(cw), int(ch)))
            elif require_complete:
                ignored_area += int(area)
        if not comps:
            return None
        comps.sort(key=lambda c: c[0])
        if require_complete:
            if len(comps) > 2 or comps[0][0] > 9:
                return None
            # A disconnected stroke can turn a 9 into a 7, or hide a leading 1.
            if ignored_area >= 10:
                return None
        # Keep only the first contiguous digit group (avoid grabbing unrelated icons far to the right)
        group = [comps[0]]
        for c in comps[1:]:
            prev = group[-1]
            if c[0] - (prev[0] + prev[2]) <= 10 and abs(c[1] - prev[1]) <= 4:
                group.append(c)
            else:
                break

        if require_complete and len(group) != len(comps):
            return None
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


def clue_delta_visible(frame_rgb: np.ndarray | None) -> bool:
    """A red spend or gold gain temporarily replaces the white clue balance."""
    if frame_rgb is None:
        return False
    patch = normalize_to_logical_1080p(frame_rgb)[46:78, 347:415].astype(np.int16)
    red, green, blue = cv2.split(patch)
    spend = (red > 100) & (red > green * 1.4) & (red > blue * 1.35)
    gain = (red > 130) & (green > 113) & (red - blue > 42)
    return np.count_nonzero(spend | gain) >= 20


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
        max_rmse: float = 0.040,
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


def red_book_pixels(patch: np.ndarray) -> int:
    red, green, blue = cv2.split(patch.astype(np.int16))
    return int(np.count_nonzero((red > 60) & (red * 5 > green * 8) & (red * 5 > blue * 7)))


def _purchase_visible(rgb: np.ndarray, x: int, y: int) -> bool:
    """The clue icon and price divider survive translation and disabled buttons."""
    book = rgb[y+182:y+210, x+357:x+380]
    divider = rgb[y+184:y+207, x+408:x+416]
    columns = divider.min(axis=2).mean(axis=0)
    return (red_book_pixels(book) >= 80 and columns[2:6].max() >= 85
            and columns[2:6].max() - max(columns[0], columns[-1]) >= 24)


def has_shop_layout(frame_rgb: np.ndarray) -> bool:
    """Check the two bottom controls and a separate price button without reading a label."""
    rgb = normalize_to_logical_1080p(frame_rgb)
    return bool(
        rgb[945:988, 1068:1110].min(axis=2).mean() > 155
        and rgb[945:988, 1280:1322].min(axis=2).mean() > 105
        and rgb[945:988, 675:711].min(axis=2).mean() < 65
        and red_book_pixels(rgb[948:987, 582:620]) >= 190
        and any(_purchase_visible(rgb, x, y) for x, y, _, _ in SHOP_SLOT_BOXES)
    )


def _modifier_divider(rgb: np.ndarray, x: int, y: int) -> int | None:
    """A horizontal bronze rule separates bonus lines from the base description."""
    red, green, blue = cv2.split(rgb[y+40:y+173, x+147:x+482])
    rule = (red > 40) & (red < 94) & (red > green) & (green > blue)
    rows = np.flatnonzero(rule.sum(axis=1) > 250)
    return y + 40 + int(rows[-1]) if rows.size else None


@lru_cache(maxsize=1)
def _edition_signatures() -> dict[tuple[int, str], str]:
    return {
        (spec["price_markup"], ("x" if spec["op"] == "mul_mult" else "+") + str(spec["value"])): key
        for key, spec in load_rules()["editions"].items() if spec.get("price_markup", 0) > 0
    }


def _numeric_edition(parts: list[str], markup: int) -> str | None:
    """A single signed bonus below the separator must agree with the observed surcharge."""
    text = unicodedata.normalize("NFKC", " ".join(parts)).casefold().replace("×", "x")
    match = re.fullmatch(r"[^:0-9+]+:[^\d+]*?([+x])\s*(\d+(?:[.,]\d+)?)[^\d+]*", text)
    if match:
        return _edition_signatures().get((markup, match[1] + match[2].replace(",", ".")))
    return None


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
        return not re.search(r"[?？]", text)
    for loc in locales:
        if any(norm.strip("0一Oo") == normalize_text(word) for words in loc.rarities.values() for word in words):
            return True
        for prefix in loc.ui.get("seal_counter_prefix", []):
            if re.fullmatch(re.escape(normalize_text(prefix)) + r"\d*", norm):
                return True
        for buy_word in loc.ui.get("purchase", []):
            if norm.strip("0123456789") == normalize_text(buy_word):
                return True
    # Pure punctuation / digits / OCR icon noise like "《0一"
    if re.fullmatch(r"[0-9一二oO《》<>]+", norm):
        return True
    return False


def _informant_badges(
    card: CardDef | None, body: str, locales: list[LocalePack],
) -> tuple[str | None, bool]:
    """Read instance modifiers from the description, independently of the title."""
    if card and card.id.startswith("dyn_"):
        meta = rule_metadata(normalize_rule(body))
        badges = meta[1] if meta else frozenset()
        return next(iter(badges - {"fated"}), None), "fated" in badges

    # For catalog cards the text may omit the colored badge but retain its description.
    editions = {ed for loc in locales for ed in loc.detect_editions(body)}
    norm = normalize_text(body)
    compact = re.sub(r"\s+", "", body)
    fated = "fated" in editions or any(
        k in norm for k in ("无法卖出", "无氵去卖出", "卖出或摧毁", "卖出或港毁", "cannotbesold", "cannotbedestroyed")
    ) or ("卖出" in norm and any(k in norm for k in ("摧毁", "港毁", "无")))
    if "informantslot" in norm or re.search(r"知情者(?:数量)?上限[+十]1", compact):
        editions.add("ecstatic")
    for edition, bonus in (
        ("delight", r"[×xX]1\.5可信度"),
        ("cunning", r"[+十]10可信度"),
        ("fear", r"(?:传[闻闾园][+十]50|[+十]50传[闻闾园])"),
    ):
        if re.search(r"[:：]" + bonus, compact):
            editions.add(edition)
    return next((e for e in ("ecstatic", "delight", "cunning", "fear") if e in editions), None), fated


def _resolve_screen_card(
    card_db: CardDatabase, locales: list[LocalePack], title: str, body: str,
    category: str, *, price: int | None = None, artwork_id: str | None = None, owned: bool = False,
) -> CardDef | None:
    """Use identical title and rule resolution for offers and owned-card popups."""
    if known := card_db.lookup_exact(title):
        if owned and known.category != "informant":
            return None
        # Pair Crown gives a fixed bonus. Twin Crown accumulates a separate balance.
        if (body and known.id in ("inf_twin_crown", "inf_bijection_crown")
                and normalize_text(title) in ("paircrown", "twincrown")):
            meta = rule_metadata(normalize_rule(body))
            core = re.sub(r"\s+", "", meta[0]).casefold() if meta else ""
            if core == "thisinformantgains+8integrityifthecardsplayedincludeaonepair":
                return known if known.id == "inf_bijection_crown" else None
            if "currentintegrity" in normalize_text(body) or core.startswith("thisinformantgains"):
                return None
            # An exact fixed description can disambiguate a misread English title.
            fixed = card_db.get("inf_twin_crown")
            if fixed and core == normalize_rule(fixed.effect_text["en"]).replace(" ", "").casefold():
                return fixed
        if body:
            # A complete conflicting description takes precedence over a familiar title.
            parsed = parse_generic_card(raw_name=title, effect_body=body, category_hint=known.category, locales=locales)
            if not parsed or parsed.effects != known.effects:
                normalized = normalize_rule(body)
                meta = rule_metadata(normalized) if known.category == "informant" else None
                core = (meta[0] if meta else normalized).replace(" ", "").casefold()
                refs = [normalize_rule(ref).replace(" ", "").casefold() for ref in known.effect_text.values() if ref]
                # The shop may omit the starting balance shown in the catalog.
                printed = [re.sub(r"\(初始\+\d+(?:传闻|可信度)\)$|^startsat\+\d+(?:chips|integrity);", "", ref)
                           for ref in refs]
                if parsed:
                    if core not in printed:
                        return None
                elif core not in refs and any(expected and expected in core and expected != core for expected in printed):
                    return None
        return known
    readable = re.search(r"[\u4e00-\u9fff]{2}|[a-zA-Z]{3}", normalize_text(title))
    if not readable:
        if artwork_id and (art := card_db.get(artwork_id)):
            # Never let artwork override a complete contradictory printed rule.
            parsed = parse_generic_card(raw_name=title, effect_body=body, category_hint=art.category,
                                        locales=locales) if body else None
            return None if parsed and parsed.effects != art.effects else art
        if body:
            # Fuzzy matches are suggestions, never an authority for the effect on an unseen card.
            normalized = normalize_rule(body).casefold()
            matches = [c for c in card_db.cards if category in ("unknown", c.category)
                       and any(normalize_rule(ref).casefold() == normalized for ref in c.effect_text.values() if ref)]
            if len(matches) == 1:
                return matches[0]
    if not body:
        return None
    rarity = next((r for loc in locales if (r := loc.detect_rarity(f"{title} {body}"))), "common")
    compiled = parse_generic_card(
        raw_name=title, effect_body=body, category_hint=category, price=price, rarity=rarity, locales=locales,
    )
    # A readable rule can still be ineligible for purchase. candidate_for_offer checks that separately.
    if compiled is None:
        return None
    return card_db.register_dynamic(compiled)


def _read_growth_state(
    rule: GrowthRule, body: str, *, new_offer: bool = False,
) -> tuple[float | None, float | None, float | None] | None:
    """Decode one complete set of counters for either a shop item or an owned tooltip."""
    normalized = normalize_rule(body)
    meta = rule_metadata(normalized)
    if meta is None:
        return None
    core, _, counters = meta
    if re.search(r"当前(?:可信度|传闻(?!类型)|秘密线索)|current (?:integrity|mult|chips|insider info)\b", core, re.I):
        return None
    if not counters and new_offer and rule.additive_stat:
        return (None, None, None)
    if counters.keys() - {"mul_mult", "chips", "mult"}:
        return None
    return rule.read_totals(counters.get("mul_mult"), counters.get("chips"), counters.get("mult"))


def parse_shop_offers(
    ocr_lines: list[dict[str, Any]],
    card_db: CardDatabase,
    locales: list[LocalePack],
    frame_rgb: np.ndarray | None = None,
    icon_bank: CardIconBank | None = None,
    digit_bank: HudDigitBank | None = None,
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

        title_candidates: list[tuple[float, float, str]] = []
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
                    title_candidates.append((rel_cy, rel_x, clean_title))
                continue

            body_texts.append(txt)

        art = card_db.get(icon_match["card_id"]) if icon_match and icon_match["ok"] else None
        visible_button = rgb1080 is not None and _purchase_visible(rgb1080, sx0, sy0)
        if not title_candidates and not body_texts and not button_texts and border_cat == "unknown" and not visible_button:
            # Slot is empty / sold out
            offers.append(
                ShopOffer(slot_index=slot_idx, card_id=None, category="unknown", price=0, sold_out=True)
            )
            continue

        # Explicit sold-out detection ("暂无道具" / "暫无道具" / "Sold Out" or empty slot with no button & no card frame)
        joined_slot_norm = normalize_text(" ".join([t for _, _, t in title_candidates] + body_texts + button_texts))
        sold_out_confirmed = any(mk in joined_slot_norm for mk in SOLD_OUT_MARKERS)
        if sold_out_confirmed or (
            not button_texts and not visible_button and border_cat == "unknown" and rgb1080 is not None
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
        visual_price = None
        if (button_texts or visible_button) and rgb1080 is not None and digit_bank is not None:
            visual_price = digit_bank.read_shop_price(rgb1080, sx0, sy0)
            if price is None:
                price = visual_price
        live_price = price

        raw_title = ""
        if title_candidates:
            top = min(y for y, _, _ in title_candidates)
            row = sorted((x, t) for y, x, t in title_candidates if y - top <= 9)
            raw_title = " ".join(t for _, t in row)
            body_texts = [t for y, _, t in title_candidates if y - top > 9] + body_texts
        # Guard: if title accidentally got glued with rarity like "辐射 《0一普通", strip right part
        for loc in locales:
            for rwords in loc.rarities.values():
                for rw in rwords:
                    if rw in raw_title and len(raw_title) > len(rw):
                        raw_title = re.sub(rf"[《<0-9一\-—\s]*{re.escape(rw)}.*$", "", raw_title).strip()

        full_body = " ".join(body_texts)
        full_slot_text = " ".join([raw_title, full_body])

        printed = card_db.lookup_exact(raw_title)
        use_art = bool(art and not printed and visible_button and visual_price is not None)
        # A localized title can be arbitrary. A matching portrait plus an independently
        # measured purchase button identifies the card. The text can still veto its rule.
        card_def = _resolve_screen_card(
            card_db, locales, "" if use_art else raw_title, full_body, border_cat, price=price,
            artwork_id=art.id if art else None,
        )
        by_art = bool(art and card_def and art.id == card_def.id and not printed)
        review = ""
        if (art and card_def and art.id != card_def.id
                and (visible_button or (icon_bank and card_def.id in icon_bank.card_ids))):
            review = "identity_conflict"
        if art and not card_def and visible_button:
            review = "rule_conflict"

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

        scoring_edition, fated = _informant_badges(card_def, full_body, locales) if category == "informant" else (None, False)
        if art and card_def == art and category == "informant" and rgb1080 is not None:
            divider = _modifier_divider(rgb1080, sx0, sy0)
            # Fate restricts resale and can be printed alongside a paid modifier.
            if divider is not None and not scoring_edition:
                if visible_button and visual_price is not None and art.base_price is not None:
                    panel_lines = [
                        text for cx, cy, _, _, text in slot_lines
                        if cy > divider and (cy < sy0 + by0 - 8 or cx < sx0 + bx0 - 40)
                    ]
                    scoring_edition = _numeric_edition(panel_lines, visual_price - art.base_price)
                if not scoring_edition and not fated:
                    review = "unread_modifier"

        # Read the live instance, never a previously cached description for a matching card.
        observed_multiplier = observed_chips = observed_mult = None
        rule = growth_rule(card_def)
        if rule:
            values = _read_growth_state(rule, full_body, new_offer=True)
            if values is None:
                if art and card_def == art and visible_button:
                    # The portrait identifies the card, never the current bonus.
                    review = review or "unread_growth"
                else:
                    card_def = None
            else:
                observed_multiplier, observed_chips, observed_mult = values
        price_conflict = price is None and card_def is not None and (
            card_def.id.startswith("dyn_") or rgb1080 is not None
        )
        if card_def is not None and card_def.base_price is not None:
            markup = edition_markups().get(scoring_edition or "", 0)
            expected_price = card_def.base_price + markup
            if visual_price == expected_price:
                price = visual_price
            elif art and visible_button and visual_price is not None and visual_price != expected_price:
                price_conflict = True
            if price is None:
                price = expected_price
            elif category in ("lager", "seal"):
                # Preserve the reading for review. Neither the stored price nor OCR proves the other wrong.
                price_conflict = price_conflict or price != expected_price
            elif expected_price >= 8 and price <= 2:
                # Guard against 2-digit OCR truncation (e.g., "11" misread as "1" on 孤行之冠!)
                price = expected_price

        if price is None:
            price = 3 if category in ("lager", "seal") else 5

        sold_out = not (button_texts or raw_title or body_texts or visible_button)
        if visible_button and live_price is None:
            review = "unread_price"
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
                price_conflict=price_conflict,
                identified_by_art=by_art,
                review_reason=review,
                observed_multiplier=observed_multiplier,
                observed_chips=observed_chips,
                observed_mult=observed_mult,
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


def informant_centers(
    frame_rgb: np.ndarray | None, total_owned: int, *, in_shop: bool = True
) -> list[tuple[int, int]]:
    """Use the ticket rims, requiring a regular stack with exactly the observed number of rows."""
    if not 1 <= total_owned <= MAX_INFORMANT_SLOTS:
        return []
    shift = 0 if in_shop else _COMBAT_INFORMANT_Y_OFFSET
    if frame_rgb is not None:
        y0 = 238 + shift
        roi = normalize_to_logical_1080p(frame_rgb)[y0:650 + shift, 282:398]
        rims = np.concatenate((roi[:, 1:11], roi[:, -12:-4]), axis=1)
        bright = (np.ptp(rims, axis=2) < 35) & (rims.min(axis=2) > 85)
        rows = bright.mean(axis=1) > 0.30
        spans = np.flatnonzero(np.diff(np.r_[False, rows, False])).reshape(-1, 2)
        for max_gap in (1, 4, 10):
            merged: list[tuple[int, int]] = []
            for start, end in spans:
                if merged and start - merged[-1][1] <= max_gap:
                    merged[-1] = (merged[-1][0], int(end))
                else:
                    merged.append((int(start), int(end)))
            centers = [(340, y0 + (start + end - 1) // 2) for start, end in merged if 14 <= end - start <= 65]
            if len(centers) != total_owned or abs(centers[0][1] - 278 - shift) > 30:
                continue
            pitch = np.diff([y for _, y in centers])
            if not len(pitch) or (pitch.min() >= 18 and pitch.max() <= 76 and np.ptp(pitch) <= 10):
                return centers
    # The fixed grid is calibrated only up to eight. Never guess a ninth sell/drag target.
    if total_owned > 8:
        return []
    return [(p[0], p[1] + shift) for i in range(total_owned)
            if (p := get_informant_slot_center(i, total_owned)) is not None]


def locate_informant_after_drag(
    before: np.ndarray | None, after: np.ndarray | None, centers: list[tuple[int, int]], src: int, dst: int
) -> int | None:
    """Return a verified landing slot, the original slot if unchanged, or None for an ambiguous drag."""
    if before is None or after is None or src == dst or not 0 <= min(src, dst) <= max(src, dst) < len(centers):
        return None
    radius = min(22, min(b[1] - a[1] for a, b in zip(centers, centers[1:])) // 2 - 1)
    if radius < 7:
        return None

    def tiles(image: np.ndarray) -> list[np.ndarray]:
        rgb = normalize_to_logical_1080p(image)
        return [rgb[y - radius:y + radius, x - 35:x + 35] for x, y in centers]

    def similarity(reference: np.ndarray, observed: np.ndarray) -> float:
        # Plain-color tiles contain no spatial detail for normalized correlation.
        if reference.std(axis=(0, 1)).max() < 3:
            return 1.0 - float(cv2.absdiff(reference, observed).mean()) / 80
        template = reference[3:-3, 3:-3]
        return float(cv2.matchTemplate(observed, template, cv2.TM_CCOEFF_NORMED).max())

    original, current = tiles(before), tiles(after)
    span = range(min(src, dst), max(src, dst) + 1)
    same = {i: similarity(original[i], current[i]) for i in span}
    candidates = []
    for landed in span:
        if landed == src:
            continue
        order = list(range(len(centers)))
        order.insert(landed, order.pop(src))
        improvement = 0.0
        for i in span:
            if order[i] == i:
                if same[i] < 0.65:
                    break
                continue
            match = similarity(original[order[i]], current[i])
            if match < 0.65 or match < same[i] + 0.08:
                break
            improvement += match - same[i]
        else:
            candidates.append((improvement, landed))
    candidates.sort(reverse=True)
    if candidates and (len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= 0.08):
        return candidates[0][1]
    if not candidates and min(same.values()) >= 0.85:
        return src
    return None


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
    out: dict[int, bool] = {}
    centers = informant_centers(rgb1080, total_owned, in_shop=in_shop)
    radius = min([20] + [(b[1] - a[1]) // 2 for a, b in zip(centers, centers[1:])])
    for idx, (_, cy) in enumerate(centers):
        y0, y1 = max(0, cy - radius), min(h, cy + radius)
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
        if (not norm and not re.search(r"[?？]", txt)) or norm in ("出售", "sell") or re.fullmatch(r"\d+", norm):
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
    card_def = _resolve_screen_card(card_db, locales, raw_title, full_body, "informant", owned=True)
    if card_def is None:
        return None

    scoring_edition, fated = _informant_badges(card_def, full_body, locales)
    if rule := growth_rule(card_def):
        values = _read_growth_state(rule, full_body)
        if values is None:
            return None
        multiplier, chips, mult = values
        return OwnedInformant(card_id=card_def.id, edition=scoring_edition, fated=fated,
                              scaled_mul_mult=multiplier or 1.0, scaled_chips=chips or 0.0, scaled_mult=mult or 0.0,
                              buy_price=int(card_def.base_price or 4))
    if card_def.id.startswith("dyn_"):
        full_body = normalize_rule(full_body)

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
