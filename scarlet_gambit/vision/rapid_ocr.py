"""Fast local RapidOCR (PP-OCRv4 ONNX) engine with fixed-ROI batch reading and WinRT fallback."""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from scarlet_gambit.vision.cards_vision import normalize_to_logical_1080p
from scarlet_gambit.vision.card_text_model import verified_model
from scarlet_gambit.vision.coordinates import (
    SHOP_PORTRAIT_REL, SHOP_PRICE_DIGITS_REL, SHOP_SLOT_BOXES, SHOP_TITLE_REL,
)
from scarlet_gambit.vision.ocr_worker import OcrResult, PersistentWinRTOcr
from scarlet_gambit.vision.shop_vision import has_shop_layout

_COUNTER_LINE = re.compile(r"(当前可信度|当前传闻|当前秘密线索|currentintegrity|currentmult|currentchips)([a-z¥+*?.0-9]+)")
_SIGNED_NUMBER = re.compile(r"[x+]\d+(?:\.\d+)?")


def _counter_text(line: dict[str, Any]) -> str:
    text = unicodedata.normalize("NFKC", line.get("text", "")).lower().replace("×", "x")
    return re.sub(r"\s+", "", text)

# Logical 1920x1080 single-line UI ROIs for fast detection-free batch recognition (~200ms total).
# Widths are intentionally generous to fit both zh_CN and en_US labels.
FAST_HUD_ROIS: tuple[tuple[str, tuple[int, int, int, int]], ...] = (
    ("round", (1605, 70, 1775, 108)),
    ("score_me", (1485, 140, 1680, 174)),
    ("score_opp", (1718, 140, 1912, 174)),
    ("clues", (368, 40, 465, 76)),
    ("informants", (250, 124, 415, 162)),
    ("seals", (1515, 326, 1705, 362)),
    ("hand_ratio", (905, 988, 1015, 1024)),
    ("deck_ratio", (1545, 1000, 1655, 1036)),
    ("btn_discard", (590, 670, 795, 714)),
    ("btn_play", (1120, 670, 1335, 714)),
    ("btn_reset", (305, 790, 410, 830)),
    ("shop_title", (415, 212, 720, 268)),
    ("btn_reroll", (580, 946, 860, 996)),
    ("btn_next_round", (1055, 946, 1345, 996)),
)

# Keep the slash in "Informants: 3/4" legible without cropping the taller Chinese text.
_EN_HUD_ROIS = tuple(
    (key, (248, 128, 402, 156) if key == "informants" else box)
    for key, box in FAST_HUD_ROIS
)

# Wide shop-mode detection zones (BetterGI-style anchor/zone det+rec).
# When entering the shop, the top-left 1.0x speed button hides and HUD counters shift left/down;
# running real det+rec on generous zones eliminates cropped digits ('28' -> '3') and missed '知情者 4/5'.
SHOP_HUD_DET_ZONES: tuple[tuple[str, tuple[int, int, int, int]], ...] = (
    ("shop_top_bar", (240, 18, 520, 96)),
    ("shop_left_header", (210, 110, 445, 265)),
    ("shop_right_header", (1490, 315, 1740, 545)),
    ("shop_deck_area", (1475, 980, 1685, 1055)),
)

_RX_IN_GAME_ROUND = re.compile(r"(?:回合|round)\s*\d{1,2}\s*/\s*\d{1,2}", re.IGNORECASE)
_RX_PLAY_OR_DISC = re.compile(r"(?:出牌|弃牌|play|discard)\s*[（(]\s*\d+\s*[)）]", re.IGNORECASE)
_RX_SCORE_LABEL = re.compile(r"(?:我方|对方|对手|your\s*score|opponent|target)", re.IGNORECASE)
_RX_SHOP_TITLE = re.compile(r"(?:桌边服务|tabletop\s*service|services?)", re.IGNORECASE)
_RX_NEXT_ROUND = re.compile(r"(?:下一回合|next\s*round)", re.IGNORECASE)
_RX_BANNER_TARGET = re.compile(r"^\d{3,6}$")
_RX_OPPONENT_MENU = re.compile(r"(?:红藤秘弈|紅藤秘弈|scarlet\s*gambit|红藤漫游|秘密交易)", re.IGNORECASE)
_RX_CHALLENGE_BTN = re.compile(r"(?:挑战|挑戰|challenge)", re.IGNORECASE)

# Opponent selection left nameplate + passive ability banner (frequently dropped by WinRT OCR over bright art)
OPPONENT_NAMEPLATE_ZONE: tuple[int, int, int, int] = (120, 290, 620, 520)
OPPONENT_CHALLENGE_ZONE: tuple[int, int, int, int] = (1350, 880, 1900, 1042)
_RX_CLEARED = re.compile(r"cleared\s*[:：]?\s*\d{1,2}\s*/\s*\d{1,2}", re.IGNORECASE)


def _rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim == 3 and rgb.shape[2] == 3:
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return rgb


def _locate_white_text_box(
    rgb1080: np.ndarray,
    zone_box: tuple[int, int, int, int],
    *,
    pad_x: int = 10,
    pad_y: int = 6,
    digits_only: bool = False,
) -> tuple[int, int, int, int] | None:
    """BetterGI BvOcr-style adaptive white-text bounding box locator inside a generous search zone.

    Finds bright low-saturation HUD text pixels regardless of UI layout shifts (e.g., hidden 1.0x button
    shifting shop clues left by 35px or '知情者 4/5' down by 80px) in <0.5ms.
    """
    h, w = rgb1080.shape[:2]
    x0, y0 = max(0, zone_box[0]), max(0, zone_box[1])
    x1, y1 = min(w, zone_box[2]), min(h, zone_box[3])
    if x1 <= x0 + 8 or y1 <= y0 + 8:
        return None
    crop = rgb1080[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    # Bright neutral-white HUD text mask.
    mask = (hsv[:, :, 2] >= 165) & (hsv[:, :, 1] <= 70)
    if digits_only:
        # The clue book's white glint can look like a leading 1. Keep adjacent
        # digits together even when the whole counter shifts horizontally.
        cols = np.flatnonzero(mask.any(axis=0))
        if not cols.size:
            return None
        groups = np.split(cols, np.flatnonzero(np.diff(cols) > 14) + 1)
        digits = max(groups, key=lambda group: np.count_nonzero(mask[:, group]))
        mask[:, :digits[0]] = False
        mask[:, digits[-1] + 1:] = False
    ys, xs = np.where(mask)
    if len(xs) < 12 or (digits_only and np.ptp(ys) < 10):
        return None
    bx0 = max(x0, x0 + int(xs.min()) - pad_x)
    by0 = max(y0, y0 + int(ys.min()) - pad_y)
    bx1 = min(x1, x0 + int(xs.max()) + pad_x + 1)
    by1 = min(y1, y0 + int(ys.max()) + pad_y + 1)
    if (bx1 - bx0) < 12 or (by1 - by0) < 10 or (by1 - by0) > 58:
        return None
    return (bx0, by0, bx1, by1)


def _crop_signature(rgb1080: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    crop = rgb1080[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
    return cv2.resize(gray, (128, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def _sig_similar(
    a: np.ndarray | None,
    b: np.ndarray | None,
    max_mad: float = 1.2,
    max_block_mad: float = 3.5,
    max_p98: float = 14.0,
) -> bool:
    """Strict local-change-sensitive cache check so swapped cards over dark backgrounds never hit stale cache."""
    if a is None or b is None or a.shape != b.shape:
        return False
    diff = np.abs(a - b)
    if float(np.mean(diff)) > max_mad:
        return False
    if float(np.percentile(diff, 98)) > max_p98:
        return False
    h, w = diff.shape
    if h >= 8 and w >= 16:
        # Check 4x2 sub-blocks so a single changed title or effect line invalidates immediately
        bh, bw = h // 2, w // 4
        for r in range(2):
            for c in range(4):
                blk = diff[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
                if float(np.mean(blk)) > max_block_mad:
                    return False
    return True


def draw_recognition_overlay(
    rgb: np.ndarray,
    lines: Sequence[dict[str, Any]],
    *,
    extra_boxes: Sequence[tuple[str, tuple[int, int, int, int], tuple[int, int, int]]] | None = None,
) -> np.ndarray:
    """Render BetterGI-style visual recognition debug overlay onto a copy of an RGB frame."""
    canvas = normalize_to_logical_1080p(rgb).copy()
    if extra_boxes:
        for label, (x0, y0, x1, y1), color in extra_boxes:
            cv2.rectangle(canvas, (int(x0), int(y0)), (int(x1), int(y1)), color, 2)
            cv2.putText(
                canvas,
                str(label),
                (int(x0) + 2, max(14, int(y0) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
    for ln in lines or []:
        words = ln.get("words") or []
        if not words:
            continue
        x0 = min(int(w.get("x", 0)) for w in words)
        y0 = min(int(w.get("y", 0)) for w in words)
        x1 = max(int(w.get("x", 0)) + int(w.get("w", 1)) for w in words)
        y1 = max(int(w.get("y", 0)) + int(w.get("h", 1)) for w in words)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 220, 120), 2)
    return canvas


def _make_line(text: str, x0: float, y0: float, x1: float, y1: float, score: float = 1.0) -> dict[str, Any]:
    return {
        "text": text,
        "score": float(score),
        "words": [
            {
                "text": text,
                "x": int(round(x0)),
                "y": int(round(y0)),
                "w": max(1, int(round(x1 - x0))),
                "h": max(1, int(round(y1 - y0))),
            }
        ],
    }


class RapidOcrEngine:
    """Lazy-loaded RapidOCR (PP-OCRv4 ONNX CPU) wrapper with fast batch single-line recognition."""

    def __init__(
        self,
        *,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        engine_factory: Callable[[], Any] | None = None,
        rec_model_path: str | None = None,
    ):
        self._intra_threads = int(intra_op_num_threads)
        self._inter_threads = int(inter_op_num_threads)
        self._engine_factory = engine_factory
        self._rec_model_path = rec_model_path
        self._engine: Any = None
        self._init_failed = False
        self._lock = threading.Lock()

    def _ensure_engine(self) -> Any | None:
        if self._engine is not None:
            return self._engine
        if self._init_failed:
            return None
        with self._lock:
            if self._engine is not None:
                return self._engine
            if self._init_failed:
                return None
            try:
                if self._engine_factory is not None:
                    self._engine = self._engine_factory()
                else:
                    from rapidocr_onnxruntime import RapidOCR

                    self._engine = RapidOCR(
                        use_cls=False,
                        intra_op_num_threads=self._intra_threads,
                        inter_op_num_threads=self._inter_threads,
                        **({"rec_model_path": self._rec_model_path} if self._rec_model_path else {}),
                    )
            except Exception:
                self._init_failed = True
                return None
        return self._engine

    def is_available(self) -> bool:
        return self._ensure_engine() is not None

    def recognize_lines_batch(
        self,
        rgb1080: np.ndarray,
        rois: Sequence[tuple[str, tuple[int, int, int, int]]] = FAST_HUD_ROIS,
        *,
        min_score: float = 0.50,
    ) -> dict[str, dict[str, Any]]:
        """Batch-recognize single-line fixed UI ROIs without running text detection (~200ms)."""
        eng = self._ensure_engine()
        if eng is None or not rois:
            return {}
        h, w = rgb1080.shape[:2]
        crops: list[np.ndarray] = []
        valid_meta: list[tuple[str, tuple[int, int, int, int]]] = []
        for name, (x0, y0, x1, y1) in rois:
            cx0, cy0 = max(0, x0), max(0, y0)
            cx1, cy1 = min(w, x1), min(h, y1)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            crops.append(_rgb_to_bgr(rgb1080[cy0:cy1, cx0:cx1]))
            valid_meta.append((name, (cx0, cy0, cx1, cy1)))
        if not crops:
            return {}

        rec_fn = getattr(eng, "text_rec", None)
        out: dict[str, dict[str, Any]] = {}
        if callable(rec_fn):
            rec_res, _ = rec_fn(crops)
            pairs = list(rec_res or [])
        else:
            pairs = []
            for crop in crops:
                res, _ = eng(crop, use_det=False, use_cls=False, use_rec=True)
                if res:
                    pairs.append(res[0])
                else:
                    pairs.append(("", 0.0))

        for (name, (x0, y0, x1, y1)), item in zip(valid_meta, pairs):
            if not item or len(item) < 2:
                continue
            txt = str(item[0] or "").strip()
            score = float(item[1] or 0.0)
            if txt and score >= min_score:
                out[name] = _make_line(txt, x0, y0, x1, y1, score=score)
        return out

    def recognize_crop(
        self,
        rgb1080: np.ndarray,
        box: tuple[int, int, int, int],
        *,
        min_score: float = 0.45,
    ) -> list[dict[str, Any]]:
        """Run full det+rec on a cropped region and offset boxes back to 1920x1080 coordinates."""
        eng = self._ensure_engine()
        if eng is None:
            return []
        h, w = rgb1080.shape[:2]
        x0, y0 = max(0, box[0]), max(0, box[1])
        x1, y1 = min(w, box[2]), min(h, box[3])
        if x1 <= x0 or y1 <= y0:
            return []
        crop_bgr = _rgb_to_bgr(rgb1080[y0:y1, x0:x1])
        res, _ = eng(crop_bgr)
        lines: list[dict[str, Any]] = []
        for poly, txt, score in res or []:
            text = str(txt or "").strip()
            sc = float(score or 0.0)
            if not text or sc < min_score:
                continue
            xs = [float(p[0]) + x0 for p in poly]
            ys = [float(p[1]) + y0 for p in poly]
            lines.append(_make_line(text, min(xs), min(ys), max(xs), max(ys), score=sc))
        return lines

    def recognize_full(
        self,
        rgb1080: np.ndarray,
        *,
        min_score: float = 0.45,
    ) -> list[dict[str, Any]]:
        """Full-frame RapidOCR fallback when WinRT is unavailable."""
        h, w = rgb1080.shape[:2]
        return self.recognize_crop(rgb1080, (0, 0, w, h), min_score=min_score)


class HybridOcrEngine:
    """RapidOCR-first engine: fast batch ROIs in-game, per-slot cached RapidOCR in shop, WinRT fallback for menus."""

    def __init__(
        self,
        default_lang: str = "zh-Hans-CN",
        *,
        stop_event: threading.Event | None = None,
        timeout_s: float = 15.0,
        rapid: RapidOcrEngine | None = None,
        card_reader: RapidOcrEngine | None = None,
        winrt: PersistentWinRTOcr | None = None,
        enable_winrt_fallback: bool = True,
    ):
        self.default_lang = default_lang
        self._stop_event = stop_event
        self._timeout_s = float(timeout_s)
        self.rapid = rapid if rapid is not None else RapidOcrEngine()
        self.card_reader = card_reader
        self._chinese_cards = default_lang.lower().startswith("zh")
        if rapid is None and card_reader is None and default_lang.lower().startswith("zh"):
            if model := verified_model():
                self.card_reader = RapidOcrEngine(rec_model_path=str(model))
        self._winrt = winrt
        self._enable_winrt_fallback = bool(enable_winrt_fallback)
        self._slot_cache: dict[int, tuple[tuple[np.ndarray, ...], list[dict[str, Any]]]] = {}
        self._review_cache: dict[int, tuple[np.ndarray, tuple[str, str]]] = {}
        self._shop_hud_cache: dict[str, tuple[np.ndarray, list[dict[str, Any]]]] = {}

    def invalidate_shop_cache(self) -> None:
        """Force fresh shop slot and HUD zone OCR on the next frame (call after buy/reroll/sell)."""
        self._slot_cache.clear()
        self._review_cache.clear()
        self._shop_hud_cache.clear()

    def _get_winrt(self) -> PersistentWinRTOcr | None:
        if not self._enable_winrt_fallback:
            return None
        if self._winrt is None:
            self._winrt = PersistentWinRTOcr(
                default_lang=self.default_lang,
                stop_event=self._stop_event,
                timeout_s=self._timeout_s,
            )
        return self._winrt

    def _check_cancelled(self) -> None:
        if self._stop_event is not None and self._stop_event.is_set():
            raise InterruptedError("OCR cancelled")

    def _card_text_reader(self) -> RapidOcrEngine:
        if self._chinese_cards and self.card_reader is not None and self.card_reader.is_available():
            return self.card_reader
        return self.rapid

    def _read_card_text(self, rgb: np.ndarray, box: tuple[int, int, int, int]) -> list[dict[str, Any]]:
        """Re-read ambiguous numeric fields and missing subjects from the original pixels."""
        reader = self._card_text_reader()
        lines = reader.recognize_crop(rgb, box)
        if reader is self.rapid:
            return lines
        for i, line in enumerate(lines):
            words = line.get("words", [])
            if len(words) != 1:
                continue
            w = words[0]
            x, y = int(w["x"]), int(w["y"])
            raw = line.get("text", "").strip()
            if re.match(r"^(和|与|且|并且|或者|以及)", raw):
                region = ("line", (x, y, x + int(w["w"]), y + int(w["h"])))
                a, b = (model.recognize_lines_batch(rgb, [region]).get("line", {}).get("text", "").strip()
                        for model in (reader, self.rapid))
                if a == b and len(a) > len(raw) and a.endswith(raw):
                    lines[i] = {**line, "text": a, "words": [{**w, "text": a}]}
                continue
            match = _COUNTER_LINE.fullmatch(_counter_text(line))
            if not match or _SIGNED_NUMBER.fullmatch(match[2]):
                continue
            # The text detector may include the line above or clip the ends of a symbol.
            right, bottom = x + int(w["w"]), y + int(w["h"])
            regions = [("counter", (x - 2, y - 2, right + 2, bottom + 2))]
            if right - x > 2 and bottom - y > 2:
                regions.append(("tight", (x + 1, y + 1, right - 1, bottom - 1)))
            primary, secondary = (model.recognize_lines_batch(rgb, regions) for model in (reader, self.rapid))
            candidates = set()
            for key, _ in regions:
                value = _counter_text(primary.get(key, {}))
                candidate = _COUNTER_LINE.fullmatch(value)
                if (candidate and candidate[1] == match[1] and _SIGNED_NUMBER.fullmatch(candidate[2])
                        and value == _counter_text(secondary.get(key, {}))):
                    candidates.add(candidate[2])
            if len(candidates) != 1:
                continue
            amount = candidates.pop()
            digits = re.sub(r"[^\d.]", "", match[2])
            if digits and amount[1:] != digits:
                continue
            label = match[1]
            if label.startswith("current"):
                label = "current " + label.removeprefix("current") + " "
            text = label + amount
            lines[i] = {**line, "text": text, "words": [{**w, "text": text}]}
        return lines

    def _read_shop_slots_cached(self, rgb1080: np.ndarray) -> list[dict[str, Any]]:
        """Read the 4 shop card text areas via RapidOCR, reusing cached slots whose pixels didn't change."""
        slot_lines: list[dict[str, Any]] = []
        for idx, (x0, y0, x1, y1) in enumerate(SHOP_SLOT_BOXES):
            self._check_cancelled()
            # Focus RapidOCR det+rec on the text/price half of the slot (skip portrait artwork on left)
            text_box = (x0 + 130, y0, x1, y1)
            # A replacement can change only a short name and a suit in an otherwise identical sentence.
            # Compare identifying regions separately so a large dark background cannot hide the change.
            regions = [text_box] + [
                (x0 + left, y0 + top, x0 + right, y0 + bottom)
                for left, top, right, bottom in (SHOP_PORTRAIT_REL, SHOP_TITLE_REL, SHOP_PRICE_DIGITS_REL)
            ]
            sig = tuple(_crop_signature(rgb1080, box) for box in regions)
            cached = self._slot_cache.get(idx)
            if cached is not None and all(_sig_similar(a, b) for a, b in zip(cached[0], sig)):
                slot_lines.extend(cached[1])
            else:
                fresh = self._read_card_text(rgb1080, text_box)
                self._slot_cache[idx] = (sig, fresh)
                slot_lines.extend(fresh)
        return slot_lines

    def _read_shop_hud_zones_cached(self, rgb1080: np.ndarray) -> list[dict[str, Any]]:
        """Read wide shop HUD zones using BetterGI-style adaptive white-text bbox + batch rec (det fallback)."""
        hud_lines: list[dict[str, Any]] = []
        pending_fast: list[tuple[str, tuple[int, int, int, int], np.ndarray]] = []
        pending_det: list[tuple[str, tuple[int, int, int, int], np.ndarray]] = []

        for zone_key, box in SHOP_HUD_DET_ZONES:
            self._check_cancelled()
            sig = _crop_signature(rgb1080, box)
            cached = self._shop_hud_cache.get(zone_key)
            if cached is not None and _sig_similar(cached[0], sig):
                hud_lines.extend(cached[1])
                continue
            tight = _locate_white_text_box(rgb1080, box, digits_only=zone_key == "shop_top_bar")
            if tight is not None:
                pending_fast.append((zone_key, tight, sig))
            else:
                pending_det.append((zone_key, box, sig))

        if pending_fast:
            batch_rois = [(k, b) for k, b, _ in pending_fast]
            batch_res = self.rapid.recognize_lines_batch(rgb1080, batch_rois, min_score=0.65)
            for zone_key, tight, sig in pending_fast:
                ln = batch_res.get(zone_key)
                if ln is not None and str(ln.get("text") or "").strip():
                    fresh = [ln]
                    self._shop_hud_cache[zone_key] = (sig, fresh)
                    hud_lines.extend(fresh)
                else:
                    # Low-confidence or complex crop -> fall back to full det+rec on the wide zone
                    orig_box = dict(SHOP_HUD_DET_ZONES)[zone_key]
                    pending_det.append((zone_key, orig_box, sig))

        for zone_key, box, sig in pending_det:
            self._check_cancelled()
            fresh = self.rapid.recognize_crop(rgb1080, box)
            self._shop_hud_cache[zone_key] = (sig, fresh)
            hud_lines.extend(fresh)

        return hud_lines

    def recognize_shop_review(self, rgb: np.ndarray, slot_index: int) -> tuple[str, str]:
        """Read fixed title and first-rule rows independently of tooltip text detection."""
        self._check_cancelled()
        x, y, _, _ = SHOP_SLOT_BOXES[slot_index]
        rows = rgb[y + 8:y + 69, x + 150:x + 493]
        cached = self._review_cache.get(slot_index)
        if cached is not None and np.array_equal(cached[0], rows):
            return cached[1]
        result = self.rapid.recognize_lines_batch(rgb, [
            ("title", (x + 151, y + 8, x + 350, y + 43)),
            ("rule", (x + 150, y + 44, x + 493, y + 69)),
        ], min_score=0.85)
        text = (result.get("title", {}).get("text", ""), result.get("rule", {}).get("text", ""))
        self._review_cache[slot_index] = (rows.copy(), text)
        return text

    def recognize_informant_popup(self, rgb: np.ndarray, slot_cy: int) -> list[dict[str, Any]]:
        """Read the tooltip popup opened to the right of a clicked owned Informant slot."""
        self._check_cancelled()
        rgb1080 = normalize_to_logical_1080p(rgb)
        if not self.rapid.is_available():
            return []
        # The tooltip grows by a line for each wrapped effect, counter or badge.
        # Its gold bottom rule spans the panel, unlike a highlighted word.
        y0 = max(140, int(slot_cy) + 12)
        y1 = min(1060, int(slot_cy) + 255)
        start = int(slot_cy) + 105
        strip = rgb1080[start - 5:min(1060, start + 230), 417:664:2].astype(np.int16)
        if len(strip) > 5:
            r, g, b = strip.transpose(2, 0, 1)
            rim = (r - b >= 7) & (r - g >= 3) & (r > 27) & (r < 125)
            # A divider above edition text also spans the center, but stops
            # short of the left margin at x=417..433.
            edge = rim[5:] & (r[5:] - r[:-5] > 9)
            edges = np.flatnonzero((edge.mean(axis=1) > 0.73) & (edge[:, :9].mean(axis=1) > 0.5))
            if edges.size:
                y1 = start + int(edges[0])
        return self._read_card_text(rgb1080, (415, y0, 676, y1))

    def recognize_rgb(self, rgb: np.ndarray, lang: str | None = None) -> OcrResult:
        """Recognize an RGB frame normalized to 1920x1080 with RapidOCR fast paths and WinRT fallback."""
        self._check_cancelled()
        t0 = time.perf_counter()
        rgb1080 = normalize_to_logical_1080p(rgb)
        h, w = rgb1080.shape[:2]
        eff_lang = lang or self.default_lang
        chinese = eff_lang.lower().startswith("zh")
        if self._chinese_cards != chinese:
            self._chinese_cards = chinese
            self.invalidate_shop_cache()

        if self.rapid.is_available():
            roi_map = self.rapid.recognize_lines_batch(rgb1080, FAST_HUD_ROIS if chinese else _EN_HUD_ROIS)
            self._check_cancelled()

            shop_title_txt = (roi_map.get("shop_title") or {}).get("text", "")
            next_rnd_txt = (roi_map.get("btn_next_round") or {}).get("text", "")
            is_shop = bool(_RX_SHOP_TITLE.search(shop_title_txt) or _RX_NEXT_ROUND.search(next_rnd_txt)
                           or has_shop_layout(rgb1080))

            if is_shop:
                # Keep shop action buttons from batch pass + shift-immune wide det+rec HUD zones + cached slot OCR.
                # Deliberately omit fixed combat-aligned clues/informants/seals ROIs which clip shifted shop counters!
                lines = [
                    ln
                    for key, ln in roi_map.items()
                    if key in ("shop_title", "btn_reroll", "btn_next_round")
                ]
                lines.extend(self._read_shop_hud_zones_cached(rgb1080))
                lines.extend(self._read_shop_slots_cached(rgb1080))
                return OcrResult(
                    language=eff_lang,
                    width=w,
                    height=h,
                    ocr_ms=int((time.perf_counter() - t0) * 1000),
                    lines=lines,
                )

            round_txt = (roi_map.get("round") or {}).get("text", "")
            play_txt = (roi_map.get("btn_play") or {}).get("text", "")
            disc_txt = (roi_map.get("btn_discard") or {}).get("text", "")
            me_txt = (roi_map.get("score_me") or {}).get("text", "")
            opp_txt = (roi_map.get("score_opp") or {}).get("text", "")

            has_round = bool(_RX_IN_GAME_ROUND.search(round_txt))
            has_controls = bool(_RX_PLAY_OR_DISC.search(play_txt) or _RX_PLAY_OR_DISC.search(disc_txt))
            has_scores = bool(_RX_SCORE_LABEL.search(me_txt) or _RX_SCORE_LABEL.search(opp_txt))

            numeric_controls = (
                re.search(r"\d{1,2}\s*[/／]\s*\d{1,2}\s*$", round_txt)
                and all(re.search(r"[(（]\s*\d{1,2}\s*[)）]", text) for text in (play_txt, disc_txt))
            )
            if (has_round and has_controls) or numeric_controls:
                # Active combat screen with visible Play/Discard controls (never fires on victory/defeat/banner overlays)
                self.invalidate_shop_cache()
                lines = [
                    ln
                    for key, ln in roi_map.items()
                    if key not in ("shop_title", "btn_reroll", "btn_next_round")
                ]
                return OcrResult(
                    language=eff_lang,
                    width=w,
                    height=h,
                    ocr_ms=int((time.perf_counter() - t0) * 1000),
                    lines=lines,
                )

            # Menu / banner / victory / defeat / modal screen: use WinRT fast full-screen scan,
            # augmented with RapidOCR banner target read if needed; fall back to RapidOCR full if WinRT unavailable.
            self.invalidate_shop_cache()
            winrt = self._get_winrt()
            if winrt is not None:
                try:
                    w_res = winrt.recognize_rgb(rgb1080, lang=eff_lang)
                    lines = list(w_res.lines)
                    # Merge any high-confidence RapidOCR HUD score/round lines that WinRT may have garbled
                    for key in ("round", "score_me", "score_opp", "clues", "informants"):
                        if key in roi_map:
                            lines.append(roi_map[key])
                    # Opponent selection screen: WinRT frequently drops stylized white character names
                    # (e.g. '04 边沁', '03 劳伦') AND top-left header over dark/bright art; trigger
                    # RapidOCR nameplate scan whenever Challenge or Scarlet Gambit menu cues appear!
                    w_joined = " ".join(str(ln.get("text") or "").replace(" ", "") for ln in w_res.lines)
                    is_rechallenge = ("重新挑战" in w_joined) or ("rechallenge" in w_joined.lower())
                    if (not is_rechallenge) and (
                        _RX_CHALLENGE_BTN.search(w_joined) or _RX_OPPONENT_MENU.search(w_joined)
                    ):
                        lines.extend(self.rapid.recognize_crop(rgb1080, OPPONENT_NAMEPLATE_ZONE))
                        # The small Cleared label can lose letters even when Challenge is intact.
                        if (
                            "scarletgambit" in w_joined.lower()
                            and "challenge" in w_joined.lower().split()
                            and not _RX_CLEARED.search(w_joined)
                        ):
                            panel = self.rapid.recognize_crop(rgb1080, OPPONENT_CHALLENGE_ZONE)
                            lines.extend(ln for ln in panel if _RX_CLEARED.search(ln.get("text") or ""))
                    return OcrResult(
                        language=w_res.language,
                        width=w,
                        height=h,
                        ocr_ms=int((time.perf_counter() - t0) * 1000),
                        lines=lines,
                    )
                except InterruptedError:
                    raise
                except Exception:
                    pass

            full_lines = self.rapid.recognize_full(rgb1080)
            return OcrResult(
                language=eff_lang,
                width=w,
                height=h,
                ocr_ms=int((time.perf_counter() - t0) * 1000),
                lines=full_lines,
            )

        # RapidOCR unavailable -> pure WinRT fallback
        winrt = self._get_winrt()
        if winrt is None:
            return OcrResult(language=eff_lang, width=w, height=h, ocr_ms=0, lines=[])
        return winrt.recognize_rgb(rgb1080, lang=eff_lang)

    def close(self) -> None:
        self.invalidate_shop_cache()
        if self._winrt is not None:
            self._winrt.close()

    def __enter__(self) -> "HybridOcrEngine":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
