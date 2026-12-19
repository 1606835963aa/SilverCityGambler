"""Fast local RapidOCR (PP-OCRv4 ONNX) engine with fixed-ROI batch reading and WinRT fallback."""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from scarlet_gambit.vision.cards_vision import normalize_to_logical_1080p
from scarlet_gambit.vision.coordinates import SHOP_SLOT_BOXES
from scarlet_gambit.vision.ocr_worker import OcrResult, PersistentWinRTOcr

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

_RX_IN_GAME_ROUND = re.compile(r"(?:回合|round)\s*\d{1,2}\s*/\s*\d{1,2}", re.IGNORECASE)
_RX_PLAY_OR_DISC = re.compile(r"(?:出牌|弃牌|play|discard)\s*[（(]\s*\d+\s*[)）]", re.IGNORECASE)
_RX_SCORE_LABEL = re.compile(r"(?:我方|对方|对手|your\s*score|opponent|target)", re.IGNORECASE)
_RX_SHOP_TITLE = re.compile(r"(?:桌边服务|tabletop\s*service|services?)", re.IGNORECASE)
_RX_NEXT_ROUND = re.compile(r"(?:下一回合|next\s*round)", re.IGNORECASE)
_RX_BANNER_TARGET = re.compile(r"^\d{3,6}$")


def _rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim == 3 and rgb.shape[2] == 3:
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return rgb


def _crop_signature(rgb1080: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    crop = rgb1080[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
    return cv2.resize(gray, (48, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def _sig_similar(a: np.ndarray | None, b: np.ndarray | None, max_mad: float = 2.5) -> bool:
    if a is None or b is None or a.shape != b.shape:
        return False
    return float(np.mean(np.abs(a - b))) <= max_mad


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
    ):
        self._intra_threads = int(intra_op_num_threads)
        self._inter_threads = int(inter_op_num_threads)
        self._engine_factory = engine_factory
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
        winrt: PersistentWinRTOcr | None = None,
        enable_winrt_fallback: bool = True,
    ):
        self.default_lang = default_lang
        self._stop_event = stop_event
        self._timeout_s = float(timeout_s)
        self.rapid = rapid if rapid is not None else RapidOcrEngine()
        self._winrt = winrt
        self._enable_winrt_fallback = bool(enable_winrt_fallback)
        self._slot_cache: dict[int, tuple[np.ndarray, list[dict[str, Any]]]] = {}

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

    def _read_shop_slots_cached(self, rgb1080: np.ndarray) -> list[dict[str, Any]]:
        """Read the 4 shop card text areas via RapidOCR, reusing cached slots whose pixels didn't change."""
        slot_lines: list[dict[str, Any]] = []
        for idx, (x0, y0, x1, y1) in enumerate(SHOP_SLOT_BOXES):
            self._check_cancelled()
            # Focus RapidOCR det+rec on the text/price half of the slot (skip portrait artwork on left)
            text_box = (x0 + 130, y0, x1, y1)
            sig = _crop_signature(rgb1080, text_box)
            cached = self._slot_cache.get(idx)
            if cached is not None and _sig_similar(cached[0], sig):
                slot_lines.extend(cached[1])
            else:
                fresh = self.rapid.recognize_crop(rgb1080, text_box)
                self._slot_cache[idx] = (sig, fresh)
                slot_lines.extend(fresh)
        return slot_lines

    def recognize_rgb(self, rgb: np.ndarray, lang: str | None = None) -> OcrResult:
        """Recognize an RGB frame normalized to 1920x1080 with RapidOCR fast paths and WinRT fallback."""
        self._check_cancelled()
        t0 = time.perf_counter()
        rgb1080 = normalize_to_logical_1080p(rgb)
        h, w = rgb1080.shape[:2]
        eff_lang = lang or self.default_lang

        if self.rapid.is_available():
            roi_map = self.rapid.recognize_lines_batch(rgb1080, FAST_HUD_ROIS)
            self._check_cancelled()

            shop_title_txt = (roi_map.get("shop_title") or {}).get("text", "")
            next_rnd_txt = (roi_map.get("btn_next_round") or {}).get("text", "")
            is_shop = bool(_RX_SHOP_TITLE.search(shop_title_txt) or _RX_NEXT_ROUND.search(next_rnd_txt))

            if is_shop:
                # Keep non-combat header/button lines + high-precision per-slot cached card OCR
                lines = [
                    ln
                    for key, ln in roi_map.items()
                    if key in ("clues", "informants", "seals", "deck_ratio", "shop_title", "btn_reroll", "btn_next_round")
                ]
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

            if has_round and has_controls:
                # Active combat screen with visible Play/Discard controls (never fires on victory/defeat/banner overlays)
                self._slot_cache.clear()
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
            self._slot_cache.clear()
            winrt = self._get_winrt()
            if winrt is not None:
                try:
                    w_res = winrt.recognize_rgb(rgb1080, lang=eff_lang)
                    lines = list(w_res.lines)
                    # Merge any high-confidence RapidOCR HUD score/round lines that WinRT may have garbled
                    for key in ("round", "score_me", "score_opp", "clues", "informants"):
                        if key in roi_map:
                            lines.append(roi_map[key])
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
        self._slot_cache.clear()
        if self._winrt is not None:
            self._winrt.close()

    def __enter__(self) -> "HybridOcrEngine":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
