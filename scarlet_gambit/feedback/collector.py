"""Rigorous, privacy-first anomaly collector with strict UID redaction and Scheme-C GitHub Issue builder."""

from __future__ import annotations

import json
import os
import re
import secrets
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scarlet_gambit import __version__
from scarlet_gambit.data_loader import CardDatabase, LocalePack, edition_markups, normalize_text
from scarlet_gambit.engine.models import ShopOffer
from scarlet_gambit.settings_store import default_app_data_dir
from scarlet_gambit.vision.cards_vision import normalize_to_logical_1080p
from scarlet_gambit.vision.coordinates import (
    SHOP_PORTRAIT_REL,
    SHOP_PRICE_BTN_REL,
    SHOP_SLOT_BOXES,
    SHOP_TITLE_REL,
)
from scarlet_gambit.vision.shop_vision import (
    CardIconBank,
    classify_card_border_category,
    compute_color_phash,
)

from scarlet_gambit.repository import GITHUB_REPO

GITHUB_NEW_ISSUE_URL = f"https://github.com/{GITHUB_REPO}/issues/new"

# Bottom-left game UID banner on logical 1920x1080 frames (x0, y0, x1, y1)
UID_REDACT_BOX_1080P: tuple[int, int, int, int] = (0, 1015, 480, 1080)

MAX_QUEUE_ITEMS = 50
MAX_ISSUE_URL_LEN = 6000
UI_STUCK_MIN_FRAMES = 8
UI_STUCK_MIN_BRIGHTNESS = 25.0
ICON_OCR_CONFLICT_MAX_RMSE = 0.11
SCORE_DRIFT_MIN_VALUE = 100.0
SCORE_DRIFT_MIN_RATIO = 0.25

ANOMALY_KINDS: tuple[str, ...] = (
    "unknown_shop_card",
    "edition_price_mismatch",
    "shop_price_mismatch",
    "icon_ocr_conflict",
    "score_prediction_drift",
    "ui_stuck_unknown",
    "hand_stalled",
)

_SAFE_ITEM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}\Z")
_UID_TAG_RE = re.compile(r"U\s*[I丨l|1]\s*D\s*[:：._\-\s]*\d(?:[\s\-]*\d){4,}", re.IGNORECASE)
_UID_10DIGIT_RE = re.compile(r"(?<!\d)100\d{7}(?!\d)")


@dataclass(frozen=True)
class IssueDraft:
    url: str
    full_body: str
    count: int
    omitted: int


def default_feedback_queue_dir() -> Path:
    """Return `%LOCALAPPDATA%\\ScarletGambit\\feedback_queue` (never inside repo workspace)."""
    return default_app_data_dir() / "feedback_queue"


def scrub_uid_text(text: str) -> str:
    """Redact game UID patterns from OCR strings and metadata."""
    if not text:
        return ""
    cleaned = _UID_TAG_RE.sub("[UID_REDACTED]", str(text))
    cleaned = _UID_10DIGIT_RE.sub("[UID_REDACTED]", cleaned)
    return cleaned


def scrub_metadata(obj: Any) -> Any:
    """Recursively scrub UID patterns from every string inside a JSON-serializable object."""
    if isinstance(obj, str):
        return scrub_uid_text(obj)
    if isinstance(obj, dict):
        return {str(k): scrub_metadata(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub_metadata(v) for v in obj]
    if isinstance(obj, tuple):
        return [scrub_metadata(v) for v in obj]
    return obj


def redact_fullscreen_uid(frame_rgb: np.ndarray) -> np.ndarray:
    """Normalize frame to logical 1920x1080 and solid-black redact the bottom-left UID region."""
    norm = normalize_to_logical_1080p(frame_rgb).copy()
    h, w = norm.shape[:2]
    x0, y0, x1, y1 = UID_REDACT_BOX_1080P
    norm[min(h, y0) : min(h, y1), min(w, x0) : min(w, x1)] = 0
    return norm


def crop_shop_slot(frame_rgb: np.ndarray, slot_index: int) -> np.ndarray | None:
    """Crop strictly the single shop slot box (~512x216 px) — never saves full-screen pixels."""
    if not (0 <= slot_index < len(SHOP_SLOT_BOXES)):
        return None
    norm = normalize_to_logical_1080p(frame_rgb)
    sx0, sy0, sx1, sy1 = SHOP_SLOT_BOXES[slot_index]
    crop = norm[sy0:sy1, sx0:sx1]
    if crop.size == 0:
        return None
    return crop.copy()


def _phash_hamming(h1: str, h2: str) -> int:
    if not h1 or not h2 or len(h1) != len(h2):
        return 64
    try:
        return (int(h1, 16) ^ int(h2, 16)).bit_count()
    except ValueError:
        return 64


def _extract_slot_ocr_parts(
    ocr_lines: list[dict[str, Any]],
    slot_index: int,
    locales: list[LocalePack] | None = None,
) -> tuple[str, str, str]:
    """Return (raw_title, body_text, combined_text) for a shop slot box."""
    if not (0 <= slot_index < len(SHOP_SLOT_BOXES)):
        return "", "", ""
    sx0, sy0, sx1, sy1 = SHOP_SLOT_BOXES[slot_index]
    tx0, ty0, tx1, ty1 = SHOP_TITLE_REL
    bx0, by0, _, _ = SHOP_PRICE_BTN_REL

    slot_lines: list[tuple[float, float, float, float, str]] = []
    for ln in ocr_lines or []:
        txt = (ln.get("text") or "").strip()
        if not txt:
            continue
        words = ln.get("words") or []
        if words:
            xs = [w["x"] for w in words]
            ys = [w["y"] for w in words]
            x2s = [w["x"] + w["w"] for w in words]
            y2s = [w["y"] + w["h"] for w in words]
            x0, y0 = float(min(xs)), float(min(ys))
            cx, cy = (x0 + max(x2s)) / 2.0, (y0 + max(y2s)) / 2.0
        else:
            cx, cy = float(ln.get("cx", 0)), float(ln.get("cy", 0))
            x0, y0 = float(ln.get("x", 0)), float(ln.get("y", 0))
        if sx0 - 10 <= cx <= sx1 + 10 and sy0 - 10 <= cy <= sy1 + 15:
            slot_lines.append((cx, cy, x0, y0, txt))

    title_parts: list[str] = []
    body_parts: list[str] = []
    all_parts: list[str] = []
    for cx, cy, x0, y0, txt in sorted(slot_lines, key=lambda item: (item[3], item[2])):
        all_parts.append(txt)
        rel_x = x0 - sx0
        rel_cx = cx - sx0
        rel_cy = cy - sy0
        if rel_cy >= by0 - 8 and rel_cx >= bx0 - 40:
            continue
        if rel_cy <= ty1 + 12 and rel_x <= tx1 - 20 and rel_cx <= tx1 + 25:
            clean = re.sub(r"^[》>《<·•\-\s]+", "", txt).strip()
            if clean:
                title_parts.append(clean)
            continue
        body_parts.append(txt)

    raw_title = title_parts[0] if title_parts else ""
    if locales and raw_title:
        for loc in locales:
            for rwords in loc.rarities.values():
                for rw in rwords:
                    if rw in raw_title and len(raw_title) > len(rw):
                        raw_title = re.sub(rf"[《<0-9一\-—\s]*{re.escape(rw)}.*$", "", raw_title).strip()
    return raw_title, " ".join(body_parts), " ".join(all_parts)


def _line_overlaps_uid_region(ln: dict[str, Any]) -> bool:
    """Return True when an OCR line's bounding box overlaps the logical bottom-left UID region."""
    words = ln.get("words") or []
    x0: float | None = None
    y1: float | None = None
    if words:
        try:
            x0 = float(min(w["x"] for w in words))
            y1 = float(max(w["y"] + w["h"] for w in words))
        except (KeyError, TypeError, ValueError):
            x0 = y1 = None
    elif "x" in ln and "y" in ln:
        try:
            x0 = float(ln["x"])
            y1 = float(ln["y"]) + float(ln.get("h", 0))
        except (TypeError, ValueError):
            x0 = y1 = None
    if x0 is None or y1 is None:
        return False
    ux0, uy0, ux1, uy1 = UID_REDACT_BOX_1080P
    return x0 < ux1 and y1 >= uy0 and x0 >= ux0 and y1 <= uy1 + 60


def _summarize_ocr_lines(ocr_lines: list[dict[str, Any]] | None, max_chars: int = 240) -> str:
    if not ocr_lines:
        return ""
    texts: list[str] = []
    for ln in ocr_lines:
        if not isinstance(ln, dict):
            continue
        if _line_overlaps_uid_region(ln):
            continue
        txt = (ln.get("text") or "").strip()
        if txt:
            texts.append(scrub_uid_text(txt))
    joined = scrub_uid_text(" | ".join(texts))
    if len(joined) > max_chars:
        return joined[: max_chars - 1] + "…"
    return joined


def _encode_png(rgb: np.ndarray) -> bytes | None:
    if rgb is None or rgb.size == 0:
        return None
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return None
    return buf.tobytes()


class AnomalyCollector:
    """Privacy-first anomaly detector & local queue with Scheme-C GitHub Issue submission."""

    def __init__(
        self,
        *,
        queue_dir: Path | None = None,
        enabled: bool = False,
        max_items: int = MAX_QUEUE_ITEMS,
        app_version: str = __version__,
        upload_endpoint: str = "",
    ):
        self.queue_dir: Path = Path(queue_dir) if queue_dir is not None else default_feedback_queue_dir()
        self.max_items: int = max(1, int(max_items))
        self.app_version: str = str(app_version or __version__)
        self.upload_endpoint: str = str(upload_endpoint or "").strip()

        self._lock = threading.RLock()
        self._enabled: bool = bool(enabled)
        self._unknown_streak: int = 0
        self._items: list[dict[str, Any]] = self._load_items_locked()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> bool:
        with self._lock:
            self._enabled = bool(enabled)
            if not self._enabled:
                self._unknown_streak = 0
            return self._enabled

    @property
    def has_upload_endpoint(self) -> bool:
        return bool(self.upload_endpoint)

    @property
    def _index_path(self) -> Path:
        return self.queue_dir / "items.json"

    @property
    def _images_dir(self) -> Path:
        return self.queue_dir / "images"

    def _load_items_locked(self) -> list[dict[str, Any]]:
        if not self._index_path.is_file():
            return []
        try:
            data = json.loads(self._index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return []
        if not isinstance(data, list):
            return []
        out: list[dict[str, Any]] = []
        for rec in data:
            if isinstance(rec, dict) and isinstance(rec.get("id"), str) and _SAFE_ITEM_ID_RE.match(rec["id"]):
                out.append(rec)
        return out

    def _save_items_locked(self) -> None:
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._items, ensure_ascii=False, indent=2) + "\n"
        tmp_path: Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(
                prefix=".feedback_",
                suffix=".tmp",
                dir=str(self.queue_dir),
            )
            tmp_path = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            last_exc: OSError | None = None
            for attempt in range(4):
                try:
                    os.replace(str(tmp_path), str(self._index_path))
                    tmp_path = None
                    last_exc = None
                    break
                except PermissionError as exc:
                    last_exc = exc
                    if attempt < 3:
                        time.sleep(0.02 * (attempt + 1))
            if last_exc is not None:
                raise last_exc
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _is_duplicate_locked(self, kind: str, dedup_key: str, phash: str = "", *, fuzzy_phash: bool = False) -> bool:
        for existing in self._items:
            if existing.get("kind") != kind or existing.get("app_version") != self.app_version:
                continue
            if dedup_key and existing.get("dedup_key") == dedup_key:
                return True
            if fuzzy_phash and phash and existing.get("phash"):
                if _phash_hamming(phash, str(existing.get("phash") or "")) <= 6:
                    return True
        return False

    def _enqueue_locked(
        self,
        *,
        kind: str,
        dedup_key: str,
        summary: str,
        image_rgb: np.ndarray | None,
        phash: str = "",
        fuzzy_phash: bool = False,
        locale: str = "zh_CN",
        round_num: int | None = None,
        slot_index: int | None = None,
        card_id: str | None = None,
        raw_name: str = "",
        ocr_text: str = "",
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if not self._enabled:
            return None
        clean_dedup_key = scrub_uid_text(dedup_key)
        if self._is_duplicate_locked(kind, clean_dedup_key, phash=phash, fuzzy_phash=fuzzy_phash):
            return None

        item_id = f"anm_{int(time.time() * 1000)}_{secrets.token_hex(3)}"
        has_image = False
        img_filename = ""
        img_w = 0
        img_h = 0

        if image_rgb is not None and image_rgb.size > 0:
            png_bytes = _encode_png(image_rgb)
            if png_bytes:
                self._images_dir.mkdir(parents=True, exist_ok=True)
                img_filename = f"{item_id}.png"
                (self._images_dir / img_filename).write_bytes(png_bytes)
                has_image = True
                img_h, img_w = int(image_rgb.shape[0]), int(image_rgb.shape[1])

        record = scrub_metadata(
            {
                "id": item_id,
                "kind": kind,
                "dedup_key": clean_dedup_key,
                "phash": phash,
                "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "app_version": self.app_version,
                "locale": locale or "zh_CN",
                "round_num": round_num,
                "slot_index": slot_index,
                "card_id": card_id,
                "raw_name": raw_name,
                "ocr_text": ocr_text,
                "summary": summary,
                "details": details or {},
                "has_image": has_image,
                "image_filename": img_filename,
                "image_width": img_w,
                "image_height": img_h,
            }
        )

        self._items.append(record)
        while len(self._items) > self.max_items:
            evicted = self._items.pop(0)
            ev_img = evicted.get("image_filename")
            if isinstance(ev_img, str) and ev_img:
                try:
                    (self._images_dir / Path(ev_img).name).unlink(missing_ok=True)
                except OSError:
                    pass

        self._save_items_locked()
        return dict(record)

    # ------------------------------------------------------------------
    # Detector 1: unknown_shop_card
    # ------------------------------------------------------------------

    def record_unknown_shop_card(
        self,
        offer: ShopOffer,
        *,
        frame_rgb: np.ndarray | None = None,
        ocr_text: str = "",
        border_category: str = "unknown",
        round_num: int | None = None,
        locale: str = "zh_CN",
    ) -> dict[str, Any] | None:
        """Detect non-sold-out shop slot with visible border/price where `card_id is None`."""
        with self._lock:
            if not self._enabled:
                return None
            if offer.sold_out or offer.card_id is not None:
                return None
            eff_cat = offer.category if offer.category != "unknown" else border_category
            has_visible_card = (eff_cat != "unknown") or (offer.price is not None and offer.price > 0)
            if not has_visible_card:
                return None

            crop = crop_shop_slot(frame_rgb, offer.slot_index) if frame_rgb is not None else None
            phash = ""
            if crop is not None:
                px0, py0, px1, py1 = SHOP_PORTRAIT_REL
                por = crop[py0:py1, px0:px1]
                if por.size > 0:
                    phash = compute_color_phash(por)

            clean_raw_name = scrub_uid_text(offer.raw_name)
            clean_ocr = scrub_uid_text(ocr_text)
            norm_name = normalize_text(clean_raw_name)
            if norm_name:
                dedup_key = f"unknown_shop_card:name:{norm_name}"
                fuzzy = False
            elif phash:
                dedup_key = f"unknown_shop_card:phash:{phash[:8]}"
                fuzzy = True
            else:
                norm_ocr = normalize_text(clean_ocr)[:32]
                dedup_key = f"unknown_shop_card:ocr:{norm_ocr or f'cat_{eff_cat}_p{offer.price}'}"
                fuzzy = False

            display_name = clean_raw_name or "(未识别名称)"
            return self._enqueue_locked(
                kind="unknown_shop_card",
                dedup_key=dedup_key,
                summary=f"未知商店卡: {display_name} (cat={eff_cat}, price={offer.price})",
                image_rgb=crop,
                phash=phash,
                fuzzy_phash=fuzzy,
                locale=locale,
                round_num=round_num,
                slot_index=offer.slot_index,
                card_id=None,
                raw_name=clean_raw_name,
                ocr_text=clean_ocr,
                details={
                    "category": eff_cat,
                    "price": offer.price,
                    "border_category": border_category,
                },
            )

    # ------------------------------------------------------------------
    # Detector 2: edition_price_mismatch
    # ------------------------------------------------------------------

    def record_edition_price_mismatch(
        self,
        offer: ShopOffer,
        base_price: int | None,
        *,
        frame_rgb: np.ndarray | None = None,
        ocr_text: str = "",
        round_num: int | None = None,
        locale: str = "zh_CN",
    ) -> dict[str, Any] | None:
        """Distinguish conflicting observed prices from possible Informant edition markups."""
        with self._lock:
            if not self._enabled:
                return None
            if offer.sold_out or not offer.card_id or base_price is None:
                return None
            delta = offer.price - int(base_price)
            if offer.price_conflict:
                kind = "shop_price_mismatch"
                summary = f"价格待核对: {offer.card_id} 识别价 {offer.price} vs 基础价 {base_price}"
            elif offer.category == "informant" and offer.edition is None and delta in edition_markups().values():
                kind = "edition_price_mismatch"
                summary = f"疑似漏识别版本: {offer.card_id} 实测价 {offer.price} vs 基础价 {base_price} (+{delta})"
            else:
                return None

            crop = crop_shop_slot(frame_rgb, offer.slot_index) if frame_rgb is not None else None
            phash = ""
            if crop is not None:
                px0, py0, px1, py1 = SHOP_PORTRAIT_REL
                por = crop[py0:py1, px0:px1]
                if por.size > 0:
                    phash = compute_color_phash(por)

            dedup_key = f"{kind}:{offer.card_id}:{offer.price}:{int(base_price)}"
            return self._enqueue_locked(
                kind=kind,
                dedup_key=dedup_key,
                summary=summary,
                image_rgb=crop,
                phash=phash,
                locale=locale,
                round_num=round_num,
                slot_index=offer.slot_index,
                card_id=offer.card_id,
                raw_name=offer.raw_name,
                ocr_text=ocr_text,
                details={
                    "observed_price": offer.price,
                    "base_price": int(base_price),
                    "price_delta": delta,
                },
            )

    # ------------------------------------------------------------------
    # Detector 3: icon_ocr_conflict
    # ------------------------------------------------------------------

    def record_icon_ocr_conflict(
        self,
        *,
        slot_index: int,
        ocr_card_id: str,
        icon_card_id: str,
        icon_rmse: float,
        icon_ok: bool = True,
        frame_rgb: np.ndarray | None = None,
        raw_name: str = "",
        ocr_text: str = "",
        round_num: int | None = None,
        locale: str = "zh_CN",
    ) -> dict[str, Any] | None:
        """Detect OCR title match A disagreeing with high-confidence CardIconBank match B."""
        with self._lock:
            if not self._enabled:
                return None
            if not ocr_card_id or not icon_card_id or ocr_card_id == icon_card_id:
                return None
            if (not icon_ok) or float(icon_rmse) > ICON_OCR_CONFLICT_MAX_RMSE:
                return None

            crop = crop_shop_slot(frame_rgb, slot_index) if frame_rgb is not None else None
            phash = ""
            if crop is not None:
                px0, py0, px1, py1 = SHOP_PORTRAIT_REL
                por = crop[py0:py1, px0:px1]
                if por.size > 0:
                    phash = compute_color_phash(por)

            dedup_key = f"icon_ocr_conflict:{ocr_card_id}:{icon_card_id}"
            return self._enqueue_locked(
                kind="icon_ocr_conflict",
                dedup_key=dedup_key,
                summary=f"图文识别冲突: OCR={ocr_card_id} vs 立绘={icon_card_id} (rmse={icon_rmse:.4f})",
                image_rgb=crop,
                phash=phash,
                locale=locale,
                round_num=round_num,
                slot_index=slot_index,
                card_id=ocr_card_id,
                raw_name=raw_name,
                ocr_text=ocr_text,
                details={
                    "ocr_card_id": ocr_card_id,
                    "icon_card_id": icon_card_id,
                    "icon_rmse": round(float(icon_rmse), 5),
                },
            )

    # ------------------------------------------------------------------
    # Combined shop frame inspector (hooks cleanly into Assistant._handle_shop)
    # ------------------------------------------------------------------

    def inspect_shop_frame(
        self,
        offers: list[ShopOffer],
        ocr_lines: list[dict[str, Any]],
        frame_rgb: np.ndarray | None,
        card_db: CardDatabase,
        locales: list[LocalePack],
        icon_bank: CardIconBank | None = None,
        *,
        round_num: int | None = None,
        locale: str = "zh_CN",
    ) -> list[dict[str, Any]]:
        """Inspect all shop offers for detectors 1, 2, and 3 in one non-invasive pass."""
        if not self.enabled:
            return []

        rgb1080 = normalize_to_logical_1080p(frame_rgb) if frame_rgb is not None else None
        created: list[dict[str, Any]] = []

        for offer in offers:
            if offer.sold_out:
                continue
            raw_title, body_text, full_ocr = _extract_slot_ocr_parts(ocr_lines, offer.slot_index, locales=locales)
            border_cat = "unknown"
            icon_match: dict[str, Any] | None = None
            if rgb1080 is not None and 0 <= offer.slot_index < len(SHOP_SLOT_BOXES):
                sx0, sy0, sx1, sy1 = SHOP_SLOT_BOXES[offer.slot_index]
                px0, py0, px1, py1 = SHOP_PORTRAIT_REL
                portrait = rgb1080[sy0 + py0 : sy0 + py1, sx0 + px0 : sx0 + px1]
                if portrait.size > 0:
                    border_cat = classify_card_border_category(portrait)
                    if icon_bank is not None:
                        icon_match = icon_bank.match(
                            portrait,
                            category_hint=border_cat if border_cat != "unknown" else None,
                        )

            # Detector 1: unknown_shop_card
            if offer.card_id is None:
                rec = self.record_unknown_shop_card(
                    offer,
                    frame_rgb=rgb1080,
                    ocr_text=full_ocr,
                    border_category=border_cat,
                    round_num=round_num,
                    locale=locale,
                )
                if rec:
                    created.append(rec)
                continue

            # Detector 2: edition_price_mismatch
            cdef = card_db.get(offer.card_id)
            if cdef is not None and cdef.base_price is not None:
                rec = self.record_edition_price_mismatch(
                    offer,
                    cdef.base_price,
                    frame_rgb=rgb1080,
                    ocr_text=full_ocr,
                    round_num=round_num,
                    locale=locale,
                )
                if rec:
                    created.append(rec)

            # Detector 3: icon_ocr_conflict (OCR title match A vs high-confidence icon match B)
            if icon_match is not None and icon_match.get("ok") and float(icon_match.get("rmse", 1.0)) <= ICON_OCR_CONFLICT_MAX_RMSE:
                ocr_card = card_db.lookup(
                    raw_title,
                    effect_text=body_text,
                    category_hint=border_cat if border_cat != "unknown" else None,
                )
                # A nearest-neighbor search cannot contradict an answer absent from its candidates.
                if (ocr_card is not None and icon_bank is not None
                        and ocr_card.id in icon_bank.card_ids
                        and border_cat in ("unknown", ocr_card.category)
                        and ocr_card.id != icon_match.get("card_id")):
                    rec = self.record_icon_ocr_conflict(
                        slot_index=offer.slot_index,
                        ocr_card_id=ocr_card.id,
                        icon_card_id=str(icon_match["card_id"]),
                        icon_rmse=float(icon_match["rmse"]),
                        icon_ok=bool(icon_match["ok"]),
                        frame_rgb=rgb1080,
                        raw_name=raw_title or offer.raw_name,
                        ocr_text=full_ocr,
                        round_num=round_num,
                        locale=locale,
                    )
                    if rec:
                        created.append(rec)

        return created

    # ------------------------------------------------------------------
    # Detector 4: score_prediction_drift
    # ------------------------------------------------------------------

    def record_score_prediction_drift(
        self,
        *,
        expected_score: float,
        actual_delta: float,
        frame_rgb: np.ndarray | None = None,
        ocr_lines: list[dict[str, Any]] | None = None,
        round_num: int | None = None,
        hand_type: str = "",
        informant_ids: list[str] | None = None,
        cards_summary: list[str] | None = None,
        score_factors: str = "",
        informant_state: list[str] | None = None,
        locale: str = "zh_CN",
    ) -> dict[str, Any] | None:
        """Detect large prediction drift after a played hand finishes scoring."""
        with self._lock:
            if not self._enabled:
                return None
            exp_val = float(expected_score)
            act_val = float(actual_delta)
            if act_val < SCORE_DRIFT_MIN_VALUE or exp_val < SCORE_DRIFT_MIN_VALUE:
                return None
            ratio = abs(act_val - exp_val) / max(act_val, exp_val)
            if ratio < SCORE_DRIFT_MIN_RATIO:
                return None

            redacted = redact_fullscreen_uid(frame_rgb) if frame_rgb is not None else None
            phash = compute_color_phash(redacted) if redacted is not None else ""
            infs = [str(x) for x in (informant_ids or [])]
            exp_bucket = int(round(exp_val / 50.0))
            dedup_key = f"score_prediction_drift:r{round_num}:{hand_type}:{','.join(infs)}:{exp_bucket}"

            return self._enqueue_locked(
                kind="score_prediction_drift",
                dedup_key=dedup_key,
                summary=(
                    f"计分预测偏差: 实测 +{int(round(act_val))} vs 预测 {int(round(exp_val))} "
                    f"(误差 {ratio * 100:.1f}%, {hand_type or 'hand'})"
                ),
                image_rgb=redacted,
                phash=phash,
                locale=locale,
                round_num=round_num,
                ocr_text=_summarize_ocr_lines(ocr_lines),
                details={
                    "expected_score": round(exp_val, 1),
                    "actual_delta": round(act_val, 1),
                    "drift_ratio": round(ratio, 4),
                    "hand_type": hand_type,
                    "informants": infs,
                    "cards": list(cards_summary or []),
                    "score_factors": score_factors,
                    "informant_state": list(informant_state or []),
                },
            )

    def record_hand_stall(self, *, reason: str, frame_rgb: np.ndarray | None, round_num: int,
                          hand_count: int | None, locale: str) -> dict[str, Any] | None:
        with self._lock:
            if not self._enabled:
                return None
            redacted = redact_fullscreen_uid(frame_rgb) if frame_rgb is not None else None
            return self._enqueue_locked(
                kind="hand_stalled", dedup_key=f"hand_stalled:{round_num}:{reason}:{hand_count}",
                summary=f"R{round_num} · {reason} · n={hand_count if hand_count is not None else '?'}",
                round_num=round_num, image_rgb=redacted, locale=locale,
                details={"reason": reason, "hand_count": hand_count},
            )

    # ------------------------------------------------------------------
    # Detector 5: ui_stuck_unknown
    # ------------------------------------------------------------------

    def observe_screen_state(
        self,
        screen_state: str,
        frame_rgb: np.ndarray | None,
        ocr_lines: list[dict[str, Any]] | None = None,
        *,
        round_num: int | None = None,
        locale: str = "zh_CN",
    ) -> dict[str, Any] | None:
        """Track consecutive non-dark `unknown` frames; record anomaly at >= 8 frames."""
        with self._lock:
            if not self._enabled:
                self._unknown_streak = 0
                return None
            if screen_state != "unknown":
                self._unknown_streak = 0
                return None
            if frame_rgb is None or frame_rgb.size == 0:
                return None

            mean_brightness = float(np.mean(frame_rgb))
            if mean_brightness < UI_STUCK_MIN_BRIGHTNESS:
                # Dark loading / black transition screen — reset streak cleanly
                self._unknown_streak = 0
                return None

            self._unknown_streak += 1
            if self._unknown_streak < UI_STUCK_MIN_FRAMES:
                return None

            return self._record_ui_stuck_locked(
                frame_rgb=frame_rgb,
                ocr_lines=ocr_lines,
                streak=self._unknown_streak,
                mean_brightness=mean_brightness,
                round_num=round_num,
                locale=locale,
            )

    def _record_ui_stuck_locked(
        self,
        *,
        frame_rgb: np.ndarray,
        ocr_lines: list[dict[str, Any]] | None,
        streak: int,
        mean_brightness: float,
        round_num: int | None,
        locale: str,
    ) -> dict[str, Any] | None:
        redacted = redact_fullscreen_uid(frame_rgb)
        phash = compute_color_phash(redacted)
        ocr_summary = _summarize_ocr_lines(ocr_lines)
        dedup_key = f"ui_stuck_unknown:{phash[:8] or normalize_text(ocr_summary)[:24]}"
        return self._enqueue_locked(
            kind="ui_stuck_unknown",
            dedup_key=dedup_key,
            summary=f"未识别界面卡住 ({streak} 帧, 亮度 {mean_brightness:.0f})",
            image_rgb=redacted,
            phash=phash,
            fuzzy_phash=bool(phash),
            locale=locale,
            round_num=round_num,
            ocr_text=ocr_summary,
            details={
                "consecutive_frames": streak,
                "mean_brightness": round(mean_brightness, 1),
            },
        )

    # ------------------------------------------------------------------
    # Queue Inspection, Safe Image Serving, Deletion & Explorer Open
    # ------------------------------------------------------------------

    def count(self) -> int:
        with self._lock:
            return len(self._items)

    def list_items(self) -> list[dict[str, Any]]:
        """Return queued anomalies newest-first with image URL metadata."""
        with self._lock:
            out: list[dict[str, Any]] = []
            for item in reversed(self._items):
                rec = dict(item)
                rec["image_url"] = f"/api/feedback/image/{rec['id']}" if rec.get("has_image") else None
                out.append(rec)
            return out

    @staticmethod
    def validate_item_id(item_id: str) -> str | None:
        if not isinstance(item_id, str):
            return None
        cleaned = item_id.strip()
        if not _SAFE_ITEM_ID_RE.match(cleaned):
            return None
        return cleaned

    def get_image_bytes(self, item_id: str) -> bytes | None:
        """Safely read the PNG bytes for an anomaly item (blocks any path traversal)."""
        safe_id = self.validate_item_id(item_id)
        if not safe_id:
            return None
        images_root = self._images_dir.resolve()
        candidate = (images_root / f"{safe_id}.png").resolve()
        try:
            candidate.relative_to(images_root)
        except ValueError:
            return None
        if not candidate.is_file():
            return None
        try:
            return candidate.read_bytes()
        except OSError:
            return None

    def delete_item(self, item_id: str) -> bool:
        """Safely delete a queued anomaly item and its PNG crop (blocks path traversal)."""
        safe_id = self.validate_item_id(item_id)
        if not safe_id:
            return False
        with self._lock:
            idx = next((i for i, it in enumerate(self._items) if it.get("id") == safe_id), None)
            if idx is None:
                return False
            removed = self._items.pop(idx)
            img_name = removed.get("image_filename")
            if isinstance(img_name, str) and img_name:
                images_root = self._images_dir.resolve()
                candidate = (images_root / Path(img_name).name).resolve()
                try:
                    candidate.relative_to(images_root)
                    candidate.unlink(missing_ok=True)
                except (ValueError, OSError):
                    pass
            self._save_items_locked()
            return True

    def clear_all(self) -> int:
        """Delete all queued anomaly items and their stored PNG images."""
        with self._lock:
            removed_count = len(self._items)
            for item in self._items:
                img_name = item.get("image_filename")
                if isinstance(img_name, str) and img_name:
                    try:
                        (self._images_dir / Path(img_name).name).unlink(missing_ok=True)
                    except OSError:
                        pass
            self._items = []
            self._unknown_streak = 0
            if self._index_path.is_file():
                self._save_items_locked()
            return removed_count

    def open_queue_folder(self) -> tuple[bool, str]:
        """Open the local redacted feedback folder in Windows Explorer."""
        try:
            self.queue_dir.mkdir(parents=True, exist_ok=True)
            if sys.platform == "win32" and hasattr(os, "startfile"):
                os.startfile(str(self.queue_dir))  # type: ignore[attr-defined]
                return True, str(self.queue_dir)
            return False, f"Folder ready at: {self.queue_dir}"
        except OSError as exc:
            return False, str(exc)

    # ------------------------------------------------------------------
    # Scheme-C GitHub Pre-Filled Issue URL Builder (<= 6000 chars)
    # ------------------------------------------------------------------

    def build_github_issue_url(
        self,
        item_ids: list[str] | None = None,
        *,
        app_version: str | None = None,
        locale: str = "zh_CN",
        window_size: tuple[int, int] | None = None,
    ) -> str:
        """Build a pre-filled GitHub link within the browser length limit."""
        return self.build_github_issue_draft(
            item_ids, app_version=app_version, locale=locale, window_size=window_size,
        ).url

    def build_github_issue_draft(
        self,
        item_ids: list[str] | None = None,
        *,
        app_version: str | None = None,
        locale: str = "zh_CN",
        window_size: tuple[int, int] | None = None,
    ) -> IssueDraft:
        """Build the link and a copyable report from one snapshot of the redacted queue."""
        ver = str(app_version or self.app_version or __version__)[:32]
        loc = str(locale or "zh_CN")[:16]
        with self._lock:
            if item_ids is not None:
                wanted = {self.validate_item_id(x) for x in item_ids}
                wanted.discard(None)
                selected = [dict(it) for it in self._items if it.get("id") in wanted]
            else:
                selected = [dict(it) for it in self._items]

        is_en = loc.lower().startswith("en")
        count = len(selected)
        kinds_present = sorted({it["kind"] if it.get("kind") in ANOMALY_KINDS else "unknown" for it in selected})
        versions = [f"v{it['app_version']}" if it.get("app_version") else "?" for it in selected]
        version_label = versions[0][:32] if count and len(set(versions)) == 1 else ("multiple versions" if is_en else "多版本")
        if is_en:
            title = (
                f"[Feedback] {count} card/recognition anomaly report(s) ({version_label})"
                if count
                else f"[Feedback] Card / recognition anomaly report (v{ver})"
            )
            header = (
                f"### Environment\n"
                f"- Exported with: `v{ver}`\n"
                f"- Locale: `{loc}`\n"
                f"- Anomalies Attached: `{count}` ({', '.join(kinds_present) or 'manual'})\n\n"
                f"### How to attach redacted screenshots\n"
                f"1. Click **Open Redacted Folder** in the app (UID is already cropped/blacked out).\n"
                f"2. Drag & drop the PNG files from `images/` directly into this issue box.\n\n"
                f"### Anomaly Summary\n"
                f"| # | Capture version | Type | Card / OCR | Details | PNG |\n"
                f"|---|---|---|---|---|---|\n"
            )
        else:
            title = (
                f"[异常反馈] {count} 条卡牌/识别异常报告 ({version_label})"
                if count
                else f"[异常反馈] 卡牌/识别异常反馈 (v{ver})"
            )
            header = (
                f"### 环境信息\n"
                f"- 导出版本：`v{ver}`\n"
                f"- 语言环境：`{loc}`\n"
                f"- 异常条目数：`{count}`（{', '.join(kinds_present) or '手动反馈'}）\n\n"
                f"### 附上脱敏截图步骤\n"
                f"1. 在软件「异常反馈」页点击 **打开脱敏目录**（截图已自动裁剪或抹黑左下角 UID）。\n"
                f"2. 将 `images/` 中的 PNG 图片直接拖拽到下方即可上传。\n\n"
                f"### 异常清单\n"
                f"| # | 采集版本 | 类型 | 卡牌 / OCR 原文 | 摘要 | 截图文件 |\n"
                f"|---|---|---|---|---|---|\n"
            )

        if window_size and all(isinstance(v, int) and 0 < v < 65536 for v in window_size):
            label = "Current game client" if is_en else "当前游戏窗口"
            header = header.replace("\n\n", f"\n- {label} `{window_size[0]}×{window_size[1]}`\n\n", 1)

        def _encode_url(body_text: str) -> str:
            qs = urllib.parse.urlencode(
                {
                    "title": scrub_uid_text(title),
                    "labels": "bug,card-data",
                    "body": scrub_uid_text(body_text),
                },
                quote_via=urllib.parse.quote,
            )
            return f"{GITHUB_NEW_ISSUE_URL}?{qs}"

        def _cell(val: Any, limit: int = 56) -> str:
            s = scrub_uid_text(str(val or "")).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()
            if len(s) > limit:
                s = s[: limit - 1] + "…"
            return s or "—"

        rows: list[str] = []
        for idx, (it, version) in enumerate(zip(selected, versions), start=1):
            ocr_snippet = it.get("raw_name") or it.get("card_id") or it.get("ocr_text") or ""
            snippet_limit = 48
            if it.get("ocr_text") and it.get("raw_name"):
                ocr_snippet = str(it["ocr_text"])
                if it["raw_name"] not in ocr_snippet:
                    ocr_snippet = f"{it['raw_name']} / {ocr_snippet}"
                snippet_limit = 240
            if it.get("kind") == "score_prediction_drift":
                details = it.get("details") or {}
                cards = ", ".join(map(str, details.get("cards") or []))
                owned = ", ".join(map(str, details.get("informant_state") or details.get("informants") or []))
                factors = details.get("score_factors")
                parts = [f"R{it.get('round_num') or '?'}", cards, factors, owned]
                if cards or owned or factors:
                    ocr_snippet = " · ".join(str(p) for p in parts if p)
                    snippet_limit = 900
            row = (
                f"| {idx} | {_cell(version, 32)} | `{_cell(it.get('kind'), 28)}` "
                f"| {_cell(ocr_snippet, snippet_limit)} "
                f"| {_cell(it.get('summary'), 64)} "
                f"| `{_cell(it.get('image_filename') or 'none', 32)}` |\n"
            )
            rows.append(row)

        if not selected:
            message = "Describe the issue here" if is_en else "请在此补充遇到的问题"
            rows.append(f"| — | — | — | — | ({message}) | — |\n")

        full_body = scrub_uid_text(header + "".join(rows))
        url = _encode_url(full_body)
        if len(url) <= MAX_ISSUE_URL_LEN:
            return IssueDraft(url, full_body, count, 0)

        # Reserve the actual localized footer before admitting any whole table row.
        def shortened_url(visible: int) -> str:
            omitted = count - visible
            note = (f"{omitted} more records. Use Copy full report in the app to replace this description."
                    if is_en else f"还有 {omitted} 条未显示。请在软件中点击「复制完整报告」，粘贴替换本页正文。")
            return _encode_url(header + "".join(rows[:visible]) + "\n" + note)

        lo, hi = 0, count
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if len(shortened_url(mid)) <= MAX_ISSUE_URL_LEN:
                lo = mid
            else:
                hi = mid
        return IssueDraft(shortened_url(lo), full_body, count, count - lo)
