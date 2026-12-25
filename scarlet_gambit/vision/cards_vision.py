"""Language-agnostic playing card rank & 4-suit visual recognition (supports 6-12 dynamic hand size)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .coordinates import LOGICAL_H, LOGICAL_W

from scarlet_gambit.paths import resource_path

REPO_ROOT = resource_path()
DEFAULT_GLYPHS_PATH = resource_path("data", "templates", "glyphs.npz")
LEGACY_GLYPHS_PATH = resource_path("自动化", "templates", "glyphs.npz")

SEARCH_X0, SEARCH_X1 = 285, 1635
SEARCH_Y0, SEARCH_Y1 = 725, 1010  # Strictly below bright Play/Discard buttons (y=665..720)

NORM_H = 30
NORM_W = 46
NORM_PAD_Y = 2
SHIFT = 3

MAX_MATCH_DISTANCE = 95.0
MIN_CLASS_MARGIN = 2.0

# Typical single-card horizontal pitch at 1920x1080 is ~110 px for 8 cards (width ~881 px).
# Hand width scales smoothly for 6..12 cards (Argos has 10 cards, The Deal has 7, late round can have fewer).
DEFAULT_CARD_PITCH = 110.1


@dataclass(frozen=True)
class CardVisionResult:
    slot: int
    rank: str
    suit: str  # moon | rose | snowflake | feather | unknown
    center_x: int
    center_y: int
    rank_distance: float
    rank_margin: float
    suit_votes: int
    insignia: str | None = None


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Read image (including Unicode Windows paths) as RGB uint8 ndarray."""
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def normalize_to_logical_1080p(rgb: np.ndarray) -> np.ndarray:
    """Normalize any 16:9 resolution frame (720p/1080p/1440p/4K) to logical 1920x1080."""
    h, w = rgb.shape[:2]
    if (h, w) == (LOGICAL_H, LOGICAL_W):
        return rgb
    interp = cv2.INTER_AREA if w > LOGICAL_W else cv2.INTER_CUBIC
    return cv2.resize(rgb, (LOGICAL_W, LOGICAL_H), interpolation=interp)


def normalize_glyph(mask: np.ndarray) -> np.ndarray:
    """Normalize binary rank glyph mask to 34x46 float32 canvas."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    if arr.dtype != np.uint8:
        arr = (arr > 0).astype(np.uint8) * 255
    elif arr.max() <= 1:
        arr = (arr * 255).astype(np.uint8)
    h, w = arr.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Empty glyph mask")
    nw = max(1, int(round(w * NORM_H / float(h))))
    resized = cv2.resize(arr, (nw, NORM_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    canvas = np.zeros((NORM_H + NORM_PAD_Y * 2, NORM_W), dtype=np.float32)
    ox = (NORM_W - nw) // 2
    if ox < 0:
        resized = resized[:, :NORM_W]
        nw = NORM_W
        ox = 0
    canvas[NORM_PAD_Y : NORM_PAD_Y + NORM_H, ox : ox + nw] = resized
    return canvas


def _shift_distance(a: np.ndarray, b: np.ndarray) -> float:
    best = float("inf")
    for dx in range(-SHIFT, SHIFT + 1):
        if dx == 0:
            bb = b
        elif dx > 0:
            bb = np.zeros_like(b)
            bb[:, dx:] = b[:, :-dx]
        else:
            bb = np.zeros_like(b)
            bb[:, :dx] = b[:, -dx:]
        d = float(((a - bb) ** 2).sum())
        if d < best:
            best = d
    return best


class GlyphTemplateBank:
    def __init__(self, features: np.ndarray, labels: list[str]):
        self.features = np.asarray(features, dtype=np.float32)
        self.labels = [str(s) for s in labels]

    @classmethod
    def load(cls, path: Path | None = None) -> "GlyphTemplateBank":
        target = path
        if target is None:
            target = DEFAULT_GLYPHS_PATH if DEFAULT_GLYPHS_PATH.exists() else LEGACY_GLYPHS_PATH
        z = np.load(str(target), allow_pickle=False)
        return cls(z["features"], [str(s) for s in z["labels"]])

    def classify(self, mask: np.ndarray) -> dict[str, Any]:
        expected_shape = (NORM_H + 2 * NORM_PAD_Y, NORM_W)
        feat = mask if (mask.dtype == np.float32 and mask.shape == expected_shape) else normalize_glyph(mask)
        ds = np.array([_shift_distance(feat, t) for t in self.features], dtype=np.float64)
        order = np.argsort(ds)
        best_i = int(order[0])
        best_label = self.labels[best_i]
        best_d = float(ds[best_i])
        second_label, second_d = None, float("inf")
        for idx in order[1:]:
            lab = self.labels[int(idx)]
            if lab != best_label:
                second_label, second_d = lab, float(ds[int(idx)])
                break
        margin = (second_d - best_d) if second_label is not None else float("inf")
        ok = bool(best_d <= MAX_MATCH_DISTANCE and margin >= MIN_CLASS_MARGIN)
        return {
            "label": best_label,
            "distance": best_d,
            "second_label": second_label,
            "second_distance": second_d,
            "margin": margin,
            "ok": ok,
        }


def classify_suit_patch(
    rgb: np.ndarray,
    sx: int,
    top: int,
    slot_w: int,
) -> tuple[str, int]:
    """Pure visual HSV hue-bucket suit voter immune to insignia slash overlays.

    Calibrated on real Scarlet Gambit card faces:
      - moon:      Gold      H in [15, 34],  S > 65, V in [60, 230]
      - feather:   Teal      H in [68, 95],  S > 45, V in [45, 170]
      - snowflake: Deep Blue H in [98, 128], S > 60, V in [40, 160]
      - rose:      Crimson   (H >= 165 or H <= 7), S > 65, V in [40, 132]
                   (V <= 132 excludes bright orange-red Seize insignia slashes!)
    """
    h, w = rgb.shape[:2]
    y0c, y1c = max(0, top + 45), min(h, top + 145)
    x0c, x1c = max(0, sx + 12), min(w, sx + min(100, max(52, slot_w - 6)))
    y0m, y1m = max(0, top + 36), min(h, top + 72)
    x0m, x1m = max(0, sx), min(w, sx + 40)

    def vote(patch: np.ndarray) -> dict[str, int]:
        if patch.size == 0:
            return {"moon": 0, "feather": 0, "snowflake": 0, "rose": 0}
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        return {
            "moon": int(((H >= 15) & (H <= 34) & (S > 65) & (V >= 60) & (V <= 230)).sum()),
            "feather": int(((H >= 68) & (H <= 95) & (S > 45) & (V >= 45) & (V <= 170)).sum()),
            "snowflake": int(((H >= 98) & (H <= 128) & (S > 60) & (V >= 40) & (V <= 160)).sum()),
            "rose": int((((H >= 165) | (H <= 7)) & (S > 65) & (V >= 40) & (V <= 132)).sum()),
        }

    vc = vote(rgb[y0c:y1c, x0c:x1c])
    vm = vote(rgb[y0m:y1m, x0m:x1m])
    scores = {k: vc[k] + vm[k] * 2 for k in vc}
    best_suit = max(scores, key=lambda k: scores[k])
    if scores[best_suit] < 20:
        return "unknown", 0
    return best_suit, scores[best_suit]


def _merge_candidates(
    comps: list[tuple[int, int, int, int, int]],
) -> list[tuple[int, int, int, int, int]]:
    """Merge split rank glyph pieces (e.g. '10' or 'K') without truncating right/bottom edges."""
    comps_sorted = sorted(comps, key=lambda c: (c[1], c[0]))
    used = [False] * len(comps_sorted)
    merged: list[tuple[int, int, int, int, int]] = []
    for i, c in enumerate(comps_sorted):
        if used[i]:
            continue
        bx, by, bw, bh, ba = c
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j, d in enumerate(comps_sorted):
                if used[j]:
                    continue
                if (
                    d[1] < by + bh
                    and by < d[1] + d[3]
                    and d[0] <= bx + bw + 4
                    and d[0] + d[2] >= bx - 4
                ):
                    used[j] = True
                    changed = True
                    # Fixed bbox merge: compute old right/bottom BEFORE mutating bx/by!
                    old_right = bx + bw
                    old_bottom = by + bh
                    nx = min(bx, d[0])
                    ny = min(by, d[1])
                    nr = max(old_right, d[0] + d[2])
                    nb = max(old_bottom, d[1] + d[3])
                    bx, by, bw, bh = nx, ny, nr - nx, nb - ny
                    ba += d[4]
        merged.append((bx, by, bw, bh, ba))
    return merged


def _glyph_mask_from_roi(roi_gray: np.ndarray, threshold: int = 110) -> np.ndarray | None:
    dark = (roi_gray < threshold).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    keep: list[int] = []
    for j in range(1, n):
        _, y, ww, hh, area = stats[j]
        if area >= 40 and hh >= 20 and ww >= 4 and y <= 12:
            keep.append(j)
    if not keep:
        return None
    x1 = min(int(stats[j][0]) for j in keep)
    y1 = min(int(stats[j][1]) for j in keep)
    x2 = max(int(stats[j][0] + stats[j][2]) for j in keep)
    y2 = max(int(stats[j][1] + stats[j][3]) for j in keep)
    # Resampling can split the diagonal of K into two shorter strokes. Include
    # the neighbouring fragment on the same baseline before matching the stem.
    if (x2 - x1) * 2 < y2 - y1:
        for x, y, w, h, area in stats[1:]:
            if (x1 < x <= x2 + 4 and area >= 40 and h * 2 >= y2 - y1
                    and y >= y1 and abs(y + h - y2) <= 2 and x + w - x1 <= y2 - y1 + 4):
                x2 = max(x2, int(x + w))
    # A glyph must be anchored near this slot's leading edge. Drifting anchors indicate a wrong grid.
    if x1 > 18 or x2 >= roi_gray.shape[1]:
        return None
    return dark[y1:y2, x1:x2]


def _card_surface(rgb: np.ndarray) -> np.ndarray:
    """Locate a row of cards independently of rank, including silver faces without white paper."""
    lo = rgb.min(axis=2)
    spread = rgb.max(axis=2) - lo
    return ((lo > 155) & (spread < 48)) | ((lo >= 42) & (spread <= 9))


def _aligned_edges(rgb: np.ndarray, top: int, bottom: int) -> np.ndarray:
    """Find columns bounded by both card edges regardless of the color inside them."""
    def edge(y: int) -> np.ndarray:
        strip = rgb[y - 4:y + 4, SEARCH_X0:SEARCH_X1].astype(np.int16)
        delta = np.abs(strip[4:].mean(axis=0) - strip[:4].mean(axis=0))
        return delta.max(axis=1) > 40

    paired = edge(top) & edge(bottom + 1)
    return np.convolve(paired, np.ones(13), mode="same") >= 10


def _slot_pitch(gray: np.ndarray, geom: dict[str, Any], count: int) -> float:
    """Fit repeated vertical dividers. The last card can expose its full width in a fan."""
    left, top = geom["left"], geom["top"]
    width, height = geom["width"], geom["height"]
    uniform = width / count
    last_width = round(height * 0.71)
    if count < 4 or uniform >= last_width:
        return uniform
    row = gray[top + 5:top + height - 5, left:left + width].astype(np.int16)
    # Long straight edges contribute more than short ink strokes inside the cards.
    energy = np.minimum(np.abs(np.diff(row, axis=1)), 45).mean(axis=0)
    peaks = cv2.dilate(energy[None, :], np.ones((1, 3), np.uint8))[0]
    spans = np.arange(round((count - 1) * uniform), width - last_width - 1, -1)
    pitches = spans / (count - 1)
    boundaries = np.rint(pitches[:, None] * np.arange(1, count)).astype(int) - 1
    scores = np.minimum(peaks[boundaries], 19).mean(axis=1)
    best = int(scores.argmax())
    return float(pitches[best]) if scores[best] > scores[0] + 3 else uniform


def _silver_face(patch: np.ndarray) -> bool:
    """A Chaos face has achromatic, curved light bands over textured gray across the slot."""
    if patch.size == 0 or float((np.ptp(patch, axis=2) <= 12).mean()) < 0.92:
        return False
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    if not 65 <= gray.mean() <= 152 or (gray < 140).mean() < 0.6:
        return False
    # Reject empty/flat gaps, pasted text, linear fades and high-frequency capture noise.
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.1)
    if smooth.std() < 17 or np.mean(smooth >= 155) < 0.018:
        return False
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    return all(float((gradient > 32).mean()) > 0.025 and float((gradient < -32).mean()) > 0.025
               for gradient in (dx, dy))


class HandVisionReader:
    """Detects dynamic hand count (6-12), ranks, and 4 suits from any 16:9 frame."""

    def __init__(self, bank: GlyphTemplateBank | None = None):
        self.bank = bank or GlyphTemplateBank.load()

    def _read_rank(self, roi: np.ndarray) -> dict[str, Any]:
        mask = _glyph_mask_from_roi(roi)
        best = self.bank.classify(mask) if mask is not None else {"ok": False}
        if best["ok"] and best["distance"] < 35.0:
            return best
        # Resampling can split a thin stroke off the glyph. Derive a second ink
        # threshold from the local paper contrast, then compare the complete shapes.
        threshold, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        adaptive = _glyph_mask_from_roi(roi, int(threshold) + 1)
        if adaptive is not None:
            candidate = self.bank.classify(adaptive)
            if candidate["ok"] and (not best["ok"] or candidate["distance"] < best["distance"]):
                return candidate
        return best

    def detect_hand_geometry(self, rgb_any: np.ndarray) -> dict[str, Any] | None:
        rgb = normalize_to_logical_1080p(rgb_any)
        h, w = rgb.shape[:2]
        area = _card_surface(rgb[SEARCH_Y0:SEARCH_Y1, SEARCH_X0:SEARCH_X1])
        if area.size == 0:
            return None
        row_count = area.sum(axis=1)
        rows = np.where(row_count > 220)[0]
        if len(rows) == 0:
            return None
        main_top = int(rows.min() + SEARCH_Y0)
        bottom = int(rows.max() + SEARCH_Y0)

        # Measure horizontal span in the card-body overlap band (y ~825..930) where BOTH raised
        # and unselected cards sit contiguously, so non-adjacent raised cards never split the hand.
        band_y0 = max(main_top, bottom - 150)
        band_y1 = min(h, max(band_y0 + 45, bottom - 45))
        band = area[band_y0 - SEARCH_Y0:band_y1 - SEARCH_Y0]
        col_count = band.sum(axis=0)
        active = col_count > 12
        # Cards share a baseline and a top edge, even when their faces have no paper pixels.
        row_top = SEARCH_Y0 + int(np.argmax(np.diff(row_count.astype(np.int32), prepend=0)))
        if 120 <= bottom - row_top <= 210 and row_top > 775:
            active |= _aligned_edges(rgb, row_top, bottom)
        if not active.any():
            return None

        # Find contiguous horizontal segments (gap <= 25px tolerates card dividers, while the
        # ~120px dark table gap cleanly separates the hand from the bottom-right deck pile).
        segments: list[tuple[int, int]] = []
        in_seg = False
        seg_start = 0
        gap = 0
        for idx_c, is_on in enumerate(active):
            if is_on:
                if not in_seg:
                    seg_start = idx_c
                    in_seg = True
                gap = 0
            elif in_seg:
                gap += 1
                if gap > 25:
                    segments.append((seg_start, idx_c - gap))
                    in_seg = False
        if in_seg:
            last_on = int(np.where(active)[0][-1])
            segments.append((seg_start, last_on))
        if not segments:
            return None

        # Choose the widest segment overlapping or closest to logical center x=960
        def seg_score(seg: tuple[int, int]) -> tuple[int, int]:
            s0, s1 = seg[0] + SEARCH_X0, seg[1] + SEARCH_X0
            contains_center = 1 if (s0 <= 960 <= s1) else 0
            return (contains_center, s1 - s0)

        best_seg = max(segments, key=seg_score)
        left = int(best_seg[0] + SEARCH_X0)
        right = int(best_seg[1] + SEARCH_X0)
        width = right - left + 1
        if abs((left + right) / 2 - LOGICAL_W / 2) > 75:
            return None

        # Measure the full-row top separately from narrow raised faces or fragments of clothing.
        paper_sub = area[:bottom + 1 - SEARCH_Y0, left - SEARCH_X0:right + 1 - SEARCH_X0]
        paper_row_sums = paper_sub.sum(axis=1)
        clean_row_thresh = max(220, int(width * 0.55))
        clean_rows = np.where(paper_row_sums >= clean_row_thresh)[0]
        clean_top = int(clean_rows.min() + SEARCH_Y0) if len(clean_rows) else main_top

        # Look for a sustained patch of card paper above the unselected row.
        raised_limit = max(0, clean_top - 22 - SEARCH_Y0)
        raised_above = paper_row_sums[:raised_limit] > 72
        has_raised = False
        raised_top = clean_top
        if raised_above.any():
            # Require a contiguous vertical run of >=12 rows (real raised card top, not small clothing/glint)
            run_len = 0
            run_start = 0
            for ry, flag in enumerate(raised_above):
                if flag:
                    if run_len == 0:
                        run_start = ry
                    run_len += 1
                    if run_len >= 12:
                        has_raised = True
                        raised_top = int(run_start + SEARCH_Y0)
                        break
                else:
                    run_len = 0

        if has_raised and raised_top >= SEARCH_Y0 + 2:
            # A bright outfit can cross several slots. A lifted card normally
            # exposes a flat top edge or leaves a gap at the bottom of its slot.
            y = raised_top - SEARCH_Y0
            edge_width = np.count_nonzero(paper_sub[y + 1] & ~paper_sub[y - 2])
            if edge_width < 48:
                # Require continuous coverage along the lower band, allowing
                # narrow gaps at dividers and printed corner symbols.
                base = paper_sub[-36:-4].sum(axis=0) >= 12
                coverage = np.convolve(base, np.ones(48, dtype=np.int32), mode="valid")
                if coverage.min() >= 24:
                    has_raised = False

        top = raised_top if has_raised else clean_top
        height = bottom - top + 1

        # Widened width bounds: supports 4 cards (~440px) up to 12 cards (~1200px)
        layout = None
        if 380 <= width <= 1340:
            if has_raised and 120 <= height <= 320:
                layout = "selected"
            elif top <= 775 and 120 <= height <= 300:
                # All cards in a small hand raised together into y~730..750
                layout = "selected"
            elif 120 <= height <= 215:
                layout = "clean"
            elif 215 < height <= 300:
                layout = "selected"
        if layout is None:
            return None

        est_count = max(1, min(12, int(round(width / DEFAULT_CARD_PITCH))))
        return {
            "layout": layout,
            "top": top,
            "bottom": bottom,
            "left": left,
            "right": right,
            "width": width,
            "height": height,
            "estimated_count": est_count,
        }

    def read_clean_hand(
        self,
        rgb_any: np.ndarray,
        expected_count: int | None = None,
        geom: dict[str, Any] | None = None,
    ) -> tuple[list[CardVisionResult] | None, dict[str, Any]]:
        rgb = normalize_to_logical_1080p(rgb_any)
        if geom is None:
            geom = self.detect_hand_geometry(rgb)
        if geom is None or geom["layout"] != "clean":
            return None, {"error": "Not a clean (unselected) hand frame"}

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        top, left, width, height = geom["top"], geom["left"], geom["width"], geom["height"]

        # A HUD count proposes a grid. During dealing the visible row can still be shorter.
        est = geom["estimated_count"]
        counts_to_try = list(dict.fromkeys(
            n for n in (expected_count, est, est - 1, est + 1)
            if n and 1 <= n <= 14 and 60 <= width / n <= 136
        ))

        best_attempt: tuple[float, list[CardVisionResult], dict[str, Any]] | None = None
        for card_n in counts_to_try:
            slot_w = _slot_pitch(gray, geom, card_n)
            overlapping = width - card_n * slot_w > 6
            cards: list[CardVisionResult] = []
            details: list[dict[str, Any]] = []
            ok_all = True
            total_dist = 0.0
            unreadable = 0
            for i in range(card_n):
                x0 = left + int(round(i * slot_w))
                x1 = left + int(round((i + 1) * slot_w))
                sx = x0 + 4
                cx = (x0 + x1) // 2
                cy = top + height // 2
                face = rgb[top + 6:top + min(height - 6, 160), x0 + 7:x1 - 7]
                if _silver_face(face):
                    cards.append(CardVisionResult(i, "∅", "unknown", cx, cy, 0.0, 0.0, 0, "chaos"))
                    details.append({"slot": i, "insignia": "chaos"})
                    continue
                roi = gray[top + 4 : top + 55, sx : min(sx + 64, x1)]
                if roi.shape[0] < 40 or roi.shape[1] < 30:
                    ok_all = False
                    break
                cls = self._read_rank(roi)
                # A crowded hand can overlap at normal glyph size or be horizontally compressed.
                # Compare both against the same templates and keep the stronger match.
                if card_n == expected_count and not overlapping and slot_w < DEFAULT_CARD_PITCH * 0.9:
                    expanded = cv2.resize(roi, None, fx=DEFAULT_CARD_PITCH / slot_w, fy=1)
                    alt = self._read_rank(expanded)
                    if alt["ok"] and (not cls["ok"] or alt["distance"] < cls["distance"]):
                        cls = alt
                details.append({"slot": i, **cls})
                suit, votes = classify_suit_patch(rgb, sx, top, int(round(slot_w)))
                surface_fraction = float(_card_surface(face).mean())
                if not cls["ok"] or suit == "unknown" or surface_fraction < 0.30:
                    # Only a HUD-backed, occupied slot may be skipped. A missing slot invalidates
                    # the grid, otherwise centers on either side of a gap could move by a card.
                    unreadable += 1
                    has_face = (float((face.min(axis=2) > 155).mean()) >= 0.55 or
                                (face.std(axis=(0, 1)).max() > 18 and np.ptp(face, axis=2).mean() > 15))
                    if card_n != expected_count or unreadable * 3 > card_n or not has_face:
                        ok_all = False
                        break
                    cards.append(CardVisionResult(i, "?", "unknown", cx, cy, MAX_MATCH_DISTANCE, 0.0, 0))
                    total_dist += MAX_MATCH_DISTANCE
                    continue
                total_dist += cls["distance"]
                cards.append(
                    CardVisionResult(
                        slot=i,
                        rank=cls["label"],
                        suit=suit,
                        center_x=cx,
                        center_y=cy,
                        rank_distance=cls["distance"],
                        rank_margin=cls["margin"],
                        suit_votes=votes,
                    )
                )
            if ok_all and len(cards) == card_n:
                avg_dist = total_dist / card_n
                if best_attempt is None or avg_dist < best_attempt[0]:
                    best_attempt = (avg_dist, cards, {"layout": "clean", "card_count": card_n, "details": details,
                                                      "geom": {**geom, "estimated_count": card_n, "slot_pitch": slot_w}})
                if card_n == expected_count or avg_dist < 35.0:
                    break

        if best_attempt is None:
            return None, {"error": "Low-confidence or unreadable clean hand", "geom": geom}
        return best_attempt[1], best_attempt[2]

    def read_selected_hand(
        self,
        rgb_any: np.ndarray,
        expected_count: int = 8,
        geom: dict[str, Any] | None = None,
    ) -> tuple[list[CardVisionResult] | None, dict[str, Any]]:
        rgb = normalize_to_logical_1080p(rgb_any)
        if geom is None:
            geom = self.detect_hand_geometry(rgb)
        if geom is None or geom["layout"] != "selected":
            return None, {"error": "Not a selected hand frame"}

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        roi = gray[700:990, 380:1540]
        dark = (roi < 110).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
        comps: list[tuple[int, int, int, int, int]] = []
        for j in range(1, n):
            x = int(stats[j][0] + 380)
            y = int(stats[j][1] + 700)
            ww, hh, area = int(stats[j][2]), int(stats[j][3]), int(stats[j][4])
            if area > 25 and 20 <= hh <= 35 and 5 <= ww <= 32 and 50 <= area <= 400:
                comps.append((x, y, ww, hh, area))
        merged = _merge_candidates(comps)
        good: list[dict[str, Any]] = []
        for bx, by, bw, bh, ba in merged:
            if 24 <= bh <= 32 and 6 <= bw <= 40 and ba >= 60:
                mask = (gray[by : by + bh, bx : bx + bw] < 110).astype(np.uint8)
                cls = self.bank.classify(mask)
                if cls["ok"]:
                    good.append({"bbox": (bx, by, bw, bh), "area": ba, **cls})
        good.sort(key=lambda c: (c["bbox"][1], c["bbox"][0]))
        picked = good[:expected_count]
        if len(picked) < expected_count:
            return None, {
                "layout": "selected",
                "geom": geom,
                "error": f"Only found {len(picked)}/{expected_count} confident glyphs",
            }
        picked.sort(key=lambda c: c["bbox"][0])

        cards: list[CardVisionResult] = []
        for idx, c in enumerate(picked):
            bx, by, bw, bh = c["bbox"]
            suit, votes = classify_suit_patch(rgb, max(0, bx - 4), max(0, by - 4), 105)
            cards.append(
                CardVisionResult(
                    slot=idx,
                    rank=c["label"],
                    suit=suit,
                    center_x=bx + 45,
                    center_y=by + 70,
                    rank_distance=c["distance"],
                    rank_margin=c["margin"],
                    suit_votes=votes,
                )
            )
        return cards, {"layout": "selected", "card_count": len(cards), "details": picked, "geom": geom}

    def read_hand(
        self,
        rgb_any: np.ndarray,
        expected_count: int | None = None,
    ) -> tuple[list[CardVisionResult] | None, dict[str, Any]]:
        rgb = normalize_to_logical_1080p(rgb_any)
        geom = self.detect_hand_geometry(rgb)
        if geom is None:
            return None, {"error": "No hand region detected"}
        if geom["layout"] == "clean":
            return self.read_clean_hand(rgb, expected_count=expected_count, geom=geom)
        return self.read_selected_hand(rgb, expected_count=expected_count or geom["estimated_count"], geom=geom)

    def detect_selected_slots(
        self,
        after_rgb: np.ndarray,
        clean_geom: dict[str, Any],
        card_count: int,
        *,
        baseline_rgb: np.ndarray | None = None,
    ) -> tuple[set[int], list[float]]:
        """Detect which hand slots are visibly raised (selected) after clicking.

        Calibrated on real Scarlet Gambit hand captures: selected cards lift ~67-76px
        above `clean_geom['top']`, filling `[top - 52 : top - 10]` with neutral cream/white
        card paper (`0.92-0.99` ratio vs `0.00` for unselected slots, immune to background
        character skin tones and red/orange Insignia slashes).
        """
        if card_count <= 0:
            return set(), []
        top = int(clean_geom.get("top", 0))
        left = int(clean_geom.get("left", 0))
        width = int(clean_geom.get("width", 0))
        if top < 55 or width < 80:
            return set(), []

        after = normalize_to_logical_1080p(after_rgb)
        base = normalize_to_logical_1080p(baseline_rgb) if baseline_rgb is not None else None
        h, w = after.shape[:2]
        y0 = max(0, top - 52)
        y1 = min(h, max(y0 + 1, top - 10))
        sw = float(clean_geom.get("slot_pitch", width / float(card_count)))
        pad = max(10, int(round(sw * 0.14)))

        def _surface_ratio(img: np.ndarray, x0: int, x1: int) -> float:
            patch = img[y0:y1, x0:x1]
            if patch.size == 0:
                return 0.0
            return float(_card_surface(patch).mean())

        selected: set[int] = set()
        ratios: list[float] = []
        for i in range(card_count):
            sx0 = max(0, left + int(round(i * sw)) + pad)
            sx1 = min(w, left + int(round((i + 1) * sw)) - pad)
            if sx1 <= sx0:
                ratios.append(0.0)
                continue
            ra = _surface_ratio(after, sx0, sx1)
            ratios.append(round(ra, 3))
            if base is not None:
                rb = _surface_ratio(base, sx0, sx1)
                patch_a = after[y0:y1, sx0:sx1]
                patch_b = base[y0:y1, sx0:sx1]
                mad = float(np.abs(patch_a.astype(np.int16) - patch_b.astype(np.int16)).mean()) if patch_a.size else 0.0
                is_sel = (ra >= 0.40 and (ra - rb) >= 0.25) or (ra >= 0.85 and rb < 0.75 and mad >= 12.0)
            else:
                is_sel = ra >= 0.45
            if is_sel:
                selected.add(i)
        return selected, ratios

    def hand_still_present(self, rgb_any: np.ndarray, clean_geom: dict[str, Any]) -> bool:
        """Verify the hand row still sits on screen before issuing repair clicks (prevents clicking into Victory/Shop)."""
        top = int(clean_geom.get("top", 0))
        left = int(clean_geom.get("left", 0))
        width = int(clean_geom.get("width", 0))
        if width < 80 or top < 100:
            return False
        rgb = normalize_to_logical_1080p(rgb_any)
        h, w = rgb.shape[:2]
        y0, y1 = max(0, top + 10), min(h, top + 115)
        x0, x1 = max(0, left), min(w, left + width)
        patch = rgb[y0:y1, x0:x1]
        if patch.size == 0:
            return False
        return float(_card_surface(patch).mean()) >= 0.25
