"""Pure visual stage progression scanner for the Scarlet Gambit Level Selection screen.

Distinguishes each difficulty row (I..VIII for Red Rose, I..III for opponents 02-06)
purely from its left-side badge pixels in logical 1920x1080 space (language-agnostic):
  - 'cleared'  : bright green circular checkmark icon (green_ratio >= 0.04)
  - 'locked'   : neutral grey-white padlock ring icon (lock_ratio >= 0.025)
  - 'unlocked' : neither checkmark nor padlock (ready to challenge next!)
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .cards_vision import normalize_to_logical_1080p
from .coordinates import HIGH_OPPONENT_DIFFICULTY_ROWS, RED_ROSE_DIFFICULTY_ROWS
from .shop_vision import red_book_pixels


def plain_round_panel(frame_rgb: np.ndarray) -> str | None:
    """Identify only intermediate round panels with a single blank-area continue prompt."""
    rgb = normalize_to_logical_1080p(frame_rgb)
    # The two finale choices share the gold victory banner. Reject their dark
    # buttons and require the centered continue prompt in the clear gap.
    for left in (605, 1180):
        if np.mean(rgb[949:980, left:left+105].max(axis=2) < 20) > 0.30:
            return None
    if np.count_nonzero(rgb[947:990, 889:1028].min(axis=2) > 124) < 110:
        return None
    # Paired ornaments flank the round ratio, independent of the text in the header.
    for left in (319, 547):
        if not 22 <= np.count_nonzero(rgb[570:584, left:left+30].min(axis=2) > 90) <= 155:
            return None
    if np.count_nonzero(rgb[568:589, 385:514].min(axis=2) > 140) < 130:
        return None
    red, green, blue = rgb[438:475, 262:324].mean(axis=(0, 1))
    reward = red_book_pixels(rgb[586:619, 1578:1629])
    earned = red_book_pixels(rgb[442:476, 1545:1605])
    if red > blue > green and reward >= 190 and earned < 80:
        return "round_banner"
    if red > green > blue * 1.6 and earned >= 140 and reward < 80:
        return "victory"
    return None


@dataclass(frozen=True)
class StageSlotStatus:
    difficulty: str
    status: str  # "cleared" | "unlocked" | "locked"
    center: tuple[int, int]
    green_ratio: float
    lock_ratio: float
    selected: bool = False


def english_difficulty_strokes_match(frame_rgb: np.ndarray, target: str) -> bool:
    """Verify the vertical strokes after 'Difficulty' in the right detail pane."""
    if target not in ("II", "III", "VI", "VII", "VIII"):
        return False
    patch = normalize_to_logical_1080p(frame_rgb)[142:171, 1545:1595]
    mask = (cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) > 110).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    glyphs = sorted((int(x), int(w), int(h)) for x, _, w, h, area in stats[1:] if area >= 8)
    if any(not 11 <= h <= 17 for _, _, h in glyphs):
        return False
    if target.startswith("V"):
        if not glyphs or not 7 <= glyphs[0][1] <= 16:
            return False
        glyphs = glyphs[1:]
    if len(glyphs) != target.count("I") or any(w > 3 for _, w, _ in glyphs):
        return False
    return all(4 <= b[0] - a[0] <= 7 for a, b in zip(glyphs, glyphs[1:]))


def inspect_level_select_stages(
    frame_rgb: np.ndarray,
    opponent_id: str = "red_rose",
) -> list[StageSlotStatus]:
    """Scan all difficulty rows for the given opponent and classify each as cleared/unlocked/locked."""
    rgb1080 = normalize_to_logical_1080p(frame_rgb)
    row_map = RED_ROSE_DIFFICULTY_ROWS if opponent_id == "red_rose" else HIGH_OPPONENT_DIFFICULTY_ROWS
    h, w = rgb1080.shape[:2]

    results: list[StageSlotStatus] = []
    for roman, (rx, ry) in row_map.items():
        # Left icon badge region around x in [75..135], y in [ry-24..ry+24]
        y0, y1 = max(0, ry - 24), min(h, ry + 24)
        x0, x1 = max(0, 75), min(w, 135)
        badge = rgb1080[y0:y1, x0:x1]
        hsv = cv2.cvtColor(badge, cv2.COLOR_RGB2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        green_r = float(((H >= 28) & (H <= 78) & (S > 70) & (V > 90)).mean())

        # Inner core around padlock circle x in [82..122], y in [ry-18..ry+18]
        my0, my1 = max(0, ry - 18), min(h, ry + 18)
        mx0, mx1 = max(0, 82), min(w, 122)
        b_mid = rgb1080[my0:my1, mx0:mx1]
        bm_hsv = cv2.cvtColor(b_mid, cv2.COLOR_RGB2HSV)
        lock_r = float(((bm_hsv[:, :, 1] < 50) & (bm_hsv[:, :, 2] > 95) & (bm_hsv[:, :, 2] < 210)).mean())
        mid_v = float(bm_hsv[:, :, 2].mean())

        # Card top/bottom border brightness distinguishes dark locked rows (b_v ~38) from glowing selected rows (b_v ~117)
        t0, t1 = max(0, ry - 41), max(1, ry - 33)
        b0, b1 = min(h - 1, ry + 33), min(h, ry + 41)
        bstrip = np.concatenate([rgb1080[t0:t1, 75:245], rgb1080[b0:b1, 75:245]], axis=0)
        border_v = float(cv2.cvtColor(bstrip, cv2.COLOR_RGB2HSV)[:, :, 2].mean()) if bstrip.size else 0.0

        if green_r >= 0.04:
            st = "cleared"
        elif 0.025 <= lock_r <= 0.16 and mid_v < 62.0 and border_v < 78.0:
            st = "locked"
        else:
            st = "unlocked"

        is_selected = border_v >= 78.0

        results.append(
            StageSlotStatus(
                difficulty=roman,
                status=st,
                center=(rx, ry),
                green_ratio=round(green_r, 4),
                lock_ratio=round(lock_r, 4),
                selected=is_selected,
            )
        )
    return results


def pick_next_uncleared_stage(stages: list[StageSlotStatus]) -> StageSlotStatus | None:
    """Return the first (top-most) unlocked uncleared difficulty, or None if all cleared / none unlocked."""
    for st in stages:
        if st.status == "unlocked":
            return st
    return None


def format_stage_progress_bar(stages: list[StageSlotStatus]) -> str:
    """Compact human-readable progress string, e.g. 'I✓ II✓ III✓ IV✓ V✓ VI○ VII🔒 VIII🔒'."""
    sym = {"cleared": "✓", "unlocked": "○", "locked": "×"}
    return " ".join(f"{s.difficulty}{sym.get(s.status, '?')}" for s in stages)
