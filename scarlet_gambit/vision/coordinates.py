"""Logical 1920x1080 coordinate definitions and 16:9 multi-resolution viewport mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

LOGICAL_W = 1920
LOGICAL_H = 1080
LOGICAL_ASPECT = LOGICAL_W / LOGICAL_H  # 16:9


def is_16_9(width: int, height: int) -> bool:
    """Accept at most one row of raster rounding, including 1366×768."""
    return width > 0 and height > 0 and abs(9 * width - 16 * height) <= 16


@dataclass(frozen=True)
class ViewportTransform:
    """Maps between logical 1920x1080 UI coordinates and any physical 16:9 client rect.

    Handles 1080p, 1440p, 4K, 720p, and windowed 16:9 (plus pillarboxed/letterboxed windows
    by centering the active 16:9 logical canvas inside the client area).
    """

    client_left: int
    client_top: int
    client_width: int
    client_height: int

    @property
    def active_rect(self) -> tuple[float, float, float, float]:
        """Return (ox, oy, aw, ah) of the 16:9 logical UI inside the client rect."""
        cw, ch = float(self.client_width), float(self.client_height)
        if cw <= 0 or ch <= 0:
            return (float(self.client_left), float(self.client_top), float(LOGICAL_W), float(LOGICAL_H))
        if self.native:
            return (float(self.client_left), float(self.client_top), cw, ch)
        aw = min(self.client_width, round(ch * LOGICAL_ASPECT))
        ah = min(self.client_height, round(cw / LOGICAL_ASPECT))
        return (self.client_left + (self.client_width - aw) // 2,
                self.client_top + (self.client_height - ah) // 2, aw, ah)

    @property
    def native(self) -> bool:
        return is_16_9(self.client_width, self.client_height)

    @property
    def client_box(self) -> tuple[int, int, int, int]:
        return (self.client_left, self.client_top,
                self.client_left + self.client_width, self.client_top + self.client_height)

    def verified_crop(self, rgb: np.ndarray) -> np.ndarray | None:
        """Accept padding only when both dark bars end at the predicted picture edges."""
        if rgb.shape[:2] != (self.client_height, self.client_width):
            return None
        if self.native:
            return rgb
        left, top, right, bottom = self.capture_box
        x, y = left - self.client_left, top - self.client_top
        w, h = right - left, bottom - top
        # Treat side bars and top/bottom bars identically. Sample along the long axis.
        rows, start, end = (rgb, y, y + h) if y else (rgb.swapaxes(0, 1), x, x + w)
        rows = rows[:, ::max(1, rows.shape[1] // 320), :3]
        if start < 2 or len(rows) - end < 2:
            return None
        for bar, inside in ((rows[:start], rows[start:start + 8]), (rows[end:], rows[end - 8:end])):
            # The table has a dark vignette. Look for contrast against the actual
            # bar so a dim edge can qualify but a uniform fade cannot.
            brightness = bar.max(axis=2)
            if (brightness > 12).mean() > 0.01:
                return None
            if (inside.max(axis=2) > np.median(brightness) + 6).mean() < 0.08:
                return None
        return rgb[y:y + h, x:x + w]

    @property
    def capture_box(self) -> tuple[int, int, int, int]:
        return self.box_to_physical((0, 0, LOGICAL_W, LOGICAL_H))

    def to_physical(self, lx: float, ly: float) -> tuple[int, int]:
        ox, oy, aw, ah = self.active_rect
        px = int(round(ox + (lx / LOGICAL_W) * aw))
        py = int(round(oy + (ly / LOGICAL_H) * ah))
        return px, py

    def to_logical(self, px: float, py: float) -> tuple[float, float]:
        ox, oy, aw, ah = self.active_rect
        lx = ((px - ox) / max(1.0, aw)) * LOGICAL_W
        ly = ((py - oy) / max(1.0, ah)) * LOGICAL_H
        return lx, ly

    def box_to_physical(self, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = box
        px0, py0 = self.to_physical(x0, y0)
        px1, py1 = self.to_physical(x1, y1)
        return (px0, py0, px1, py1)


# ---------------------------------------------------------------------------
# Verified 1920x1080 logical UI coordinates (from real game captures)
# ---------------------------------------------------------------------------

# In-game & transition fallback button centers
BTN_CONTINUE = (400, 300)
BTN_PLAY = (1228, 692)
BTN_DISCARD = (690, 683)
BTN_RESET_HAND = (330, 816)
BTN_SPEED_TOGGLE = (205, 56)
NEUTRAL_CURSOR_POS = (960, 620)    # Safe empty table spot above hand to clear card hover-zoom

# Shop buttons & regions
BTN_SHOP_REROLL = (714, 968)
BTN_SHOP_NEXT_ROUND = (1204, 968)

# 12/12 Finale Choice dual buttons (Diff IV+ round 12/12)
BTN_FINALE_TALLY = (696, 970)
BTN_FINALE_CONTINUE = (1224, 970)

# Clear / rewards / navigation buttons
BTN_SKIP_REWARD = (706, 989)       # Skip button on Free Time Contention reward page
BTN_CLAIM_REWARD = (1214, 988)     # Golden Claim Rewards button (measured center of y=960..1016)
BTN_REWARD_MINUS = (795, 524)      # [-] decrement chest count button on reward page
BTN_REWARD_PLUS = (1128, 524)      # [+] increment chest count button on reward page
BTN_FIRST_CLEAR_EXIT = (705, 989)
BTN_RECHALLENGE = (1216, 989)      # Right-side Rechallenge button on Obtained Items / First Clear screen
BTN_MODAL_CANCEL = (706, 700)      # Fallback Cancel button on stamina refill / confirmation popups
BTN_RETRY = (1220, 968)            # 2-button defeat screen right-side Rechallenge fallback
BTN_FAILURE_RETRY_3BTN = (960, 988)  # 3-button defeat screen middle Rechallenge (strictly left of Claim Rewards!)
BTN_CHALLENGE = (1680, 947)
BTN_START_STAGE = (1668, 989)

# Opponent selection right-side cards (next 3 opponents) & Q/E circular navigation arrows
# Calibrated from live 1080p opponent_select capture
OPPONENT_CARD_CENTERS = [(1245, 460), (1471, 460), (1698, 460)]
BTN_OPPONENT_PAGE_PREV = (65, 531)
BTN_OPPONENT_PAGE_NEXT = (1853, 531)

# Stage difficulty rows:
# Red Rose has 8 rows (I..VIII); Opponents 02-06 have 3 rows labeled I..III (mapping to tiers VI..VIII)
RED_ROSE_DIFFICULTY_ROWS: dict[str, tuple[int, int]] = {
    "I": (180, 185),
    "II": (180, 294),
    "III": (180, 403),
    "IV": (180, 512),
    "V": (180, 621),
    "VI": (180, 730),
    "VII": (180, 839),
    "VIII": (180, 947),
}

HIGH_OPPONENT_DIFFICULTY_ROWS: dict[str, tuple[int, int]] = {
    "I": (180, 185),
    "II": (180, 294),
    "III": (180, 403),
}

LEGACY_HIGH_DIFF_TO_STAGE: dict[str, str] = {
    "VI": "I",
    "VII": "II",
    "VIII": "III",
}

DEFAULT_HIGH_STAGE_TO_TIER: dict[str, str] = {
    "I": "VI",
    "II": "VII",
    "III": "VIII",
}


def normalize_opponent_difficulty(opponent_id: str, difficulty: str) -> str:
    """Normalize opponent-local stage difficulty (maps legacy VI..VIII -> I..III for opponents 02-06)."""
    diff = str(difficulty or "").strip().upper()
    if opponent_id == "red_rose":
        return diff
    return LEGACY_HIGH_DIFF_TO_STAGE.get(diff, diff)


def resolve_effective_difficulty_tier(
    opponent_id: str,
    difficulty: str,
    rules: dict[str, Any] | None = None,
) -> str:
    """Map an opponent's selected stage difficulty (e.g. Alf 'I') to its rules.difficulties tier (e.g. 'VI')."""
    diff = str(difficulty or "").strip().upper()
    if opponent_id == "red_rose":
        return diff
    tier_map: dict[str, str] = DEFAULT_HIGH_STAGE_TO_TIER
    if rules and opponent_id in rules.get("opponents", {}):
        raw_map = rules["opponents"][opponent_id].get("difficulty_tier_map")
        if isinstance(raw_map, dict) and raw_map:
            tier_map = {str(k).upper(): str(v).upper() for k, v in raw_map.items()}
    if diff in tier_map:
        return tier_map[diff]
    return diff


def get_difficulty_row_center(opponent_id: str, difficulty: str) -> tuple[int, int] | None:
    """Return logical (x, y) center of the left-side difficulty row for any opponent (accepts legacy VI..VIII)."""
    if opponent_id == "red_rose":
        return RED_ROSE_DIFFICULTY_ROWS.get(str(difficulty).upper())
    norm = normalize_opponent_difficulty(opponent_id, difficulty)
    return HIGH_OPPONENT_DIFFICULTY_ROWS.get(norm)

# Shop 2x2 slot boxes: (x0, y0, x1, y1) in logical 1920x1080 (exact 1px aligned to portrait borders)
SHOP_SLOT_BOXES: list[tuple[int, int, int, int]] = [
    (446, 282, 958, 498),   # 0: top-left  (portrait frame at x=451..581, y=286..476)
    (986, 282, 1498, 498),  # 1: top-right (portrait frame at x=991..1121, y=286..476)
    (446, 504, 958, 720),   # 2: bottom-left (portrait frame at x=451..581, y=508..698)
    (986, 504, 1498, 720),  # 3: bottom-right (portrait frame at x=991..1121, y=508..698)
]

# Relative sub-regions inside each shop slot box (dx0, dy0, dx1, dy1)
SHOP_PORTRAIT_REL = (5, 4, 136, 195)     # Exact 131x191 card art + frame border
SHOP_TITLE_REL = (146, 8, 360, 58)       # Left column card title (avoids right-aligned rarity badge!)
SHOP_RARITY_REL = (360, 8, 505, 54)      # Right-aligned rarity pill
SHOP_PRICE_BTN_REL = (335, 166, 505, 214)  # Purchase button + price digits
SHOP_PRICE_DIGITS_REL = (381, 182, 408, 208)  # Between the clue icon and the vertical divider
SHOP_BUY_CLICK_REL = (445, 190)          # Safe click center on the Purchase button

# Top-left clue balance ROI (logical 1920x1080)
ROI_CLUE_BALANCE = (335, 36, 465, 86)

# Top-right round & target score ROI
ROI_HUD_ROUND_SCORE = (1500, 40, 1900, 210)

# Owned Informant vertical stack on left side (for drag-reordering & selling)
# Calibrated from live 1080p shop captures:
# - For 1..5 owned informants: ~65px vertical pitch starting at y=278
# - For 6..8 owned informants (Alf + Ecstatic): tiles compress smoothly inside y=278..548 (54px pitch at 6 slots)
INFORMANT_SLOT_CENTERS: list[tuple[int, int]] = [
    (340, 278),
    (340, 343),
    (340, 408),
    (340, 473),
    (340, 538),
    (340, 592),
    (340, 646),
    (340, 700),
]


MAX_INFORMANT_SLOTS = 12


def get_informant_slot_center(slot_idx: int, total_owned: int) -> tuple[int, int] | None:
    """Nominal shop grid. Crowded layouts require visual confirmation before clicking."""
    if not 0 <= slot_idx < total_owned <= MAX_INFORMANT_SLOTS:
        return None
    if total_owned <= 5:
        return INFORMANT_SLOT_CENTERS[slot_idx]
    # Compressed layout verified from 6/7 live shop capture (slot 0 center y=278, last slot center y=548)
    span = total_owned - 1
    y = int(round(278 + (270.0 * slot_idx) / span))
    return (340, y)


BTN_INFORMANT_SELL_OFFSET = (132, 0)  # Click Informant -> wait 0.32s -> 'N | 出售' pill button at x=472

# Owned Wax Seal tray on right side (above '火漆印章 k/2' / 'Wax Seals k/2' label at y≈437)
# Calibrated from live 1080p shop captures:
# - 1 owned seal centers at (1609, 372); 2 owned seals sit side-by-side at (1570, 372) and (1647, 372)
# - Clicking a held seal opens 'N | 出售' at dy=+67 (y~439) and '使用' / 'Use' at dy=+122 (y~494)
WAX_SEAL_SLOTS_BY_COUNT: dict[int, list[tuple[int, int]]] = {
    1: [(1609, 372)],
    2: [(1570, 372), (1647, 372)],
}
WAX_SEAL_USE_DY = 122


def get_wax_seal_slot_center(slot_idx: int, total_owned: int) -> tuple[int, int] | None:
    """Return logical (x, y) center for held Wax Seal `slot_idx` when `total_owned` seals are in the tray."""
    slots = WAX_SEAL_SLOTS_BY_COUNT.get(total_owned)
    if not slots or slot_idx < 0 or slot_idx >= len(slots):
        return None
    return slots[slot_idx]
