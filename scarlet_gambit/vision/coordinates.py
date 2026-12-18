"""Logical 1920x1080 coordinate definitions and 16:9 multi-resolution viewport mapping."""

from __future__ import annotations

from dataclasses import dataclass

LOGICAL_W = 1920
LOGICAL_H = 1080
LOGICAL_ASPECT = LOGICAL_W / LOGICAL_H  # 16:9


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
        cur_aspect = cw / ch
        if abs(cur_aspect - LOGICAL_ASPECT) <= 0.02:
            return (float(self.client_left), float(self.client_top), cw, ch)
        if cur_aspect > LOGICAL_ASPECT:
            # Pillarboxed (wider than 16:9)
            ah = ch
            aw = ch * LOGICAL_ASPECT
            ox = self.client_left + (cw - aw) / 2.0
            oy = float(self.client_top)
            return (ox, oy, aw, ah)
        # Letterboxed (taller than 16:9)
        aw = cw
        ah = cw / LOGICAL_ASPECT
        ox = float(self.client_left)
        oy = self.client_top + (ch - ah) / 2.0
        return (ox, oy, aw, ah)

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
BTN_RETRY = (1220, 968)
BTN_CHALLENGE = (1680, 947)
BTN_START_STAGE = (1668, 989)

# Opponent selection cards & pagination arrows (for 05 Argos / 06 Gratia)
OPPONENT_CARD_CENTERS = [(1251, 460), (1476, 460), (1700, 460)]
BTN_OPPONENT_PAGE_PREV = (1130, 460)
BTN_OPPONENT_PAGE_NEXT = (1825, 460)

# Stage difficulty rows:
# Red Rose has 8 rows (I..VIII); Opponents 02-06 only have 3 rows (VI..VIII)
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
    "VI": (180, 185),
    "VII": (180, 294),
    "VIII": (180, 403),
}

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
SHOP_BUY_CLICK_REL = (445, 190)          # Safe click center on the Purchase button

# Top-left clue balance ROI (logical 1920x1080)
ROI_CLUE_BALANCE = (335, 36, 465, 86)

# Top-right round & target score ROI
ROI_HUD_ROUND_SCORE = (1500, 40, 1900, 210)

# Owned Informant vertical stack on left side (for drag-reordering & selling)
# Calibrated from live 1080p shop capture (65px vertical pitch; up to 6 slots for Alf)
INFORMANT_SLOT_CENTERS: list[tuple[int, int]] = [
    (340, 278),
    (340, 343),
    (340, 408),
    (340, 473),
    (340, 538),
    (340, 603),
]
BTN_INFORMANT_SELL_OFFSET = (132, 0)  # Click Informant -> wait 0.32s -> 'N | 出售' pill button at x=472
