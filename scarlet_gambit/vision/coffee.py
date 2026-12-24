"""Coffee Workshop readings on the 1920 × 1080 logical game picture."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from scarlet_gambit.vision.cards_vision import normalize_to_logical_1080p
from scarlet_gambit.vision.coordinates import is_16_9


@dataclass(frozen=True)
class CoffeeFrame:
    stage: str = "unknown"
    order: tuple[str, ...] = ()
    selected: frozenset[str] = frozenset()
    ready: bool = False
    position: int | None = None
    target: int | None = None


BEANS = ("fruit", "wine", "wood")
CUPS = ("small", "medium", "large")
SYRUPS = ("vanilla", "hazelnut", "caramel")
PANELS = {
    "beans": BEANS + CUPS,
    "extras": ("milk", "ice", "water") + SYRUPS + ("cream",),
}

# Each order symbol is measured by twelve regional brightness averages and
# three central RGB averages. Colour separates syrups with identical bottles.
_FEATURES = {
    "fruit": (110, 174, 149, 105, 160, 127, 99, 132, 77, 76, 69, 58, 201, 128, 65),
    "wine": (61, 124, 126, 87, 135, 95, 63, 141, 57, 79, 102, 56, 124, 142, 180),
    "wood": (68, 159, 131, 108, 203, 161, 103, 165, 101, 66, 91, 75, 183, 180, 165),
    "small": (27, 27, 24, 61, 91, 47, 67, 60, 59, 25, 44, 30, 85, 81, 83),
    "medium": (35, 58, 34, 49, 91, 52, 77, 65, 56, 25, 21, 24, 85, 80, 78),
    "large": (89, 68, 60, 164, 116, 99, 90, 69, 31, 63, 65, 64, 84, 75, 73),
    "milk": (27, 141, 27, 50, 218, 51, 76, 183, 81, 89, 188, 86, 206, 208, 208),
    "ice": (30, 42, 39, 166, 183, 171, 206, 190, 155, 34, 40, 31, 179, 194, 203),
    "water": (59, 148, 80, 66, 163, 96, 119, 162, 122, 99, 154, 96, 174, 158, 156),
    "vanilla": (25, 130, 23, 28, 148, 26, 38, 170, 39, 39, 148, 34, 164, 169, 173),
    "hazelnut": (25, 126, 22, 27, 128, 26, 37, 162, 37, 37, 119, 32, 184, 151, 82),
    "caramel": (25, 124, 23, 26, 85, 24, 30, 146, 41, 33, 90, 30, 173, 100, 76),
    "cream": (102, 178, 112, 127, 159, 106, 93, 121, 92, 73, 182, 98, 144, 115, 101),
}
_NAMES = tuple(_FEATURES)
_REFERENCE = np.array(list(_FEATURES.values()), dtype=np.float32)

# The fork and centre diamond distinguish the pointer from reflections on the machine.
_ARROW = np.zeros((49, 49), dtype=np.uint8)
cv2.fillPoly(_ARROW, [np.array([(0, 24), (14, 22), (25, 18), (35, 24), (25, 30), (14, 26)])], 1)
cv2.polylines(_ARROW, [np.array([(23, 2), (33, 12), (48, 22), (48, 26), (33, 36), (23, 46)])],
              False, 1, 4)


def valid_order(order: tuple[str, ...]) -> bool:
    if not order or len(order) > 4 or order[0] not in BEANS or len(set(order)) != len(order):
        return False
    return (all(name in _FEATURES for name in order)
            and not set(BEANS).intersection(order[1:])
            and not set(CUPS).intersection(order[2:])
            and len(set(SYRUPS).intersection(order)) <= 1)


def read_order(rgb: np.ndarray) -> tuple[str, ...]:
    """Read the first ticket only. The second guest shifts it up by 12 pixels."""
    # The bottom of the first symbol's ring stays bright on both dark and light backgrounds.
    rings = [(rgb[y+42:y+46, 195:206].mean(axis=(1, 2)).max(), y) for y in (265, 277)]
    strength, y = max(rings)
    if strength < 100:
        return ()
    order = []
    for i, x in enumerate((201, 302, 403, 504)):
        tile = rgb[y-33:y+33, x-24:x+24]
        ring = rgb[y+41:y+47, x-6:x+6].mean(axis=(1, 2)).max()
        if tile.std() < 16 and tile.mean() < 75:
            if ring >= 95:  # Occupied, but the symbol is obscured.
                return ()
            continue
        if ring < 95 or i != len(order):
            return ()
        gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
        regions = cv2.resize(gray, (3, 4), interpolation=cv2.INTER_AREA)
        vector = np.concatenate((regions.ravel(), tile[24:48, 15:33].mean(axis=(0, 1))))
        distances = np.sqrt(np.mean((_REFERENCE - vector) ** 2, axis=1))
        best, other = np.argsort(distances)[:2]
        if distances[best] > 14 or distances[other] - distances[best] < 4:
            return ()
        order.append(_NAMES[best])
    result = tuple(order)
    return result if valid_order(result) else ()


def _distance(tile: np.ndarray, fingerprint: int) -> int:
    """Hamming distance to a 64-bit brightness fingerprint."""
    grid = cv2.resize(cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY), (8, 8), interpolation=cv2.INTER_AREA)
    bits = int.from_bytes(np.packbits(grid > grid.mean()).tobytes(), "big")
    return (bits ^ fingerprint).bit_count()


def _panel(rgb: np.ndarray, order: tuple[str, ...]) -> CoffeeFrame:
    # The bean bags and the ice tray occupy the same tile on different pages.
    middle = rgb[222:314, 1600:1685]
    if _distance(middle, 0x1F1F1E1E1E1C1C00) <= 10:
        stage = "beans"
    elif _distance(middle, 0x00003F7FFF7F0000) <= 10:
        stage = "extras"
    else:
        return CoffeeFrame()
    selected = set()
    for i, name in enumerate(PANELS[stage]):
        x, y = 1549 + 145 * (i % 3), 225 + 226 * (i // 3)
        # A selected radio ring or check is pale gold. A grey hover halo is insufficient.
        marker = rgb[y-14:y+14, x-14:x+14]
        lit = int(np.count_nonzero(marker.min(axis=2) > 115))
        if lit > 260:
            selected.add(name)
        elif lit > 100:
            return CoffeeFrame()
    # At 720p the thin border blends with the background. Check the label too.
    border = rgb[958:965, 1515:1780].min(axis=2).max(axis=0)
    label = rgb[974:1004, 1644:1722].min(axis=2)
    ready = (border > 90).mean() > 0.8 and np.count_nonzero(label > 145) > 65
    if stage == "beans" and ready != bool(selected.intersection(BEANS)):
        return CoffeeFrame()
    return CoffeeFrame(stage, order, frozenset(selected), bool(ready))


def read_gauge(rgb: np.ndarray, stage: str) -> tuple[int, int] | None:
    """Measure the fill or pointer and target in logical vertical pixels."""
    column = rgb[283:789, 1282:1291].mean(axis=(1, 2))
    if stage == "heat":
        # The thin target line splits the grey band. The rising fill covers it on contact.
        if (column[:125] < 32).mean() < 0.95:
            return None
        # A cursor crossing the meter can light up a few rows, but does not
        # create a continuous column of coffee from the bottom.
        dark = np.flatnonzero(column < 115)
        level = int(dark[-1]) + 284
        if level == 789:
            level = 795
        marker = np.flatnonzero(column[130:211] > 32) + 413
        if not len(marker):
            return None
        if level > 465:
            marker = marker[marker < level - 8]
            if not 11 <= len(marker) <= 20:
                return None
            return level, int(round(marker.mean()))
        # Once the fill overlaps the marker the controller uses its last clear reading.
        return level, int(marker[0]) + 7
    if stage != "froth" or (column < 36).mean() < 0.68:
        return None
    # The milk zone has a bright middle and two darker shoulders. Discard
    # isolated highlights from the moving pointer.
    bands = np.flatnonzero(column > 100)
    runs = np.split(bands, np.where(np.diff(bands) > 1)[0] + 1)
    band = max(runs, key=len)
    if not 96 <= len(band) <= 116 or column[band[35:65]].mean() < 180:
        return None
    r, g, b = cv2.split(rgb[251:822, 1214:1263])
    gold = (r > 220) & (g > 210) & (b > 147) & (r.astype(int) - b > 17)
    match = cv2.matchTemplate(gold.astype(np.uint8), _ARROW, cv2.TM_CCOEFF_NORMED)
    offset = int(match.argmax())
    position = 275 + offset
    arms = gold[offset:offset+49, 23:44]
    if (match.max() < 0.32 or position >= 795
            or min(arms[6:15].sum(), arms[34:43].sum()) < 12):
        return None
    return position, int(round(band.mean())) + 283


def read_coffee_frame(rgb: np.ndarray) -> CoffeeFrame:
    if not is_16_9(rgb.shape[1], rgb.shape[0]):
        return CoffeeFrame()
    rgb = normalize_to_logical_1080p(rgb)
    # The exit glyph and the white countdown track are common to all brewing pages.
    if ((rgb[34:81, 69:93].min(axis=2) > 125).mean() < 0.62
            or (rgb[84:91, 773:1147].min(axis=2) > 195).mean() < 0.012):
        if _distance(rgb[47:220, 841:1079], 0x000842727EFE3C3C) <= 6:
            return CoffeeFrame("complete")
        return CoffeeFrame()
    # During brewing the moving background shines through the ticket.
    # Identify the control and gauge independently of the confirmed recipe.
    button = rgb[835:963, 1659:1791]
    for stage, symbols in (("heat", (0x7EC3818181C0E7EF,)),
                           ("froth", (0x5ECFC3C9D9C1C3C3, 0x5F5F8F5DDDC18142, 0x1EFCFBF8D9C3C342))):
        if any(_distance(button, symbol) <= 12 for symbol in symbols):
            gauge = read_gauge(rgb, stage)
            if gauge is not None:
                return CoffeeFrame(stage, position=gauge[0], target=gauge[1])
    if (rgb[836:923, 1470:1840].mean() < 54
            and all(rgb[y:y+12, x:x+105].mean() > 128 for y in (338, 564) for x in (1451, 1596, 1741))):
        order = read_order(rgb)
        if order:
            return _panel(rgb, order)
    return CoffeeFrame()
