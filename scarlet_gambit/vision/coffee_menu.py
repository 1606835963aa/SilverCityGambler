"""Chinese Coffee Workshop menu and settlement on the logical 1920 × 1080 canvas."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np

from scarlet_gambit.vision.coffee import read_coffee_frame


@dataclass(frozen=True)
class CoffeeLevel:
    id: str
    zh: str
    en: str
    cost: int
    revenue: int = 0
    seconds: int = 0
    streak: int = 0
    heat: bool = True


DAILY_LEVELS = (
    CoffeeLevel("intro", "入门指南", "Getting Started", 4, 250, 35, 2, heat=False),
    CoffeeLevel("cups", "小杯、中杯、大杯？", "Small, Medium, Large?", 4, 350, 35, 3, heat=False),
    CoffeeLevel("milk", "奶与咖的交织", "Milk and Coffee", 6, 450, 35, 3, heat=False),
    CoffeeLevel("sweet", "苦中亦有甜", "Bittersweet", 6, 550, 45, 3, heat=False),
    CoffeeLevel("bold", "大胆的新尝试", "A Bold Experiment", 15, 600, 50, 3),
    CoffeeLevel("challenge", "一点小小的挑战", "A Little Challenge", 15, 750, 60, 4),
    CoffeeLevel("theory", "理论与实践", "Theory and Practice", 20, 1000, 65, 5),
)
PEAK = CoffeeLevel("peak", "峰值营业", "Peak Hours", 2, heat=False)
LEVELS = DAILY_LEVELS + (PEAK,)


def _text(value: str) -> str:
    return "".join(unicodedata.normalize("NFKC", value).split())


def _labels(reader, rgb: np.ndarray, regions: tuple) -> dict[str, str]:
    lines = reader.recognize_lines_batch(rgb, regions, min_score=0.85)
    return {key: _text(line["text"]) for key, line in lines.items()}


def _start_enabled(rgb: np.ndarray) -> bool:
    for y in (904, 959):
        border = rgb[y-3:y+4, 1530:1800].min(axis=2).max(axis=0)
        if (border > 90).mean() < 0.80:
            return False
    label = rgb[916:948, 1622:1713].min(axis=2)
    return np.count_nonzero(label > 155) >= 110


def level_center(level: CoffeeLevel) -> tuple[int, int]:
    return 252, 249 + 107 * DAILY_LEVELS.index(level)


def menu_action(reader, rgb: np.ndarray, level: CoffeeLevel) -> str:
    """Determine the next safe menu action. A ticket alone cannot authorize Start."""
    if rgb.shape != (1080, 1920, 3):
        return ""
    daily = (rgb[103:141, 88:254].min(axis=2) > 170).mean() >= 0.50
    peak = (rgb[103:141, 336:506].min(axis=2) > 170).mean() >= 0.50
    if daily == peak:
        return ""
    regions = (
        ("workshop", (105, 48, 211, 84)),
        ("daily", (120, 101, 235, 145)),
        ("peak", (365, 100, 483, 146)),
    )
    if level == PEAK:
        regions += (("stage", (1264, 214, 1488, 275)), ("start", (1593, 923, 1694, 960)),
                    ("cost", (1787, 299, 1810, 329)))
    else:
        _, y = level_center(level)
        n = len(level.zh)
        regions += (("ticket", (80, y-36, 90 + 24*n, y-1)),
                    ("stage", (557, 230, 570 + 40*n, 281)),
                    ("cost", (637 + 40*n, 243, 665 + 40*n, 272)),
                    ("start", (1617, 914, 1719, 950)))
    labels = _labels(reader, rgb, regions)
    if (labels.get("workshop") != "咖啡工坊" or labels.get("daily") != "日常营业"
            or labels.get("peak") != "峰值营业"):
        return ""
    if (level == PEAK) != peak:
        return "peak" if level == PEAK else "daily"
    if daily:
        if labels.get("ticket") != _text(level.zh):
            return ""
        if labels.get("stage") != _text(level.zh):
            return "select"
        enabled = _start_enabled(rgb)
    else:
        enabled = (labels.get("stage") == PEAK.zh
                   and (rgb[925:952, 1470:1575].min(axis=2) > 150).mean() > 0.90)
    return "start" if enabled and labels.get("start") == "开始制作" and labels.get("cost") == str(level.cost) else ""


_RESULT_REGIONS = (
    ("title", (885, 179, 1035, 226)),
    ("claim", (1244, 972, 1353, 1012)),
    ("retry", (904, 972, 1019, 1010)),
    ("skip", (554, 971, 685, 1011)),
    ("label", (1233, 918, 1305, 954)),
    ("free", (1740, 41, 1837, 81)),
    ("exit", (674, 970, 738, 1011)),
    ("retry_after", (1147, 969, 1274, 1010)),
)
_QUANTITY = ("quantity", (920, 584, 1002, 621))
_PENDING_REWARD = {"title": "营业完成", "skip": "跳过并退出", "retry": "重新挑战",
                   "claim": "领取奖励", "label": "消耗:"}


def read_peak_summary(reader, rgb: np.ndarray) -> tuple[int, int, str] | None:
    """Peak Hours shows a score sheet before its reward controls."""
    if rgb.shape != (1080, 1920, 3) or read_coffee_frame(rgb).stage != "complete":
        return None
    labels = _labels(reader, rgb, (
        ("title", (885, 179, 1035, 226)),
        ("score", (900, 470, 1017, 510)),
        ("orders", (640, 632, 803, 670)),
        ("time", (1127, 630, 1244, 670)),
        ("more", (871, 984, 1048, 1022)),
        ("amount", (826, 510, 1095, 562)),
        ("count", (668, 670, 782, 725)),
        ("elapsed", (1113, 670, 1256, 725)),
    ))
    expected = {"title": "营业完成", "score": "经营评分", "orders": "完成订单数量",
                "time": "完成时间", "more": "点击空白处继续"}
    if any(labels.get(key) != value for key, value in expected.items()):
        return None
    if (not re.fullmatch(r"[0-9]{1,7}", labels.get("amount", ""))
            or not re.fullmatch(r"[0-9]{1,3}", labels.get("count", ""))
            or not re.fullmatch(r"[0-9]{1,2}:[0-5][0-9]", labels.get("elapsed", ""))):
        return None
    return int(labels["amount"]), int(labels["count"]), labels["elapsed"]


def _quantity(labels: dict[str, str]) -> tuple[int, int] | None:
    match = re.fullmatch(r"([1-9][0-9]?)/([1-9][0-9]?)", labels.get("quantity", ""))
    if not match:
        return None
    selected, maximum = map(int, match.groups())
    return (selected, maximum) if selected <= maximum else None


def read_peak_quantity(reader, rgb: np.ndarray) -> tuple[int, int] | None:
    """Verify the quantity against the total cost before touching the minus button."""
    if rgb.shape != (1080, 1920, 3) or read_coffee_frame(rgb).stage != "complete":
        return None
    labels = _labels(reader, rgb, _RESULT_REGIONS + (_QUANTITY, ("cost", (1335, 922, 1360, 952))))
    if any(labels.get(k) != v for k, v in _PENDING_REWARD.items()):
        return None
    quantity = _quantity(labels)
    if not quantity or labels.get("cost") != str(quantity[0] * PEAK.cost):
        return None
    if quantity[0] > 1:
        minus = rgb[522:528, 786:805].min(axis=2).max(axis=0)
        above = rgb[515:521, 790:800].max(axis=2)
        if (minus > 165).mean() < 0.85 or (above < 100).mean() < 0.85:
            return None
    return quantity


def read_settlement(reader, rgb: np.ndarray, level: CoffeeLevel) -> tuple[str, int] | None:
    """Require the trophy, exact button layout and a readable Free Time balance."""
    if rgb.shape != (1080, 1920, 3) or read_coffee_frame(rgb).stage != "complete":
        return None
    # The icon sits farther right for single digits. Keep its edge out of the number.
    cost_box = (1335, 922, 1360, 952) if level.cost < 10 else (1333, 921, 1369, 951)
    regions = _RESULT_REGIONS + (("cost", cost_box),)
    if level == PEAK:
        regions += (_QUANTITY,)
    labels = _labels(reader, rgb, regions)
    balance = re.fullmatch(r"([0-9]{1,3})/300", labels.get("free", ""))
    if labels.get("title") != "营业完成" or not balance:
        return None
    available = int(balance.group(1))
    if labels.get("exit") == "退出" and labels.get("retry_after") == "重新挑战" and not labels.get("claim"):
        return "received", available
    if (any(labels.get(k) != v for k, v in _PENDING_REWARD.items())
            or labels.get("cost") != str(level.cost) or available < level.cost):
        return None
    if level == PEAK:
        quantity = _quantity(labels)
        if not quantity or quantity[0] != 1:
            return None
    edge = rgb[973:1005, 1174:1224].min(axis=2)
    if (edge > 145).mean() < 0.9:
        return None
    return "claim", available
