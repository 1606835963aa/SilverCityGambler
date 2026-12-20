"""Closed-loop screen-truth state synchronization (BetterGI-inspired perception verification).

Eliminates open-loop memory drift (ghost informants, missed Fated tags, stale scaling stacks,
and mid-run takeover desync) by treating live screen observations as the single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from scarlet_gambit.data_loader import CardDatabase, LocalePack
from scarlet_gambit.engine.models import OwnedInformant
from scarlet_gambit.vision.coordinates import get_informant_slot_center
from scarlet_gambit.vision.shop_vision import (
    detect_fated_informant_slots,
    parse_informant_popup,
)

# Safe blank header spot in shop to dismiss an opened informant tooltip without hitting any card/button
SHOP_POPUP_DISMISS_POS = (960, 120)


@dataclass
class ScoreDriftReport:
    expected_score: float
    actual_delta: int
    rel_error: float
    drifted: bool


class InformantSyncTracker:
    """Tracks prediction-vs-reality score drift and drives closed-loop Informant reconciliation."""

    def __init__(self, drift_threshold: float = 0.18):
        self.drift_threshold = float(drift_threshold)
        self.needs_shop_resync: bool = False
        self.resync_reason: str = ""
        self.score_drift_streak: int = 0
        self.shop_resync_attempted: bool = False

    def reset_run(self) -> None:
        self.needs_shop_resync = False
        self.resync_reason = ""
        self.score_drift_streak = 0
        self.shop_resync_attempted = False

    def on_enter_shop(self) -> None:
        self.shop_resync_attempted = False

    def record_score_observation(
        self,
        expected_score: float,
        actual_delta: int,
    ) -> ScoreDriftReport:
        """Compare predicted play score against actual HUD score gain to detect state drift."""
        exp = float(expected_score)
        act = int(actual_delta)
        if exp < 100.0 or act <= 0:
            return ScoreDriftReport(exp, act, 0.0, False)
        rel_err = abs(act - exp) / max(exp, float(act), 1.0)
        drifted = rel_err > self.drift_threshold
        if drifted:
            self.score_drift_streak += 1
            self.needs_shop_resync = True
            self.resync_reason = f"score_drift({exp:.0f} vs {act}, err={rel_err:.0%})"
        elif rel_err <= 0.12:
            self.score_drift_streak = 0
        return ScoreDriftReport(exp, act, rel_err, drifted)

    def reconcile_combat_count(
        self,
        informants: list[OwnedInformant],
        hud_owned: int | None,
        frame_rgb: np.ndarray | None,
    ) -> tuple[bool, int]:
        """Reconcile in-combat Informant list against live HUD count & purple hourglass Fated badges.

        Returns (trimmed_or_flagged, newly_marked_fated_count).
        """
        changed = False
        if hud_owned is not None and 0 <= hud_owned <= 12:
            if len(informants) > hud_owned:
                del informants[hud_owned:]
                self.needs_shop_resync = True
                self.resync_reason = f"combat_excess_trimmed(hud={hud_owned})"
                changed = True
            elif len(informants) < hud_owned:
                # Mid-run takeover or missed purchase -> inspect in next shop
                self.needs_shop_resync = True
                self.resync_reason = f"combat_missing_slots(mem={len(informants)}, hud={hud_owned})"
                changed = True

        marked = apply_visual_fated_badges(
            informants,
            frame_rgb,
            total_owned=hud_owned if (hud_owned is not None and hud_owned > 0) else len(informants),
            in_shop=False,
        )
        return changed, marked

    def should_resync_in_shop(
        self,
        informants: Sequence[OwnedInformant],
        hud_owned: int | None,
    ) -> tuple[bool, str]:
        """Return whether the shop should actively inspect owned Informant popups to rebuild truth."""
        if self.shop_resync_attempted:
            return False, ""
        if hud_owned is None or hud_owned <= 0:
            return False, ""
        if len(informants) != hud_owned:
            return True, f"count_mismatch(mem={len(informants)}, hud={hud_owned})"
        if self.needs_shop_resync:
            return True, self.resync_reason or "flagged_drift"
        return False, ""


def apply_visual_fated_badges(
    informants: list[OwnedInformant],
    frame_rgb: np.ndarray | None,
    *,
    total_owned: int,
    in_shop: bool = True,
) -> int:
    """Sync purple hourglass Fated icons directly from screen pixels onto OwnedInformant entries."""
    if frame_rgb is None or total_owned <= 0 or not informants:
        return 0
    badges = detect_fated_informant_slots(frame_rgb, total_owned, in_shop=in_shop)
    marked = 0
    for idx, is_fated in badges.items():
        if is_fated and 0 <= idx < len(informants) and not informants[idx].fated:
            informants[idx].fated = True
            marked += 1
    return marked


def inspect_owned_informants_in_shop(
    *,
    hud_owned: int,
    existing_informants: list[OwnedInformant],
    input_sink: Any,
    capture_rgb: Callable[[], np.ndarray | None],
    recognize_popup: Callable[[np.ndarray, int], list[dict[str, Any]]],
    card_db: CardDatabase,
    locales: list[LocalePack],
    park_cursor: Callable[[], None],
    log: Callable[[str], None] = lambda _: None,
    initial_frame_rgb: np.ndarray | None = None,
) -> list[OwnedInformant] | None:
    """Click each owned Informant slot in shop, OCR its live tooltip, and rebuild ground truth.

    Restores exact card IDs, editions, Fated flags, and live scaling stacks (e.g. +45 chips, x1.6 mult)
    even after mid-run takeover or open-loop drift.
    """
    if hud_owned <= 0 or hud_owned > 10:
        return None

    visual_fated = detect_fated_informant_slots(initial_frame_rgb, hud_owned, in_shop=True)
    rebuilt: list[OwnedInformant] = []
    parsed_ok = 0

    for idx in range(hud_owned):
        center = get_informant_slot_center(idx, hud_owned)
        if center is None:
            break
        sx, sy = center
        input_sink.click(sx, sy, reason=f"sync_inspect_informant_{idx}")
        input_sink.sleep(0.24)
        frame = capture_rgb()
        inst: OwnedInformant | None = None
        if frame is not None:
            pop_lines = recognize_popup(frame, sy)
            inst = parse_informant_popup(pop_lines, card_db, locales)
        if inst is not None:
            parsed_ok += 1
            if visual_fated.get(idx):
                inst.fated = True
            rebuilt.append(inst)
        elif idx < len(existing_informants):
            kept = existing_informants[idx].clone()
            if visual_fated.get(idx):
                kept.fated = True
            rebuilt.append(kept)

    # Dismiss the last opened tooltip safely on a blank top-bar spot, then park cursor neutral
    input_sink.click(SHOP_POPUP_DISMISS_POS[0], SHOP_POPUP_DISMISS_POS[1], reason="dismiss_informant_popup")
    input_sink.sleep(0.18)
    park_cursor()

    if parsed_ok <= 0:
        log(f"[sync] 商店知情者弹窗校准未读到有效卡片（hud={hud_owned}），保持现有列表")
        return None

    # Trim to exact hud_owned count so ghost slots can never survive
    rebuilt = rebuilt[:hud_owned]
    summary = ", ".join(
        f"{x.card_id}{'(宿命)' if x.fated else ''}"
        + (f"[+{x.scaled_chips:.0f}c]" if x.scaled_chips > 0 else "")
        + (f"[+{x.scaled_mult:.0f}m]" if x.scaled_mult > 0 else "")
        + (f"[x{x.scaled_mul_mult:.2f}]" if x.scaled_mul_mult > 1.0 else "")
        for x in rebuilt
    )
    log(f"[sync] 商店闭环校准完成 ({parsed_ok}/{hud_owned}): [{summary}]")
    return rebuilt
