"""Closed-loop screen-truth state synchronization (BetterGI-inspired perception verification).

Eliminates open-loop memory drift (ghost informants, missed Fated tags, stale scaling stacks,
and mid-run takeover desync) by treating live screen observations as the single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from scarlet_gambit.data_loader import CardDatabase, LocalePack
from scarlet_gambit.engine.growth import growth_rule
from scarlet_gambit.engine.models import OwnedInformant
from scarlet_gambit.vision.shop_vision import (
    detect_fated_informant_slots,
    informant_centers,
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
        self.growth_due: str | None = "all"

    def reset_run(self) -> None:
        self.growth_due = "all"
        self.needs_shop_resync = False
        self.resync_reason = ""
        self.score_drift_streak = 0
        self.shop_resync_attempted = False

    def on_enter_shop(self) -> None:
        self.growth_due = "all"
        self.shop_resync_attempted = False

    def on_shop_reroll(self) -> None:
        if self.growth_due is None:
            self.growth_due = "shop_rerolls"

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


def _read_owned_slot(
    *, y: int, input_sink: Any, capture: Callable[[], np.ndarray | None],
    read: Callable[[np.ndarray, int], list[dict[str, Any]]],
    card_db: CardDatabase, locales: list[LocalePack],
    existing: OwnedInformant | None, targeted: bool,
) -> OwnedInformant | None:
    """Accept counter-dependent cards only after consecutive matching captures."""
    previous = None
    for attempt in range(3):
        if attempt:
            input_sink.sleep(0.12)
        frame = capture()
        seen = parse_informant_popup(read(frame, y), card_db, locales) if frame is not None else None
        if not targeted and seen is None:
            return None
        same = seen and existing and seen.card_id == existing.card_id
        if not seen or (targeted and not same):
            previous = None
            continue
        rule = growth_rule(card_db.get(seen.card_id))
        if not rule:
            return seen if attempt == 0 else None
        sample = (seen.card_id, seen.edition, seen.scaled_mul_mult, seen.scaled_chips, seen.scaled_mult)
        if sample == previous:
            if rule.additive_stat:
                value = seen.scaled_chips if rule.additive_stat == "chips" else seen.scaled_mult
                if same and existing.confirmed_growth is not None:
                    delta = value - existing.confirmed_growth
                    if delta < 0 or delta % rule.step:
                        continue
                seen.confirmed_growth = value
            if same and rule.basis in ("insignia_triggers", "card_additions") and seen.scaled_mul_mult < existing.scaled_mul_mult:
                continue
            return seen
        previous = sample
    return None


def refresh_growth_totals(
    *, informants: list[OwnedInformant], hud_owned: int | None, in_shop: bool,
    input_sink: Any, frame_source: Any, card_db: CardDatabase, locales: list[LocalePack],
    park_cursor: Callable[[], None], initial_frame_rgb: np.ndarray | None,
    basis: str = "all",
    log: Callable[[str], None] = lambda _: None,
) -> str | None:
    """Check only live counters. Never replay a probability as an event or replace the slot."""
    targets = [(i, inst, rule) for i, inst in enumerate(informants)
               if (rule := growth_rule(card_db.get(inst.card_id))) and basis in ("all", rule.basis)]
    if not targets:
        return None
    capture = getattr(frame_source, "capture_rgb", None)
    read = getattr(frame_source, "recognize_informant_popup", None)
    for _, inst, _ in targets:
        inst.growth_unconfirmed = True
    if hud_owned != len(informants) or initial_frame_rgb is None or not callable(capture) or not callable(read):
        return None
    centers = informant_centers(initial_frame_rgb, hud_owned, in_shop=in_shop)
    if len(centers) != hud_owned:
        return None
    for i, inst, rule in targets:
        x, y = centers[i]
        input_sink.click(x, y, reason=f"growth_inspect_{i}")
        input_sink.sleep(0.28)
        seen = _read_owned_slot(y=y, input_sink=input_sink, capture=capture, read=read, card_db=card_db,
                                locales=locales, existing=inst, targeted=True)
        if seen:
            if rule.additive_stat or rule.basis == "deck_shortfall":
                chips = rule.additive_stat == "chips"
                start = rule.initial or 0
                before = start + (inst.scaled_chips if chips else inst.scaled_mult)
                after = start + (seen.scaled_chips if chips else seen.scaled_mult)
                log(f"[growth] 位置 {i + 1} {'传闻' if chips else '可信度'} +{before:g} → +{after:g}")
            else:
                log(f"[growth] 位置 {i + 1} {rule.basis} ×{inst.scaled_mul_mult:g} → ×{seen.scaled_mul_mult:g}")
            inst.scaled_mul_mult = seen.scaled_mul_mult
            inst.scaled_chips = seen.scaled_chips
            inst.scaled_mult = seen.scaled_mult
            inst.confirmed_growth = seen.confirmed_growth
            inst.growth_unconfirmed = False
        if inst.growth_unconfirmed:
            log(f"[growth] 位置 {i + 1} 暂无一致读数，保留已确认记录")
    input_sink.click(*SHOP_POPUP_DISMISS_POS, reason="dismiss_informant_popup")
    input_sink.sleep(0.18)
    park_cursor()
    return "growth_unconfirmed" if any(inst.growth_unconfirmed for _, inst, _ in targets) else "growth_refreshed"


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
    centers = informant_centers(initial_frame_rgb, hud_owned)
    if not centers:
        return None

    visual_fated = detect_fated_informant_slots(initial_frame_rgb, hud_owned, in_shop=True)
    rebuilt: list[OwnedInformant] = []
    for idx, (sx, sy) in enumerate(centers):
        input_sink.click(sx, sy, reason=f"sync_inspect_informant_{idx}")
        input_sink.sleep(0.24)
        inst = _read_owned_slot(
            y=sy, input_sink=input_sink, capture=capture_rgb, read=recognize_popup, card_db=card_db,
            locales=locales, existing=existing_informants[idx] if idx < len(existing_informants) else None,
            targeted=False,
        )
        if inst is not None:
            if visual_fated.get(idx):
                inst.fated = True
            if idx < len(existing_informants) and existing_informants[idx].card_id == inst.card_id:
                inst.buy_price = existing_informants[idx].buy_price
                inst.counter = existing_informants[idx].counter
            rebuilt.append(inst)

    # Dismiss the last opened tooltip safely on a blank top-bar spot, then park cursor neutral
    input_sink.click(SHOP_POPUP_DISMISS_POS[0], SHOP_POPUP_DISMISS_POS[1], reason="dismiss_informant_popup")
    input_sink.sleep(0.18)
    park_cursor()

    if len(rebuilt) != hud_owned:
        log(f"[sync] 知情者读取不完整（{len(rebuilt)}/{hud_owned}），保留原顺序")
        return None
    summary = ", ".join(
        f"{x.card_id}{'(宿命)' if x.fated else ''}"
        + (f"[+{x.scaled_chips:.0f}c]" if x.scaled_chips > 0 else "")
        + (f"[+{x.scaled_mult:.0f}m]" if x.scaled_mult > 0 else "")
        + (f"[x{x.scaled_mul_mult:.2f}]" if x.scaled_mul_mult > 1.0 else "")
        for x in rebuilt
    )
    log(f"[sync] 已核对 {len(rebuilt)} 张知情者 [{summary}]")
    return rebuilt
