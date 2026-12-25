"""Recover missed hand upgrades from confirmed plays after joining a shop mid-run."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from scarlet_gambit.engine.models import OwnedInformant
from scarlet_gambit.engine.scoring import ScoringEngine
from .hand_control import PendingHandAction


# Limit the number of alternative upgrades evaluated per score observation.
MAX_REPLAY_UPGRADES = 16


@dataclass
class LevelProbe:
    action: PendingHandAction
    owned: list[OwnedInformant]
    levels: dict[str, int]
    scoring_args: dict[str, Any]

    def matching_level(self, scoring: ScoringEngine, hand: str, actual: int) -> int | None:
        """Change only this hand's level. No purchases, card growth or draws are simulated."""
        if any(c.insignia for c in (*self.action.played, *self.action.held)):
            return None
        for inst in self.owned:
            card = scoring.card_db.get(inst.card_id)
            if not card or inst.growth_unconfirmed or card.requires_observation or inst.card_id.startswith("dyn_"):
                return None
            if any("chance" in e or "total_hand" in e["op"] or "deck_" in e["op"] for e in card.effects):
                return None
        # Bound replay cost. Scores must rise strictly and cross the observed value.
        match = None
        previous = -1
        base = self.levels[hand]
        for level in range(base, base + MAX_REPLAY_UPGRADES + 2):
            score = scoring.score_play(
                list(self.action.played), informants=self.owned,
                hand_levels={**self.levels, hand: level}, **self.scoring_args,
            ).total_score
            if score <= previous:
                return None
            if score > actual:
                return match
            if score == actual and level > base:
                match = level
            previous = score
        return None


class HandLevelRecovery:
    """Corroborate one exact level with two different deals of the same hand type."""

    def __init__(self) -> None:
        self._pending: dict[str, tuple[int, int, tuple[str, ...]]] = {}
        self._resolved: set[str] = set()

    def observe(self, scoring: ScoringEngine, probe: LevelProbe, hand: str,
                actual: int, expected: int, levels: dict[str, int]) -> int | None:
        if hand in self._resolved:
            return None
        prior = self._pending.pop(hand, None)
        base = probe.levels[hand]
        if levels[hand] != base or actual <= expected:
            return None
        matched = probe.matching_level(scoring, hand, actual)
        if matched is None:
            return None
        ranks = tuple(sorted(card.rank for card in probe.action.played))
        if prior and prior[:2] == (base, matched) and prior[2] != ranks:
            self._resolved.add(hand)
            return matched
        self._pending[hand] = (base, matched, ranks)
        return None
