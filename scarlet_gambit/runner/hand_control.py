"""Separate an input request from observable game progress."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from scarlet_gambit.engine.models import PlayingCard
from .state_machine import HudSnapshot

SELECTION_FAILURES = frozenset({"in_game_select_reset", "in_game_selection_missed"})
WAIT_REASONS = {
    "waiting_clean_hand": "无法确认手牌",
    "waiting_hand_deal": "未确认新一手牌",
    "waiting_hand_stable": "手牌位置或内容持续变化",
    "waiting_action_confirmation": "未确认出牌或弃牌生效",
    "waiting_scoring_animation": "计分后未确认下一画面",
    "in_game_select_reset": "选牌校验连续失败",
    "in_game_selection_missed": "连续选牌未生效",
    "waiting_frame": "未能读取对局画面",
}


def hand_signature(cards: Sequence[Any]) -> tuple[tuple[str, str, str | None], ...]:
    return tuple((card.rank, card.suit, getattr(card, "insignia", None)) for card in cards)


@dataclass(frozen=True)
class PendingHandAction:
    action: str
    score_before: int
    plays_before: int
    discards_before: int
    deck_before: int | None
    hand: tuple[tuple[str, str, str | None], ...]
    played: tuple[PlayingCard, ...]
    held: tuple[PlayingCard, ...]
    sent_at: float

    def acknowledged(self, hud: HudSnapshot) -> bool:
        if self.action == "play":
            return ((hud.score_current is not None and hud.score_current > self.score_before)
                    or hud.plays_left == self.plays_before - 1)
        return hud.discards_left == self.discards_before - 1

    def same_deal(self, hud: HudSnapshot, cards: Sequence[Any]) -> bool:
        deck_unchanged = (hud.deck_left is None or self.deck_before is None or hud.deck_left == self.deck_before)
        return deck_unchanged and self.hand == hand_signature(cards)

    def replacement_dealt(self, hud: HudSnapshot, cards: Sequence[Any]) -> bool:
        # A new deal can corroborate a missing counter. A stray rank change alone cannot.
        if self.deck_before is None or hud.deck_left is None or hud.deck_left >= self.deck_before:
            return False
        if self.action == "play" and hud.plays_left is not None:
            return False
        if self.action == "discard" and hud.discards_left is not None:
            return False
        return self.hand != hand_signature(cards)
