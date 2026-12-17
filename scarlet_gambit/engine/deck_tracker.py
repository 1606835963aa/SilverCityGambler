"""Deck generator and in-round card tracker supporting all 6 opponents."""

from __future__ import annotations

import random
from collections import Counter

from .models import FACE_RANKS, OpponentConfig, PlayingCard

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
SUITS = ["moon", "rose", "snowflake", "feather"]


def build_initial_deck(opponent: OpponentConfig) -> list[PlayingCard]:
    """Build exact starting deck for Red Rose / Alf / Lorin / Bentham / Argos / Gratia."""
    cards: list[PlayingCard] = []
    uid = 1
    if opponent.deck_preset == "no_face_cards":
        # Lorin: 40 cards (no J, Q, K)
        ranks = [r for r in RANKS if r not in FACE_RANKS]
        for suit in SUITS:
            for rank in ranks:
                cards.append(PlayingCard(rank=rank, suit=suit, uid=uid))
                uid += 1
    elif opponent.deck_preset == "moon_feather_52":
        # Gratia: 26 Moon + 26 Feather (two full sets of each)
        for suit in ("moon", "feather"):
            for _ in range(2):
                for rank in RANKS:
                    cards.append(PlayingCard(rank=rank, suit=suit, uid=uid))
                    uid += 1
    else:
        for suit in SUITS:
            for rank in RANKS:
                cards.append(PlayingCard(rank=rank, suit=suit, uid=uid))
                uid += 1
    return cards


class DeckTracker:
    """Tracks full run deck and remaining unseen cards within the current round."""

    def __init__(self, full_deck: list[PlayingCard]):
        self.full_deck: list[PlayingCard] = list(full_deck)
        self.remaining: list[PlayingCard] = list(full_deck)
        self.seen_this_round: list[PlayingCard] = []

    @classmethod
    def for_opponent(cls, opponent: OpponentConfig) -> "DeckTracker":
        return cls(build_initial_deck(opponent))

    def start_round(self, rng: random.Random | None = None) -> None:
        self.remaining = list(self.full_deck)
        self.seen_this_round = []
        if rng is not None:
            rng.shuffle(self.remaining)

    def draw(self, count: int) -> list[PlayingCard]:
        n = min(count, len(self.remaining))
        drawn = self.remaining[:n]
        self.remaining = self.remaining[n:]
        self.seen_this_round.extend(drawn)
        return drawn

    def mark_observed_hand(self, hand: list[PlayingCard]) -> None:
        """Synchronize unseen deck pool against live observed hand cards (vision runner)."""
        # Remove matching (rank, suit) pairs from remaining if not already marked
        rem = list(self.remaining)
        for hc in hand:
            for i, dc in enumerate(rem):
                if dc.rank == hc.rank and (hc.suit == "unknown" or dc.suit == hc.suit):
                    rem.pop(i)
                    break
        self.remaining = rem

    def suit_counts_remaining(self) -> Counter[str]:
        return Counter(c.suit for c in self.remaining if not c.is_chaos)

    def rank_counts_remaining(self) -> Counter[str]:
        return Counter(c.rank for c in self.remaining if not c.is_chaos)

    @property
    def chaos_count(self) -> int:
        return sum(1 for c in self.full_deck if c.is_chaos)
