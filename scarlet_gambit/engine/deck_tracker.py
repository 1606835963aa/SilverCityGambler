"""Deck generator and in-round card tracker supporting all 6 opponents."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace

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
        self._last_observed_counts: Counter[tuple[str, str]] = Counter()

    @classmethod
    def for_opponent(cls, opponent: OpponentConfig) -> "DeckTracker":
        return cls(build_initial_deck(opponent))

    def start_round(self, rng: random.Random | None = None) -> None:
        self.remaining = list(self.full_deck)
        self.seen_this_round = []
        self._last_observed_counts = Counter()
        if rng is not None:
            rng.shuffle(self.remaining)

    def draw(self, count: int) -> list[PlayingCard]:
        n = min(count, len(self.remaining))
        drawn = self.remaining[:n]
        self.remaining = self.remaining[n:]
        self.seen_this_round.extend(drawn)
        return drawn

    def mark_observed_hand(self, hand: list[PlayingCard]) -> None:
        """Synchronize unseen deck pool incrementally against live observed hand cards.

        Uses multiset diff against the previous observed hand so polling the same hand
        multiple times (e.g. dry-run hint mode or Gratia's 2-copy deck) never double-drains cards.
        """
        curr_counts: Counter[tuple[str, str]] = Counter()
        for hc in hand:
            if hc.suit != "unknown":
                curr_counts[(hc.rank, hc.suit)] += 1
                if hc.insignia:
                    # Gratia can have indistinguishable copies. Do not assign a
                    # permanent mark unless the original card is unambiguous.
                    copies = [i for i, c in enumerate(self.full_deck) if (c.rank, c.suit) == (hc.rank, hc.suit)]
                    if len(copies) == 1:
                        idx = copies[0]
                        self.full_deck[idx] = replace(self.full_deck[idx], insignia=hc.insignia)
        if not curr_counts:
            return
        delta = curr_counts - self._last_observed_counts
        if delta:
            rem = list(self.remaining)
            for (rank, suit), cnt in delta.items():
                left_to_pop = cnt
                i = 0
                while i < len(rem) and left_to_pop > 0:
                    if rem[i].rank == rank and rem[i].suit == suit:
                        rem.pop(i)
                        left_to_pop -= 1
                    else:
                        i += 1
            self.remaining = rem
        self._last_observed_counts = curr_counts

    def suit_counts_remaining(self) -> Counter[str]:
        return Counter(c.suit for c in self.remaining if not c.is_chaos)

    def rank_counts_remaining(self) -> Counter[str]:
        return Counter(c.rank for c in self.remaining if not c.is_chaos)

    @property
    def chaos_count(self) -> int:
        return sum(1 for c in self.full_deck if c.is_chaos)

    @property
    def insignia_type_count(self) -> int:
        return len({c.insignia for c in self.full_deck if c.insignia is not None})
