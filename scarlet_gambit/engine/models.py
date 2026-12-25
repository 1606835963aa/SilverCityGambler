"""Pure data models for the zero-UI Scarlet Gambit strategy engine."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any


HAND_TYPE_ORDER = [
    "high_card",
    "one_pair",
    "two_pair",
    "three_of_a_kind",
    "straight",
    "flush",
    "full_house",
    "four_of_a_kind",
    "straight_flush",
]

RANK_VALUES = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "10": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
}

RANK_CHIPS = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "10": 10, "J": 10, "Q": 10, "K": 10, "A": 11,
}

FACE_RANKS = frozenset({"J", "Q", "K"})
ODD_RANKS = frozenset({"A", "3", "5", "7", "9"})
EVEN_RANKS = frozenset({"2", "4", "6", "8", "10"})


@dataclass(frozen=True)
class PlayingCard:
    rank: str
    suit: str  # moon | rose | snowflake | feather | unknown
    insignia: str | None = None  # seize|bellow|fear|cunning|delight|morph|chaos|lurk|bind|sacrifice|opportunity
    uid: int = 0

    @property
    def is_chaos(self) -> bool:
        return self.insignia == "chaos"

    @property
    def is_wild_suit(self) -> bool:
        return self.insignia == "morph"

    @property
    def is_face(self) -> bool:
        return (not self.is_chaos) and (self.rank in FACE_RANKS)

    @property
    def is_unenhanced(self) -> bool:
        return self.insignia is None

    @property
    def chip_value(self) -> int:
        if self.is_chaos:
            return 0
        return RANK_CHIPS.get(self.rank, 0)

    @property
    def rank_value(self) -> int:
        if self.is_chaos:
            return 0
        return RANK_VALUES.get(self.rank, 0)


@dataclass
class OwnedInformant:
    card_id: str
    edition: str | None = None  # fear | cunning | delight | ecstatic | None
    fated: bool = False
    scaled_chips: float = 0.0
    scaled_mult: float = 0.0
    scaled_mul_mult: float = 1.0
    counter: int = 0
    buy_price: int = 4
    growth_unconfirmed: bool = False
    # Last additive growth seen in two matching tooltips. A local prediction can be higher.
    confirmed_growth: float | None = field(default=None, compare=False, repr=False)
    # A multiplier accumulated across rounds retains more precision than a displayed value.
    multiplier_from_round_end: bool = False

    def clone(self) -> "OwnedInformant":
        return OwnedInformant(
            card_id=self.card_id,
            edition=self.edition,
            fated=self.fated,
            scaled_chips=self.scaled_chips,
            scaled_mult=self.scaled_mult,
            scaled_mul_mult=self.scaled_mul_mult,
            counter=self.counter,
            buy_price=self.buy_price,
            growth_unconfirmed=self.growth_unconfirmed,
            confirmed_growth=self.confirmed_growth,
            multiplier_from_round_end=self.multiplier_from_round_end,
        )

    @property
    def sell_value(self) -> int:
        if self.fated:
            return 0
        return max(1, self.buy_price // 2)


@dataclass(frozen=True)
class OpponentConfig:
    id: str
    index: int = 1
    starting_clues_bonus: int = 10
    hand_size: int = 8
    informant_slots: int = 5
    seal_slots: int = 2
    plays_per_round: int = 4
    discards_per_round: int = 4
    deck_preset: str = "standard_52"
    no_interest_bonus: bool = False
    remaining_discards_clue_bonus: int = 0

    @classmethod
    def from_rules(cls, rules: dict[str, Any], opponent_id: str = "red_rose") -> "OpponentConfig":
        raw = rules["opponents"][opponent_id]
        return cls(
            id=opponent_id,
            index=int(raw.get("index", 1)),
            starting_clues_bonus=int(raw.get("starting_clues_bonus", 0)),
            hand_size=int(raw.get("hand_size", 8)),
            informant_slots=int(raw.get("informant_slots", 5)),
            seal_slots=int(raw.get("seal_slots", 2)),
            plays_per_round=int(raw.get("plays_per_round", 4)),
            discards_per_round=int(raw.get("discards_per_round", 4)),
            deck_preset=str(raw.get("deck_preset", "standard_52")),
            no_interest_bonus=bool(raw.get("no_interest_bonus", False)),
            remaining_discards_clue_bonus=int(raw.get("remaining_discards_clue_bonus", 0)),
        )


@dataclass
class RoundState:
    hand: list[PlayingCard]
    deck_remaining: list[PlayingCard]
    hand_levels: dict[str, int]
    informants: list[OwnedInformant]
    score_current: int
    score_target: int
    plays_left: int
    discards_left: int
    round_num: int = 1
    total_rounds: int = 8
    clues: int = 15
    opponent: OpponentConfig = field(default_factory=lambda: OpponentConfig(id="red_rose"))
    difficulty: str = "II"
    consecutive_high_card: int = 0
    lagers_used: int = 0
    seals_used: int = 0
    deck_chaos_count: int = 0
    deck_insignia_types: int = 0
    score_target_verified: bool = True
    deck_insignia_count: int | None = None
    deck_shortfall: int | None = None

    @property
    def deficit(self) -> int:
        return max(0, self.score_target - self.score_current)


@dataclass(frozen=True)
class ScoreBreakdown:
    total_score: int
    chips: float
    mult: float
    hand_type: str
    contained_hands: frozenset[str]
    scoring_indices: tuple[int, ...]
    unscored_count: int
    scaling_chips_gained: float = 0.0
    scaling_mult_gained: float = 0.0
    clues_gained: float = 0.0
    hand_upgrade_triggered: str | None = None
    devoured_indices: tuple[int, ...] = ()
    discards_gained: int = 0
    random_insignia_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class PlayDecision:
    action: str  # "play" | "discard"
    indices: tuple[int, ...]
    hand_type: str
    expected_score: float
    reason: str


@dataclass(frozen=True)
class ShopOffer:
    slot_index: int
    card_id: str | None
    category: str  # informant | lager | seal | unknown
    price: int
    edition: str | None = None
    fated: bool = False
    raw_name: str = ""
    sold_out: bool = False
    # A blank or unreadable slot is also excluded from planning, but cannot prove a purchase.
    sold_out_confirmed: bool = False
    price_conflict: bool = False
    observed_multiplier: float | None = None
    # Additive values exclude the fixed bonus applied by the scoring rules.
    observed_chips: float | None = None
    observed_mult: float | None = None
    # A visible offer may be identified yet unsafe to buy, e.g. an unreadable modifier.
    identified_by_art: bool = False
    review_reason: str = ""

    @property
    def purchasable(self) -> bool:
        return bool(self.card_id and not self.sold_out and self.price > 0
                    and not self.price_conflict and not self.review_reason)

    def as_informant(self, *, multiplier: float | None = None) -> OwnedInformant:
        if not self.card_id or self.category != "informant":
            raise ValueError("An identified Informant is required")
        value = self.observed_multiplier if multiplier is None else multiplier
        return OwnedInformant(self.card_id, edition=self.edition, fated=self.fated, buy_price=self.price,
                              scaled_chips=self.observed_chips or 0.0,
                              scaled_mult=self.observed_mult or 0.0,
                              scaled_mul_mult=1.0 if value is None else value)


def automated_offers(
    offers: list[ShopOffer],
    *,
    allow_data_leak: bool = True,
    seals_full: bool = False,
    rejected_slot: int | None = None,
) -> list[ShopOffer]:
    """Exclude uncertain prices and unavailable seal actions without changing the observed shop."""
    can_buy_data_leak = allow_data_leak and not seals_full
    return [
        replace(o, sold_out=True)
        if o.price_conflict or o.review_reason or o.slot_index == rejected_slot
        or (o.category == "seal" and not (can_buy_data_leak and o.card_id == "seal_data_leak"))
        else o
        for o in offers
    ]


@dataclass
class ShopState:
    offers: list[ShopOffer]
    clues: int
    informants: list[OwnedInformant]
    hand_levels: dict[str, int]
    round_completed: int
    total_rounds: int
    next_round_target: int
    reroll_cost: int = 4
    rerolls_used: int = 0
    opponent: OpponentConfig = field(default_factory=lambda: OpponentConfig(id="red_rose"))
    difficulty: str = "II"
    deck_cards: list[PlayingCard] = field(default_factory=list)
    seals_held: int = 0
    lagers_used: int = 0
    seals_used: int = 0
    fated_chance: float = 0.0
    max_informant_slots: int | None = None
    deck_insignia_count: int | None = None
    deck_shortfall: int | None = None


@dataclass(frozen=True)
class ShopDecision:
    action: str  # "buy" | "sell" | "reorder" | "reroll" | "next_round"
    slot_index: int = -1
    informant_index: int = -1
    new_order: tuple[int, ...] = ()
    reason: str = ""
