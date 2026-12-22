"""Evidence for multipliers that depend on a deck snapshot or a sequence of successes."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from math import isfinite

from scarlet_gambit.data_loader import CardDef
from .models import OwnedInformant, ShopOffer


@dataclass(frozen=True)
class GrowthRule:
    basis: str
    step: float
    every: int = 1
    insignia: str | None = None
    chips_step: int = 0

    def accepts(self, multiplier: float | None, chips: float | None = None, mult: float | None = None) -> bool:
        """A displayed total must be a whole number of steps above the initial x1."""
        if self.basis == "deck_shortfall":
            return (multiplier is None and chips is None and mult is not None and isfinite(mult)
                    and mult >= 0 and self.step > 0 and mult % self.step == 0)
        if mult is not None:
            return False
        if multiplier is None or not isfinite(multiplier) or multiplier < 1 or self.step <= 0:
            return False
        if self.chips_step:
            if chips is None or not isfinite(chips) or chips < 0 or chips % self.chips_step:
                return False
        elif chips is not None:
            return False
        return (Decimal(str(multiplier)) - 1) % Decimal(str(self.step)) == 0

    def from_count(self, count: int) -> float:
        base = 0 if self.basis == "deck_shortfall" else 1
        return round(base + (max(0, count) // self.every) * self.step, 8)

    def effects(self) -> list[dict]:
        sequence = []
        if self.chips_step:
            sequence.append({"trigger": "on_hand_played", "op": "add_scaled_chips", "scaling_step_value": self.chips_step})
        op = "add_scaled_mult" if self.basis == "deck_shortfall" else "mul_scaled_mult"
        sequence.append({"trigger": "on_hand_played", "op": op, "requires_observation": True,
                         "basis": self.basis, "scaling_step_value": self.step, "every": self.every,
                         **({"insignia": self.insignia} if self.insignia else {})})
        return sequence


def growth_rule(card: CardDef | None) -> GrowthRule | None:
    if card is None or not card.effects:
        return None
    effect = card.effects[-1]
    if effect.get("op") == "add_scaled_mult" and effect.get("basis") == "deck_shortfall":
        return GrowthRule("deck_shortfall", effect["scaling_step_value"], effect["every"])
    if len(card.effects) == 2 and effect.get("op") == "mul_scaled_mult":
        change = card.effects[0]
        if (change.get("trigger") == "on_card_added" and change.get("op") == "scale_stat"
                and change.get("stat") == "mul_mult" and not change.get("condition")):
            return GrowthRule("card_additions", change["value"])
    if effect.get("op") != "mul_scaled_mult" or effect.get("basis") not in ("deck_insignias", "insignia_triggers", "shop_rerolls"):
        return None
    chips_step = card.effects[0].get("scaling_step_value", 0) if effect["basis"] == "shop_rerolls" else 0
    return GrowthRule(effect["basis"], effect["scaling_step_value"], effect["every"], effect.get("insignia"), chips_step)


def candidate_for_offer(
    card: CardDef, offer: ShopOffer, *, deck_insignia_count: int | None = None,
    deck_shortfall: int | None = None,
) -> OwnedInformant | None:
    """Use a complete deck only when supplied. A starting preset is not a live inventory."""
    rule = growth_rule(card)
    if rule is None:
        return None if card.requires_observation else offer.as_informant()
    if rule.basis == "deck_insignias" and deck_insignia_count is not None:
        return offer.as_informant(multiplier=rule.from_count(deck_insignia_count))
    if rule.basis == "deck_shortfall" and deck_shortfall is not None:
        inst = offer.as_informant()
        inst.scaled_mult = rule.from_count(deck_shortfall)
        return inst
    if not rule.accepts(offer.observed_multiplier, offer.observed_chips, offer.observed_mult):
        return None
    return offer.as_informant()
