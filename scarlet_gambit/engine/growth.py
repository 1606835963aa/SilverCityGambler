"""Convert visible card totals into the state consumed by scoring and shop decisions."""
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
    additive_stat: str | None = None
    initial: float | None = None

    def read_totals(
        self, multiplier: float | None, chips: float | None, mult: float | None,
    ) -> tuple[float | None, float | None, float | None] | None:
        """The displayed balance includes the fixed bonus already applied by the rule."""
        if self.additive_stat == "chips" and chips is not None:
            chips -= self.initial or 0
        if self.additive_stat == "mult" and mult is not None:
            mult -= self.initial or 0
        return (multiplier, chips, mult) if self.accepts(multiplier, chips, mult) else None

    def accepts(self, multiplier: float | None, chips: float | None = None, mult: float | None = None) -> bool:
        """Check the unit and the growth increments after removing a declared fixed bonus."""
        if self.additive_stat:
            amount, other = (chips, mult) if self.additive_stat == "chips" else (mult, chips)
            return (multiplier is None and other is None and amount is not None and isfinite(amount)
                    and amount >= 0 and amount == int(amount) and self.step > 0
                    and (self.initial is None or amount % self.step == 0))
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
        base = 0 if self.additive_stat or self.basis == "deck_shortfall" else 1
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
    if effect.get("op") in ("add_scaled_mult", "add_scaled_chips"):
        stat = effect["op"].removeprefix("add_scaled_")
        changes = [e for e in card.effects if e.get("op") in ("scale_stat", "scale_stat_per_unscored_played")
                   and e.get("stat") == stat]
        if len(changes) == 1:
            fixed = [e["value"] for e in card.effects if e.get("trigger") == "on_hand_played"
                     and e.get("op") == f"add_{stat}" and not e.get("condition")]
            return GrowthRule("accumulated", changes[0]["value"], additive_stat=stat,
                              initial=sum(fixed) if fixed else None)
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
    if rule.additive_stat and (offer.observed_multiplier, offer.observed_chips, offer.observed_mult) == (None, None, None):
        # A new simulated or catalog offer can start at the rule's printed base.
        return offer.as_informant()
    if rule.basis == "deck_insignias" and deck_insignia_count is not None:
        return offer.as_informant(multiplier=rule.from_count(deck_insignia_count))
    if rule.basis == "deck_shortfall" and deck_shortfall is not None:
        inst = offer.as_informant()
        inst.scaled_mult = rule.from_count(deck_shortfall)
        return inst
    if not rule.accepts(offer.observed_multiplier, offer.observed_chips, offer.observed_mult):
        return None
    return offer.as_informant()
