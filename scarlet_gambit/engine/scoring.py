"""Exact top-to-bottom Scarlet Gambit scoring simulator (zero UI dependencies)."""

from __future__ import annotations

from collections import Counter
from random import Random
from typing import Any, Sequence

from scarlet_gambit.data_loader import CardDatabase, load_rules
from .growth import growth_rule
from .models import (
    EVEN_RANKS,
    HAND_TYPE_ORDER,
    ODD_RANKS,
    OwnedInformant,
    PlayingCard,
    ScoreBreakdown,
)


ALL_SUITS: tuple[str, ...] = ("moon", "rose", "snowflake", "feather")
_CARD_PREDICATES = frozenset({
    "rank_in", "is_face_card", "is_unenhanced", "is_odd_rank", "is_even_rank", "suit", "suits",
})
_HAND_PREDICATES = frozenset({
    "contains_hand", "hand_type", "min_same_suit_cards", "distinct_scoring_ranks_min",
    "all_five_score", "scoring_count_eq", "unscored_count_eq", "is_last_play",
    "remaining_discards_gte", "consecutive_hand",
})
_DEFAULT_SUIT_GROUPS: tuple[frozenset[str], ...] = tuple(frozenset((s,)) for s in ALL_SUITS)


def _merge_suit_groups(raw_groups: Sequence[Sequence[str]]) -> list[tuple[str, ...]]:
    """Compute disjoint merged suit groups (transitive closure) preserving deterministic order."""
    if not raw_groups:
        return []
    parent: dict[str, str] = {}
    order: list[str] = []

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for grp in raw_groups:
        cleaned = [str(s).strip().lower() for s in grp if str(s).strip()]
        unique: list[str] = []
        for s in cleaned:
            if s not in unique:
                unique.append(s)
        if len(unique) < 2:
            continue
        for s in unique:
            if s not in parent:
                parent[s] = s
                order.append(s)
        root0 = find(unique[0])
        for s in unique[1:]:
            rs = find(s)
            if rs != root0:
                parent[rs] = root0

    components: dict[str, list[str]] = {}
    for s in order:
        components.setdefault(find(s), []).append(s)
    return [tuple(members) for members in components.values() if len(members) >= 2]


def suit_equivalence_groups(
    merged_suits: Sequence[Sequence[str]] | None,
) -> tuple[frozenset[str], ...]:
    """Return disjoint suit equivalence classes covering all 4 suits."""
    if not merged_suits:
        return _DEFAULT_SUIT_GROUPS
    merged = _merge_suit_groups(merged_suits)
    if not merged:
        return _DEFAULT_SUIT_GROUPS
    out: list[frozenset[str]] = []
    covered: set[str] = set()
    for grp in merged:
        fgrp = frozenset(grp)
        out.append(fgrp)
        covered.update(fgrp)
    for suit in ALL_SUITS:
        if suit not in covered:
            out.append(frozenset((suit,)))
    return tuple(out)


def suits_match(
    card_suit: str,
    target_suit: str,
    merged_suits: Sequence[Sequence[str]] | None = None,
) -> bool:
    """Return True if `card_suit` counts as `target_suit` under active `merged_suits`."""
    if card_suit == target_suit:
        return True
    if not merged_suits:
        return False
    for grp in merged_suits:
        if card_suit in grp and target_suit in grp:
            return True
    return False


def default_hand_levels() -> dict[str, int]:
    return {ht: 1 for ht in HAND_TYPE_ORDER}


class ScoringEngine:
    """Evaluates poker hands and simulates exact top-to-bottom Scarlet Gambit scoring."""

    def __init__(self, card_db: CardDatabase | None = None, rules: dict[str, Any] | None = None):
        self.card_db = card_db or CardDatabase.load()
        self.rules = rules or load_rules()
        self.hand_table: dict[str, dict[str, int]] = self.rules["hand_types"]
        self.editions_table: dict[str, dict[str, Any]] = self.rules["editions"]
        self.insignias_table: dict[str, dict[str, Any]] = self.rules["insignias"]

    def active_rules(self, informants: list[OwnedInformant]) -> dict[str, Any]:
        """Extract passive rule modifications granted by owned Informants and editions."""
        mods: dict[str, Any] = {
            "all_played_cards_score": False,
            "four_card_flush_straight": False,
            "all_cards_are_face": False,
            "shortcut_straight": False,
            "hand_size_delta": 0,
            "plays_delta": 0,
            "discards_delta": 0,
            "informant_slots_delta": 0,
            "merged_suits": [],
        }
        raw_merged_suits: list[Sequence[str]] = []
        for inst in informants:
            if inst.edition == "ecstatic":
                mods["informant_slots_delta"] += 1
            cdef = self.card_db.get(inst.card_id)
            if not cdef:
                continue
            for eff in cdef.effects:
                if eff.get("trigger") == "passive_rule" and eff.get("op", "modify_rule") == "modify_rule":
                    rname = eff.get("rule")
                    if rname in (
                        "all_played_cards_score",
                        "four_card_flush_straight",
                        "all_cards_are_face",
                        "shortcut_straight",
                    ):
                        mods[rname] = True
                    elif rname in ("hand_size_delta", "plays_delta", "discards_delta", "informant_slots_delta"):
                        mods[rname] += int(eff.get("value", 0))
                    elif rname == "merged_suits":
                        groups = eff.get("groups") or eff.get("value") or []
                        if isinstance(groups, (list, tuple)):
                            for grp in groups:
                                if isinstance(grp, (list, tuple, set, frozenset)):
                                    raw_merged_suits.append(tuple(grp))
        if raw_merged_suits:
            mods["merged_suits"] = _merge_suit_groups(raw_merged_suits)
        return mods

    def reset_round_counters(self, informants: list[OwnedInformant]) -> None:
        """Reset per-round informant counters (e.g. Ouroboros Crown) at round start."""
        for inst in informants:
            card = self.card_db.get(inst.card_id)
            if card and any(e.get("op") == "grant_discard_per_insignia_played" for e in card.effects):
                inst.counter = 0

    def hand_base_stats(self, hand_type: str, level: int = 1) -> tuple[int, int]:
        spec = self.hand_table[hand_type]
        lvl = max(1, int(level))
        chips = spec["base_chips"] + (lvl - 1) * spec["level_chips"]
        mult = spec["base_mult"] + (lvl - 1) * spec["level_mult"]
        return chips, mult

    def _find_straight_indices(
        self,
        cards: list[PlayingCard],
        needed: int = 5,
        shortcut: bool = False,
    ) -> list[int] | None:
        """Return indices forming a straight of length >= needed (supports Ace-low & Leap/Shortcut gaps of 1)."""
        val_to_idx: dict[int, int] = {}
        for idx, c in enumerate(cards):
            if c.is_chaos:
                continue
            v = c.rank_value
            if v not in val_to_idx:
                val_to_idx[v] = idx
        if len(val_to_idx) < needed:
            return None

        vals = set(val_to_idx.keys())
        if not shortcut:
            # Check high-to-low runs (14 down to 2, plus Ace-low where A=1)
            for top in range(14, needed - 1, -1):
                run = list(range(top, top - needed, -1))
                if all(r in vals for r in run):
                    return [val_to_idx[r] for r in run]
            # Ace-low straight (A-2-3-4-5 or A-2-3-4 with Clemency)
            low_run = [14] + list(range(2, needed + 1))
            if all(r in vals for r in low_run):
                return [val_to_idx[r] for r in low_run]
            return None

        # Shortcut straight (Leap / 跳跃): adjacent ranks in sorted order may differ by 1 or 2
        def _longest_gap_run(ordered_desc: list[int]) -> list[int] | None:
            chain: list[int] = []
            for r in ordered_desc:
                if not chain or 1 <= (chain[-1] - r) <= 2:
                    chain.append(r)
                    if len(chain) >= needed:
                        return chain[:needed]
                else:
                    chain = [r]
            return None

        hi_chain = _longest_gap_run(sorted(vals, reverse=True))
        if hi_chain is not None:
            return [val_to_idx[r] for r in hi_chain]
        if 14 in vals:
            low_vals = sorted((vals - {14}) | {1}, reverse=True)
            low_chain = _longest_gap_run(low_vals)
            if low_chain is not None:
                return [val_to_idx[14 if r == 1 else r] for r in low_chain]
        return None

    def _find_flush_indices(
        self,
        cards: list[PlayingCard],
        needed: int = 5,
        merged_suits: Sequence[Sequence[str]] = (),
    ) -> list[int] | None:
        """Return indices forming a flush of length >= needed (respecting Morph wild suits & merged_suits)."""
        wild_indices = [i for i, c in enumerate(cards) if c.is_wild_suit and not c.is_chaos]
        best: list[int] | None = None
        for suit_group in suit_equivalence_groups(merged_suits):
            matched = [
                i for i, c in enumerate(cards)
                if (not c.is_chaos) and (c.suit in suit_group or c.is_wild_suit)
            ]
            if len(matched) >= needed:
                # Prefer natural + wilds up to len(cards)
                if best is None or len(matched) > len(best):
                    best = matched
        if best is None and len(wild_indices) >= needed:
            best = wild_indices
        return best

    def evaluate_hand(
        self,
        played: list[PlayingCard],
        four_card_flush_straight: bool = False,
        all_played_cards_score: bool = False,
        shortcut_straight: bool = False,
        merged_suits: Sequence[Sequence[str]] = (),
    ) -> tuple[str, frozenset[str], tuple[int, ...]]:
        """Evaluate best hand type, exact contained sub-hand set, and scoring card indices."""
        if not played:
            return "high_card", frozenset({"high_card"}), ()

        needed_fs = 4 if four_card_flush_straight else 5
        chaos_indices = [i for i, c in enumerate(played) if c.is_chaos]
        ranked = [(i, c) for i, c in enumerate(played) if not c.is_chaos]

        rank_groups: dict[int, list[int]] = {}
        for i, c in ranked:
            rank_groups.setdefault(c.rank_value, []).append(i)
        sorted_groups = sorted(rank_groups.items(), key=lambda kv: (len(kv[1]), kv[0]), reverse=True)
        counts = [len(idxs) for _, idxs in sorted_groups]

        flush_idxs = self._find_flush_indices(played, needed=needed_fs, merged_suits=merged_suits)
        straight_idxs = self._find_straight_indices(played, needed=needed_fs, shortcut=shortcut_straight)

        contained: set[str] = {"high_card"}
        if counts and counts[0] >= 2:
            contained.add("one_pair")
        if len(counts) >= 2 and counts[0] >= 2 and counts[1] >= 2:
            contained.add("two_pair")
        if counts and counts[0] >= 3:
            contained.add("three_of_a_kind")
        if len(counts) >= 2 and counts[0] >= 3 and counts[1] >= 2:
            contained.add("full_house")
        if counts and counts[0] >= 4:
            contained.add("four_of_a_kind")
        if straight_idxs is not None:
            contained.add("straight")
        if flush_idxs is not None:
            contained.add("flush")
        if straight_idxs is not None and flush_idxs is not None:
            # With Clemency, the highest global straight can omit a lower
            # suited run or pick the wrong copy of a duplicated rank.
            if set(straight_idxs).issubset(flush_idxs):
                contained.add("straight_flush")
            elif needed_fs == 4:
                best_sf: tuple[int, list[int], list[int]] | None = None
                for suit_group in suit_equivalence_groups(merged_suits):
                    suited = [i for i, c in ranked if c.suit in suit_group or c.is_wild_suit]
                    if len(suited) < needed_fs:
                        continue
                    run = self._find_straight_indices([played[i] for i in suited], needed_fs, shortcut_straight)
                    if run:
                        cand_straight = [suited[i] for i in run]
                        cand_scoring = set(cand_straight) | set(suited)
                        cand_chips = sum(played[i].chip_value for i in cand_scoring)
                        if best_sf is None or cand_chips > best_sf[0]:
                            best_sf = (cand_chips, cand_straight, suited)
                if best_sf is not None:
                    _, straight_idxs, flush_idxs = best_sf
                    contained.add("straight_flush")

        # Determine highest hand type and its natural scoring cards
        if "straight_flush" in contained:
            best = "straight_flush"
            scoring = sorted(set(straight_idxs) | set(flush_idxs))
        elif "four_of_a_kind" in contained:
            best = "four_of_a_kind"
            scoring = sorted(sorted_groups[0][1][:4])
        elif "full_house" in contained:
            best = "full_house"
            scoring = sorted(sorted_groups[0][1][:3] + sorted_groups[1][1][:2])
        elif "flush" in contained:
            best = "flush"
            scoring = sorted(flush_idxs or [])
        elif "straight" in contained:
            best = "straight"
            scoring = sorted(straight_idxs or [])
        elif "three_of_a_kind" in contained:
            best = "three_of_a_kind"
            scoring = sorted(sorted_groups[0][1][:3])
        elif "two_pair" in contained:
            best = "two_pair"
            scoring = sorted(sorted_groups[0][1][:2] + sorted_groups[1][1][:2])
        elif "one_pair" in contained:
            best = "one_pair"
            scoring = sorted(sorted_groups[0][1][:2])
        else:
            best = "high_card"
            if sorted_groups:
                scoring = [sorted_groups[0][1][0]]
            else:
                scoring = []

        # Chaos cards always score; Radiation ("all_played_cards_score") scores every played card
        if all_played_cards_score:
            final_scoring = tuple(range(len(played)))
        else:
            final_scoring = tuple(sorted(set(scoring) | set(chaos_indices)))

        return best, frozenset(contained), final_scoring

    def _event_effects(self, informants: Sequence[OwnedInformant], trigger: str):
        for inst in informants:
            definition = self.card_db.get(inst.card_id)
            if definition:
                for effect in definition.effects:
                    if effect.get("trigger") == trigger:
                        yield inst, effect

    @staticmethod
    def _grow(inst: OwnedInformant, effect: dict[str, Any], times: int = 1) -> None:
        if effect.get("op") != "scale_stat" or not times:
            return
        delta = float(effect["value"]) * times
        if effect["stat"] == "chips":
            inst.scaled_chips += delta
        elif effect["stat"] == "mult":
            inst.scaled_mult += delta
        elif effect["stat"] == "mul_mult":
            # Round-end multipliers accumulate in the order the rounds are settled.
            # Observed deck totals instead use discrete increments for validation.
            inst.multiplier_from_round_end = effect.get("trigger") == "on_round_end"
            value = inst.scaled_mul_mult + delta
            inst.scaled_mul_mult = value if inst.multiplier_from_round_end else round(value, 8)

    def _apply_card_event(
        self, trigger: str, cards: Sequence[PlayingCard], informants: Sequence[OwnedInformant],
    ) -> None:
        rules = self.active_rules(informants)
        for inst, effect in self._event_effects(informants, trigger):
            matches = sum(self._matches_card_condition(
                card, effect.get("condition"), all_cards_are_face=rules["all_cards_are_face"],
                merged_suits=rules["merged_suits"],
            ) for card in cards)
            self._grow(inst, effect, matches)

    def apply_card_destroyed(self, card: PlayingCard, informants: Sequence[OwnedInformant]) -> None:
        self._apply_card_event("on_card_destroyed", [card], informants)

    def apply_discard(self, cards: Sequence[PlayingCard], informants: Sequence[OwnedInformant]) -> int:
        """Apply per-card growth and count batch rewards once, after a confirmed discard."""
        self._apply_card_event("on_discard", cards, informants)
        marked = sum(c.insignia is not None for c in cards)
        grant = 0
        for _, effect in self._event_effects(informants, "on_discard_batch"):
            condition = effect.get("condition", {})
            if set(condition) != {"insignia_count_gte"} or marked < condition["insignia_count_gte"]:
                continue
            if effect.get("op") == "grant_clues":
                grant += int(effect["value"])
        return grant

    def apply_seal_used(self, informants: Sequence[OwnedInformant]) -> None:
        for inst, effect in self._event_effects(informants, "on_seal_used"):
            if not effect.get("condition"):
                self._grow(inst, effect)

    def apply_shop_reroll(self, informants: Sequence[OwnedInformant]) -> None:
        """A confirmed reroll updates both counters together, independent of shop polling."""
        for inst in informants:
            rule = growth_rule(self.card_db.get(inst.card_id))
            if rule and rule.basis == "shop_rerolls":
                inst.scaled_chips += rule.chips_step
                inst.scaled_mul_mult = round(inst.scaled_mul_mult + rule.step, 8)

    def apply_insignia_triggered(
        self, informants: Sequence[OwnedInformant], insignia: str, successes: int,
    ) -> None:
        """Apply resolved successes only. An expected payoff or a played card is not a success."""
        if not isinstance(successes, int) or successes <= 0:
            return
        for inst in informants:
            rule = growth_rule(self.card_db.get(inst.card_id))
            if rule and rule.basis == "insignia_triggers" and rule.insignia == insignia:
                inst.scaled_mul_mult = round(inst.scaled_mul_mult + successes * rule.step, 8)

    def apply_round_end(
        self, informants: Sequence[OwnedInformant], *, plays_used: int, discards_left: int, lagers_used: int,
    ) -> int:
        """Apply end-of-round growth and return the income credited by the game."""
        grant = 0
        for inst, effect in self._event_effects(informants, "on_round_end"):
            condition = effect.get("condition", {})
            if condition.keys() - {"remaining_discards_gte", "plays_used_eq", "plays_used_gt"}:
                continue
            if discards_left < condition.get("remaining_discards_gte", 0):
                continue
            if plays_used != condition.get("plays_used_eq", plays_used) or plays_used <= condition.get("plays_used_gt", -1):
                continue
            if effect["op"] == "grant_clues":
                grant += int(effect["value"])
            elif effect["op"] == "grant_clues_per_lager_used":
                grant += lagers_used * int(effect["value"])
            else:
                self._grow(inst, effect)
        return grant

    def _matches_card_condition(
        self,
        card: PlayingCard,
        cond: dict[str, Any] | None,
        *,
        all_cards_are_face: bool = False,
        merged_suits: Sequence[Sequence[str]] = (),
    ) -> bool:
        if not cond:
            return True
        if not _CARD_PREDICATES.issuperset(cond):
            return False
        if cond.get("rank_in") and (card.is_chaos or card.rank not in cond["rank_in"]):
            return False
        if cond.get("is_face_card"):
            is_face = (not card.is_chaos) if all_cards_are_face else card.is_face
            if not is_face:
                return False
        if cond.get("is_unenhanced") and not card.is_unenhanced:
            return False
        if cond.get("is_odd_rank") and (card.is_chaos or card.rank not in ODD_RANKS):
            return False
        if cond.get("is_even_rank") and (card.is_chaos or card.rank not in EVEN_RANKS):
            return False
        req_suit = cond.get("suit")
        if req_suit:
            if card.is_chaos:
                return False
            if (not card.is_wild_suit) and (not suits_match(card.suit, req_suit, merged_suits)):
                return False
        req_suits = cond.get("suits")
        if req_suits:
            if card.is_chaos:
                return False
            if (not card.is_wild_suit) and (
                not any(suits_match(card.suit, s, merged_suits) for s in req_suits)
            ):
                return False
        return True

    def _matches_play_condition(
        self,
        cond: dict[str, Any] | None,
        *,
        hand_type: str,
        contained: frozenset[str],
        scoring_count: int,
        played_count: int,
        unscored_count: int,
        plays_left: int,
        discards_left: int,
        consecutive_high_card: int,
        max_same_suit_cards: int = 0,
        distinct_scoring_ranks_count: int = 0,
        all_scoring_ranks_distinct: bool = False,
    ) -> bool:
        if not cond:
            return True
        if not _HAND_PREDICATES.issuperset(cond):
            return False
        if "contains_hand" in cond and cond["contains_hand"] not in contained:
            return False
        if "hand_type" in cond and cond["hand_type"] != hand_type:
            return False
        if "min_same_suit_cards" in cond and max_same_suit_cards < int(cond["min_same_suit_cards"]):
            return False
        if "distinct_scoring_ranks_min" in cond:
            if (not all_scoring_ranks_distinct) or distinct_scoring_ranks_count < int(cond["distinct_scoring_ranks_min"]):
                return False
        if cond.get("all_five_score") and not (played_count == 5 and scoring_count == 5):
            return False
        if "scoring_count_eq" in cond and scoring_count != int(cond["scoring_count_eq"]):
            return False
        if "unscored_count_eq" in cond and unscored_count != int(cond["unscored_count_eq"]):
            return False
        if cond.get("is_last_play") and plays_left != 1:
            return False
        if "remaining_discards_gte" in cond and discards_left < int(cond["remaining_discards_gte"]):
            return False
        if "consecutive_hand" in cond:
            if hand_type != cond["consecutive_hand"] or consecutive_high_card < 1:
                return False
        return True

    def score_play(
        self,
        played: list[PlayingCard],
        *,
        held: list[PlayingCard] | None = None,
        hand_levels: dict[str, int] | None = None,
        informants: list[OwnedInformant] | None = None,
        plays_left: int = 4,
        discards_left: int = 4,
        consecutive_high_card: int = 0,
        deck_chaos_count: int = 0,
        deck_insignia_types: int = 0,
        deck_insignia_count: int | None = None,
        deck_shortfall: int | None = None,
        mutate_informants: bool = False,
        expected_value_mode: bool = True,
        chance_rng: Random | None = None,
    ) -> ScoreBreakdown:
        """Compute exact top-to-bottom score for playing `played` cards.

        When `mutate_informants=False`, runs side-effect-free for planning/lookahead.
        """
        levels = hand_levels or default_hand_levels()
        infs = informants if informants is not None else []
        held_cards = held or []
        mods = self.active_rules(infs)

        merged_suits = mods["merged_suits"]
        hand_type, contained, scoring_indices = self.evaluate_hand(
            played,
            four_card_flush_straight=mods["four_card_flush_straight"],
            all_played_cards_score=mods["all_played_cards_score"],
            shortcut_straight=mods["shortcut_straight"],
            merged_suits=merged_suits,
        )
        played_count = len(played)
        scoring_count = len(scoring_indices)
        unscored_count = played_count - scoring_count

        base_chips, base_mult = self.hand_base_stats(hand_type, levels.get(hand_type, 1))
        chips = float(base_chips)
        mult = float(base_mult)
        clues_gained = 0.0
        scaling_chips_gained = 0.0
        scaling_mult_gained = 0.0
        hand_upgrade_triggered: str | None = None
        discards_gained = 0
        random_insignia_indices: tuple[int, ...] = ()

        # Pre-fetch CardDefs for speed
        inf_defs = [(inst, self.card_db.get(inst.card_id)) for inst in infs]

        # Devouring Crown (吞噬之冠): removes insignia from scoring played cards during scoring
        has_devour = any(
            cdef is not None and any(eff.get("op") == "devour_played_insignias" for eff in cdef.effects)
            for _, cdef in inf_defs
        )
        devoured_indices: tuple[int, ...] = (
            tuple(idx for idx in scoring_indices if played[idx].insignia is not None)
            if has_devour
            else ()
        )
        devoured_set = set(devoured_indices)

        # 1. Score each scoring card in play order (with retriggers like Encore)
        for idx in scoring_indices:
            card = played[idx]
            triggers = 1
            for _, cdef in inf_defs:
                if not cdef:
                    continue
                for eff in cdef.effects:
                    if (
                        eff.get("trigger") == "on_card_scored"
                        and eff.get("op") == "retrigger"
                        and self._matches_card_condition(
                            card,
                            eff.get("condition"),
                            all_cards_are_face=mods["all_cards_are_face"],
                            merged_suits=merged_suits,
                        )
                    ):
                        triggers += int(eff.get("value", 1))

            for _ in range(triggers):
                chips += card.chip_value
                # Card's own insignia (skipped if devoured by Devouring Crown during scoring)
                if idx not in devoured_set and card.insignia and card.insignia in self.insignias_table:
                    ins = self.insignias_table[card.insignia]
                    if ins.get("trigger") == "on_card_scored":
                        op = ins.get("op")
                        if op == "add_chips":
                            chips += float(ins["value"])
                        elif op == "add_mult":
                            mult += float(ins["value"])
                        elif op == "mul_mult":
                            mult *= float(ins["value"])
                        elif op == "chance_bonus":
                            if mutate_informants and chance_rng is not None:
                                # Simulation only. Sample both rewards, counting a successful card trigger once.
                                mult_hit = chance_rng.random() < ins["mult_chance"]
                                clue_hit = chance_rng.random() < ins["clue_chance"]
                                if mult_hit:
                                    mult += float(ins["mult_value"])
                                if clue_hit:
                                    clues_gained += float(ins["clue_value"])
                                if mult_hit or clue_hit:
                                    self.apply_insignia_triggered(infs, card.insignia, 1)
                            elif expected_value_mode:
                                mult += float(ins["mult_chance"]) * float(ins["mult_value"])
                                clues_gained += float(ins["clue_chance"]) * float(ins["clue_value"])

                # On-card-scored Informants (top-to-bottom)
                for _, cdef in inf_defs:
                    if not cdef:
                        continue
                    for eff in cdef.effects:
                        if eff.get("trigger") != "on_card_scored":
                            continue
                        op = eff.get("op")
                        if op == "retrigger":
                            continue
                        if not self._matches_card_condition(
                            card,
                            eff.get("condition"),
                            all_cards_are_face=mods["all_cards_are_face"],
                            merged_suits=merged_suits,
                        ):
                            continue
                        if op == "add_chips":
                            chips += float(eff["value"])
                        elif op == "add_mult":
                            mult += float(eff["value"])
                        elif op == "mul_mult":
                            mult *= float(eff["value"])

        # 2. Held-in-hand card triggers (e.g. Lurk insignia x1.5 Integrity)
        for hcard in held_cards:
            if hcard.insignia == "lurk":
                mult *= 1.5

        # 3. Informant on_hand_played effects + editions strictly TOP TO BOTTOM
        played_hand_level = levels.get(hand_type, 1)
        owned_count = len(infs)
        remaining_devour_count = len(devoured_indices)
        wild_suit_count = sum(1 for c in played if (not c.is_chaos) and c.is_wild_suit)
        if merged_suits:
            suit_groups = suit_equivalence_groups(merged_suits)
            max_same_suit_cards = (
                max(
                    (
                        sum(
                            1
                            for c in played
                            if (not c.is_chaos) and (not c.is_wild_suit) and c.suit in grp
                        )
                        for grp in suit_groups
                    ),
                    default=0,
                )
                + wild_suit_count
            )
        else:
            suit_counts = Counter(
                c.suit
                for c in played
                if (not c.is_chaos) and (not c.is_wild_suit) and c.suit and c.suit != "unknown"
            )
            max_same_suit_cards = max(suit_counts.values(), default=0) + wild_suit_count
        scoring_non_chaos_ranks = [played[idx].rank_value for idx in scoring_indices if not played[idx].is_chaos]
        distinct_scoring_ranks_count = len(set(scoring_non_chaos_ranks))
        all_scoring_ranks_distinct = len(scoring_non_chaos_ranks) == distinct_scoring_ranks_count

        has_unrounded_growth = False
        for inst, cdef in inf_defs:
            cur_scaled_chips = inst.scaled_chips
            cur_scaled_mult = inst.scaled_mult
            cur_scaled_mul = inst.scaled_mul_mult
            cur_counter = inst.counter

            if cdef:
                for eff in cdef.effects:
                    if eff.get("trigger") != "on_hand_played":
                        continue
                    if not self._matches_play_condition(
                        eff.get("condition"),
                        hand_type=hand_type,
                        contained=contained,
                        scoring_count=scoring_count,
                        played_count=played_count,
                        unscored_count=unscored_count,
                        plays_left=plays_left,
                        discards_left=discards_left,
                        consecutive_high_card=consecutive_high_card,
                        max_same_suit_cards=max_same_suit_cards,
                        distinct_scoring_ranks_count=distinct_scoring_ranks_count,
                        all_scoring_ranks_distinct=all_scoring_ranks_distinct,
                    ):
                        continue

                    op = eff.get("op")
                    if op == "add_chips":
                        chips += float(eff["value"])
                    elif op == "add_mult":
                        mult += float(eff["value"])
                    elif op == "mul_mult":
                        mult *= float(eff["value"])
                    elif op == "scale_stat":
                        stat = eff.get("stat")
                        delta = float(eff["value"])
                        if stat == "chips":
                            cur_scaled_chips += delta
                            scaling_chips_gained += delta
                        elif stat == "mult":
                            cur_scaled_mult += delta
                            scaling_mult_gained += delta
                        elif stat == "mul_mult":
                            cur_scaled_mul += delta
                    elif op == "scale_stat_per_unscored_played":
                        if unscored_count > 0:
                            delta = float(eff["value"]) * unscored_count
                            if eff.get("stat") == "mult":
                                cur_scaled_mult += delta
                                scaling_mult_gained += delta
                            elif eff.get("stat") == "chips":
                                cur_scaled_chips += delta
                                scaling_chips_gained += delta
                    elif op == "devour_played_insignias":
                        if remaining_devour_count > 0:
                            cur_scaled_mul += float(eff["value"]) * remaining_devour_count
                            remaining_devour_count = 0
                    elif op == "add_scaled_chips":
                        chips += cur_scaled_chips
                    elif op == "add_scaled_mult":
                        bonus = cur_scaled_mult
                        if eff.get("basis") == "deck_shortfall":
                            rule = growth_rule(cdef)
                            if rule and deck_shortfall is not None:
                                bonus = rule.from_count(deck_shortfall)
                            elif inst.growth_unconfirmed:
                                bonus = 0
                        mult += bonus
                    elif op == "mul_scaled_mult":
                        multiplier = cur_scaled_mul
                        if deck_insignia_count is not None and eff.get("basis") == "deck_insignias":
                            rule = growth_rule(cdef)
                            if rule:
                                multiplier = rule.from_count(deck_insignia_count)
                        elif inst.growth_unconfirmed and eff.get("basis") == "deck_insignias":
                            # The deck can shrink. A previous reading does not bound its current size.
                            multiplier = 1.0
                        has_unrounded_growth |= inst.multiplier_from_round_end
                        mult *= max(1.0, multiplier)
                    elif op == "add_chips_per_played_hand_level":
                        chips += float(eff["value"]) * played_hand_level
                    elif op == "add_chips_per_remaining_discard":
                        chips += float(eff["value"]) * discards_left
                    elif op == "add_mult_per_total_hand_levels":
                        mult += float(eff["value"]) * sum(max(1, levels.get(ht, 1)) for ht in self.hand_table)
                    elif op == "add_mult_per_total_hand_upgrades":
                        mult += float(eff["value"]) * sum(max(0, lvl - 1) for lvl in levels.values())
                    elif op == "add_chips_per_deck_insignia":
                        chips += float(eff["value"]) * deck_chaos_count
                    elif op == "mul_mult_per_deck_insignia_type":
                        if deck_insignia_types > 0:
                            mult *= 1.0 + float(eff["value"]) * deck_insignia_types
                    elif op == "add_chips_per_unscored_played":
                        chips += float(eff["value"]) * unscored_count
                    elif op == "add_mult_per_owned_informant":
                        mult += float(eff["value"]) * owned_count
                    elif op == "grant_clues":
                        clues_gained += float(eff["value"])
                    elif op == "grant_discard_per_insignia_played":
                        cur_counter += sum(c.insignia is not None for c in played)
                        batches, cur_counter = divmod(cur_counter, int(eff["every"]))
                        discards_gained += batches * int(eff["value"])
                    elif op == "add_random_insignia_to_scoring":
                        random_insignia_indices = tuple(i for i in scoring_indices if played[i].insignia is None)
                    elif op == "chance_upgrade_hand":
                        if mutate_informants and chance_rng is not None and chance_rng.random() < eff["chance"]:
                            hand_upgrade_triggered = hand_type
                    elif op == "periodic_upgrade_hand":
                        cur_counter += 1
                        every = int(eff.get("every", 4))
                        if cur_counter >= every:
                            cur_counter = 0
                            hand_upgrade_triggered = eff.get("hand_type")

            # Informant's own Edition resolves at this slot position!
            if inst.edition and inst.edition in self.editions_table:
                ed = self.editions_table[inst.edition]
                eop = ed.get("op")
                if eop == "add_chips":
                    chips += float(ed["value"])
                elif eop == "add_mult":
                    mult += float(ed["value"])
                elif eop == "mul_mult":
                    mult *= float(ed["value"])

            if mutate_informants:
                inst.scaled_chips = cur_scaled_chips
                inst.scaled_mult = cur_scaled_mult
                inst.scaled_mul_mult = cur_scaled_mul
                inst.counter = cur_counter

        # Preserve the accumulated factor through truncation. For fixed or displayed
        # factors only the final multiplication can introduce rounding noise.
        product = chips * mult
        total = int(product if has_unrounded_growth else round(product, 8))
        return ScoreBreakdown(
            total_score=total,
            chips=chips,
            mult=mult,
            hand_type=hand_type,
            contained_hands=contained,
            scoring_indices=scoring_indices,
            unscored_count=unscored_count,
            scaling_chips_gained=scaling_chips_gained,
            scaling_mult_gained=scaling_mult_gained,
            clues_gained=clues_gained,
            hand_upgrade_triggered=hand_upgrade_triggered,
            devoured_indices=devoured_indices,
            discards_gained=discards_gained,
            random_insignia_indices=random_insignia_indices,
        )

    def optimal_informant_order(self, informants: list[OwnedInformant]) -> list[int]:
        """Compute optimal top-to-bottom slot permutation: +Chips -> +Mult -> xMult."""
        if len(informants) <= 1:
            return list(range(len(informants)))

        def tier_key(idx: int) -> tuple[int, int, int]:
            inst = informants[idx]
            cdef = self.card_db.get(inst.card_id)
            has_mul = (inst.edition == "delight") or (inst.scaled_mul_mult > 1.0)
            has_add_mult = inst.edition == "cunning"
            has_add_chips = inst.edition == "fear"
            if cdef:
                for eff in cdef.effects:
                    op = eff.get("op", "")
                    if op in ("mul_mult", "mul_scaled_mult", "mul_mult_per_deck_insignia_type"):
                        has_mul = True
                    elif op in (
                        "add_mult",
                        "add_scaled_mult",
                        "add_mult_per_total_hand_levels",
                        "add_mult_per_total_hand_upgrades",
                        "add_mult_per_owned_informant",
                    ):
                        has_add_mult = True
                    elif op in (
                        "add_chips",
                        "add_scaled_chips",
                        "add_chips_per_played_hand_level",
                        "add_chips_per_deck_insignia",
                        "add_chips_per_unscored_played",
                    ):
                        has_add_chips = True

            # Tier 0: +Chips / passive / utility
            # Tier 1: pure +Mult
            # Tier 2: hybrid (+Mult and xMult, e.g. Delight on a +Mult card)
            # Tier 3: pure xMult (Asceticism, Last Stand, Seal Collector, The Benevolent)
            if has_mul and not has_add_mult:
                tier = 3
            elif has_mul and has_add_mult:
                tier = 2
            elif has_add_mult:
                tier = 1
            elif has_add_chips:
                tier = 0
            else:
                tier = 0
            return (tier, 1 if inst.edition == "delight" else 0, idx)

        return sorted(range(len(informants)), key=tier_key)
