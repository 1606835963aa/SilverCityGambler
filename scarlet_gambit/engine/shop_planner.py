"""Archetype-aware, simulator-driven shop planner (valuation, interest, sell/Fated, reorder, safe seals)."""

from __future__ import annotations

import random
from typing import Any

from scarlet_gambit.data_loader import CardDatabase, load_rules
from scarlet_gambit.vision.coordinates import resolve_effective_difficulty_tier
from .deck_tracker import build_initial_deck
from .models import (
    OwnedInformant,
    PlayingCard,
    ShopDecision,
    ShopOffer,
    ShopState,
)
from .scoring import ScoringEngine, suit_equivalence_groups


class ShopPlanner:
    """Evaluates shop actions using real ScoringEngine probes on the player's actual deck."""

    def __init__(
        self,
        scoring: ScoringEngine | None = None,
        card_db: CardDatabase | None = None,
        rules: dict[str, Any] | None = None,
        max_rerolls_per_shop: int = 2,
    ):
        self.card_db = card_db or CardDatabase.load()
        self.rules = rules or load_rules()
        self.scoring = scoring or ScoringEngine(self.card_db, self.rules)
        self.max_rerolls_per_shop = max_rerolls_per_shop

    def _build_probe_hands(
        self,
        deck: list[PlayingCard],
        hand_size: int = 8,
        probe_count: int = 24,
    ) -> list[list[PlayingCard]]:
        """Generate deterministic, deck-faithful sample hands for marginal EV valuation."""
        if not deck:
            return []
        rng = random.Random(1337)
        k = min(hand_size, len(deck))
        return [rng.sample(deck, k) for _ in range(probe_count)]

    def _best_hand_score_on_probe(
        self,
        hand: list[PlayingCard],
        hand_levels: dict[str, int],
        informants: list[OwnedInformant],
        discards_left: int = 2,
        deck_insignia_types: int = 0,
    ) -> float:
        """Evaluate the best playable hand out of a probe hand using fast candidate generation."""
        mods = self.scoring.active_rules(informants)
        needed_fs = 4 if mods["four_card_flush_straight"] else 5
        shortcut_st = bool(mods["shortcut_straight"])
        want_pad = mods["all_played_cards_score"] or any(
            inf.card_id in ("inf_solitary_crown", "inf_discarded_crown", "inf_high_stability")
            for inf in informants
        )
        n = len(hand)
        candidates: list[list[int]] = []

        # Collect candidate plays: flush, straight, pair/trips/two-pair/full-house, high card
        by_rank: dict[int, list[int]] = {}
        for i, c in enumerate(hand):
            if not c.is_chaos:
                by_rank.setdefault(c.rank_value, []).append(i)
        groups = sorted(by_rank.items(), key=lambda kv: (len(kv[1]), kv[0]), reverse=True)

        def pad(core: list[int]) -> list[int]:
            if len(core) >= 5:
                return core[:5]
            cset = set(core)
            extras = [i for i in range(n) if i not in cset]
            extras.sort(key=lambda i: hand[i].chip_value, reverse=want_pad)
            return core + extras[: 5 - len(core)]

        if groups:
            g0 = groups[0][1]
            candidates.append(g0[:4])
            if want_pad:
                candidates.append(pad(g0[:4]))
            if len(groups) >= 2:
                g1 = groups[1][1]
                if len(g0) >= 3 and len(g1) >= 2:
                    candidates.append(g0[:3] + g1[:2])
                if len(g0) >= 2 and len(g1) >= 2:
                    candidates.append(g0[:2] + g1[:2])
                    if want_pad:
                        candidates.append(pad(g0[:2] + g1[:2]))
            hi = max(range(n), key=lambda i: hand[i].rank_value)
            candidates.append([hi])
            if want_pad:
                candidates.append(pad([hi]))

        for suit_group in suit_equivalence_groups(mods["merged_suits"]):
            m = [i for i, c in enumerate(hand) if (not c.is_chaos) and (c.suit in suit_group or c.is_wild_suit)]
            if len(m) >= needed_fs:
                m.sort(key=lambda i: hand[i].chip_value, reverse=True)
                candidates.append(m[:5])

        val_map = {c.rank_value: i for i, c in enumerate(hand) if not c.is_chaos}
        if not shortcut_st:
            for top in range(14, needed_fs - 1, -1):
                run = list(range(top, top - needed_fs, -1))
                if all(r in val_map for r in run):
                    candidates.append([val_map[r] for r in run])
                    break
            low_run = [14] + list(range(2, needed_fs + 1))
            if all(r in val_map for r in low_run):
                candidates.append([val_map[r] for r in low_run])
        else:
            ordered = sorted(val_map.keys(), reverse=True)
            chain: list[int] = []
            for r in ordered:
                if not chain or 1 <= (chain[-1] - r) <= 2:
                    chain.append(r)
                    if len(chain) >= needed_fs:
                        candidates.append([val_map[x] for x in chain[:needed_fs]])
                        break
                else:
                    chain = [r]
            if 14 in val_map:
                low_asc = sorted((set(val_map.keys()) - {14}) | {1})
                lchain = [1]
                for r in low_asc[1:]:
                    if 1 <= (r - lchain[-1]) <= 2:
                        lchain.append(r)
                        if len(lchain) >= needed_fs:
                            candidates.append([val_map[14 if x == 1 else x] for x in lchain[:needed_fs]])
                            break
                    else:
                        break

        best = 0.0
        for idxs in candidates:
            played = [hand[i] for i in idxs]
            iset = set(idxs)
            held = [hand[i] for i in range(n) if i not in iset]
            br = self.scoring.score_play(
                played,
                held=held,
                hand_levels=hand_levels,
                informants=informants,
                plays_left=2,
                discards_left=discards_left,
                deck_insignia_types=deck_insignia_types,
            )
            if br.total_score > best:
                best = float(br.total_score)
        return best

    def _project_informant_for_valuation(
        self,
        inst: OwnedInformant,
        remaining_rounds: int,
        all_informants: list[OwnedInformant],
        *,
        deck_insignia_types: int = 0,
    ) -> OwnedInformant:
        """Project realistic mid-run scaling stacks for newly offered scaling Informants."""
        proj = inst.clone()
        cdef = self.card_db.get(inst.card_id)
        if not cdef:
            return proj
        horizon = min(max(1, remaining_rounds), 6)
        has_radiation = any(i.card_id == "inf_radiation" for i in all_informants)

        if inst.card_id == "inf_asceticism":
            # +0.3x per round if discards >= 3 (~80% achievable on Diff I-VI, harder on VII-VIII)
            proj.scaled_mul_mult = max(proj.scaled_mul_mult, 1.0 + 0.3 * horizon * 0.75)
        elif inst.card_id == "inf_bijection_crown":
            proj.scaled_mult = max(proj.scaled_mult, 8.0 * horizon * 1.4)
        elif inst.card_id == "inf_complete_set":
            rate = 1.6 if has_radiation else 0.9
            proj.scaled_mult = max(proj.scaled_mult, 4.0 * horizon * rate)
        elif inst.card_id == "inf_solitary_crown":
            if not has_radiation:
                proj.scaled_mult = max(proj.scaled_mult, 4.0 * horizon * 2.2)
        elif inst.card_id == "inf_rhythm_crown":
            proj.scaled_chips = max(proj.scaled_chips, 15.0 * horizon * 0.8)
        elif inst.card_id == "inf_betrayer":
            proj.scaled_chips = max(proj.scaled_chips, 5.0 * horizon * 1.6)
        elif inst.card_id == "inf_bandit":
            proj.scaled_chips = max(proj.scaled_chips, 20.0 * min(horizon, 2))
        elif inst.card_id == "inf_wax_collector":
            proj.scaled_mul_mult = max(proj.scaled_mul_mult, 1.0 + 0.1 * min(horizon, 4))
        elif inst.card_id == "inf_the_benevolent":
            proj.scaled_mul_mult = max(proj.scaled_mul_mult, 1.0 + 0.2 * min(horizon, 3))
        elif inst.card_id == "inf_devouring_crown":
            has_unicorn = any(i.card_id == "inf_unicorn_crown" for i in all_informants)
            rate = 0.85 if has_unicorn else (0.45 if deck_insignia_types > 0 else 0.15)
            proj.scaled_mul_mult = max(proj.scaled_mul_mult, 1.0 + 0.1 * horizon * rate)
        elif inst.card_id == "inf_double_dealer":
            proj.scaled_mul_mult = max(proj.scaled_mul_mult, 1.0 + 0.1 * horizon * 0.5)
        else:
            # Generic scaling projection for auto-parsed dynamic cards (no hardcoded card_id needed)
            for eff in cdef.effects:
                op = eff.get("op")
                if op == "mul_scaled_mult":
                    init_mul = float(eff.get("initial_mul_mult", 1.0))
                    rate = float(eff.get("projected_mul_rate", 0.0))
                    proj.scaled_mul_mult = max(proj.scaled_mul_mult, init_mul + rate * horizon)
                elif op == "add_scaled_mult":
                    init_m = float(eff.get("initial_mult", 0.0))
                    rate = float(eff.get("projected_mult_rate", 0.0))
                    proj.scaled_mult = max(proj.scaled_mult, init_m + rate * horizon)
                elif op == "add_scaled_chips":
                    init_c = float(eff.get("initial_chips", 0.0))
                    rate = float(eff.get("projected_chips_rate", 0.0))
                    proj.scaled_chips = max(proj.scaled_chips, init_c + rate * horizon)
        return proj

    def evaluate_build_power(
        self,
        probes: list[list[PlayingCard]],
        hand_levels: dict[str, int],
        informants: list[OwnedInformant],
        remaining_rounds: int,
        plays_per_round: int,
        discards_per_round: int,
        project_scaling: bool = False,
        deck_insignia_types: int = 0,
    ) -> float:
        """Estimate expected average round score of a build (in optimal Informant order)."""
        if not probes:
            return 0.0
        eval_infs = (
            [
                self._project_informant_for_valuation(
                    i, remaining_rounds, informants, deck_insignia_types=deck_insignia_types
                )
                for i in informants
            ]
            if project_scaling
            else [i.clone() for i in informants]
        )
        order = self.scoring.optimal_informant_order(eval_infs)
        ordered = [eval_infs[i] for i in order]

        # Account for Last Stand x3 on the final play
        has_last_stand = any(i.card_id == "inf_last_stand" for i in ordered)
        disc_for_probe = min(2, discards_per_round)
        scores = [
            self._best_hand_score_on_probe(
                h,
                hand_levels,
                ordered,
                discards_left=disc_for_probe,
                deck_insignia_types=deck_insignia_types,
            )
            for h in probes
        ]
        avg_hand = sum(scores) / len(scores)
        # With discards & plays, a player typically lands ~plays_per_round * 0.88 strong hands
        effective_plays = max(1.0, plays_per_round * 0.88)
        if has_last_stand:
            # Final play triples!
            round_score = avg_hand * (effective_plays - 1.0 + 3.0)
        else:
            round_score = avg_hand * effective_plays

        # Add passive economy/utility value for pure economy/upgrade/discard Informants
        owned_set = {i.card_id for i in ordered}
        for inst in ordered:
            if inst.card_id == "inf_favor_crown":
                round_score += 180.0 * min(remaining_rounds, 5)
            elif inst.card_id == "inf_professional_quaffer":
                round_score += 60.0 * min(remaining_rounds, 5)
            elif inst.card_id == "inf_commoners_chronicle":
                round_score += 50.0 * min(remaining_rounds, 4)
            elif inst.card_id == "inf_unicorn_crown":
                round_score += 75.0 * min(remaining_rounds, 4)
            elif inst.card_id == "inf_the_deal":
                round_score += 140.0
            elif inst.card_id == "inf_picky":
                if owned_set & {"inf_asceticism", "inf_cornered_crown"} or discards_per_round <= 3:
                    round_score += 110.0 * min(remaining_rounds, 4)
                else:
                    round_score += 45.0 * min(remaining_rounds, 3)
            elif inst.card_id == "inf_double_dealer":
                round_score += 40.0 * min(remaining_rounds, 4)
            else:
                # Generic utility valuation for passive/deck-shaping dynamic cards (e.g. hand_size +1, chaos summon)
                cdef = self.card_db.get(inst.card_id)
                if cdef:
                    for eff in cdef.effects:
                        if eff.get("trigger") == "passive_rule" and eff.get("rule") == "hand_size_delta":
                            delta = int(eff.get("value", 0))
                            if delta > 0:
                                round_score += 110.0 * delta * min(remaining_rounds, 4)
                        elif eff.get("op") == "add_chaos_to_deck":
                            round_score += 65.0 * min(remaining_rounds, 4)
        return round_score

    def _effective_interest_floor(self, state: ShopState, safety_ratio: float) -> int:
        """Compute clue reserve to protect the 5-clue interest step (up to 25)."""
        if state.opponent.no_interest_bonus:
            return 0
        # Final round (no future rounds to collect interest) -> spend everything!
        if state.round_completed >= state.total_rounds - 1:
            return 0
        if safety_ratio < 1.15:
            return 0
        cur_bucket = min(25, (state.clues // 5) * 5)
        if safety_ratio >= 1.50:
            return cur_bucket
        # Moderate safety: protect at most 15 clues
        return min(cur_bucket, 15)

    def choose_action(self, state: ShopState, *, allow_reorder: bool = True) -> ShopDecision:
        """Choose the single highest-priority next shop action (reorder / buy / sell / reroll / next_round)."""
        # 1. Auto-reorder owned Informants first (free score boost!)
        if allow_reorder and len(state.informants) >= 2:
            opt_order = self.scoring.optimal_informant_order(state.informants)
            if opt_order != list(range(len(state.informants))):
                return ShopDecision(
                    action="reorder",
                    new_order=tuple(opt_order),
                    reason=f"optimize Informant order (+Chips -> +Mult -> xMult): {opt_order}",
                )

        # 2. Safe zero-target economy Wax Seal: Data Leak (溢流)
        # Exact breakeven: spending price (4) leaves (clues - 4), doubling adds min(20, clues - 4).
        # Net clue profit = min(20, clues - price) - price > 0 iff clues > 2 * price (e.g. >= 9 for price 4).
        for offer in state.offers:
            if offer.sold_out or offer.card_id != "seal_data_leak":
                continue
            if state.clues >= offer.price and state.clues > offer.price * 2:
                net_gain = min(20, state.clues - offer.price) - offer.price
                if net_gain > 0:
                    return ShopDecision(
                        action="buy",
                        slot_index=offer.slot_index,
                        reason=f"safe Data Leak profit (+{net_gain} net clues)",
                    )

        deck = state.deck_cards or build_initial_deck(state.opponent)
        deck_insignia_types = len({c.insignia for c in deck if c.insignia is not None})
        mods = self.scoring.active_rules(state.informants)
        hand_size = max(5, state.opponent.hand_size + mods["hand_size_delta"])
        eff_tier = resolve_effective_difficulty_tier(state.opponent.id, state.difficulty, self.rules)
        discards_cap = max(
            1,
            state.opponent.discards_per_round
            + self.rules["difficulties"].get(eff_tier, {}).get("discard_delta", 0)
            + mods["discards_delta"],
        )
        remaining_rounds = max(1, state.total_rounds - state.round_completed)
        probes = self._build_probe_hands(deck, hand_size=hand_size, probe_count=22)

        base_power_actual = self.evaluate_build_power(
            probes,
            state.hand_levels,
            state.informants,
            remaining_rounds=remaining_rounds,
            plays_per_round=state.opponent.plays_per_round,
            discards_per_round=discards_cap,
            project_scaling=False,
            deck_insignia_types=deck_insignia_types,
        )
        base_power_proj = self.evaluate_build_power(
            probes,
            state.hand_levels,
            state.informants,
            remaining_rounds=remaining_rounds,
            plays_per_round=state.opponent.plays_per_round,
            discards_per_round=discards_cap,
            project_scaling=True,
            deck_insignia_types=deck_insignia_types,
        )
        safety_ratio = base_power_actual / max(1.0, float(state.next_round_target))
        interest_floor = self._effective_interest_floor(state, safety_ratio)
        ecstatic_owned = sum(1 for i in state.informants if i.edition == "ecstatic")
        effective_slots = max(state.opponent.informant_slots + ecstatic_owned, state.max_informant_slots or 0)
        slots_full = len(state.informants) >= effective_slots

        # Evaluate weakest sellable Informant if slots are full
        # (Neither Fated nor Ecstatic can free a slot: Fated is unsellable, Ecstatic also removes its +1 slot!)
        weakest_idx = -1
        weakest_loss = float("inf")
        weakest_refund = 0
        if slots_full:
            for idx, inst in enumerate(state.informants):
                if inst.fated or inst.edition == "ecstatic":
                    continue
                without = [x for i, x in enumerate(state.informants) if i != idx]
                p_without = self.evaluate_build_power(
                    probes,
                    state.hand_levels,
                    without,
                    remaining_rounds=remaining_rounds,
                    plays_per_round=state.opponent.plays_per_round,
                    discards_per_round=discards_cap,
                    project_scaling=True,
                    deck_insignia_types=deck_insignia_types,
                )
                loss = base_power_proj - p_without
                if loss < weakest_loss:
                    weakest_loss = loss
                    weakest_idx = idx
                    weakest_refund = inst.sell_value

        # 3. Evaluate all active Informant & Lager offers by exact marginal EV / price
        best_buy: tuple[float, ShopOffer, str, bool] | None = None  # (score, offer, reason, need_sell)

        for offer in state.offers:
            if offer.sold_out or offer.card_id is None:
                continue
            cdef = self.card_db.get(offer.card_id)
            if not cdef:
                continue

            if offer.category == "lager" and cdef.upgrade_hand_type:
                if offer.price > state.clues:
                    continue
                new_levels = dict(state.hand_levels)
                ht = cdef.upgrade_hand_type
                new_levels[ht] = new_levels.get(ht, 1) + 1
                new_power = self.evaluate_build_power(
                    probes,
                    new_levels,
                    state.informants,
                    remaining_rounds=remaining_rounds,
                    plays_per_round=state.opponent.plays_per_round,
                    discards_per_round=discards_cap,
                    project_scaling=True,
                    deck_insignia_types=deck_insignia_types,
                )
                gain = new_power - base_power_proj
                rel_gain = gain / max(200.0, base_power_proj)
                value_per_clue = gain / max(1, offer.price)

                # Respect interest floor unless strong relative boost or low safety
                if state.clues - offer.price < interest_floor and rel_gain < 0.14 and safety_ratio >= 1.20:
                    continue
                # Minimum worthwhile gain threshold (don't waste 3 clues on Straight Flush Lv2 in a Two Pair build)
                if rel_gain < 0.035 and gain < 120.0:
                    continue
                score = value_per_clue * (1.2 if rel_gain >= 0.12 else 1.0)
                if best_buy is None or score > best_buy[0]:
                    best_buy = (score, offer, f"lager {ht} (+{gain:.0f} power, +{rel_gain:.0%})", False)

            elif offer.category == "informant":
                # Avoid duplicate passive rule Informants (e.g. two Radiations / Ensembles / Leaps)
                if offer.card_id in ("inf_radiation", "inf_clemency", "inf_ensemble", "inf_leap") and any(
                    i.card_id == offer.card_id for i in state.informants
                ):
                    continue

                cand_inst = OwnedInformant(
                    card_id=offer.card_id,
                    edition=offer.edition,
                    fated=offer.fated,
                    buy_price=offer.price,
                )
                offer_is_ecstatic = offer.edition == "ecstatic"

                if (not slots_full) or offer_is_ecstatic:
                    if offer.price > state.clues:
                        continue
                    new_infs = state.informants + [cand_inst]
                    new_power = self.evaluate_build_power(
                        probes,
                        state.hand_levels,
                        new_infs,
                        remaining_rounds=remaining_rounds,
                        plays_per_round=state.opponent.plays_per_round,
                        discards_per_round=discards_cap,
                        project_scaling=True,
                        deck_insignia_types=deck_insignia_types,
                    )
                    gain = new_power - base_power_proj
                    rel_gain = gain / max(200.0, base_power_proj)
                    value_per_clue = gain / max(1, offer.price)

                    # Fated guard on Diff VI+: demand higher quality before permanently locking a slot!
                    # Ecstatic (+1 slot) pays for its own slot, so it does NOT lock regular slot capacity.
                    if offer_is_ecstatic:
                        min_rel = 0.08
                    else:
                        min_rel = 0.22 if offer.fated else (0.06 if len(state.informants) < 3 else 0.10)
                        if offer.fated and cdef.rarity == "common" and offer.edition != "delight" and rel_gain < 0.35:
                            continue
                    if rel_gain < min_rel and gain < 180.0:
                        continue
                    # Protect interest line unless high-impact upgrade or safety is tight
                    is_t0 = (
                        rel_gain >= 0.28
                        or offer.edition == "delight"
                        or (offer_is_ecstatic and rel_gain >= 0.15)
                        or offer.card_id in (
                            "inf_asceticism",
                            "inf_last_stand",
                            "inf_complete_set",
                            "inf_bijection_crown",
                            "inf_radiation",
                        )
                    )
                    if state.clues - offer.price < interest_floor and not is_t0 and safety_ratio >= 1.25:
                        continue

                    score = value_per_clue * (1.35 if is_t0 else 1.0)
                    if best_buy is None or score > best_buy[0]:
                        best_buy = (
                            score,
                            offer,
                            f"informant {offer.card_id} (+{gain:.0f} power, +{rel_gain:.0%})",
                            False,
                        )
                else:
                    # Full slots -> evaluate replacing weakest sellable Informant
                    if weakest_idx < 0:
                        continue
                    if offer.price > state.clues + weakest_refund:
                        continue
                    swapped = [x for i, x in enumerate(state.informants) if i != weakest_idx] + [cand_inst]
                    new_power = self.evaluate_build_power(
                        probes,
                        state.hand_levels,
                        swapped,
                        remaining_rounds=remaining_rounds,
                        plays_per_round=state.opponent.plays_per_round,
                        discards_per_round=discards_cap,
                        project_scaling=True,
                        deck_insignia_types=deck_insignia_types,
                    )
                    net_gain = new_power - base_power_proj
                    rel_gain = net_gain / max(250.0, base_power_proj)
                    min_swap_rel = 0.30 if offer.fated else 0.18
                    if rel_gain < min_swap_rel:
                        continue
                    net_cost = max(1, offer.price - weakest_refund)
                    if state.clues - net_cost < interest_floor and rel_gain < 0.30 and safety_ratio >= 1.25:
                        continue
                    score = (net_gain / net_cost) * 0.95
                    if best_buy is None or score > best_buy[0]:
                        best_buy = (
                            score,
                            offer,
                            f"swap slot[{weakest_idx}] -> {offer.card_id} (+{net_gain:.0f} net power, +{rel_gain:.0%})",
                            True,
                        )

        if best_buy is not None:
            _, chosen_offer, reason, need_sell = best_buy
            if need_sell:
                return ShopDecision(
                    action="sell",
                    informant_index=weakest_idx,
                    reason=f"make room for {reason}",
                )
            return ShopDecision(
                action="buy",
                slot_index=chosen_offer.slot_index,
                reason=f"buy {reason}",
            )

        # 4. Tactical Reroll when underpowered OR overflowing well above interest cap
        can_reroll = (
            state.rerolls_used < self.max_rerolls_per_shop
            and state.clues >= state.reroll_cost + 5
        )
        if can_reroll:
            desperate = safety_ratio < 1.15 and state.clues >= state.reroll_cost + 4
            overflow_rich = (
                (state.opponent.no_interest_bonus and state.clues >= state.reroll_cost + 8)
                or (state.clues - state.reroll_cost >= 25 and state.round_completed < state.total_rounds - 1)
            )
            final_push = state.round_completed == state.total_rounds - 1 and safety_ratio < 1.50
            if desperate or overflow_rich or final_push:
                return ShopDecision(
                    action="reroll",
                    reason=f"tactical reroll (safety={safety_ratio:.2f}, clues={state.clues}, cost={state.reroll_cost})",
                )

        return ShopDecision(
            action="next_round",
            reason=f"proceed (safety={safety_ratio:.2f}, clues={state.clues}, floor={interest_floor})",
        )
