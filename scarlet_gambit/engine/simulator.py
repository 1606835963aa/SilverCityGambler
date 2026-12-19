"""Fast headless Scarlet Gambit simulator for offline batch win-rate benchmarking."""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from typing import Any

from scarlet_gambit.data_loader import CardDatabase, load_rules
from scarlet_gambit.vision.coordinates import resolve_effective_difficulty_tier
from .deck_tracker import DeckTracker
from .models import (
    OpponentConfig,
    OwnedInformant,
    PlayingCard,
    RoundState,
    ShopOffer,
    ShopState,
    automated_offers,
)
from .play_planner import PlayPlanner
from .scoring import ScoringEngine, default_hand_levels
from .shop_planner import ShopPlanner


@dataclass
class RunResult:
    won: bool
    rounds_cleared: int
    total_rounds: int
    highest_hand_score: int
    final_clues: int
    final_informants: list[str]
    hand_levels: dict[str, int]


@dataclass
class SimulationReport:
    difficulty: str
    opponent_id: str
    games: int
    wins: int
    win_rate: float
    avg_rounds_cleared: float
    avg_highest_hand: float
    avg_final_clues: float
    sample_runs: list[RunResult] = field(default_factory=list)


class HeadlessSimulator:
    """Runs complete Scarlet Gambit games offline with zero UI dependencies."""

    def __init__(
        self,
        card_db: CardDatabase | None = None,
        rules: dict[str, Any] | None = None,
        mc_samples: int = 60,
        allow_manual_seals: bool = False,
    ):
        self.card_db = card_db or CardDatabase.load()
        self.rules = rules or load_rules()
        self.allow_manual_seals = bool(allow_manual_seals)
        self.scoring = ScoringEngine(self.card_db, self.rules)
        self.play_planner = PlayPlanner(self.scoring, mc_samples=mc_samples)
        self.shop_planner = ShopPlanner(self.scoring, self.card_db, self.rules)

        self._informant_pool = self.card_db.by_category("informant")
        self._lager_pool = self.card_db.by_category("lager")
        self._seal_pool = self.card_db.by_category("seal")
        self._rarity_weights = {
            "common": 65,
            "uncommon": 25,
            "rare": 8,
            "epic": 3,
            "supreme": 2,
            "legendary": 1,
            "none": 10,
        }

    def _roll_shop_offers(
        self,
        rng: random.Random,
        owned_ids: set[str],
        fated_chance: float,
    ) -> list[ShopOffer]:
        offers: list[ShopOffer] = []
        used_ids: set[str] = set()
        # Typical 4-slot shop distribution: ~2 informants, ~1 lager, ~1 seal (with natural variance)
        slot_cats = ["informant", "informant", "lager", "seal"]
        if rng.random() < 0.25:
            slot_cats[3] = "informant"
        if rng.random() < 0.25:
            slot_cats[1] = "lager"

        for slot_idx, cat in enumerate(slot_cats):
            if cat == "informant":
                pool = [c for c in self._informant_pool if c.id not in used_ids and c.id not in owned_ids]
                if not pool:
                    pool = list(self._informant_pool)
                weights = [self._rarity_weights.get(c.rarity, 10) for c in pool]
                card = rng.choices(pool, weights=weights, k=1)[0]
                used_ids.add(card.id)
                # Random edition roll (~18% chance)
                edition = None
                price = card.base_price or 5
                r = rng.random()
                if r < 0.07:
                    edition = "fear"
                    price += 2
                elif r < 0.14:
                    edition = "cunning"
                    price += 3
                elif r < 0.18:
                    edition = "delight"
                    price += 5
                fated = rng.random() < fated_chance
                offers.append(
                    ShopOffer(
                        slot_index=slot_idx,
                        card_id=card.id,
                        category="informant",
                        price=price,
                        edition=edition,
                        fated=fated,
                        raw_name=card.display_name("en"),
                    )
                )
            elif cat == "lager":
                pool = [c for c in self._lager_pool if c.id not in used_ids]
                card = rng.choice(pool or self._lager_pool)
                used_ids.add(card.id)
                offers.append(
                    ShopOffer(
                        slot_index=slot_idx,
                        card_id=card.id,
                        category="lager",
                        price=card.base_price or 3,
                        raw_name=card.display_name("en"),
                    )
                )
            else:
                pool = [c for c in self._seal_pool if c.id not in used_ids]
                card = rng.choice(pool or self._seal_pool)
                used_ids.add(card.id)
                offers.append(
                    ShopOffer(
                        slot_index=slot_idx,
                        card_id=card.id,
                        category="seal",
                        price=card.base_price or 3,
                        raw_name=card.display_name("en"),
                    )
                )
        return offers

    @staticmethod
    def _find_deck_index(full_deck: list[PlayingCard], card: PlayingCard) -> int | None:
        if card.uid != 0:
            for pos, dc in enumerate(full_deck):
                if dc.uid == card.uid:
                    return pos
            return None
        for pos, dc in enumerate(full_deck):
            if dc == card:
                return pos
        return None

    def simulate_run(
        self,
        difficulty: str = "II",
        opponent_id: str = "red_rose",
        seed: int = 1,
        *,
        allow_manual_seals: bool | None = None,
    ) -> RunResult:
        rng = random.Random(seed)
        use_manual_seals = self.allow_manual_seals if allow_manual_seals is None else bool(allow_manual_seals)
        opp = OpponentConfig.from_rules(self.rules, opponent_id)
        eff_tier = resolve_effective_difficulty_tier(opponent_id, difficulty, self.rules)
        diff = self.rules["difficulties"][eff_tier]
        econ = self.rules["economy"]

        total_rounds = int(diff["regular_rounds"])
        thresholds: list[int] = list(diff["thresholds"])
        fated_chance = float(diff.get("fated_chance", 0.0))
        victory_clue_delta = int(diff.get("victory_clue_delta", 0))
        discard_delta = int(diff.get("discard_delta", 0))

        clues = int(econ["base_starting_clues"]) + opp.starting_clues_bonus
        hand_levels = default_hand_levels()
        informants: list[OwnedInformant] = []
        tracker = DeckTracker.for_opponent(opp)

        highest_hand = 0
        rounds_cleared = 0
        lagers_used = 0
        seals_used = 0

        for r_idx in range(total_rounds):
            round_num = r_idx + 1
            target = thresholds[r_idx] if r_idx < len(thresholds) else int(thresholds[-1] * 1.35)
            mods = self.scoring.active_rules(informants)
            hand_size = max(5, opp.hand_size + mods["hand_size_delta"])
            plays_left = opp.plays_per_round
            discards_left = max(1, opp.discards_per_round + discard_delta + mods["discards_delta"])

            self.scoring.reset_round_counters(informants)
            tracker.start_round(rng)
            hand = tracker.draw(hand_size)
            score_cur = 0
            consec_hc = 0
            plays_used = 0

            while plays_left > 0 and score_cur < target and hand:
                rstate = RoundState(
                    hand=list(hand),
                    deck_remaining=list(tracker.remaining),
                    hand_levels=hand_levels,
                    informants=informants,
                    score_current=score_cur,
                    score_target=target,
                    plays_left=plays_left,
                    discards_left=discards_left,
                    round_num=round_num,
                    total_rounds=total_rounds,
                    clues=clues,
                    opponent=opp,
                    difficulty=difficulty,
                    consecutive_high_card=consec_hc,
                    lagers_used=lagers_used,
                    seals_used=seals_used,
                    deck_chaos_count=tracker.chaos_count,
                    deck_insignia_types=tracker.insignia_type_count,
                )
                decision = self.play_planner.choose_action(rstate, rng=rng)
                idxs = sorted(decision.indices)

                if decision.action == "discard" and discards_left > 0 and idxs:
                    discarded = [hand[i] for i in idxs]
                    # Apply on_discard Informants (Betrayer, Commoner's Chronicle)
                    face_disc = sum(
                        1 for c in discarded if (not c.is_chaos) and (mods["all_cards_are_face"] or c.is_face)
                    )
                    ins_disc = sum(1 for c in discarded if c.insignia is not None)
                    for inf in informants:
                        if inf.card_id == "inf_betrayer" and face_disc:
                            inf.scaled_chips += 5.0 * face_disc
                        elif inf.card_id == "inf_commoners_chronicle" and ins_disc >= 2:
                            clues += 5
                    for i in reversed(idxs):
                        hand.pop(i)
                    discards_left -= 1
                    hand.extend(tracker.draw(hand_size - len(hand)))
                    continue

                # Play action
                if not idxs:
                    idxs = [0]
                played = [hand[i] for i in idxs]
                pset = set(idxs)
                held = [hand[i] for i in range(len(hand)) if i not in pset]
                br = self.scoring.score_play(
                    played,
                    held=held,
                    hand_levels=hand_levels,
                    informants=informants,
                    plays_left=plays_left,
                    discards_left=discards_left,
                    consecutive_high_card=consec_hc,
                    deck_chaos_count=tracker.chaos_count,
                    deck_insignia_types=tracker.insignia_type_count,
                    mutate_informants=True,
                    expected_value_mode=True,
                )
                discards_left += br.discards_gained
                score_cur += br.total_score
                if br.total_score > highest_hand:
                    highest_hand = br.total_score
                if br.clues_gained > 0:
                    clues += int(round(br.clues_gained))
                if br.hand_upgrade_triggered:
                    hand_levels[br.hand_upgrade_triggered] = hand_levels.get(br.hand_upgrade_triggered, 1) + 1
                devoured_set = set(br.devoured_indices)
                if devoured_set:
                    for idx in br.devoured_indices:
                        pos = self._find_deck_index(tracker.full_deck, played[idx])
                        if pos is not None and tracker.full_deck[pos].insignia is not None:
                            tracker.full_deck[pos] = replace(tracker.full_deck[pos], insignia=None)
                # Only sample actual plays. Planning must not modify the deck or
                # advance the random stream for unchosen combinations.
                for idx in br.random_insignia_indices:
                    card = played[idx]
                    mark = rng.choice(tuple(self.scoring.insignias_table))
                    pos = self._find_deck_index(tracker.full_deck, card)
                    if pos is not None:
                        tracker.full_deck[pos] = replace(tracker.full_deck[pos], insignia=mark)
                for idx in br.scoring_indices:
                    if idx in devoured_set:
                        continue
                    card = played[idx]
                    if card.insignia == "sacrifice" and rng.random() < self.scoring.insignias_table["sacrifice"]["destroy_chance"]:
                        pos = self._find_deck_index(tracker.full_deck, card)
                        if pos is not None:
                            tracker.full_deck.pop(pos)
                            for inf in informants:
                                if inf.card_id == "inf_bandit":
                                    inf.scaled_chips += 20
                consec_hc = (consec_hc + 1) if br.hand_type == "high_card" else 0

                for i in reversed(idxs):
                    hand.pop(i)
                plays_left -= 1
                plays_used += 1
                if score_cur < target and plays_left > 0:
                    hand.extend(tracker.draw(hand_size - len(hand)))

            if score_cur < target:
                return RunResult(
                    won=False,
                    rounds_cleared=rounds_cleared,
                    total_rounds=total_rounds,
                    highest_hand_score=highest_hand,
                    final_clues=clues,
                    final_informants=[i.card_id for i in informants],
                    hand_levels=dict(hand_levels),
                )

            rounds_cleared = round_num

            # End-of-round Informant triggers (Asceticism, Double Dealer, Professional Quaffer) & Bind held cards
            for inf in informants:
                if inf.card_id == "inf_asceticism" and discards_left >= 3:
                    inf.scaled_mul_mult += 0.3
                elif inf.card_id == "inf_double_dealer":
                    if plays_used == 1:
                        inf.scaled_mul_mult += 0.1
                    else:
                        clues += 3
                elif inf.card_id == "inf_professional_quaffer" and lagers_used > 0:
                    clues += lagers_used
            for hc in hand:
                if hc.insignia == "bind":
                    clues += 3

            # Victory economy rewards
            vic_reward = max(1, int(econ["base_victory_reward"]) + victory_clue_delta)
            play_bonus = plays_left * int(econ["remaining_play_clue_bonus"])
            disc_bonus = discards_left * opp.remaining_discards_clue_bonus
            interest = 0 if opp.no_interest_bonus else min(int(econ["interest_cap"]), clues // int(econ["interest_step"]))
            clues += vic_reward + play_bonus + disc_bonus + interest

            if round_num >= total_rounds:
                break

            # Shop phase
            next_target = thresholds[round_num] if round_num < len(thresholds) else int(target * 1.35)
            reroll_cost = int(econ["reroll_base_cost"])
            rerolls_used = 0
            offers = self._roll_shop_offers(rng, {i.card_id for i in informants}, fated_chance)

            for _step in range(15):
                sstate = ShopState(
                    offers=offers if use_manual_seals else automated_offers(offers),
                    clues=clues,
                    informants=informants,
                    hand_levels=hand_levels,
                    round_completed=round_num,
                    total_rounds=total_rounds,
                    next_round_target=next_target,
                    reroll_cost=reroll_cost,
                    rerolls_used=rerolls_used,
                    opponent=opp,
                    difficulty=difficulty,
                    deck_cards=tracker.full_deck,
                    lagers_used=lagers_used,
                    seals_used=seals_used,
                    fated_chance=fated_chance,
                )
                sdec = self.shop_planner.choose_action(sstate)
                if sdec.action == "next_round":
                    break
                if sdec.action == "reorder":
                    informants = [informants[i] for i in sdec.new_order]
                    continue
                if sdec.action == "sell" and 0 <= sdec.informant_index < len(informants):
                    sold = informants.pop(sdec.informant_index)
                    clues += sold.sell_value
                    continue
                if sdec.action == "reroll" and clues >= reroll_cost:
                    clues -= reroll_cost
                    reroll_cost += int(econ["reroll_increment"])
                    rerolls_used += 1
                    offers = self._roll_shop_offers(rng, {i.card_id for i in informants}, fated_chance)
                    continue
                if sdec.action == "buy" and 0 <= sdec.slot_index < len(offers):
                    off = offers[sdec.slot_index]
                    if off.sold_out or ((not use_manual_seals) and off.category == "seal" and off.card_id != "seal_data_leak") or clues < off.price:
                        break
                    clues -= off.price
                    offers[sdec.slot_index] = ShopOffer(
                        slot_index=off.slot_index,
                        card_id=off.card_id,
                        category=off.category,
                        price=off.price,
                        edition=off.edition,
                        fated=off.fated,
                        raw_name=off.raw_name,
                        sold_out=True,
                    )
                    if off.category == "lager" and off.card_id:
                        cdef = self.card_db.get(off.card_id)
                        if cdef and cdef.upgrade_hand_type:
                            ht = cdef.upgrade_hand_type
                            hand_levels[ht] = hand_levels.get(ht, 1) + 1
                            lagers_used += 1
                    elif off.category == "informant" and off.card_id:
                        ecstatic_cnt = sum(1 for i in informants if i.edition == "ecstatic")
                        cap = opp.informant_slots + ecstatic_cnt + (1 if off.edition == "ecstatic" else 0)
                        if len(informants) < cap:
                            informants.append(
                                OwnedInformant(
                                    card_id=off.card_id,
                                    edition=off.edition,
                                    fated=off.fated,
                                    buy_price=off.price,
                                )
                            )
                    elif off.category == "seal" and off.card_id == "seal_data_leak":
                        clues += min(20, clues)
                        seals_used += 1
                        for inf in informants:
                            if inf.card_id == "inf_wax_collector":
                                inf.scaled_mul_mult += 0.1

        return RunResult(
            won=True,
            rounds_cleared=rounds_cleared,
            total_rounds=total_rounds,
            highest_hand_score=highest_hand,
            final_clues=clues,
            final_informants=[i.card_id for i in informants],
            hand_levels=dict(hand_levels),
        )

    def benchmark(
        self,
        difficulty: str = "II",
        opponent_id: str = "red_rose",
        games: int = 40,
        base_seed: int = 1000,
    ) -> SimulationReport:
        runs = [
            self.simulate_run(difficulty=difficulty, opponent_id=opponent_id, seed=base_seed + i)
            for i in range(games)
        ]
        wins = sum(1 for r in runs if r.won)
        return SimulationReport(
            difficulty=difficulty,
            opponent_id=opponent_id,
            games=games,
            wins=wins,
            win_rate=wins / max(1, games),
            avg_rounds_cleared=sum(r.rounds_cleared for r in runs) / max(1, games),
            avg_highest_hand=sum(r.highest_hand_score for r in runs) / max(1, games),
            avg_final_clues=sum(r.final_clues for r in runs) / max(1, games),
            sample_runs=runs[:3],
        )
