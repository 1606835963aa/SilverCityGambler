"""Seam 1: High-level pure strategy engine & headless simulator behavioral tests."""

from __future__ import annotations

import random
import unittest

from scarlet_gambit.data_loader import CardDatabase, load_rules
from scarlet_gambit.engine.deck_tracker import DeckTracker, build_initial_deck
from scarlet_gambit.engine.models import (
    OpponentConfig,
    OwnedInformant,
    PlayingCard,
    RoundState,
    ShopOffer,
    ShopState,
)
from scarlet_gambit.engine.play_planner import PlayPlanner
from scarlet_gambit.engine.scoring import ScoringEngine, default_hand_levels
from scarlet_gambit.engine.shop_planner import ShopPlanner
from scarlet_gambit.engine.simulator import HeadlessSimulator


class TestEngineSeam(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.db = CardDatabase.load()
        cls.rules = load_rules()
        cls.scoring = ScoringEngine(cls.db, cls.rules)
        cls.play_planner = PlayPlanner(cls.scoring, mc_samples=60)
        cls.shop_planner = ShopPlanner(cls.scoring, cls.db, cls.rules)

    def test_top_to_bottom_scoring_order_and_delight_edition(self) -> None:
        """Placing +Mult above xMult (Delight) yields strictly higher score."""
        played = [
            PlayingCard("K", "moon"),
            PlayingCard("K", "rose"),
            PlayingCard("9", "moon"),
            PlayingCard("9", "rose"),
        ]
        add_mult_inf = OwnedInformant("inf_mirror_crown")  # +10 mult on Two Pair
        delight_inf = OwnedInformant("inf_synergy_crown", edition="delight")  # +60 chips, x1.5 mult

        # Suboptimal: Delight above +Mult
        bad = self.scoring.score_play(played, informants=[delight_inf, add_mult_inf])
        # Optimal: +Mult above Delight
        good = self.scoring.score_play(played, informants=[add_mult_inf, delight_inf])
        self.assertGreater(good.total_score, bad.total_score)

        # ShopPlanner must emit reorder action putting Delight at the bottom
        sstate = ShopState(
            offers=[],
            clues=10,
            informants=[delight_inf, add_mult_inf],
            hand_levels=default_hand_levels(),
            round_completed=2,
            total_rounds=8,
            next_round_target=1000,
        )
        dec = self.shop_planner.choose_action(sstate)
        self.assertEqual(dec.action, "reorder")
        self.assertEqual(dec.new_order, (1, 0))

    def test_contains_hand_semantics_never_downgrades_two_pair(self) -> None:
        """Fixes legacy bug: Bijection Crown ('contains One Pair') triggers on Two Pair & Full House."""
        bijection = OwnedInformant("inf_bijection_crown", scaled_mult=10.0)
        hand = [
            PlayingCard("A", "moon"),
            PlayingCard("A", "rose"),
            PlayingCard("K", "feather"),
            PlayingCard("K", "snowflake"),
            PlayingCard("3", "moon"),
            PlayingCard("5", "rose"),
            PlayingCard("7", "feather"),
            PlayingCard("9", "snowflake"),
        ]
        two_pair = hand[:4]
        br = self.scoring.score_play(two_pair, informants=[bijection])
        self.assertEqual(br.hand_type, "two_pair")
        self.assertIn("one_pair", br.contained_hands)
        self.assertEqual(br.scaling_mult_gained, 5.0)
        # Base Two Pair mult=2 + existing 10 + newly scaled 5 = 17
        self.assertEqual(br.mult, 17.0)

        # PlayPlanner picks Two Pair (not downgraded to One Pair!)
        state = RoundState(
            hand=hand,
            deck_remaining=[],
            hand_levels=default_hand_levels(),
            informants=[bijection],
            score_current=0,
            score_target=5000,
            plays_left=4,
            discards_left=0,
        )
        dec = self.play_planner.choose_action(state, rng=random.Random(7))
        self.assertEqual(dec.action, "play")
        self.assertEqual(dec.hand_type, "two_pair")

    def test_rule_modifiers_radiation_and_clemency(self) -> None:
        """Radiation makes all 5 played cards score (enabling Complete Set); Clemency enables 4-card Flush/Straight."""
        played_pair_plus_3 = [
            PlayingCard("A", "moon"),
            PlayingCard("A", "rose"),
            PlayingCard("K", "feather"),
            PlayingCard("Q", "snowflake"),
            PlayingCard("10", "moon"),
        ]
        rad = OwnedInformant("inf_radiation")
        comp = OwnedInformant("inf_complete_set")
        br = self.scoring.score_play(played_pair_plus_3, informants=[rad, comp])
        self.assertEqual(len(br.scoring_indices), 5)
        self.assertEqual(br.unscored_count, 0)
        self.assertEqual(br.scaling_mult_gained, 4.0)

        # Clemency: 4 Moon cards = Flush!
        four_moons = [
            PlayingCard("A", "moon"),
            PlayingCard("9", "moon"),
            PlayingCard("6", "moon"),
            PlayingCard("2", "moon"),
        ]
        br_no = self.scoring.score_play(four_moons, informants=[])
        br_yes = self.scoring.score_play(four_moons, informants=[OwnedInformant("inf_clemency")])
        self.assertEqual(br_no.hand_type, "high_card")
        self.assertEqual(br_yes.hand_type, "flush")

    def test_padding_for_unscored_informants(self) -> None:
        """Solitary Crown / Outcast Crown actively pad 5 cards to gain unscored-card scaling & chips."""
        hand = [
            PlayingCard("A", "moon"),
            PlayingCard("A", "rose"),
            PlayingCard("2", "feather"),
            PlayingCard("3", "snowflake"),
            PlayingCard("4", "moon"),
            PlayingCard("6", "rose"),
            PlayingCard("8", "feather"),
            PlayingCard("10", "snowflake"),
        ]
        state = RoundState(
            hand=hand,
            deck_remaining=[],
            hand_levels=default_hand_levels(),
            informants=[OwnedInformant("inf_solitary_crown"), OwnedInformant("inf_discarded_crown")],
            score_current=0,
            score_target=3000,
            plays_left=4,
            discards_left=0,
        )
        dec = self.play_planner.choose_action(state, rng=random.Random(11))
        self.assertEqual(dec.action, "play")
        self.assertEqual(len(dec.indices), 5)

    def test_monte_carlo_discard_chases_flush_over_weak_pair_and_respects_asceticism(self) -> None:
        """When holding 4 Flushes + weak pair against high target, MC discards off-suit; Asceticism protects 3 discards."""
        hand = [
            PlayingCard("A", "moon"),
            PlayingCard("K", "moon"),
            PlayingCard("9", "moon"),
            PlayingCard("6", "moon"),
            PlayingCard("2", "rose"),
            PlayingCard("2", "feather"),
            PlayingCard("4", "snowflake"),
            PlayingCard("3", "rose"),
        ]
        deck = [c for c in build_initial_deck(OpponentConfig("red_rose")) if (c.rank, c.suit) not in {(h.rank, h.suit) for h in hand}]
        lvls = default_hand_levels()
        lvls["flush"] = 4

        state_chase = RoundState(
            hand=hand,
            deck_remaining=deck,
            hand_levels=lvls,
            informants=[OwnedInformant("inf_bloodline_crown"), OwnedInformant("inf_shared_joy_crown")],
            score_current=0,
            score_target=2500,
            plays_left=2,
            discards_left=3,
        )
        dec = self.play_planner.choose_action(state_chase, rng=random.Random(42))
        self.assertEqual(dec.action, "discard")
        # Must keep all 4 Moon cards (indices 0, 1, 2, 3) and discard off-suit cards!
        for moon_i in (0, 1, 2, 3):
            self.assertNotIn(moon_i, dec.indices)

        # With Asceticism and easy target (one-shot or safe), must NOT drop below 3 discards
        state_asc = RoundState(
            hand=hand,
            deck_remaining=deck,
            hand_levels=default_hand_levels(),
            informants=[OwnedInformant("inf_asceticism", scaled_mul_mult=2.2), OwnedInformant("inf_twin_crown")],
            score_current=0,
            score_target=180,
            plays_left=4,
            discards_left=3,
        )
        dec_asc = self.play_planner.choose_action(state_asc, rng=random.Random(42))
        self.assertEqual(dec_asc.action, "play")

    def test_shop_safe_data_leak_fated_protection_and_opponent_deck_awareness(self) -> None:
        """Data Leak bought only when net profitable (clues >= 9); Fated never sold; Lorin skips face cards."""
        # Data Leak at clues=8 -> breakeven (+0 net), should NOT buy
        dl_offer = ShopOffer(slot_index=0, card_id="seal_data_leak", category="seal", price=4)
        s8 = ShopState(
            offers=[dl_offer], clues=8, informants=[], hand_levels=default_hand_levels(),
            round_completed=1, total_rounds=8, next_round_target=225,
        )
        self.assertNotEqual(self.shop_planner.choose_action(s8).action, "buy")

        # Data Leak at clues=14 -> +6 net profit, MUST buy!
        s14 = ShopState(
            offers=[dl_offer], clues=14, informants=[], hand_levels=default_hand_levels(),
            round_completed=1, total_rounds=8, next_round_target=225,
        )
        dec14 = self.shop_planner.choose_action(s14)
        self.assertEqual(dec14.action, "buy")
        self.assertEqual(dec14.slot_index, 0)

        # Lorin (no face cards): Debut (+6 mult per face card) has 0 marginal EV and must NOT be bought
        lorin = OpponentConfig.from_rules(self.rules, "lorin")
        s_lorin = ShopState(
            offers=[ShopOffer(slot_index=0, card_id="inf_debut", category="informant", price=5)],
            clues=20,
            informants=[],
            hand_levels=default_hand_levels(),
            round_completed=1,
            total_rounds=12,
            next_round_target=400,
            opponent=lorin,
            difficulty="VI",
            deck_cards=build_initial_deck(lorin),
        )
        self.assertNotEqual(self.shop_planner.choose_action(s_lorin).action, "buy")

        # Full slots with all Fated Informants -> must NEVER emit 'sell'
        all_fated = [OwnedInformant("inf_twin_crown", fated=True) for _ in range(5)]
        s_fated = ShopState(
            offers=[ShopOffer(slot_index=0, card_id="inf_asceticism", category="informant", price=8)],
            clues=25,
            informants=all_fated,
            hand_levels=default_hand_levels(),
            round_completed=3,
            total_rounds=12,
            next_round_target=2000,
            difficulty="VI",
            fated_chance=0.3,
        )
        self.assertNotEqual(self.shop_planner.choose_action(s_fated).action, "sell")

    def test_headless_simulator_deterministic_clear(self) -> None:
        """Simulator is deterministic with fixed seeds and clears Diff II & Diff VI reliably."""
        sim = HeadlessSimulator(self.db, self.rules, mc_samples=20)
        r1 = sim.simulate_run("II", "red_rose", seed=777)
        r2 = sim.simulate_run("II", "red_rose", seed=777)
        self.assertEqual(r1, r2)
        self.assertTrue(r1.won)

        rep_gratia = sim.benchmark("VI", "gratia", games=3, base_seed=500)
        self.assertGreaterEqual(rep_gratia.win_rate, 0.66)

    def test_p1_cornered_crown_allows_discard_on_final_play_when_current_play_loses(self) -> None:
        """P1-3: On final play (plays_left=1), Cornered Crown guard must NOT block discarding when best_play < deficit."""
        alf = OpponentConfig.from_rules(self.rules, "alf")
        hand = [
            PlayingCard("K", "moon"),
            PlayingCard("K", "rose"),
            PlayingCard("10", "moon"),
            PlayingCard("6", "moon"),
            PlayingCard("2", "moon"),
            PlayingCard("8", "feather"),
            PlayingCard("4", "snowflake"),
            PlayingCard("3", "rose"),
        ]
        deck = [
            c
            for c in build_initial_deck(alf)
            if (c.rank, c.suit) not in {(h.rank, h.suit) for h in hand}
        ]
        # Pair of Ks + Cornered Crown = (30+20)*(2+15) = 850 < 880 (guaranteed defeat if played!),
        # while 850 >= 880 * 0.95 = 836. Flush Lv4 (~1950) easily wins if we discard 4 non-moon cards.
        levels = default_hand_levels()
        levels["flush"] = 4
        st = RoundState(
            hand=hand,
            deck_remaining=deck,
            hand_levels=levels,
            informants=[OwnedInformant("inf_cornered_crown")],
            score_current=0,
            score_target=880,
            plays_left=1,
            discards_left=2,
            opponent=alf,
            difficulty="I",
        )
        dec = self.play_planner.choose_action(st, rng=random.Random(7))
        self.assertEqual(dec.action, "discard")

    def test_p2_leap_ace_low_straight_in_shop_probe_and_discard_chase(self) -> None:
        """P2-15: ShopPlanner evaluates Ace-low Leap straights (A-2-4-5-6 & Ace-delight tail) and PlayPlanner chases Leap straights."""
        # 1. Pure Ace-low Leap straight A-2-4-5-6: (40 + 11+2+4+5+6) * 4 = 68 * 4 = 272 (vs High Card 21!)
        probe_low = [
            PlayingCard("A", "moon"),
            PlayingCard("2", "rose"),
            PlayingCard("4", "feather"),
            PlayingCard("5", "snowflake"),
            PlayingCard("6", "moon"),
        ]
        power_low = self.shop_planner.evaluate_build_power(
            [probe_low],
            default_hand_levels(),
            [OwnedInformant("inf_leap")],
            remaining_rounds=5,
            plays_per_round=1,
            discards_per_round=4,
        )
        # effective_plays = max(1.0, 1 * 0.88) = 1.0 -> exact expected build power == 272.0
        self.assertAlmostEqual(power_low, 272.0, places=2)

        # 2. Hand with BOTH high straight (10-9-8-7-6 -> 320) AND Ace-low Leap straight with Delight Ace (A-2-4-6-7 -> 420)
        probe_both = [
            PlayingCard("A", "moon", insignia="delight"),
            PlayingCard("10", "rose"),
            PlayingCard("9", "feather"),
            PlayingCard("8", "snowflake"),
            PlayingCard("7", "moon"),
            PlayingCard("6", "rose"),
            PlayingCard("4", "feather"),
            PlayingCard("2", "snowflake"),
        ]
        power_both = self.shop_planner.evaluate_build_power(
            [probe_both],
            default_hand_levels(),
            [OwnedInformant("inf_leap")],
            remaining_rounds=5,
            plays_per_round=1,
            discards_per_round=4,
        )
        # A(11)+2+4+6+7 = 30 -> (40+30) * (4 * 1.5) = 70 * 6 = 420.0 (NOT 320.0 from early break!)
        self.assertAlmostEqual(power_both, 420.0, places=2)

        # 3. PlayPlanner chases 4-card Leap straight draw (A-Q-10-8, span 6 > normal 4) instead of playing Two Pair
        alf = OpponentConfig.from_rules(self.rules, "alf")
        chase_hand = [
            PlayingCard("A", "moon"),
            PlayingCard("Q", "rose"),
            PlayingCard("10", "feather"),
            PlayingCard("8", "snowflake"),
            PlayingCard("2", "moon"),
            PlayingCard("2", "rose"),
            PlayingCard("3", "feather"),
            PlayingCard("3", "snowflake"),
        ]
        chase_deck = [
            c
            for c in build_initial_deck(alf)
            if (c.rank, c.suit) not in {(h.rank, h.suit) for h in chase_hand}
        ]
        levels = default_hand_levels()
        levels["straight"] = 6  # Straight Lv6: (40+150+~46)*(4+15) = 236 * 19 = 4484
        st_chase = RoundState(
            hand=chase_hand,
            deck_remaining=chase_deck,
            hand_levels=levels,
            informants=[OwnedInformant("inf_leap")],
            score_current=0,
            score_target=3000,
            plays_left=1,
            discards_left=2,
            opponent=alf,
            difficulty="I",
        )
        dec_chase = self.play_planner.choose_action(st_chase, rng=random.Random(11))
        self.assertEqual(dec_chase.action, "discard")
        # Must keep the A-Q-10-8 Leap straight draw (indices 0,1,2,3) and discard the 2s & 3s (4,5,6,7)
        self.assertEqual(set(dec_chase.indices), {4, 5, 6, 7})

    # ------------------------------------------------------------------
    # Batch-1 Focused Engine Slices (#18)
    # ------------------------------------------------------------------

    def test_ensemble_debut_encore_exact_scores_and_chaos_exclusion(self) -> None:
        """Ensemble (群像) makes non-face cards trigger Debut & Encore with exact worked scores, excluding Chaos."""
        two_pair_low = [
            PlayingCard("4", "moon"),
            PlayingCard("4", "rose"),
            PlayingCard("2", "feather"),
            PlayingCard("2", "snowflake"),
        ]
        # Base Two Pair Lv1: 40 + (4+4+2+2) = 52 chips, 2 mult -> 104
        br_base = self.scoring.score_play(two_pair_low, informants=[OwnedInformant("inf_debut")])
        self.assertEqual((br_base.chips, br_base.mult, br_base.total_score), (52.0, 2.0, 104))

        # Ensemble + Debut: 4 face triggers * +6 mult -> 52 * (2 + 24) = 1352
        br_ens = self.scoring.score_play(
            two_pair_low,
            informants=[OwnedInformant("inf_ensemble"), OwnedInformant("inf_debut")],
        )
        self.assertEqual((br_ens.chips, br_ens.mult, br_ens.total_score), (52.0, 26.0, 1352))

        # Ensemble + Debut + Encore (retrigger face cards once): chips = 40 + 2*12 = 64, mult = 2 + 8*6 = 50 -> 3200
        br_encore = self.scoring.score_play(
            two_pair_low,
            informants=[
                OwnedInformant("inf_ensemble"),
                OwnedInformant("inf_debut"),
                OwnedInformant("inf_encore"),
            ],
        )
        self.assertEqual((br_encore.chips, br_encore.mult, br_encore.total_score), (64.0, 50.0, 3200))

        # Chaos card adds +50 chips ONLY (excluded from face condition even with Ensemble): 102 * 26 = 2652
        with_chaos = two_pair_low + [PlayingCard("2", "moon", insignia="chaos")]
        br_chaos = self.scoring.score_play(
            with_chaos,
            informants=[OwnedInformant("inf_ensemble"), OwnedInformant("inf_debut")],
        )
        self.assertEqual((br_chaos.chips, br_chaos.mult, br_chaos.total_score), (102.0, 26.0, 2652))

    def test_ensemble_shop_buys_with_debut_and_blocks_duplicate_purchase(self) -> None:
        """ShopPlanner buys Ensemble (+Ecstatic+Fated) alongside Debut, but refuses buying a duplicate Ensemble."""
        alf = OpponentConfig.from_rules(self.rules, "alf")
        ens_offer = ShopOffer(
            slot_index=0,
            card_id="inf_ensemble",
            category="informant",
            price=10,
            edition="ecstatic",
            fated=True,
            raw_name="群像",
        )
        s_buy = ShopState(
            offers=[ens_offer],
            clues=31,
            informants=[
                OwnedInformant("inf_debut"),
                OwnedInformant("inf_twin_crown"),
                OwnedInformant("inf_cornered_crown"),
            ],
            hand_levels=default_hand_levels(),
            round_completed=6,
            total_rounds=12,
            next_round_target=3500,
            opponent=alf,
            difficulty="I",
            fated_chance=0.2,
        )
        dec_buy = self.shop_planner.choose_action(s_buy)
        self.assertEqual((dec_buy.action, dec_buy.slot_index), ("buy", 0))

        # Already owning Ensemble -> duplicate passive rule Informant MUST NOT be bought!
        s_dup = ShopState(
            offers=[ens_offer],
            clues=31,
            informants=[
                OwnedInformant("inf_ensemble"),
                OwnedInformant("inf_debut"),
                OwnedInformant("inf_twin_crown"),
            ],
            hand_levels=default_hand_levels(),
            round_completed=6,
            total_rounds=12,
            next_round_target=3500,
            opponent=alf,
            difficulty="I",
        )
        dec_dup = self.shop_planner.choose_action(s_dup)
        self.assertNotEqual(dec_dup.action, "buy")

    def test_leap_shortcut_straight_positive_negative_ace_low_and_clemency(self) -> None:
        """Leap (跳跃) enables gap-of-1, Ace-low, and 4-card Clemency straights while rejecting gap-of-2 hands."""
        leap = [OwnedInformant("inf_leap")]
        gapped = [
            PlayingCard("A", "moon"),
            PlayingCard("Q", "rose"),
            PlayingCard("10", "feather"),
            PlayingCard("8", "snowflake"),
            PlayingCard("6", "moon"),
        ]
        self.assertEqual(self.scoring.score_play(gapped, informants=[]).hand_type, "high_card")
        br_g = self.scoring.score_play(gapped, informants=leap)
        # (40 + 11+10+10+8+6) * 4 = 85 * 4 = 340
        self.assertEqual((br_g.hand_type, br_g.total_score), ("straight", 340))

        # Ace-low shortcut straights: A-2-4-5-6 -> (40+28)*4 = 272; A-3-4-6-7 -> straight
        ace_low = [
            PlayingCard("A", "moon"),
            PlayingCard("2", "rose"),
            PlayingCard("4", "feather"),
            PlayingCard("5", "snowflake"),
            PlayingCard("6", "moon"),
        ]
        br_low = self.scoring.score_play(ace_low, informants=leap)
        self.assertEqual((br_low.hand_type, br_low.total_score), ("straight", 272))

        # Gap-of-2 negative: A(14)-J(11)-8-5-2 (diffs 3) MUST remain high_card!
        gap2 = [
            PlayingCard("A", "moon"),
            PlayingCard("J", "rose"),
            PlayingCard("8", "feather"),
            PlayingCard("5", "snowflake"),
            PlayingCard("2", "moon"),
        ]
        self.assertEqual(self.scoring.score_play(gap2, informants=leap).hand_type, "high_card")

        # Clemency (4-card) + Leap: A-Q-10-8 -> (40 + 11+10+10+8) * 4 = 79 * 4 = 316
        four_leap = [
            PlayingCard("A", "moon"),
            PlayingCard("Q", "rose"),
            PlayingCard("10", "feather"),
            PlayingCard("8", "snowflake"),
        ]
        br_4 = self.scoring.score_play(
            four_leap,
            informants=[OwnedInformant("inf_clemency"), OwnedInformant("inf_leap")],
        )
        self.assertEqual((br_4.hand_type, br_4.total_score), ("straight", 316))

    def test_completionist_exact_worked_score_tier3_order_and_tracker_insignia_dedup(self) -> None:
        """Completionist (全成就者) scales x(1+0.3*types) with exact score 198, sorts bottom, and DeckTracker dedups insignias."""
        alf = OpponentConfig.from_rules(self.rules, "alf")
        self.assertEqual(DeckTracker.for_opponent(alf).insignia_type_count, 0)
        tracker = DeckTracker(
            build_initial_deck(alf)
            + [
                PlayingCard("A", "moon", insignia="seize"),
                PlayingCard("K", "rose", insignia="seize"),
                PlayingCard("Q", "feather", insignia="bellow"),
            ]
        )
        self.assertEqual(tracker.insignia_type_count, 2)

        two_pair_low = [
            PlayingCard("4", "moon"),
            PlayingCard("4", "rose"),
            PlayingCard("2", "feather"),
            PlayingCard("2", "snowflake"),
        ]
        comp = OwnedInformant("inf_completionist")
        br0 = self.scoring.score_play(two_pair_low, informants=[comp], deck_insignia_types=0)
        br3 = self.scoring.score_play(two_pair_low, informants=[comp], deck_insignia_types=3)
        self.assertEqual((br0.chips, br0.mult, br0.total_score), (52.0, 2.0, 104))
        self.assertAlmostEqual(br3.mult, 3.8, places=4)
        self.assertEqual(br3.total_score, 198)  # round(52 * 3.8) == 198
        self.assertEqual(
            self.scoring.optimal_informant_order([comp, OwnedInformant("inf_mirror_crown")]),
            [1, 0],
        )

    def test_picky_active_rules_shop_valuation_and_simulator_extra_discard(self) -> None:
        """Picky (挑剔) grants +1 discard in active_rules, raises ShopPlanner build power, and adds +1 discard in simulator."""
        mods = self.scoring.active_rules([OwnedInformant("inf_picky")])
        self.assertEqual(mods["discards_delta"], 1)

        probe = [[PlayingCard("A", "moon"), PlayingCard("A", "rose"), PlayingCard("9", "feather"), PlayingCard("5", "snowflake"), PlayingCard("2", "moon")]]
        base_p = self.shop_planner.evaluate_build_power(
            probe, default_hand_levels(), [], remaining_rounds=5, plays_per_round=3, discards_per_round=4
        )
        picky_p = self.shop_planner.evaluate_build_power(
            probe, default_hand_levels(), [OwnedInformant("inf_picky")], remaining_rounds=5, plays_per_round=3, discards_per_round=4
        )
        # Utility delta: 45.0 * min(5, 3) = +135.0
        self.assertAlmostEqual(picky_p - base_p, 135.0, places=2)

        cc_base = self.shop_planner.evaluate_build_power(
            probe, default_hand_levels(), [OwnedInformant("inf_cornered_crown")], remaining_rounds=5, plays_per_round=3, discards_per_round=4
        )
        cc_picky = self.shop_planner.evaluate_build_power(
            probe,
            default_hand_levels(),
            [OwnedInformant("inf_cornered_crown"), OwnedInformant("inf_picky")],
            remaining_rounds=5,
            plays_per_round=3,
            discards_per_round=4,
        )
        # Synergy utility delta with Cornered Crown: 110.0 * min(5, 4) = +440.0
        self.assertAlmostEqual(cc_picky - cc_base, 440.0, places=2)

        # Verify HeadlessSimulator actually starts rounds with +1 discard when Picky is owned
        observed_max_discards: list[int] = []
        orig_choose = PlayPlanner.choose_action

        class PickyOnlyDb(CardDatabase):
            def by_category(self, category: str):
                if category == "informant":
                    return [self.get("inf_picky")]
                return super().by_category(category)

        sim = HeadlessSimulator(PickyOnlyDb(list(self.db.cards)), self.rules, mc_samples=10)

        def spy_choose(self_p, st, rng=None):
            if any(i.card_id == "inf_picky" for i in st.informants):
                observed_max_discards.append(st.discards_left)
            return orig_choose(self_p, st, rng=rng)

        sim.play_planner.choose_action = lambda st, rng=None: spy_choose(sim.play_planner, st, rng=rng)
        sim.simulate_run("I", "red_rose", seed=3)
        # Red Rose Diff I has 4 base discards -> owning inf_picky MUST produce discards_left == 5!
        self.assertTrue(observed_max_discards, "Expected simulator to buy inf_picky during run")
        self.assertGreaterEqual(max(observed_max_discards), 5)

    def test_steadfast_crown_consecutive_high_card_grants_seven_clues(self) -> None:
        """Steadfast Crown (初衷之冠) grants +7 clues on consecutive High Card plays and 0 on the first High Card."""
        infs = [OwnedInformant("inf_steadfast_crown")]
        br_first = self.scoring.score_play([PlayingCard("A", "moon")], informants=infs, consecutive_high_card=0)
        br_second = self.scoring.score_play([PlayingCard("A", "moon")], informants=infs, consecutive_high_card=1)
        self.assertEqual(br_first.clues_gained, 0.0)
        self.assertEqual(br_second.clues_gained, 7.0)

    def test_cornered_crown_on_pace_multi_play_hurdle_and_three_discards_allow(self) -> None:
        """Cornered Crown protects discards==2 when on pace or slightly behind across plays, but allows discard at discards==3."""
        alf = OpponentConfig.from_rules(self.rules, "alf")
        hand = [
            PlayingCard("K", "moon"),
            PlayingCard("K", "rose"),
            PlayingCard("10", "moon"),
            PlayingCard("6", "moon"),
            PlayingCard("2", "moon"),
            PlayingCard("8", "feather"),
            PlayingCard("4", "snowflake"),
            PlayingCard("3", "rose"),
        ]
        deck = [
            c
            for c in build_initial_deck(alf)
            if (c.rank, c.suit) not in {(h.rank, h.suit) for h in hand}
        ]
        # Exact Pair of Ks + Cornered Crown = (30+20) * (2+15) = 850
        self.assertEqual(
            self.scoring.score_play([hand[0], hand[1]], informants=[OwnedInformant("inf_cornered_crown")], discards_left=2).total_score,
            850,
        )

        # 1. On pace (3 * 850 = 2550 >= 2200 * 0.95) with discards==2 -> MUST play!
        st_pace = RoundState(
            hand=hand,
            deck_remaining=deck,
            hand_levels=default_hand_levels(),
            informants=[OwnedInformant("inf_cornered_crown")],
            score_current=0,
            score_target=2200,
            plays_left=3,
            discards_left=2,
            opponent=alf,
            difficulty="I",
        )
        self.assertEqual(self.play_planner.choose_action(st_pace, rng=random.Random(99)).action, "play")

        # 2. Slightly behind pace (3 * 850 = 2550 < 2800 * 0.95 = 2660) with Flush Lv3 (~1380):
        #    Multi-play hurdle (+2400) prevents throwing away +15 mult for 2 remaining plays -> still plays!
        lv3 = default_hand_levels()
        lv3["flush"] = 3
        st_hurdle = RoundState(
            hand=hand,
            deck_remaining=deck,
            hand_levels=lv3,
            informants=[OwnedInformant("inf_cornered_crown")],
            score_current=0,
            score_target=2800,
            plays_left=3,
            discards_left=2,
            opponent=alf,
            difficulty="I",
        )
        self.assertEqual(self.play_planner.choose_action(st_hurdle, rng=random.Random(99)).action, "play")

        # 3. With discards_left == 3, discarding keeps discards_left == 2 (Cornered Crown stays active!) -> discards!
        st_disc3 = RoundState(
            hand=hand,
            deck_remaining=deck,
            hand_levels=lv3,
            informants=[OwnedInformant("inf_cornered_crown")],
            score_current=0,
            score_target=2800,
            plays_left=3,
            discards_left=3,
            opponent=alf,
            difficulty="I",
        )
        self.assertEqual(self.play_planner.choose_action(st_disc3, rng=random.Random(99)).action, "discard")

    def test_ecstatic_bought_when_full_and_never_sold_to_free_slot(self) -> None:
        """Ecstatic (+1 slot) can be bought when slots are full and is NEVER sold when looking to free a slot."""
        alf = OpponentConfig.from_rules(self.rules, "alf")
        ens_offer = ShopOffer(
            slot_index=0,
            card_id="inf_ensemble",
            category="informant",
            price=10,
            edition="ecstatic",
            fated=True,
            raw_name="群像",
        )
        full_fated = [OwnedInformant("inf_debut", fated=True)] + [
            OwnedInformant("inf_twin_crown", fated=True) for _ in range(5)
        ]
        s_buy = ShopState(
            offers=[ens_offer],
            clues=20,
            informants=full_fated,
            hand_levels=default_hand_levels(),
            round_completed=6,
            total_rounds=12,
            next_round_target=5000,
            opponent=alf,
            difficulty="I",
            max_informant_slots=6,
        )
        dec_buy = self.shop_planner.choose_action(s_buy)
        self.assertEqual((dec_buy.action, dec_buy.slot_index), ("buy", 0))

        # 6 fated regulars + 1 non-fated weak Ecstatic (7/7) facing a strong non-Ecstatic offer:
        # selling the Ecstatic would drop capacity 7 -> 6 and NOT free a slot -> MUST NOT sell!
        full_with_ec = full_fated + [OwnedInformant("inf_picky", edition="ecstatic", fated=False)]
        strong_offer = ShopOffer(
            slot_index=0,
            card_id="inf_complete_set",
            category="informant",
            price=8,
            edition="delight",
            fated=False,
            raw_name="大满贯",
        )
        s_no_sell = ShopState(
            offers=[strong_offer],
            clues=30,
            informants=full_with_ec,
            hand_levels=default_hand_levels(),
            round_completed=6,
            total_rounds=12,
            next_round_target=5000,
            opponent=alf,
            difficulty="I",
            max_informant_slots=7,
        )
        dec_no_sell = self.shop_planner.choose_action(s_no_sell, allow_reorder=False)
        self.assertNotEqual(dec_no_sell.action, "sell")

    def test_headless_simulator_alf_difficulty_i_runs_12_rounds_with_tier_vi_r11_12000(self) -> None:
        """HeadlessSimulator maps Alf Difficulty 'I' -> Tier VI (12 regular rounds, R11 threshold == 12000)."""
        self.assertEqual(self.rules["opponents"]["alf"]["name"]["zh"], "阿芙")
        self.assertEqual(self.rules["difficulties"]["VI"]["thresholds"][10], 12000)
        sim = HeadlessSimulator(self.db, self.rules, mc_samples=25)
        res = sim.simulate_run("I", "alf", seed=42)
        self.assertEqual(res.total_rounds, 12)
        self.assertGreaterEqual(res.rounds_cleared, 1)

    def test_devouring_crown_strips_scoring_insignias_scales_exact_score_and_sorts_bottom(self) -> None:
        """Devouring Crown (吞噬之冠) removes scoring insignias before scoring, gains +0.1x each, ignores unscored, and sorts Tier 3."""
        devour = OwnedInformant("inf_devouring_crown", scaled_mul_mult=1.0)
        pair_ins = [
            PlayingCard("A", "rose", insignia="seize", uid=1),
            PlayingCard("A", "moon", insignia="bellow", uid=2),
            PlayingCard("2", "feather", insignia="delight", uid=3),  # unscored -> NOT devoured!
        ]
        # Side-effect-free lookahead: One Pair base 30c/2m + A(11) + A(11) = 52c; seize(+30c) & bellow(+4m) stripped;
        # Devouring Crown scales 1.0 -> 1.2x => round(52 * (2 * 1.2)) = round(124.8) = 125!
        br_plan = self.scoring.score_play(pair_ins, informants=[devour], mutate_informants=False)
        self.assertEqual(br_plan.hand_type, "one_pair")
        self.assertEqual(br_plan.devoured_indices, (0, 1))
        self.assertAlmostEqual(br_plan.chips, 52.0, places=5)
        self.assertAlmostEqual(br_plan.mult, 2.4, places=5)
        self.assertEqual(br_plan.total_score, 125)
        self.assertAlmostEqual(devour.scaled_mul_mult, 1.0, places=5)

        # Committed play mutates scaled_mul_mult permanently
        br_live = self.scoring.score_play(pair_ins, informants=[devour], mutate_informants=True)
        self.assertEqual(br_live.total_score, 125)
        self.assertAlmostEqual(devour.scaled_mul_mult, 1.2, places=5)

        # Two Devouring Crowns do NOT double-devour the same scoring insignia
        d1 = OwnedInformant("inf_devouring_crown", scaled_mul_mult=1.0)
        d2 = OwnedInformant("inf_devouring_crown", scaled_mul_mult=1.0)
        one_ins = [PlayingCard("K", "rose", insignia="seize", uid=10)]
        self.scoring.score_play(one_ins, informants=[d1, d2], mutate_informants=True)
        self.assertAlmostEqual(d1.scaled_mul_mult, 1.1, places=5)
        self.assertAlmostEqual(d2.scaled_mul_mult, 1.0, places=5)

        # Sorts into Tier 3 (xMult bottom, after +Chips and +Mult)
        infs = [
            OwnedInformant("inf_devouring_crown"),
            OwnedInformant("inf_bandit"),
            OwnedInformant("inf_twin_crown"),
        ]
        order = self.scoring.optimal_informant_order(infs)
        self.assertEqual(infs[order[-1]].card_id, "inf_devouring_crown")

    def test_devouring_crown_shop_valuation_scales_higher_with_insignia_synergy(self) -> None:
        """ShopPlanner values Devouring Crown higher when owning Unicorn Crown / deck insignias."""
        probes = [[
            PlayingCard("A", "moon"),
            PlayingCard("A", "rose"),
            PlayingCard("9", "feather"),
            PlayingCard("5", "snowflake"),
            PlayingCard("2", "moon"),
        ]]
        base_power = self.shop_planner.evaluate_build_power(
            probes, default_hand_levels(), [OwnedInformant("inf_twin_crown"), OwnedInformant("inf_devouring_crown")],
            remaining_rounds=6, plays_per_round=4, discards_per_round=4, project_scaling=True, deck_insignia_types=0,
        )
        syn_power = self.shop_planner.evaluate_build_power(
            probes, default_hand_levels(), [OwnedInformant("inf_twin_crown"), OwnedInformant("inf_devouring_crown")],
            remaining_rounds=6, plays_per_round=4, discards_per_round=4, project_scaling=True, deck_insignia_types=2,
        )
        self.assertGreater(syn_power, base_power)

    def test_double_dealer_exact_score_tier3_sort_and_shop_projection(self) -> None:
        """Double Dealer (两面派) multiplies by scaled_mul_mult, sorts Tier 3, and gains projected shop value."""
        dd = OwnedInformant("inf_double_dealer", scaled_mul_mult=1.3)
        pair = [PlayingCard("A", "rose", uid=1), PlayingCard("A", "moon", uid=2)]
        # One Pair: (30 + 11 + 11) * (2 * 1.3) = 52 * 2.6 = 135.2 -> 135
        br = self.scoring.score_play(pair, informants=[dd])
        self.assertEqual(br.total_score, 135)

        infs = [OwnedInformant("inf_double_dealer"), OwnedInformant("inf_bandit"), OwnedInformant("inf_twin_crown")]
        order = self.scoring.optimal_informant_order(infs)
        self.assertEqual(infs[order[-1]].card_id, "inf_double_dealer")

        probes = [[
            PlayingCard("A", "moon"), PlayingCard("A", "rose"), PlayingCard("9", "feather"),
            PlayingCard("5", "snowflake"), PlayingCard("2", "moon"),
        ]]
        base_p = self.shop_planner.evaluate_build_power(
            probes, default_hand_levels(), [], remaining_rounds=6, plays_per_round=4, discards_per_round=4, project_scaling=True
        )
        dd_p = self.shop_planner.evaluate_build_power(
            probes, default_hand_levels(), [OwnedInformant("inf_double_dealer")],
            remaining_rounds=6, plays_per_round=4, discards_per_round=4, project_scaling=True,
        )
        self.assertGreater(dd_p, base_p + 100.0)

    def test_headless_simulator_double_dealer_multi_play_grants_clues_and_one_play_scales_mult(self) -> None:
        """HeadlessSimulator: Double Dealer grants +3 clues (mult 1.0x) on 2-play win vs +0.1x mult (no +3 clues) on 1-play win."""
        import copy
        from scarlet_gambit.engine.play_planner import PlayDecision

        class DoubleDealerOnlyDb(CardDatabase):
            def by_category(self, category: str):
                if category == "informant":
                    return [self.get("inf_double_dealer")]
                return super().by_category(category)

        def _run_case(*, target_r2: int, force_two_plays_r2: bool) -> tuple[RunResult, int, float]:
            rules_mod = copy.deepcopy(self.rules)
            rules_mod["opponents"]["red_rose"]["informant_slots"] = 1
            rules_mod["opponents"]["red_rose"]["no_interest_bonus"] = True
            rules_mod["opponents"]["red_rose"]["remaining_discards_clue_bonus"] = 0
            rules_mod["economy"]["base_starting_clues"] = 20
            rules_mod["economy"]["base_victory_reward"] = 4
            rules_mod["economy"]["remaining_play_clue_bonus"] = 1
            rules_mod["difficulties"]["I"]["regular_rounds"] = 2
            rules_mod["difficulties"]["I"]["thresholds"] = [1, target_r2]
            rules_mod["difficulties"]["I"]["victory_clue_delta"] = 0

            sim = HeadlessSimulator(DoubleDealerOnlyDb(list(self.db.cards)), rules_mod, mc_samples=10)
            r2_start_clues: list[int] = []
            dd_refs: list[OwnedInformant] = []

            def _controlled_play(st: RoundState, rng=None) -> PlayDecision:
                if st.round_num == 2 and not r2_start_clues:
                    r2_start_clues.append(st.clues)
                    for inf in st.informants:
                        if inf.card_id == "inf_double_dealer":
                            dd_refs.append(inf)
                # Always play lowest-rank single card so High Card scores deterministically (~12-21)
                low_idx = min(range(len(st.hand)), key=lambda i: st.hand[i].chip_value)
                if st.round_num == 2 and force_two_plays_r2 and st.plays_left == 4:
                    return PlayDecision(action="play", indices=[low_idx], hand_type="high_card", expected_score=12.0, reason="controlled_r2_play1")
                return PlayDecision(action="play", indices=[low_idx], hand_type="high_card", expected_score=12.0, reason="controlled_play")

            sim.play_planner.choose_action = _controlled_play
            res = sim.simulate_run("I", "red_rose", seed=7)
            self.assertTrue(res.won)
            self.assertIn("inf_double_dealer", res.final_informants)
            self.assertEqual(len(r2_start_clues), 1)
            self.assertEqual(len(dd_refs), 1)
            return res, r2_start_clues[0], dd_refs[0].scaled_mul_mult

        # 1-play win on Round 2 (plays_used == 1, plays_left == 3):
        # scaled_mul_mult becomes 1.1; victory economy = +4 base + 3 remaining plays = +7 (NO +3 Double Dealer bonus)
        res_1p, r2_clues_1p, mult_1p = _run_case(target_r2=1, force_two_plays_r2=False)
        self.assertAlmostEqual(mult_1p, 1.1, places=5)
        self.assertEqual(res_1p.final_clues - r2_clues_1p, 7)

        # 2-play win on Round 2 (threshold=20 requires 2 low single-card plays, plays_used == 2, plays_left == 2):
        # scaled_mul_mult stays 1.0; victory economy = +4 base + 2 remaining plays + 3 Double Dealer = +9!
        res_2p, r2_clues_2p, mult_2p = _run_case(target_r2=20, force_two_plays_r2=True)
        self.assertEqual(r2_clues_2p, r2_clues_1p)
        self.assertAlmostEqual(mult_2p, 1.0, places=5)
        self.assertEqual(res_2p.final_clues - r2_clues_2p, 9)

    def test_headless_simulator_devouring_crown_strips_deck_insignia_permanently_and_prevents_double_devour(self) -> None:
        """HeadlessSimulator: Devouring Crown strips scoring card insignia from tracker.full_deck & scales +0.1x once only."""
        import copy
        from unittest import mock
        from scarlet_gambit.engine.play_planner import PlayDecision

        class DevourOnlyDb(CardDatabase):
            def by_category(self, category: str):
                if category == "informant":
                    return [self.get("inf_devouring_crown")]
                return super().by_category(category)

        rules_mod = copy.deepcopy(self.rules)
        rules_mod["economy"]["base_starting_clues"] = 20
        rules_mod["difficulties"]["I"]["regular_rounds"] = 3
        rules_mod["difficulties"]["I"]["thresholds"] = [1, 1, 1]

        # 8-card deck so every card (including uid=101 with 'seize') is drawn every round
        seed_deck = [
            PlayingCard("A", "rose", insignia="seize", uid=101),
            PlayingCard("K", "moon", uid=102),
            PlayingCard("Q", "feather", uid=103),
            PlayingCard("J", "snowflake", uid=104),
            PlayingCard("9", "rose", uid=105),
            PlayingCard("7", "moon", uid=106),
            PlayingCard("5", "feather", uid=107),
            PlayingCard("3", "snowflake", uid=108),
        ]
        tracker_holder: list[DeckTracker] = []

        def _make_seeded_tracker(opp: OpponentConfig) -> DeckTracker:
            tr = DeckTracker(list(seed_deck))
            tracker_holder.append(tr)
            return tr

        sim = HeadlessSimulator(DevourOnlyDb(list(self.db.cards)), rules_mod, mc_samples=10)
        devour_ref: list[OwnedInformant] = []
        r2_card101_insignia: list[str | None] = []
        r3_card101_insignia: list[str | None] = []
        r3_deck_insignia_types: list[int] = []
        r3_mult_before_play: list[float] = []

        def _controlled_play(st: RoundState, rng=None) -> PlayDecision:
            idx_101 = next(i for i, c in enumerate(st.hand) if c.uid == 101)
            if st.round_num == 1:
                # Keep uid=101 intact during Round 1 before Devouring Crown is purchased in Shop 1
                plain_idx = next(i for i, c in enumerate(st.hand) if c.uid != 101)
                return PlayDecision(action="play", indices=[plain_idx], hand_type="high_card", expected_score=10.0, reason="r1_save_insignia")
            if st.round_num == 2:
                for inf in st.informants:
                    if inf.card_id == "inf_devouring_crown" and not devour_ref:
                        devour_ref.append(inf)
                r2_card101_insignia.append(st.hand[idx_101].insignia)
                return PlayDecision(action="play", indices=[idx_101], hand_type="high_card", expected_score=20.0, reason="r2_devour_101")
            # Round 3: observe stripped card & replay uid=101 to verify it cannot be devoured twice
            r3_card101_insignia.append(st.hand[idx_101].insignia)
            r3_deck_insignia_types.append(st.deck_insignia_types)
            if devour_ref:
                r3_mult_before_play.append(devour_ref[0].scaled_mul_mult)
            return PlayDecision(action="play", indices=[idx_101], hand_type="high_card", expected_score=20.0, reason="r3_replay_101")

        sim.play_planner.choose_action = _controlled_play
        with mock.patch("scarlet_gambit.engine.simulator.DeckTracker.for_opponent", side_effect=_make_seeded_tracker):
            res = sim.simulate_run("I", "red_rose", seed=11)

        self.assertTrue(res.won)
        self.assertEqual(res.rounds_cleared, 3)
        self.assertIn("inf_devouring_crown", res.final_informants)
        self.assertEqual(len(devour_ref), 1)
        self.assertEqual(r2_card101_insignia, ["seize"])
        # In Round 3, uid=101 must already have insignia=None in both hand and tracker.full_deck
        self.assertEqual(r3_card101_insignia, [None])
        self.assertEqual(r3_deck_insignia_types, [0])
        self.assertAlmostEqual(r3_mult_before_play[0], 1.1, places=5)
        # Replaying uid=101 in Round 3 must NOT devour a second time!
        self.assertAlmostEqual(devour_ref[0].scaled_mul_mult, 1.1, places=5)
        deck_card_101 = next(c for c in tracker_holder[0].full_deck if c.uid == 101)
        self.assertIsNone(deck_card_101.insignia)


if __name__ == "__main__":
    unittest.main()
