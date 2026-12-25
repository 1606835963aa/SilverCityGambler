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

    def test_cumulative_round_end_multiplier_preserves_scoreboard_cutoff(self) -> None:
        owned = [OwnedInformant("inf_gemini_chips_crown"), OwnedInformant("inf_mirror_crown"),
                 OwnedInformant("inf_bijection_crown", edition="cunning", scaled_mult=32),
                 OwnedInformant("inf_asceticism")]
        for _ in range(6):
            self.scoring.apply_round_end(owned, plays_used=1, discards_left=3, lagers_used=0)
        for rank, points in (("K", 16119), ("5", 18359)):
            self.scoring.apply_round_end(owned, plays_used=1, discards_left=3, lagers_used=0)
            pair = [PlayingCard(rank, suit) for suit in ("rose", "snowflake")]
            score = self.scoring.score_play(pair, informants=owned, mutate_informants=True)
            self.assertEqual(score.total_score, points)
        owned = [*owned[1:], OwnedInformant("inf_last_stand", edition="fear")]
        for rank, points in (("6", 23147), ("9", 29791)):
            self.scoring.apply_round_end(owned, plays_used=1, discards_left=3, lagers_used=0)
            pair = [PlayingCard(rank, suit) for suit in ("rose", "snowflake")]
            score = self.scoring.score_play(pair, informants=owned, mutate_informants=True)
            self.assertEqual(score.total_score, points)

    def test_alf_asceticism_applies_full_precision_to_the_final_pair(self) -> None:
        owned = [OwnedInformant("inf_triad_crown"), OwnedInformant("inf_higher_education", edition="fear"),
                 OwnedInformant("inf_mirror_crown"), OwnedInformant("inf_bijection_crown", scaled_mult=64),
                 OwnedInformant("inf_clemency", edition="cunning"), OwnedInformant("inf_asceticism")]
        for _ in range(6):
            self.scoring.apply_round_end(owned, plays_used=1, discards_left=3, lagers_used=0)
        pair = [PlayingCard("10", suit) for suit in ("moon", "feather")]
        result = self.scoring.score_play(pair, informants=[card.clone() for card in owned],
                                         hand_levels={"one_pair": 4})
        self.assertEqual(result.total_score, 51659)

    def test_fractional_totals_and_slot_order_match_argos_scores(self) -> None:
        levels = {"straight": 2, "flush": 2}
        succession = OwnedInformant("inf_succession_crown", edition="fear")
        dealer = OwnedInformant("inf_double_dealer", scaled_mul_mult=1.1)
        straight = [PlayingCard(rank, "snowflake" if rank == "J" else "rose")
                    for rank in ("A", "K", "Q", "J", "10")]
        result = self.scoring.score_play(straight, informants=[dealer, succession], hand_levels=levels)
        self.assertEqual(result.total_score, 1778)
        debut, joy = OwnedInformant("inf_debut"), OwnedInformant("inf_shared_joy_crown")
        dealer.scaled_mul_mult = 1.4
        flush = [PlayingCard(rank, "feather") for rank in ("J", "8", "7", "6", "3")]
        before = self.scoring.score_play(flush, informants=[dealer, succession, debut, joy], hand_levels=levels)
        after = self.scoring.score_play(flush, informants=[succession, debut, joy, dealer], hand_levels=levels)
        self.assertEqual((before.total_score, after.total_score), (4619, 5215))
        dealer.scaled_mul_mult = 1.5000000000000004
        roses = [PlayingCard(rank, "rose") for rank in ("A", "K", "J", "10", "9")]
        score = self.scoring.score_play(roses, informants=[dealer, succession, debut, joy], hand_levels=levels)
        self.assertEqual(score.total_score, 6847)

    def test_rank_multiplier_applies_to_each_scored_king_and_queen_in_order(self):
        from scarlet_gambit.vision.generic_card_parser import parse_generic_card
        from scarlet_gambit.data_loader import CardDatabase

        db = CardDatabase.load()
        card = db.lookup("加冕")
        self.assertIsNotNone(card)
        self.assertEqual(card.base_price, 8)
        generic = parse_generic_card(raw_name="新线人", effect_body="计分时，K与Q x2可信度", category_hint="informant")
        self.assertIsNotNone(generic)
        db.register_dynamic(generic)
        engine = ScoringEngine(db)
        for cid in (card.id, generic.id):
            with self.subTest(cid=cid):
                dealer = OwnedInformant("inf_double_dealer", scaled_mul_mult=1.6)
                debut = OwnedInformant("inf_debut")
                crown = OwnedInformant("inf_succession_crown", edition="fear")
                powers = [crown, debut, dealer, OwnedInformant(cid)]
                hand = [PlayingCard(r, s) for r, s in zip(["A","K","Q","J","10"], ["moon","rose","moon","snowflake","feather"])]
                self.assertEqual(engine.score_play(hand, hand_levels={"straight": 2}, informants=powers).total_score, 25872)
                dealer.scaled_mul_mult = 1.7
                kings = [PlayingCard(r, "moon") for r in ("K", "K", "10", "10", "10")]
                powers = [debut, OwnedInformant("inf_cornered_crown"), dealer, OwnedInformant(cid)]
                score = engine.score_play(kings, hand_levels={"full_house": 3}, informants=powers, discards_left=3)
                self.assertEqual(score.total_score, 26928)
                self.assertEqual(engine.score_play([PlayingCard("A","moon")], informants=[OwnedInformant(cid)]).total_score, 21)

    def test_spy_and_bandit_have_distinct_prices_and_destruction_conditions(self):
        spy = self.db.lookup("奸细")
        self.assertIsNotNone(spy)
        self.assertEqual((spy.id, spy.base_price), ("inf_spy", 8))
        powers = [OwnedInformant(spy.id), OwnedInformant("inf_bandit")]
        self.scoring.apply_card_destroyed(PlayingCard("7", "moon"), powers)
        self.assertEqual((powers[0].scaled_mul_mult, powers[1].scaled_chips), (1.0, 20))
        self.scoring.apply_card_destroyed(PlayingCard("K", "snowflake"), powers)
        self.assertEqual((powers[0].scaled_mul_mult, powers[1].scaled_chips), (1.3, 40))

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
        self.assertEqual(br.scaling_mult_gained, 8.0)
        # Base Two Pair mult=2 + existing 10 + newly scaled 8 = 20
        self.assertEqual(br.mult, 20.0)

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
        """Completionist scales x(1+0.3*types), sorts bottom, and DeckTracker deduplicates insignias."""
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
        self.assertEqual(br3.total_score, 197)  # 52 * 3.8 = 197.6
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
        # 52 * (2 * 1.2) = 124.8, with 124 credited points.
        br_plan = self.scoring.score_play(pair_ins, informants=[devour], mutate_informants=False)
        self.assertEqual(br_plan.hand_type, "one_pair")
        self.assertEqual(br_plan.devoured_indices, (0, 1))
        self.assertAlmostEqual(br_plan.chips, 52.0, places=5)
        self.assertAlmostEqual(br_plan.mult, 2.4, places=5)
        self.assertEqual(br_plan.total_score, 124)
        self.assertAlmostEqual(devour.scaled_mul_mult, 1.0, places=5)

        # Committed play mutates scaled_mul_mult permanently
        br_live = self.scoring.score_play(pair_ins, informants=[devour], mutate_informants=True)
        self.assertEqual(br_live.total_score, 124)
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

        def _run_case(*, target_r2: int) -> tuple[RunResult, int, float]:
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
        res_1p, r2_clues_1p, mult_1p = _run_case(target_r2=1)
        self.assertAlmostEqual(mult_1p, 1.1, places=5)
        self.assertEqual(res_1p.final_clues - r2_clues_1p, 7)

        # 2-play win on Round 2 (threshold=20 requires 2 low single-card plays, plays_used == 2, plays_left == 2):
        # scaled_mul_mult stays 1.0; victory economy = +4 base + 2 remaining plays + 3 Double Dealer = +9!
        res_2p, r2_clues_2p, mult_2p = _run_case(target_r2=20)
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

    def test_clemency_four_card_straight_flush_with_offsuit_high_or_duplicate_rank(self) -> None:
        """Clemency detects 4-card Straight Flush even with an offsuit higher run card or duplicate rank."""
        clemency = [OwnedInformant("inf_clemency")]
        offsuit_high = [
            PlayingCard("6", "rose"),
            PlayingCard("2", "moon"),
            PlayingCard("3", "moon"),
            PlayingCard("4", "moon"),
            PlayingCard("5", "moon"),
        ]
        br_high = self.scoring.score_play(offsuit_high, informants=clemency)
        self.assertEqual(br_high.hand_type, "straight_flush")
        self.assertIn("straight_flush", br_high.contained_hands)
        self.assertEqual(br_high.scoring_indices, (1, 2, 3, 4))
        self.assertEqual(br_high.total_score, 1140)

        dup_rank = [
            PlayingCard("3", "rose"),
            PlayingCard("2", "moon"),
            PlayingCard("3", "moon"),
            PlayingCard("4", "moon"),
            PlayingCard("5", "moon"),
        ]
        br_dup = self.scoring.score_play(dup_rank, informants=clemency)
        self.assertEqual(br_dup.hand_type, "straight_flush")
        self.assertIn("straight_flush", br_dup.contained_hands)
        self.assertEqual(br_dup.scoring_indices, (1, 2, 3, 4))
        self.assertEqual(br_dup.total_score, 1140)

        # Ace-low 4-card Straight Flush (A-2-3-4 moon + offsuit 5 rose)
        ace_low_sf = [
            PlayingCard("5", "rose"),
            PlayingCard("A", "moon"),
            PlayingCard("2", "moon"),
            PlayingCard("3", "moon"),
            PlayingCard("4", "moon"),
        ]
        br_al = self.scoring.score_play(ace_low_sf, informants=clemency)
        self.assertEqual(br_al.hand_type, "straight_flush")
        self.assertEqual(br_al.scoring_indices, (1, 2, 3, 4))
        self.assertEqual(br_al.total_score, 1200)  # (100 + 11 + 2 + 3 + 4) * 10

        # Leap + Clemency 4-card Straight Flush (2-4-6-7 moon + offsuit 8 rose)
        leap_sf = [
            PlayingCard("8", "rose"),
            PlayingCard("2", "moon"),
            PlayingCard("4", "moon"),
            PlayingCard("6", "moon"),
            PlayingCard("7", "moon"),
        ]
        br_leap = self.scoring.score_play(
            leap_sf,
            informants=[OwnedInformant("inf_clemency"), OwnedInformant("inf_leap")],
        )
        self.assertEqual(br_leap.hand_type, "straight_flush")
        self.assertEqual(br_leap.scoring_indices, (1, 2, 3, 4))
        self.assertEqual(br_leap.total_score, 1190)  # (100 + 2 + 4 + 6 + 7) * 10

        # 3 morph wilds: evaluate all 4 suits and pick highest-chip SF (rose 3-4-5-6 -> 1180 over moon 2-3-4-5 -> 1140)
        morph_tie = [
            PlayingCard("2", "moon"),
            PlayingCard("3", "moon", insignia="morph"),
            PlayingCard("4", "moon", insignia="morph"),
            PlayingCard("5", "moon", insignia="morph"),
            PlayingCard("6", "rose"),
        ]
        br_morph = self.scoring.score_play(morph_tie, informants=clemency)
        self.assertEqual(br_morph.hand_type, "straight_flush")
        self.assertEqual(br_morph.scoring_indices, (1, 2, 3, 4))
        self.assertEqual(br_morph.total_score, 1180)

    def test_ouroboros_and_unicorn_crown_scoring_planning_and_round_reset(self) -> None:
        """Unicorn Crown marks scoring unmarked High Cards; Ouroboros grants discards every 2 insignia plays and resets per round."""
        unicorn = OwnedInformant("inf_unicorn_crown")
        br_uni = self.scoring.score_play([PlayingCard("A", "moon")], informants=[unicorn])
        self.assertEqual(br_uni.hand_type, "high_card")
        self.assertEqual(br_uni.random_insignia_indices, (0,))

        br_uni_marked = self.scoring.score_play(
            [PlayingCard("A", "moon", insignia="seize")], informants=[unicorn]
        )
        self.assertEqual(br_uni_marked.random_insignia_indices, ())

        br_uni_pair = self.scoring.score_play(
            [PlayingCard("A", "moon"), PlayingCard("A", "rose")], informants=[unicorn]
        )
        self.assertEqual(br_uni_pair.random_insignia_indices, ())

        # Ouroboros: planning (mutate_informants=False) leaves counter == 0
        ouro = OwnedInformant("inf_ouroboros_crown")
        br_plan = self.scoring.score_play(
            [PlayingCard("A", "moon", insignia="seize"), PlayingCard("K", "rose", insignia="bellow")],
            informants=[ouro],
            mutate_informants=False,
        )
        self.assertEqual(br_plan.discards_gained, 1)
        self.assertEqual(ouro.counter, 0)

        # 3 committed 1-insignia plays yield discards_gained (0, 1, 0), then reset_round_counters zeroes counter
        gained = tuple(
            self.scoring.score_play(
                [PlayingCard("A", "moon", insignia="seize")],
                informants=[ouro],
                mutate_informants=True,
            ).discards_gained
            for _ in range(3)
        )
        self.assertEqual(gained, (0, 1, 0))
        self.assertEqual(ouro.counter, 1)
        self.scoring.reset_round_counters([ouro])
        self.assertEqual(ouro.counter, 0)

        # PlayPlanner prefers unmarked High Card via br.random_insignia_indices (+35.0)
        # Use morph insignia (0 bonus chips/mult) so both single Aces score identically (16).
        hand_tie = [
            PlayingCard("A", "moon", insignia=None),
            PlayingCard("A", "rose", insignia="morph"),
        ]
        st_uni = RoundState(
            hand=hand_tie,
            deck_remaining=[],
            hand_levels=default_hand_levels(),
            informants=[OwnedInformant("inf_unicorn_crown")],
            score_current=0,
            score_target=10,
            plays_left=4,
            discards_left=0,
        )
        dec_uni = self.play_planner.choose_action(st_uni, rng=random.Random(1))
        self.assertEqual(dec_uni.action, "play")
        self.assertEqual(dec_uni.indices, (0,))

        # With Ouroboros counter=1, PlayPlanner prefers marked Ace for +1 discard (+5.0)
        st_ouro = RoundState(
            hand=hand_tie,
            deck_remaining=[],
            hand_levels=default_hand_levels(),
            informants=[OwnedInformant("inf_ouroboros_crown", counter=1)],
            score_current=0,
            score_target=10,
            plays_left=4,
            discards_left=0,
        )
        dec_ouro = self.play_planner.choose_action(st_ouro, rng=random.Random(1))
        self.assertEqual(dec_ouro.action, "play")
        self.assertEqual(dec_ouro.indices, (1,))

    def test_automated_offers_disables_seals_without_mutating_originals(self) -> None:
        """automated_offers allows seal_data_leak unless disabled/full while blocking target seals; HeadlessSimulator aligns."""
        import copy
        from dataclasses import replace as dc_replace
        from scarlet_gambit.engine.models import ShopDecision, automated_offers

        offers = [
            ShopOffer(slot_index=0, card_id="inf_twin_crown", category="informant", price=5, sold_out=False),
            ShopOffer(slot_index=1, card_id="seal_data_leak", category="seal", price=4, sold_out=False),
            ShopOffer(slot_index=2, card_id="seal_decay", category="seal", price=3, sold_out=False),
        ]
        # Default: Data Leak enabled, target-requiring seal (seal_decay) disabled, originals unmutated
        filtered = automated_offers(offers)
        self.assertEqual(len(filtered), 3)
        self.assertFalse(filtered[0].sold_out)
        self.assertFalse(filtered[1].sold_out)
        self.assertTrue(filtered[2].sold_out)
        self.assertEqual(filtered[1].slot_index, 1)
        self.assertEqual(filtered[2].slot_index, 2)
        self.assertFalse(offers[1].sold_out)
        self.assertFalse(offers[2].sold_out)

        # seals_full=True blocks seal_data_leak too without mutating originals
        filtered_full = automated_offers(offers, seals_full=True)
        self.assertFalse(filtered_full[0].sold_out)
        self.assertTrue(filtered_full[1].sold_out)
        self.assertTrue(filtered_full[2].sold_out)
        self.assertFalse(offers[1].sold_out)

        # allow_data_leak=False blocks seal_data_leak too without mutating originals
        filtered_no_dl = automated_offers(offers, allow_data_leak=False)
        self.assertFalse(filtered_no_dl[0].sold_out)
        self.assertTrue(filtered_no_dl[1].sold_out)
        self.assertTrue(filtered_no_dl[2].sold_out)
        self.assertFalse(offers[1].sold_out)

        # Simulator alignment: HeadlessSimulator(allow_manual_seals=False) buys & activates seal_data_leak
        # (+min(20, clues), seals_used+=1, scales inf_wax_collector) while blocking target seals like seal_decay.
        cards_mod = []
        for c in self.db.cards:
            if c.category in ("informant", "lager"):
                cards_mod.append(dc_replace(c, base_price=999))
            elif c.id in ("seal_data_leak", "seal_decay"):
                cards_mod.append(dc_replace(c, base_price=4))
            else:
                cards_mod.append(c)

        class SingleSealDb(CardDatabase):
            def __init__(self, cards, seal_id: str):
                super().__init__(cards)
                self._seal_id = seal_id

            def by_category(self, category: str):
                if category == "seal":
                    return [self.get(self._seal_id)]
                return super().by_category(category)

        rules_mod = copy.deepcopy(self.rules)
        rules_mod["opponents"]["red_rose"]["no_interest_bonus"] = True
        rules_mod["opponents"]["red_rose"]["remaining_discards_clue_bonus"] = 0
        rules_mod["economy"]["base_starting_clues"] = 14
        rules_mod["economy"]["reroll_base_cost"] = 999
        rules_mod["difficulties"]["I"]["regular_rounds"] = 2
        rules_mod["difficulties"]["I"]["thresholds"] = [1, 1]

        seal_seed = next(s for s in range(1, 50) if random.Random(s).random() >= 0.25)
        db_dl = SingleSealDb(cards_mod, "seal_data_leak")
        db_decay = SingleSealDb(cards_mod, "seal_decay")

        sim_auto_dl = HeadlessSimulator(db_dl, rules_mod, mc_samples=10, allow_manual_seals=False)
        observed_auto_dl_states: list[ShopState] = []
        real_planner_dl = sim_auto_dl.shop_planner

        class _SpyPlanner:
            def choose_action(self, sstate: ShopState) -> ShopDecision:
                observed_auto_dl_states.append(sstate)
                return real_planner_dl.choose_action(sstate)

        sim_auto_dl.shop_planner = _SpyPlanner()  # type: ignore[assignment]
        res_auto_dl = sim_auto_dl.simulate_run("I", "red_rose", seed=seal_seed)

        sim_manual_dl = HeadlessSimulator(db_dl, rules_mod, mc_samples=10, allow_manual_seals=True)
        res_manual_dl = sim_manual_dl.simulate_run("I", "red_rose", seed=seal_seed)

        sim_auto_decay = HeadlessSimulator(db_decay, rules_mod, mc_samples=10, allow_manual_seals=False)
        res_auto_decay = sim_auto_decay.simulate_run("I", "red_rose", seed=seal_seed)

        self.assertTrue(res_auto_dl.won)
        self.assertTrue(res_manual_dl.won)
        self.assertTrue(res_auto_decay.won)
        # Automated mode MUST buy & immediately activate seal_data_leak (+16 net clues, seals_used==1), matching manual mode
        self.assertGreaterEqual(res_auto_dl.final_clues - res_auto_decay.final_clues, 10)
        self.assertEqual(res_auto_dl.final_clues, res_manual_dl.final_clues)
        self.assertTrue(any(st.seals_used == 1 for st in observed_auto_dl_states))

        # Verify seal_data_leak also scales owned inf_wax_collector (+0.1x) under allow_manual_seals=False
        cards_wax = []
        for c in self.db.cards:
            if c.id == "inf_wax_collector":
                cards_wax.append(dc_replace(c, base_price=1))
            elif c.id == "seal_data_leak":
                cards_wax.append(dc_replace(c, base_price=4))
            else:
                cards_wax.append(dc_replace(c, base_price=999))

        class WaxAndDataLeakDb(CardDatabase):
            def by_category(self, category: str):
                if category == "informant":
                    return [self.get("inf_wax_collector")]
                if category == "seal":
                    return [self.get("seal_data_leak")]
                return super().by_category(category)

        sim_wax = HeadlessSimulator(WaxAndDataLeakDb(cards_wax), rules_mod, mc_samples=10, allow_manual_seals=False)
        wax_mults_seen: list[float] = []

        class _BuyWaxThenDataLeakPlanner:
            def choose_action(self, sstate: ShopState) -> ShopDecision:
                for inf in sstate.informants:
                    if inf.card_id == "inf_wax_collector":
                        wax_mults_seen.append(inf.scaled_mul_mult)
                for off in sstate.offers:
                    if not off.sold_out and off.card_id == "inf_wax_collector" and not sstate.informants:
                        return ShopDecision(action="buy", slot_index=off.slot_index, reason="buy_wax")
                for off in sstate.offers:
                    if not off.sold_out and off.card_id == "seal_data_leak":
                        return ShopDecision(action="buy", slot_index=off.slot_index, reason="buy_dl")
                return ShopDecision(action="next_round", reason="done")

        sim_wax.shop_planner = _BuyWaxThenDataLeakPlanner()  # type: ignore[assignment]
        sim_wax.simulate_run("I", "red_rose", seed=seal_seed)
        self.assertTrue(any(abs(m - 1.1) < 1e-6 for m in wax_mults_seen), f"Expected 1.1x wax mult, got {wax_mults_seen}")

        # Even if a planner tries to buy seal_decay directly, allow_manual_seals=False blocks it in simulator buy guard
        class _ForceBuySlot3Planner:
            def choose_action(self, sstate: ShopState) -> ShopDecision:
                return ShopDecision(action="buy", slot_index=3, reason="force_buy_decay")

        sim_guard_auto = HeadlessSimulator(db_decay, rules_mod, mc_samples=10, allow_manual_seals=False)
        sim_guard_auto.shop_planner = _ForceBuySlot3Planner()  # type: ignore[assignment]
        res_guard_auto = sim_guard_auto.simulate_run("I", "red_rose", seed=seal_seed)

        sim_guard_manual = HeadlessSimulator(db_decay, rules_mod, mc_samples=10, allow_manual_seals=True)
        sim_guard_manual.shop_planner = _ForceBuySlot3Planner()  # type: ignore[assignment]
        res_guard_manual = sim_guard_manual.simulate_run("I", "red_rose", seed=seal_seed)

        self.assertEqual(res_guard_auto.final_clues, res_auto_decay.final_clues)
        self.assertEqual(res_guard_auto.final_clues - res_guard_manual.final_clues, 4)

        # Also verify benchmark_sim banner reflects Phase 1 automated Data Leak rules
        import io
        from contextlib import redirect_stdout
        from tools.benchmark_sim import main as bench_main

        buf = io.StringIO()
        with redirect_stdout(buf):
            bench_main(["--difficulties", "I", "--games", "1", "--mc-samples", "5"])
        self.assertIn("Automated shop rules: Data Leak enabled, target-requiring seals disabled", buf.getvalue())

    def test_simulator_devouring_crown_plus_sacrifice_and_unicorn_uid_updates(self) -> None:
        """Simulator prevents Devouring+Sacrifice crash/destruction, updates full_deck by uid, and resets Ouroboros per round."""
        import copy
        from unittest import mock
        from scarlet_gambit.engine.models import ShopDecision
        from scarlet_gambit.engine.play_planner import PlayDecision

        def _make_buy_all_informants_shop():
            def _shop_action(st: ShopState) -> ShopDecision:
                for off in st.offers:
                    if (
                        not off.sold_out
                        and off.category == "informant"
                        and off.card_id not in {i.card_id for i in st.informants}
                        and st.clues >= off.price
                    ):
                        return ShopDecision(action="buy", slot_index=off.slot_index, reason="test_buy")
                return ShopDecision(action="next_round", reason="test_next")
            return _shop_action

        class SubsetInformantDb(CardDatabase):
            def __init__(self, cards, inf_ids: list[str]):
                super().__init__(cards)
                self._inf_ids = inf_ids

            def by_category(self, category: str):
                if category == "informant":
                    return [self.get(cid) for cid in self._inf_ids]
                return super().by_category(category)

        # --- Subcase 1: Devouring Crown + Bandit + Sacrifice (uid=101, destroy_chance=1.0) ---
        rules_sac = copy.deepcopy(self.rules)
        rules_sac["insignias"]["sacrifice"]["destroy_chance"] = 1.0
        rules_sac["economy"]["base_starting_clues"] = 40
        rules_sac["difficulties"]["I"]["regular_rounds"] = 2
        rules_sac["difficulties"]["I"]["thresholds"] = [1, 1]

        seed_deck_1 = [
            PlayingCard("A", "rose", insignia="sacrifice", uid=101),
            PlayingCard("A", "rose", insignia="sacrifice", uid=201),
            PlayingCard("K", "moon", uid=102),
            PlayingCard("Q", "feather", uid=103),
            PlayingCard("J", "snowflake", uid=104),
            PlayingCard("9", "rose", uid=105),
            PlayingCard("7", "moon", uid=106),
            PlayingCard("5", "feather", uid=107),
        ]
        trackers_1: list[DeckTracker] = []
        infs_1: dict[str, OwnedInformant] = {}

        sim1 = HeadlessSimulator(
            SubsetInformantDb(list(self.db.cards), ["inf_devouring_crown", "inf_bandit"]),
            rules_sac,
            mc_samples=10,
        )
        sim1.shop_planner.choose_action = _make_buy_all_informants_shop()

        def _play_1(st: RoundState, rng=None) -> PlayDecision:
            if st.round_num == 1:
                idx = next(i for i, c in enumerate(st.hand) if c.uid == 102)
                return PlayDecision("play", (idx,), "high_card", 15.0, "r1")
            for inf in st.informants:
                infs_1[inf.card_id] = inf
            idx = next(i for i, c in enumerate(st.hand) if c.uid == 101)
            return PlayDecision("play", (idx,), "high_card", 15.0, "r2_sac")

        sim1.play_planner.choose_action = _play_1
        with mock.patch(
            "scarlet_gambit.engine.simulator.DeckTracker.for_opponent",
            side_effect=lambda opp: (trackers_1.append(DeckTracker(list(seed_deck_1))) or trackers_1[-1]),
        ):
            res1 = sim1.simulate_run("I", "red_rose", seed=5)

        self.assertTrue(res1.won)
        self.assertIn("inf_devouring_crown", infs_1)
        self.assertIn("inf_bandit", infs_1)
        c101 = next((c for c in trackers_1[0].full_deck if c.uid == 101), None)
        self.assertIsNotNone(c101, "Devoured sacrifice card must NOT be destroyed")
        self.assertIsNone(c101.insignia)
        self.assertEqual(infs_1["inf_bandit"].scaled_chips, 0.0)
        self.assertAlmostEqual(infs_1["inf_devouring_crown"].scaled_mul_mult, 1.1, places=5)

        # --- Subcase 2: Control without Devouring Crown removes uid=101 by uid & scales Bandit +20 ---
        trackers_2: list[DeckTracker] = []
        infs_2: dict[str, OwnedInformant] = {}
        sim2 = HeadlessSimulator(
            SubsetInformantDb(list(self.db.cards), ["inf_bandit"]),
            rules_sac,
            mc_samples=10,
        )
        sim2.shop_planner.choose_action = _make_buy_all_informants_shop()

        def _play_2(st: RoundState, rng=None) -> PlayDecision:
            if st.round_num == 1:
                idx = next(i for i, c in enumerate(st.hand) if c.uid == 102)
                return PlayDecision("play", (idx,), "high_card", 15.0, "r1")
            for inf in st.informants:
                infs_2[inf.card_id] = inf
            idx = next(i for i, c in enumerate(st.hand) if c.uid == 101)
            return PlayDecision("play", (idx,), "high_card", 15.0, "r2_sac")

        sim2.play_planner.choose_action = _play_2
        with mock.patch(
            "scarlet_gambit.engine.simulator.DeckTracker.for_opponent",
            side_effect=lambda opp: (trackers_2.append(DeckTracker(list(seed_deck_1))) or trackers_2[-1]),
        ):
            res2 = sim2.simulate_run("I", "red_rose", seed=5)

        self.assertTrue(res2.won)
        self.assertIsNone(next((c for c in trackers_2[0].full_deck if c.uid == 101), None))
        # Duplicate card uid=201 with identical rank/suit/insignia must remain intact
        self.assertIsNotNone(next((c for c in trackers_2[0].full_deck if c.uid == 201), None))
        self.assertEqual(infs_2["inf_bandit"].scaled_chips, 20.0)

        # --- Subcase 3: Unicorn Crown updates uid=102 in full_deck by uid ---
        seed_deck_3 = [
            PlayingCard("K", "moon", uid=102),
            PlayingCard("K", "moon", uid=202),
            PlayingCard("Q", "feather", uid=103),
            PlayingCard("J", "snowflake", uid=104),
            PlayingCard("9", "rose", uid=105),
            PlayingCard("7", "moon", uid=106),
            PlayingCard("5", "feather", uid=107),
            PlayingCard("3", "snowflake", uid=108),
        ]
        trackers_3: list[DeckTracker] = []
        sim3 = HeadlessSimulator(
            SubsetInformantDb(list(self.db.cards), ["inf_unicorn_crown"]),
            rules_sac,
            mc_samples=10,
        )
        sim3.shop_planner.choose_action = _make_buy_all_informants_shop()

        def _play_3(st: RoundState, rng=None) -> PlayDecision:
            target_uid = 103 if st.round_num == 1 else 102
            idx = next(i for i, c in enumerate(st.hand) if c.uid == target_uid)
            return PlayDecision("play", (idx,), "high_card", 15.0, "play_target")

        sim3.play_planner.choose_action = _play_3
        with mock.patch(
            "scarlet_gambit.engine.simulator.DeckTracker.for_opponent",
            side_effect=lambda opp: (trackers_3.append(DeckTracker(list(seed_deck_3))) or trackers_3[-1]),
        ):
            res3 = sim3.simulate_run("I", "red_rose", seed=5)

        self.assertTrue(res3.won)
        c102 = next(c for c in trackers_3[0].full_deck if c.uid == 102)
        c202 = next(c for c in trackers_3[0].full_deck if c.uid == 202)
        self.assertIsNotNone(c102.insignia)
        self.assertIsNone(c202.insignia)

        # --- Subcase 4: Ouroboros Crown grants +1 discard in R2 and resets counter at R3 start ---
        rules_ouro = copy.deepcopy(self.rules)
        rules_ouro["economy"]["base_starting_clues"] = 40
        rules_ouro["difficulties"]["I"]["regular_rounds"] = 3
        rules_ouro["difficulties"]["I"]["thresholds"] = [1, 45, 1]

        seed_deck_4 = [
            PlayingCard("A", "rose", insignia="morph", uid=301),
            PlayingCard("K", "moon", insignia="morph", uid=302),
            PlayingCard("Q", "feather", insignia="morph", uid=303),
            PlayingCard("J", "snowflake", uid=304),
            PlayingCard("9", "rose", uid=305),
            PlayingCard("7", "moon", uid=306),
            PlayingCard("5", "feather", uid=307),
            PlayingCard("3", "snowflake", uid=308),
        ]
        sim4 = HeadlessSimulator(
            SubsetInformantDb(list(self.db.cards), ["inf_ouroboros_crown"]),
            rules_ouro,
            mc_samples=10,
        )
        sim4.shop_planner.choose_action = _make_buy_all_informants_shop()
        r2_discards_seq: list[int] = []
        r2_play_seq = [301, 302, 303]
        r3_counter_at_start: list[int] = []

        def _play_4(st: RoundState, rng=None) -> PlayDecision:
            if st.round_num == 1:
                idx = next(i for i, c in enumerate(st.hand) if c.uid == 304)
                return PlayDecision("play", (idx,), "high_card", 15.0, "r1")
            if st.round_num == 2:
                r2_discards_seq.append(st.discards_left)
                uid_pick = r2_play_seq[len(r2_discards_seq) - 1]
                idx = next(i for i, c in enumerate(st.hand) if c.uid == uid_pick)
                return PlayDecision("play", (idx,), "high_card", 15.0, "r2_ouro")
            ouro_inst = next(i for i in st.informants if i.card_id == "inf_ouroboros_crown")
            r3_counter_at_start.append(ouro_inst.counter)
            return PlayDecision("play", (0,), "high_card", 15.0, "r3")

        sim4.play_planner.choose_action = _play_4
        with mock.patch(
            "scarlet_gambit.engine.simulator.DeckTracker.for_opponent",
            side_effect=lambda opp: DeckTracker(list(seed_deck_4)),
        ):
            res4 = sim4.simulate_run("I", "red_rose", seed=5)

        self.assertTrue(res4.won)
        # Play 1 (16 pts, counter->1): discards stays 4; Play 2 (15 pts, total 31 < 45, counter->0, +1 discard):
        # Play 3 sees discards == 5! And after Play 3 (15 pts, total 46 >= 45, counter->1), R3 starts with counter == 0!
        self.assertEqual(r2_discards_seq, [4, 4, 5])
        self.assertEqual(r3_counter_at_start, [0])

        # --- Subcase 5: Bandit does NOT scale if card is missing from full_deck (pos is None), and uid=0 falls back cleanly ---
        seed_deck_5 = [
            PlayingCard("A", "rose", insignia="sacrifice", uid=0),
            PlayingCard("K", "moon", uid=502),
            PlayingCard("Q", "feather", uid=503),
            PlayingCard("J", "snowflake", uid=504),
            PlayingCard("9", "rose", uid=505),
            PlayingCard("7", "moon", uid=506),
            PlayingCard("5", "feather", uid=507),
            PlayingCard("3", "snowflake", uid=508),
        ]
        trackers_5: list[DeckTracker] = []
        infs_5: dict[str, OwnedInformant] = {}
        sim5 = HeadlessSimulator(
            SubsetInformantDb(list(self.db.cards), ["inf_bandit"]),
            rules_sac,
            mc_samples=10,
        )
        sim5.shop_planner.choose_action = _make_buy_all_informants_shop()

        def _play_5_missing(st: RoundState, rng=None) -> PlayDecision:
            if st.round_num == 1:
                idx = next(i for i, c in enumerate(st.hand) if c.uid == 502)
                return PlayDecision("play", (idx,), "high_card", 15.0, "r1")
            for inf in st.informants:
                infs_5[inf.card_id] = inf
            # Simulate card already absent from full_deck -> pos is None -> Bandit MUST NOT scale!
            trackers_5[0].full_deck = [c for c in trackers_5[0].full_deck if c.insignia != "sacrifice"]
            idx = next(i for i, c in enumerate(st.hand) if c.insignia == "sacrifice")
            return PlayDecision("play", (idx,), "high_card", 15.0, "r2_missing")

        sim5.play_planner.choose_action = _play_5_missing
        with mock.patch(
            "scarlet_gambit.engine.simulator.DeckTracker.for_opponent",
            side_effect=lambda opp: (trackers_5.append(DeckTracker(list(seed_deck_5))) or trackers_5[-1]),
        ):
            res5 = sim5.simulate_run("I", "red_rose", seed=5)
        self.assertTrue(res5.won)
        self.assertEqual(infs_5["inf_bandit"].scaled_chips, 0.0)

        # Control with uid=0 present in full_deck: removes by value fallback and scales Bandit +20
        trackers_6: list[DeckTracker] = []
        infs_6: dict[str, OwnedInformant] = {}
        sim6 = HeadlessSimulator(
            SubsetInformantDb(list(self.db.cards), ["inf_bandit"]),
            rules_sac,
            mc_samples=10,
        )
        sim6.shop_planner.choose_action = _make_buy_all_informants_shop()

        def _play_6_uid0(st: RoundState, rng=None) -> PlayDecision:
            if st.round_num == 1:
                idx = next(i for i, c in enumerate(st.hand) if c.uid == 502)
                return PlayDecision("play", (idx,), "high_card", 15.0, "r1")
            for inf in st.informants:
                infs_6[inf.card_id] = inf
            idx = next(i for i, c in enumerate(st.hand) if c.insignia == "sacrifice")
            return PlayDecision("play", (idx,), "high_card", 15.0, "r2_uid0")

        sim6.play_planner.choose_action = _play_6_uid0
        with mock.patch(
            "scarlet_gambit.engine.simulator.DeckTracker.for_opponent",
            side_effect=lambda opp: (trackers_6.append(DeckTracker(list(seed_deck_5))) or trackers_6[-1]),
        ):
            res6 = sim6.simulate_run("I", "red_rose", seed=5)
        self.assertTrue(res6.won)
        self.assertEqual(infs_6["inf_bandit"].scaled_chips, 20.0)
        self.assertFalse(any(c.insignia == "sacrifice" for c in trackers_6[0].full_deck))

    def test_canvassing_and_acquaintances_exact_worked_scores_scaling_morph_and_tier_order(self) -> None:
        """Canvassing (笼络) scales +50 chips on Straight + >=3 same-suit (respecting chaos/morph); Acquaintances (同谋) +3/inf; tier order 0 < 1 < 3."""
        c_canv = self.db.get("inf_canvassing")
        self.assertIsNotNone(c_canv)
        assert c_canv is not None
        self.assertEqual(c_canv.name["zh"], "笼络")
        self.assertEqual(c_canv.base_price, 5)
        self.assertTrue(c_canv.confirmed["zh"])
        self.assertFalse(c_canv.confirmed["en"])

        c_acq = self.db.get("inf_acquaintances")
        self.assertIsNotNone(c_acq)
        assert c_acq is not None
        self.assertEqual(c_acq.name["zh"], "同谋")
        self.assertEqual(c_acq.base_price, 4)
        self.assertTrue(c_acq.confirmed["zh"])
        self.assertTrue(c_acq.confirmed["en"])

        canv = OwnedInformant("inf_canvassing")

        # 1. Non-triggering High Card A-moon: base 10 + A(11) + canv base(50) = 71 chips, mult 1 -> 71
        high_card = [PlayingCard("A", "moon")]
        br_hc = self.scoring.score_play(high_card, informants=[canv], mutate_informants=True)
        self.assertEqual(br_hc.hand_type, "high_card")
        self.assertEqual(br_hc.chips, 71.0)
        self.assertEqual(br_hc.mult, 1.0)
        self.assertEqual(br_hc.total_score, 71)
        self.assertEqual(br_hc.scaling_chips_gained, 0.0)
        self.assertEqual(canv.scaled_chips, 0.0)

        # 2. Triggering Straight with 3 moon cards: 9M 8M 7M 6R 5F
        #    Base 40 + (9+8+7+6+5=35) + 50 base + 50 newly scaled = 175 chips, mult 4 -> 700
        trigger_straight = [
            PlayingCard("9", "moon"),
            PlayingCard("8", "moon"),
            PlayingCard("7", "moon"),
            PlayingCard("6", "rose"),
            PlayingCard("5", "feather"),
        ]
        br_nomut = self.scoring.score_play(trigger_straight, informants=[canv], mutate_informants=False)
        self.assertEqual(br_nomut.hand_type, "straight")
        self.assertEqual(br_nomut.chips, 175.0)
        self.assertEqual(br_nomut.mult, 4.0)
        self.assertEqual(br_nomut.total_score, 700)
        self.assertEqual(br_nomut.scaling_chips_gained, 50.0)
        self.assertEqual(canv.scaled_chips, 0.0)

        br_mut = self.scoring.score_play(trigger_straight, informants=[canv], mutate_informants=True)
        self.assertEqual(br_mut.total_score, 700)
        self.assertEqual(canv.scaled_chips, 50.0)

        # Next non-triggering hand applies 50 base + 50 persisted scaled = +100 chips -> (10 + 11 + 100) * 1 = 121
        br_after = self.scoring.score_play(high_card, informants=[canv], mutate_informants=True)
        self.assertEqual(br_after.chips, 121.0)
        self.assertEqual(br_after.total_score, 121)
        self.assertEqual(br_after.scaling_chips_gained, 0.0)
        self.assertEqual(canv.scaled_chips, 50.0)

        # 3. Negative cases (fresh canvassing)
        # 3a. Straight with max 2 same-suit (9M 8M 7R 6R 5F) -> does NOT scale
        canv_neg = OwnedInformant("inf_canvassing")
        st_two_suit = [
            PlayingCard("9", "moon"),
            PlayingCard("8", "moon"),
            PlayingCard("7", "rose"),
            PlayingCard("6", "rose"),
            PlayingCard("5", "feather"),
        ]
        br_2suit = self.scoring.score_play(st_two_suit, informants=[canv_neg], mutate_informants=True)
        self.assertIn("straight", br_2suit.contained_hands)
        self.assertEqual(br_2suit.scaling_chips_gained, 0.0)
        self.assertEqual(br_2suit.chips, 125.0)
        self.assertEqual(br_2suit.total_score, 500)
        self.assertEqual(canv_neg.scaled_chips, 0.0)

        # 3b. High Card / Flush with 3+ same-suit but NO Straight -> does NOT scale
        hc_3moon = [
            PlayingCard("A", "moon"),
            PlayingCard("K", "moon"),
            PlayingCard("9", "moon"),
            PlayingCard("4", "rose"),
            PlayingCard("2", "feather"),
        ]
        br_hc3 = self.scoring.score_play(hc_3moon, informants=[canv_neg], mutate_informants=True)
        self.assertNotIn("straight", br_hc3.contained_hands)
        self.assertEqual(br_hc3.scaling_chips_gained, 0.0)
        self.assertEqual(canv_neg.scaled_chips, 0.0)

        flush_no_st = [
            PlayingCard("A", "moon"),
            PlayingCard("K", "moon"),
            PlayingCard("9", "moon"),
            PlayingCard("4", "moon"),
            PlayingCard("2", "moon"),
        ]
        br_fl = self.scoring.score_play(flush_no_st, informants=[canv_neg], mutate_informants=True)
        self.assertEqual(br_fl.hand_type, "flush")
        self.assertNotIn("straight", br_fl.contained_hands)
        self.assertEqual(br_fl.scaling_chips_gained, 0.0)

        # 3c. Straight with 2 moon + 1 chaos (using Clemency so 4-card straight still triggers) -> chaos has NO suit!
        st_chaos = [
            PlayingCard("9", "moon"),
            PlayingCard("8", "moon"),
            PlayingCard("7", "rose"),
            PlayingCard("6", "feather"),
            PlayingCard("5", "moon", insignia="chaos"),
        ]
        br_chaos = self.scoring.score_play(
            st_chaos,
            informants=[OwnedInformant("inf_clemency"), canv_neg],
            mutate_informants=True,
        )
        self.assertIn("straight", br_chaos.contained_hands)
        self.assertEqual(br_chaos.scaling_chips_gained, 0.0)
        self.assertEqual(canv_neg.scaled_chips, 0.0)

        # 3d. Morph wild counts as any suit (without double-counting itself!)
        st_morph_1plus1 = [
            PlayingCard("9", "moon"),
            PlayingCard("8", "rose"),
            PlayingCard("7", "moon", insignia="morph"),
            PlayingCard("6", "feather"),
            PlayingCard("5", "snowflake"),
        ]
        br_m_no = self.scoring.score_play(st_morph_1plus1, informants=[canv_neg], mutate_informants=True)
        self.assertIn("straight", br_m_no.contained_hands)
        self.assertEqual(br_m_no.scaling_chips_gained, 0.0)
        self.assertEqual(canv_neg.scaled_chips, 0.0)

        st_morph_2plus1 = [
            PlayingCard("9", "moon"),
            PlayingCard("8", "moon"),
            PlayingCard("7", "rose", insignia="morph"),
            PlayingCard("6", "rose"),
            PlayingCard("5", "feather"),
        ]
        br_m_yes = self.scoring.score_play(st_morph_2plus1, informants=[canv_neg], mutate_informants=True)
        self.assertIn("straight", br_m_yes.contained_hands)
        self.assertEqual(br_m_yes.scaling_chips_gained, 50.0)
        self.assertEqual(br_m_yes.total_score, 700)
        self.assertEqual(canv_neg.scaled_chips, 50.0)

        # 4. Acquaintances (同谋): with 2 owned informants, adds +6 mult (3 * 2)
        infs_pair = [OwnedInformant("inf_canvassing"), OwnedInformant("inf_acquaintances")]
        br_acq = self.scoring.score_play(high_card, informants=infs_pair)
        # chips = 10 + 11 + 50 = 71; mult = 1 + 3*2 = 7 -> 497
        self.assertEqual(br_acq.chips, 71.0)
        self.assertEqual(br_acq.mult, 7.0)
        self.assertEqual(br_acq.total_score, 497)

        # 5. optimal_informant_order: Tier 0 (Canvassing) < Tier 1 (Acquaintances) < Tier 3 (Last Stand xMult)
        unordered = [
            OwnedInformant("inf_last_stand"),
            OwnedInformant("inf_acquaintances"),
            OwnedInformant("inf_canvassing"),
        ]
        order = self.scoring.optimal_informant_order(unordered)
        self.assertEqual([unordered[i].card_id for i in order], ["inf_canvassing", "inf_acquaintances", "inf_last_stand"])


if __name__ == "__main__":
    unittest.main()
