"""Seam 1: High-level pure strategy engine & headless simulator behavioral tests."""

from __future__ import annotations

import random
import unittest

from scarlet_gambit.data_loader import CardDatabase, load_rules
from scarlet_gambit.engine.deck_tracker import build_initial_deck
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


if __name__ == "__main__":
    unittest.main()
