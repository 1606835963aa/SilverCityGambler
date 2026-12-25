"""Compare live-style and catalog decisions using visible state only."""
from dataclasses import replace
import random
import unittest

from scarlet_gambit.data_loader import CardDatabase, load_rules
from scarlet_gambit.engine.deck_tracker import build_initial_deck
from scarlet_gambit.engine.models import (
    OpponentConfig, OwnedInformant, PlayingCard, RoundState, ShopOffer, ShopState,
)
from scarlet_gambit.engine.play_planner import PlayPlanner
from scarlet_gambit.engine.scoring import ScoringEngine, default_hand_levels
from scarlet_gambit.engine.shop_planner import ShopPlanner


class RoundSurvival(unittest.TestCase):
    def setUp(self):
        self.db = CardDatabase.load()
        self.engine = ScoringEngine(self.db)
        self.shop = ShopPlanner(self.engine, self.db)
        self.play = PlayPlanner(self.engine, mc_samples=12)
        self.opponent = OpponentConfig.from_rules(load_rules(), "alf")
        self.deck = build_initial_deck(self.opponent)
        self.levels = dict(default_hand_levels(), two_pair=2, full_house=2)
        self.rhythm = OwnedInformant("inf_rhythm_crown")
        self.pair = OwnedInformant("inf_duality_crown", fated=True)
        self.shop3 = ShopState(
            [ShopOffer(1, "inf_frugality", "informant", 5, fated=True),
             ShopOffer(2, "lager_unity", "lager", 3)], 12, [self.rhythm], self.levels, 3, 14, 1500,
            opponent=self.opponent, difficulty="III", deck_cards=self.deck, lagers_used=2,
        )
        self.shop6 = replace(
            self.shop3, clues=9, round_completed=6, next_round_target=4000,
            offers=[ShopOffer(0, "inf_professional_quaffer", "informant", 6)],
            informants=[replace(self.rhythm, scaled_chips=15), self.pair],
        )

    def test_simulator_and_live_share_the_same_remaining_discard_card(self):
        card = self.db.lookup_exact("Frugality")
        self.assertIsNotNone(card)
        self.assertIn(card, self.db.by_category("informant"))
        self.assertEqual(card.id, self.db.lookup_exact("节俭").id)
        self.assertEqual(card.base_price, 5)

    def test_immediate_scores_count_when_future_growth_would_hide_the_upgrade(self):
        decision = self.shop.choose_action(self.shop3)
        self.assertEqual((decision.action, decision.slot_index), ("buy", 1))
        self.assertEqual(self.rhythm.scaled_chips, 0)

    def test_future_income_never_pays_for_points_needed_next_round(self):
        self.assertEqual(self.shop.choose_action(self.shop6).action, "reroll")
        safe = replace(self.shop6, next_round_target=600, clues=34)
        self.assertEqual(self.shop.choose_action(safe).action, "buy")
        final = replace(safe, round_completed=13)
        self.assertNotEqual(self.shop.choose_action(final).action, "buy")
        boosted = replace(self.shop6, offers=[replace(self.shop6.offers[0], edition="fear", price=8)])
        self.assertEqual(self.shop.choose_action(boosted).action, "buy")

    def test_ineligible_offers_cannot_override_survival(self):
        for cause in (dict(price_conflict=True), dict(review_reason="unread_modifier")):
            for offer in (self.shop3.offers[0], ShopOffer(0, "seal_data_leak", "seal", 4)):
                state = replace(self.shop3, offers=[replace(offer, **cause)])
                self.assertNotEqual(self.shop.choose_action(state).action, "buy")

    def second_hand(self):
        suits = dict(m="moon", r="rose", s="snowflake", f="feather")
        hand = [PlayingCard(code[0], suits[code[1]]) for code in "Af Km 9m 9s 5m 5r 4m 2f".split()]
        seen = {(c.rank, c.suit) for c in hand} | {("Q", "snowflake"), ("Q", "feather")}
        deck = [c for c in self.deck if (c.rank, c.suit) not in seen]
        return RoundState(hand, deck, self.levels, [
            replace(self.rhythm, scaled_chips=15), OwnedInformant("inf_professional_quaffer"), self.pair,
        ], 1105, 4000, 2, 3, round_num=7, total_rounds=14, opponent=self.opponent, difficulty="III")

    def test_two_plays_left_redraw_before_spending_a_losing_pair(self):
        state = self.second_hand()
        for seed in range(5):
            decision = self.play.choose_action(state, random.Random(seed))
            self.assertEqual(decision.action, "discard")
            self.assertTrue(1 <= len(decision.indices) <= 5)
            self.assertFalse(set(decision.indices) & {2, 3})
        self.assertEqual(state.informants[0].scaled_chips, 15)
        self.assertEqual((len(state.deck_remaining), state.discards_left), (42, 3))

    def test_no_speculative_discard_when_winning_or_out_of_discards(self):
        state = self.second_hand()
        for easy in (replace(state, score_target=1800), replace(state, discards_left=0),
                     replace(state, deck_remaining=[])):
            self.assertEqual(self.play.choose_action(easy).action, "play")

    def test_confirmed_two_play_win_uses_the_right_order_for_growth(self):
        cards = [PlayingCard(r, "moon") for r in "56789"] + [
            PlayingCard("K", "rose"), PlayingCard("K", "feather"), PlayingCard("3", "feather"),
        ]
        state = replace(self.second_hand(), hand=cards, deck_remaining=[], score_current=0,
                        score_target=3000, discards_left=0)
        first = self.play.choose_action(state)
        self.assertEqual(first.hand_type, "straight_flush")
        self.assertEqual(state.informants[0].scaled_chips, 15)

    def test_lower_opening_scores_more_over_two_plays_than_the_biggest_pair(self):
        # AA is worth more immediately. The straight grows the pair by 15 x 17.
        cards = [PlayingCard(r, "moon" if i % 2 else "rose") for i, r in enumerate("34567")]
        cards += [PlayingCard("A", "moon"), PlayingCard("A", "feather"), PlayingCard("9", "rose")]
        state = replace(self.second_hand(), hand=cards, deck_remaining=[], score_current=0,
                        score_target=1720, discards_left=0)
        first = self.play.choose_action(state)
        self.assertEqual(first.hand_type, "straight")
        self.assertEqual(state.informants[0].scaled_chips, 15)

    def test_score_ceiling_respects_draws_and_discard_costs(self):
        from scarlet_gambit.engine.play_planner import final_play_ceiling
        st = replace(self.second_hand(), plays_left=1)
        self.assertEqual(final_play_ceiling(self.engine, st), 1810)
        st.informants.append(OwnedInformant("inf_frugality"))
        self.assertEqual(final_play_ceiling(self.engine, st), 2560)
        self.assertEqual(final_play_ceiling(self.engine, replace(st, discards_left=0)), 1810)
        self.assertIsNone(final_play_ceiling(self.engine, replace(st, deck_insignia_count=1)))
        st.informants.append(OwnedInformant("inf_gale_crown"))
        self.assertIsNone(final_play_ceiling(self.engine, st))
