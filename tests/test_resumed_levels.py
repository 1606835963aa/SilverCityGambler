"""Hand levels inferred from independently confirmed scores after a mid-run attach."""
import unittest

from scarlet_gambit.engine.models import OwnedInformant, PlayingCard
from scarlet_gambit.runner.assistant import FrameObservation
from scarlet_gambit.runner.hand_control import PendingHandAction

try:
    from tests.test_observation_contracts import Frames, runner
except ImportError:
    from test_observation_contracts import Frames, runner


class ResumedHandLevels(unittest.TestCase):
    def setUp(self):
        self.frame = FrameObservation(None, [])
        self.bot = runner(Frames(self.frame), opponent_id="lorin", difficulty="III")
        self.bot.current_round = 11
        self.owned = [
            OwnedInformant("inf_wonder_crown"),
            OwnedInformant("inf_gemini_chips_crown"),
            OwnedInformant("inf_complete_set", edition="cunning", scaled_mult=24),
            OwnedInformant("inf_acquaintances"),
            OwnedInformant("inf_last_stand"),
        ]

    def play(self, ranks, actual, *, marked=False):
        cards = tuple(PlayingCard(rank, suit, "fear" if marked else None)
                      for rank, suit in zip(ranks, ("rose", "snowflake", "moon", "rose", "feather")))
        self.bot._pending_action = PendingHandAction(
            "play", 0, 4, 3, None, (), cards, (), 1.0,
        )
        self.bot._confirm_hand_action()
        self.bot._observe_play_score(self.frame, actual)

    def test_two_different_pairs_recover_only_the_pair_level(self):
        self.bot._accept_shop_inventory(self.owned)
        self.play("77", 10230)
        self.assertEqual(self.bot.hand_levels["one_pair"], 1)
        self.play("99", 10450)
        self.assertEqual(self.bot.hand_levels["one_pair"], 3)
        self.assertEqual(self.bot.hand_levels["full_house"], 1)
        self.assertEqual(self.bot.lagers_used, 0)
        self.assertFalse(self.bot.input_sink.physical_clicks)
        self.bot.reset_run_state()
        self.assertEqual(self.bot.hand_levels["one_pair"], 1)
        self.assertIsNone(self.bot._level_recovery)

    def test_replays_use_growth_before_the_play_without_applying_it_twice(self):
        self.bot._accept_shop_inventory(self.owned)
        self.play("AAA33", 20398)
        self.assertEqual(self.bot.hand_levels["full_house"], 1)
        self.assertEqual(self.owned[2].scaled_mult, 28)
        self.play("99333", 20922)
        self.assertEqual(self.bot.hand_levels["full_house"], 2)
        self.assertEqual(self.owned[2].scaled_mult, 32)

    def test_repeated_ambiguous_or_conflicting_results_do_not_raise_levels(self):
        self.bot._accept_shop_inventory(self.owned)
        self.play("77", 10230)
        self.play("77", 10230)
        self.play("99", 10450, marked=True)
        self.play("99", 9275)
        self.play("77", 10230)
        self.assertEqual(self.bot.hand_levels["one_pair"], 1)

    def test_an_ordinary_inventory_refresh_does_not_trigger_inference(self):
        self.bot.informants = [card.clone() for card in self.owned]
        self.bot._accept_shop_inventory(self.owned)
        self.play("77", 10230)
        self.play("99", 10450)
        self.assertEqual(self.bot.hand_levels["one_pair"], 1)

    def test_verified_purchase_between_plays_invalidates_the_first_level_estimate(self):
        self.bot._accept_shop_inventory(self.owned)
        self.play("77", 10230)
        self.bot.hand_levels["one_pair"] += 1
        self.play("99", 10450)
        self.assertEqual(self.bot.hand_levels["one_pair"], 2)

    def test_an_active_run_started_from_the_menu_does_not_use_resume_evidence(self):
        self.bot._menu_opponent_confirmed = True
        self.bot._accept_shop_inventory(self.owned)
        self.assertIsNone(self.bot._level_recovery)
