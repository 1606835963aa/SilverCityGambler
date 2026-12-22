"""Growth rules must preserve the difference between a measured value and a forecast."""
from __future__ import annotations

from dataclasses import replace
from random import Random
import unittest

from scarlet_gambit.data_loader import CardDatabase, load_all_locales
from scarlet_gambit.engine.deck_tracker import DeckTracker
from scarlet_gambit.engine.models import OwnedInformant, PlayingCard, ShopState
from scarlet_gambit.engine.scoring import ScoringEngine, default_hand_levels
from scarlet_gambit.engine.shop_planner import ShopPlanner
from scarlet_gambit.vision.coordinates import SHOP_SLOT_BOXES
from scarlet_gambit.vision.shop_vision import parse_informant_popup, parse_shop_offers

try:
    from tests.test_observation_contracts import Frames, HAND, combat, line, make_readable_hand_frame, runner
except ImportError:
    from test_observation_contracts import Frames, HAND, combat, line, make_readable_hand_frame, runner


DECK = "牌组中每有2张印记传闻 ×0.15可信度"
EVENT = "每成功触发1次契机印记，这名知情者获得 ×0.2可信度"
REROLL = "每在桌边服务中更换一次商品，这名知情者 获得 +20传闻 x0.1可信度"


def row(text, x, y):
    return {"text": text, "words": [{"text": text, "x": x, "y": y, "w": 90, "h": 20}]}


def popup_lines(title, body, current):
    return [row(title, 440, 305), row(body, 440, 342), row(current, 440, 390)]


class GrowthEvidence(unittest.TestCase):
    def setUp(self):
        self.db = CardDatabase.load()
        self.locales = list(load_all_locales().values())
        self.engine = ScoringEngine(self.db)
        self.planner = ShopPlanner(self.engine, self.db)

    def offer(self, rule, current, title="新知情者"):
        x, y = SHOP_SLOT_BOXES[0][:2]
        lines = [row(title, x + 145, y + 16), row(rule, x + 145, y + 55),
                 row(current, x + 145, y + 105), row("6购买", x + 360, y + 184)]
        return parse_shop_offers(lines, self.db, self.locales)[0]

    def state(self, offer):
        return ShopState(offers=[offer], clues=20, informants=[], hand_levels=default_hand_levels(),
                         round_completed=1, total_rounds=6, next_round_target=300, reroll_cost=30)

    def test_observed_values_are_instance_data_and_drive_purchase(self):
        for rule in (DECK, EVENT):
            with self.subTest(rule=rule):
                weak = self.offer(rule, "当前可信度×1")
                strong = self.offer(rule, "当前可信度×1.6")
                self.assertIsNotNone(strong.card_id)
                self.assertEqual(weak.card_id, strong.card_id)
                self.assertEqual((weak.observed_multiplier, strong.observed_multiplier), (1, 1.6))
                self.assertNotEqual(self.planner.choose_action(self.state(weak)).action, "buy")
                self.assertEqual(self.planner.choose_action(self.state(strong)).action, "buy")
                for v in (None, 1.13, 0.2, float("inf")):
                    unsafe = replace(strong, observed_multiplier=v)
                    self.assertNotEqual(self.planner.choose_action(self.state(unsafe)).action, "buy")
                owned = strong.as_informant()
                self.assertEqual(owned.scaled_mul_mult, 1.6)
                for _ in range(3):
                    br = self.engine.score_play([PlayingCard("A", "moon")], informants=[owned], mutate_informants=True)
                    self.assertAlmostEqual(br.mult, 1.6)
                    self.assertAlmostEqual(owned.scaled_mul_mult, 1.6)

    def test_missing_partial_or_impossible_reading_has_no_authority(self):
        for rule, reading in [(EVENT, ""), (EVENT, "当前可信度+6"), (EVENT, "当前可信度x1.5"),
                              (EVENT, "当前可信度x1.4 当前可信度x1.6"), (DECK, "当前可信度x1.4"),
                              (DECK, "当前可信度x1.6?"), (DECK.replace("0.15", "0.00"), "当前可信度x1")]:
            with self.subTest(rule=rule, reading=reading):
                self.assertIsNone(self.offer(rule, reading).card_id)
                self.assertIsNone(parse_informant_popup(popup_lines("无效读数", rule, reading), self.db, self.locales))

    def test_complete_deck_counts_marked_cards_including_repeated_types_and_can_shrink(self):
        off = self.offer(DECK, "当前可信度x1.6")
        self.assertIsNotNone(off.card_id)
        owned = off.as_informant()
        for n, expected in [(0, 1), (1, 1), (2, 1.15), (3, 1.15), (4, 1.3), (2, 1.15), (None, 1.6)]:
            br = self.engine.score_play([PlayingCard("A", "rose")], informants=[owned],
                                        deck_insignia_count=n, deck_insignia_types=1)
            self.assertAlmostEqual(br.mult, expected)
            self.assertEqual(owned.scaled_mul_mult, 1.6)
        deck = [PlayingCard(rank, "rose", "fear", uid=i) for i, rank in enumerate("2357")]
        tracker = DeckTracker(deck)
        tracker.draw(3)
        self.assertEqual(tracker.insignia_type_count, 1)
        self.assertEqual(tracker.full_deck_insignia_count, 4)
        self.assertNotEqual(self.planner.choose_action(replace(self.state(replace(off, observed_multiplier=None)),
                                                              deck_cards=deck)).action, "buy")
        complete = replace(self.state(replace(off, observed_multiplier=None)), deck_cards=deck,
                           deck_insignia_count=len(deck))
        self.assertEqual(self.planner.choose_action(complete).action, "buy")

    def test_visible_card_addition_growth_is_not_an_automatic_future_gain(self):
        text = "每向牌组中添加1张传闻，这名知情者获得 x0.2可信度"
        for title in ("博爱", "新增长规则"):
            with self.subTest(title=title):
                offer = self.offer(text, "当前可信度X1", title)
                self.assertEqual(offer.observed_multiplier, 1.0)
                self.assertNotEqual(self.planner.choose_action(self.state(offer)).action, "buy")
                grown = self.offer(text, "当前可信度X1.6", title)
                self.assertEqual(grown.as_informant().scaled_mul_mult, 1.6)
                self.assertEqual(self.planner.choose_action(self.state(grown)).action, "buy")
        self.assertIsNone(self.offer(text, "当前可信度X1.5", "博爱").card_id)

    def test_deck_shortfall_is_additive_and_not_a_count_of_cards_drawn(self):
        text = "当前牌组每比完整牌组少1张 +10可信度"
        zero = self.offer(text, "当前可信度 +0", title="刺客")
        grown = self.offer(text, "当前可信度 +20", title="刺客")
        self.assertIsNotNone(zero.card_id)
        self.assertEqual(zero.card_id, grown.card_id)
        self.assertIsNone(self.offer(text, "当前可信度x20").card_id)
        self.assertIsNone(self.offer(text, "当前可信度+12").card_id)
        self.assertNotEqual(self.planner.choose_action(self.state(zero)).action, "buy")
        self.assertEqual(self.planner.choose_action(self.state(grown)).action, "buy")
        owned = grown.as_informant()
        self.assertEqual((owned.scaled_mult, owned.scaled_mul_mult), (20, 1))
        deck = DeckTracker([PlayingCard(r, "rose") for r in "23456"])
        cards = deck.draw(1)
        self.assertEqual(deck.deck_shortfall, 0)
        for missing, expected in ((None, 21), (0, 1), (2, 21), (1, 11)):
            br = self.engine.score_play(cards, informants=[owned], deck_shortfall=missing)
            self.assertEqual(br.mult, expected)
        deck.full_deck.pop()
        self.assertEqual(deck.deck_shortfall, 1)
        popup = parse_informant_popup(popup_lines("刺客", text, "当前可信度 +30"), self.db, self.locales)
        self.assertEqual((popup.card_id, popup.scaled_mult), (zero.card_id, 30))

    def test_observed_success_and_simulated_chance_are_separate(self):
        off = self.offer(EVENT, "当前可信度x1.2", title="任意新名")
        self.assertIsNotNone(off.card_id)
        owned = off.as_informant()
        cards = [PlayingCard("A", "moon", "opportunity")]
        for _ in range(5):
            self.engine.score_play(cards, informants=[owned], mutate_informants=True)
            self.assertEqual(owned.scaled_mul_mult, 1.2)
        self.engine.apply_insignia_triggered([owned], "fear", 1)
        self.engine.apply_insignia_triggered([owned], "opportunity", 0)
        self.assertEqual(owned.scaled_mul_mult, 1.2)
        self.engine.apply_insignia_triggered([owned], "opportunity", 2)
        self.assertAlmostEqual(owned.scaled_mul_mult, 1.6)
        self.assertEqual(self.engine.score_play(cards, informants=[owned], expected_value_mode=False).mult, 1.6)

    def test_verified_reroll_updates_both_current_totals_once(self):
        offer = self.offer(REROLL, "当前传闻+20 当前可信度×1", title="好事之徒")
        self.assertIsNotNone(offer.card_id)
        inst = offer.as_informant()
        self.assertEqual((inst.scaled_chips, inst.scaled_mul_mult), (20, 1))
        cards = [PlayingCard("A", "moon")]
        for _ in range(3):
            self.assertEqual(self.engine.score_play(cards, informants=[inst], mutate_informants=True).total_score, 41)
        self.engine.apply_shop_reroll([inst])
        self.assertEqual((inst.scaled_chips, inst.scaled_mul_mult), (40, 1.1))
        self.assertEqual(self.engine.score_play(cards, informants=[inst]).total_score, 67)
        popup = parse_informant_popup(popup_lines("好事之徒", REROLL, "当前传闻+60 当前可信度×1.2"),
                                     self.db, self.locales)
        self.assertEqual((popup.card_id, popup.scaled_chips, popup.scaled_mul_mult), (inst.card_id, 60, 1.2))
        for incomplete in ("当前可信度x1", "当前传闻+20", "当前传闻+25 当前可信度x1.1",
                           "当前传闻+20 当前可信度v1.7", "当前传闻+20 当前传闻+40 当前可信度x1"):
            self.assertIsNone(self.offer(REROLL, incomplete).card_id)
        self.assertIsNone(self.offer(EVENT, "当前可信度v1").card_id)

    def test_shop_measurements_cannot_be_replaced_by_unrelated_units(self):
        for text in ("当前传闻+20 当前可信度1", "当前传闻+20 当前可信度¥1", "当前传闻+20 当前可信度v1"):
            offer = self.offer(REROLL, text, title="好事之徒")
            self.assertIsNone(offer.card_id)
        self.assertIsNone(self.offer(EVENT, "当前可信度1").card_id)
        self.assertIsNone(self.offer(EVENT, "当前秘密线索+0").card_id)
        drink = "本局每饮用过1瓶拉格汽水，回合结束时获 得1则秘密线索"
        self.assertEqual(self.offer(drink, "当前秘密线索+0", "职业酒客").card_id, "inf_professional_quaffer")
        flat = self.offer("回合结束时获得4则秘密线索。", "", "白银生长")
        self.assertIsNotNone(flat.card_id)
        self.assertEqual(self.engine.apply_round_end([flat.as_informant()], plays_used=2, discards_left=2,
                                                     lagers_used=0), 4)

    def test_missing_shop_price_is_read_from_the_button_not_from_a_prior_instance(self):
        import numpy as np
        from scarlet_gambit.vision.shop_vision import HudDigitBank

        x, y = SHOP_SLOT_BOXES[0][:2]
        lines = [row("新知情者", x + 145, y + 16), row(EVENT, x + 145, y + 55),
                 row("当前可信度x1.6", x + 145, y + 105), row("购买", x + 360, y + 184)]
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        digits = HudDigitBank.load()
        mask = digits.features[digits.labels.index("6")] > .45
        frame[y + 187:y + 205, x + 381:x + 395][mask] = (157, 70, 47)
        offer = parse_shop_offers(lines, self.db, self.locales, frame, digit_bank=digits)[0]
        self.assertEqual(offer.price, 6)
        self.assertFalse(offer.price_conflict)
        frame[:] = 0
        unknown = parse_shop_offers(lines, self.db, self.locales, frame, digit_bank=digits)[0]
        self.assertTrue(unknown.price_conflict)

    def test_simulated_chance_samples_only_resolved_scoring_triggers(self):
        offer = self.offer(EVENT, "当前可信度x1")
        card = PlayingCard("3", "moon", "opportunity")
        for seed, stacks in ((0, 1.0), (1, 1.2)):
            rng = Random(seed)
            owned = offer.as_informant()
            self.engine.score_play([card], informants=[owned], chance_rng=rng)
            self.assertEqual(rng.getstate(), Random(seed).getstate())
            self.engine.score_play([card], informants=[owned], chance_rng=rng, mutate_informants=True)
            self.assertAlmostEqual(owned.scaled_mul_mult, stacks)
        for cards, others in (([card, PlayingCard("K", "moon")], []),
                              ([card], [OwnedInformant("inf_devouring_crown")])):
            owned = offer.as_informant()
            rng = Random(1)
            self.engine.score_play(cards, informants=[owned] + others, chance_rng=rng, mutate_informants=True)
            self.assertEqual(owned.scaled_mul_mult, 1)
            self.assertEqual(rng.getstate(), Random(1).getstate())

    def test_different_step_threshold_and_language_share_the_same_semantics(self):
        for zh, en, reading in [
            ("牌组中每有3张印记传闻 ×0.25可信度",
             "Gains x0.25 Integrity for every 3 Insignia cards in your deck", "1.5"),
            ("每成功触发1次契机印记，这名知情者获得×0.1可信度",
             "Gains x0.1 Integrity each time an Opportunity Insignia successfully triggers", "1.3"),
        ]:
            a = self.offer(zh, "当前可信度x" + reading)
            b = self.offer(en, "Current Integrity x" + reading)
            self.assertIsNotNone(a.card_id)
            self.assertEqual(a.card_id, b.card_id)
            self.assertEqual(a.observed_multiplier, b.observed_multiplier)

    def combat_runner(self, rule, readings, *, dry_run=False):
        name = "新知情者"
        offer = self.offer(rule, "当前可信度x1.6", title=name)
        frame = combat(make_readable_hand_frame(HAND))
        frame.ocr_lines.append(line("知情者1/5", 270, 160))
        src = Frames(frame)
        src.capture_rgb = lambda: frame.frame_rgb
        samples = iter(readings)
        src.recognize_informant_popup = lambda image, cy: next(samples, [])
        bot = runner(src, dry_run=dry_run)
        bot.card_db.register_dynamic(self.db.get(offer.card_id))
        bot.informants = [offer.as_informant()]
        bot.current_round = 4
        return bot

    def test_live_read_requires_the_same_slot_and_two_matching_totals(self):
        def seen(value, title="新知情者"):
            return popup_lines(title, EVENT, "当前可信度×" + value)

        bot = self.combat_runner(EVENT, [seen("1.8"), seen("2"), seen("2")])
        self.assertEqual(bot.step_once(), "growth_refreshed")
        self.assertAlmostEqual(bot.informants[0].scaled_mul_mult, 2)
        self.assertNotEqual(bot.step_once(), "growth_refreshed")
        clicks = [a.reason for a in bot.input_sink.actions if a.kind == "click"]
        self.assertEqual(clicks.count("growth_inspect_0"), 1)
        self.assertEqual(clicks.count("dismiss_informant_popup"), 1)
        for samples in ([seen("1.8", "另一张")] * 3, [seen("1.4")] * 3, [seen("1.8"), seen("2"), []]):
            bot = self.combat_runner(EVENT, samples)
            self.assertEqual(bot.step_once(), "growth_unconfirmed")
            self.assertAlmostEqual(bot.informants[0].scaled_mul_mult, 1.6)
            self.assertNotEqual(bot.step_once(), "growth_unconfirmed")

    def test_deck_multiplier_may_fall_and_dry_run_never_opens_popups(self):
        samples = [popup_lines("新知情者", DECK, "当前可信度×1.15")] * 2
        bot = self.combat_runner(DECK, samples)
        self.assertEqual(bot.step_once(), "growth_refreshed")
        self.assertAlmostEqual(bot.informants[0].scaled_mul_mult, 1.15)
        bot = self.combat_runner(DECK, [], dry_run=True)
        bot.step_once()
        self.assertFalse([a for a in bot.input_sink.actions if "inspect" in a.reason or "popup" in a.reason])

    def test_full_inventory_rebuild_also_requires_stable_growth(self):
        from scarlet_gambit.runner.state_sync import inspect_owned_informants_in_shop
        src = [popup_lines("新知情者", EVENT, "当前可信度×" + x) for x in ("1.6", "1.8", "2")]
        bot = self.combat_runner(EVENT, src)
        rebuilt = inspect_owned_informants_in_shop(
            hud_owned=1, existing_informants=bot.informants, input_sink=bot.input_sink,
            capture_rgb=bot.frame_source.capture_rgb, recognize_popup=bot.frame_source.recognize_informant_popup,
            card_db=bot.card_db, locales=self.locales, park_cursor=lambda: None,
        )
        self.assertIsNone(rebuilt)

    def test_unreadable_deck_growth_is_not_spent_or_used_as_current(self):
        bot = self.combat_runner(DECK, [[], [], []])
        self.assertEqual(bot.step_once(), "growth_unconfirmed")
        self.assertTrue(bot.informants[0].growth_unconfirmed)
        self.assertEqual(bot.informants[0].scaled_mul_mult, 1.6)
        result = self.engine.score_play([PlayingCard("A", "moon")], informants=bot.informants)
        self.assertEqual(result.mult, 1.0)
