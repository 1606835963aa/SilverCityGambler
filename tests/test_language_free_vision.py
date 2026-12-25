"""Replay the same screen geometry with no language pack, broken labels and missing references."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from scarlet_gambit.data_loader import CardDatabase, load_all_locales
from scarlet_gambit.engine.models import automated_offers
from scarlet_gambit.runner.assistant import FrameObservation, RunnerConfig, ScarletGambitAssistant
from scarlet_gambit.runner.input_driver import FakeInputSink
from scarlet_gambit.runner.state_machine import parse_hud_snapshot
from scarlet_gambit.vision.cards_vision import load_rgb_image
from scarlet_gambit.vision.coordinates import SHOP_SLOT_BOXES, SHOP_PORTRAIT_REL
from scarlet_gambit.vision.shop_vision import CardIconBank, HudDigitBank, parse_shop_offers


def line(text, x, y, w=80):
    return {"text": text, "words": [{"text": text, "x": x, "y": y, "w": w, "h": 18}]}


def artwork(cid):
    a, b, c, d = SHOP_PORTRAIT_REL
    png = Path(__file__).resolve().parents[1] / "data" / "card_icons" / (cid + ".png")
    return cv2.resize(load_rgb_image(png), (c-a, d-b))


class ShopArt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = CardDatabase.load()
        cls.bank = CardIconBank.load()
        cls.digits = HudDigitBank.load()
        cls.locales = list(load_all_locales().values())

    def setUp(self):
        self.frame = np.zeros((1080, 1920, 3), np.uint8)
        self.x, self.y = SHOP_SLOT_BOXES[0][:2]

    def put(self, cid, price):
        x, y = self.x, self.y
        a, b, c, d = SHOP_PORTRAIT_REL
        self.frame[y+b:y+d, x+a:x+c] = artwork(cid)
        if price:
            for i, digit in enumerate(str(price)):
                mask = self.digits.features[self.digits.labels.index(digit)] > .45
                left = x + 381 + i * 11
                self.frame[y+187:y+205, left:left+14][mask] = (235, 231, 225)
            self.frame[y+188:y+201, x+362:x+375] = (124, 42, 47)
            self.frame[y+185:y+206, x+411:x+413] = (208, 201, 186)

    def read(self, titles=(), body="", extra=(), locales=None):
        lines = [line(t, self.x+150+90*i, self.y+17) for i, t in enumerate(titles)]
        if body:
            lines.append(line(body, self.x+150, self.y+78))
        return parse_shop_offers(lines + list(extra), self.db, self.locales if locales is None else locales,
                                 self.frame, self.bank, self.digits)[0]

    def test_nonlexical_identity_with_no_title_foreign_title_and_broken_title(self):
        self.put("lager_unity", 3)
        for title in ((), ("UnityI", "Lager"), ("■□△",), ("무작위",), ("Ρόφημα",), ("飲み物",)):
            with self.subTest(title=title):
                offer = self.read(title, locales=[])
                self.assertEqual((offer.card_id, offer.price), ("lager_unity", 3))
                self.assertFalse(automated_offers([offer])[0].sold_out)
                self.assertFalse(offer.sold_out_confirmed)

    def test_name_join_works_without_a_picture_and_preserves_the_body(self):
        rows = [line("Unity", self.x+149, self.y+17), line("Lager", self.x+231, self.y+15),
                line("3 Purchase", self.x+355, self.y+184)]
        self.assertEqual(parse_shop_offers(rows, self.db, self.locales)[0].card_id, "lager_unity")
        rows.append(line("Upgrade Straight: +30 Chips, +3 Integrity", self.x+152, self.y+48))
        self.assertIsNone(parse_shop_offers(rows, self.db, self.locales)[0].card_id)

    def test_known_conflicting_effect_or_title_is_not_spent_on(self):
        self.put("lager_unity", 3)
        for offer in [self.read(("Golden Lager",)), self.read((), "Upgrade Straight: +30 Chips, +3 Integrity"),
                      self.read((), "Sold Out")]:
            self.assertTrue(offer.card_id is None or automated_offers([offer])[0].sold_out)
        self.assertTrue(self.read((), "Sold Out").sold_out_confirmed)

    def test_no_invented_price_or_purchase_from_an_empty_button(self):
        self.put("lager_unity", None)
        for off in (self.read(), self.read(("Unity Lager",))):
            self.assertTrue(off.card_id is None or automated_offers([off])[0].sold_out)
            self.assertFalse(off.sold_out_confirmed)
        self.put("lager_unity", 4)
        self.assertTrue(automated_offers([self.read()])[0].sold_out)

    def test_faint_digit_and_scaled_divider_can_confirm_price_together(self):
        self.put("lager_unity", 3)
        button = self.frame[self.y+182:self.y+208, self.x+381:self.x+416]
        button[button > 140] = 128
        button[:, 30:32] = (108, 105, 99)
        self.assertTrue(self.read().purchasable)
        button[:, 30:32] = 0
        self.assertFalse(self.read().purchasable)

    def test_a_detached_stroke_must_not_be_dropped_from_the_price(self):
        self.put("inf_wax_collector", 7)
        patch = self.frame[self.y+182:self.y+208, self.x+381:self.x+408]
        patch[:, 6:] = patch[:, :-6].copy()
        patch[:, :6] = 0
        self.assertEqual(self.digits.read_shop_price(self.frame, self.x, self.y), 7)
        patch[6:11, 1:4] = 232
        self.assertIsNone(self.digits.read_shop_price(self.frame, self.x, self.y))

    def test_a_faint_two_digit_price_needs_two_complete_readings(self):
        self.put("inf_refreshing_approach", 10)
        patch = self.frame[self.y+182:self.y+208, self.x+381:self.x+408]
        patch[:] = np.where(patch > 140, 133, 120)
        self.assertEqual(self.digits.read_shop_price(self.frame, self.x, self.y), 10)
        patch[patch == 133] = 129
        self.assertIsNone(self.digits.read_shop_price(self.frame, self.x, self.y))

    def test_hidden_reference_is_rejected_even_for_similar_crowns(self):
        for idx, cid in enumerate(self.bank.card_ids):
            with self.subTest(card=cid):
                img = artwork(cid)
                exact = self.bank.match(img)
                self.assertTrue(exact["ok"])
                self.assertEqual(exact["card_id"], cid)
                keep = [i for i in range(len(self.bank.card_ids)) if i != idx]
                reduced = CardIconBank(self.bank.features[keep], [self.bank.card_ids[i] for i in keep],
                                       [self.bank.categories[i] for i in keep])
                self.assertFalse(reduced.match(img)["ok"])

    def test_catalog_artwork_covers_cards_with_long_or_translated_descriptions(self):
        for cid in ("inf_kinship_and_love", "inf_silver_growth", "inf_leap", "inf_alliance", "seal_ingratiation"):
            self.assertIn(cid, self.bank.card_ids)

    def test_every_catalog_portrait_works_without_a_language_pack(self):
        for cid in self.bank.card_ids:
            with self.subTest(card=cid):
                self.frame[:] = 0
                price = self.db.get(cid).base_price
                self.put(cid, price)
                for titles in ((), ("???",), ("XYZ", "Ωλφα")):
                    offer = self.read(titles, locales=[])
                    self.assertEqual((offer.card_id, offer.price), (cid, price))
                    self.assertFalse(offer.sold_out)

    def test_the_deal_has_a_seven_clue_price_without_an_edition(self):
        self.put("inf_the_deal", 7)
        offer = self.read(locales=[])
        self.assertEqual((offer.card_id, offer.price, offer.edition), ("inf_the_deal", 7, None))
        self.assertTrue(offer.purchasable)

    def test_art_identifies_growth_cards_but_cannot_supply_current_totals(self):
        for cid in ("inf_assassin", "inf_refreshing_approach", "inf_lurker"):
            with self.subTest(card=cid):
                self.frame[:] = 0
                self.put(cid, self.db.get(cid).base_price)
                offer = self.read(locales=[])
                self.assertEqual(offer.card_id, cid)
                self.assertTrue(offer.identified_by_art)
                self.assertFalse(offer.sold_out)
                self.assertEqual(offer.review_reason, "unread_growth")
                self.assertFalse(offer.purchasable)
                self.assertTrue(automated_offers([offer])[0].sold_out)

    def test_reviewed_slot_installs_only_the_portrait_and_rejects_duplicate_art(self):
        from tools.build_templates import add_reviewed_slot
        self.put("lager_unity", 3)
        with tempfile.TemporaryDirectory() as location:
            folder = Path(location)
            slot = folder / "slot.png"
            x, y, right, bottom = SHOP_SLOT_BOXES[0]
            slot.write_bytes(cv2.imencode(".png", self.frame[y:bottom, x:right, ::-1])[1].tobytes())
            assets = folder / "data"
            add_reviewed_slot(self.db, "lager_unity", slot, assets)
            thumb = load_rgb_image(assets / "card_icons/lager_unity.png")
            self.assertEqual(thumb.shape, (128, 96, 3))
            index = json.loads((assets / "templates/card_icons_index.json").read_text(encoding="utf-8"))
            bank = CardIconBank.load(assets / "templates/card_icons.npz")
            self.assertEqual(bank.card_ids, [item["id"] for item in index])
            self.assertEqual(bank.match(artwork("lager_unity"))["card_id"], "lager_unity")
            with self.assertRaises(ValueError):
                add_reviewed_slot(self.db, "lager_golden", slot, assets)
            with self.assertRaises(ValueError):
                add_reviewed_slot(self.db, "inf_privilege", slot, assets)
            self.assertEqual(len(list((assets / "card_icons").glob("*.png"))), 1)

    def test_unknown_language_cannot_erase_a_modifier(self):
        self.put("inf_privilege", 6)
        self.frame[self.y+74:self.y+76, self.x+150:self.x+482] = (53, 43, 35)
        unknown = self.read(("◇◇◇",), "??? +50", locales=[])
        self.assertEqual(unknown.card_id, "inf_privilege")
        self.assertTrue(automated_offers([unknown])[0].sold_out)
        known = self.read(("◇◇◇",), "Fear: +50 Chips")
        self.assertEqual((known.card_id, known.edition), ("inf_privilege", "fear"))
        self.assertFalse(automated_offers([known])[0].sold_out)

    def test_badge_number_needs_agreeing_price_and_its_own_panel(self):
        self.put("inf_privilege", 6)
        self.frame[self.y+74:self.y+76, self.x+150:self.x+482] = (53, 43, 35)
        for text, expected in (("◆: +50 ☆", "fear"), ("◆: +10 ☆", None), ("◆: +50 +10", None)):
            with self.subTest(text=text):
                off = self.read(("◆◆◆",), extra=[line(text, self.x+150, self.y+96)], locales=[])
                self.assertEqual(off.edition, expected)
                self.assertEqual(off.purchasable, bool(expected))
        body = self.read(("◆◆◆",), extra=[line("◆: +50", self.x+150, self.y+40)], locales=[])
        self.assertIsNone(body.edition)
        self.assertFalse(body.purchasable)

    def test_fate_can_coexist_with_a_separate_slot_bonus(self):
        self.put("inf_synergy_crown", 9)
        self.frame[self.y+86:self.y+88, self.x+150:self.x+482] = (53, 43, 35)
        fate = line("Fate: Cannot be sold or destroyed.", self.x+150, self.y+128)
        for text in ("Fervour: +1 Informant Limit.", "◆: +1 ☆"):
            with self.subTest(text=text):
                extra = [line(text, self.x+150, self.y+98), fate]
                off = self.read(extra=extra, locales=[])
                self.assertEqual((off.card_id, off.edition, off.fated), ("inf_synergy_crown", "ecstatic", True))
                self.assertTrue(off.purchasable)
        bad = self.read(extra=[line("◆: +10 ☆", self.x+150, self.y+98), fate], locales=[])
        self.assertFalse(bad.purchasable)

    def test_art_changing_every_frame_never_authorizes_a_purchase(self):
        class Source:
            def capture(inner, lang):
                return FrameObservation(self.frame, [line("桌边服务", 430, 220), line("9", 355, 55)])

        bot = ScarletGambitAssistant(RunnerConfig(save_unknown_cards=False, click_delay_ms=0),
                                     Source(), FakeInputSink(), logger=lambda _: None)
        for cid in ("lager_unity", "lager_golden", "lager_unity"):
            self.put(cid, 3)
            self.assertNotEqual(bot.step_once(), "shop_buy")
        self.assertIsNone(bot._pending_buy_offer)

    def test_absent_title_does_not_convert_a_wrong_price_to_a_catalog_price(self):
        self.put("inf_gale_crown", 4)
        off = self.read()
        self.assertFalse(off.purchasable)
        self.assertEqual(off.price, 4)

    def test_visual_identity_does_not_need_a_translation_for_informants(self):
        self.put("inf_gale_crown", 5)
        off = self.read(("陌生文字",), "◆ ◆ ◆", locales=[])
        self.assertEqual(off.card_id, "inf_gale_crown")
        self.assertFalse(automated_offers([off])[0].sold_out)

    def test_layout_recovers_shop_without_translated_buttons_and_checks_twice(self):
        self.put("lager_unity", 3)
        self.frame[945:988, 1068:1322] = (240, 228, 201)
        self.frame[955:978, 589:611] = (127, 46, 60)
        mask = self.digits.features[self.digits.labels.index("9")] > .45
        self.frame[52:70, 354:368][mask] = 230

        class Source:
            def capture(inner, lang):
                return FrameObservation(self.frame, [])

        bot = ScarletGambitAssistant(RunnerConfig(save_unknown_cards=False, click_delay_ms=0),
                                     Source(), FakeInputSink(), logger=lambda _: None)
        self.assertEqual(bot.step_once(), "shop_waiting_settle")
        self.assertFalse(bot.input_sink.physical_clicks)
        self.assertEqual(bot.step_once(), "shop_buy")
        self.assertEqual(bot._pending_buy_offer.card_id, "lager_unity")

    def test_layout_needs_independent_evidence_away_from_the_card(self):
        self.put("lager_unity", 3)
        class Source:
            def capture(inner, lang):
                return FrameObservation(self.frame, [])

        bot = ScarletGambitAssistant(RunnerConfig(save_unknown_cards=False, click_delay_ms=0),
                                     Source(), FakeInputSink(), logger=lambda _: None)
        for _ in range(3):
            self.assertFalse(bot.step_once().startswith("shop_"))
        self.assertFalse(bot.input_sink.physical_clicks)


class NumericHud(unittest.TestCase):
    def test_unlabelled_transition_counters_are_scoped_to_the_banner(self):
        lines = [line("??? 7/14", 400, 568), line("4.000", 1575, 521)]
        hud = parse_hud_snapshot(lines, "round_banner")
        self.assertEqual((hud.round_num, hud.total_rounds, hud.score_target), (7, 14, 4000))
        self.assertIsNone(parse_hud_snapshot(lines, "in_game").score_target)

    def test_counters_use_shape_and_position_not_a_dictionary(self):
        lines = [line("第７／１４", 1640, 78), line("◆ 1 105", 1540, 147),
                 line("■ 4,000", 1760, 147), line("???(3)", 640, 680),
                 line("???(2)", 1180, 680), line("??? 2/6", 280, 133), line("??? 0/2", 1540, 337)]
        hud = parse_hud_snapshot(lines, "in_game")
        self.assertEqual((hud.round_num, hud.total_rounds, hud.score_current, hud.score_target), (7, 14, 1105, 4000))
        self.assertEqual((hud.plays_left, hud.discards_left, hud.informants_owned, hud.seals_owned), (2, 3, 2, 0))
        for state in ("unknown", "failure", "clear_rewards"):
            self.assertIsNone(parse_hud_snapshot(lines, state).plays_left)

    def test_labels_outside_their_boxes_or_conflicting_digits_do_not_create_state(self):
        lines = [line("??? (3)", 640, 180), line("??? 2/6", 580, 132),
                 line("? 5 000", 1760, 147), line("? 4000", 1760, 147)]
        hud = parse_hud_snapshot(lines, "in_game")
        self.assertEqual((hud.discards_left, hud.informants_owned, hud.score_target), (None, None, None))


class RoundPanels(unittest.TestCase):
    def test_only_stable_plain_continue_panels_advance_without_labels(self):
        class Source:
            def capture(inner, lang):
                return FrameObservation(frame, [])

        for expected in ("banner_continue", "victory_continue"):
            frame = np.zeros((1080, 1920, 3), np.uint8)
            frame[940:995, 525:1390] = (99, 64, 27)
            frame[950:972, 930:958] = (184, 179, 159)
            frame[568:589, 417:452] = (211, 200, 184)
            for x in (320, 550):
                frame[574:580, x:x+10] = (174, 158, 133)
            if expected == "banner_continue":
                frame[438:475, 262:324] = (44, 19, 26)
                frame[590:615, 1596:1620] = (119, 39, 49)
            else:
                frame[438:475, 262:324] = (96, 68, 25)
                frame[448:469, 1564:1585] = (119, 39, 49)
            bot = ScarletGambitAssistant(RunnerConfig(save_unknown_cards=False, click_delay_ms=0),
                                         Source(), FakeInputSink(), logger=lambda _: None)
            self.assertEqual(bot.step_once(), "waiting_round_panel")
            self.assertFalse(bot.input_sink.physical_clicks)
            self.assertEqual(bot.step_once(), expected)
            before = list(bot.input_sink.physical_clicks)
            frame[950:980, 605:710] = 0
            frame[950:980, 1180:1286] = 0
            for _ in range(3):
                self.assertEqual(bot.step_once(), "unknown")
            self.assertEqual(bot.input_sink.physical_clicks, before)
