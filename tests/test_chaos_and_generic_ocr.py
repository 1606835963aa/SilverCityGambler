"""Chaos fault-injection tests, generic card compiler tests, and HybridOcrEngine seam tests."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scarlet_gambit.data_loader import CardDatabase, load_all_locales, load_rules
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
from scarlet_gambit.runner.assistant import FrameObservation, RunnerConfig, ScarletGambitAssistant
from scarlet_gambit.runner.input_driver import FakeInputSink
from scarlet_gambit.runner.state_machine import detect_lounge_tier_from_ocr, parse_hud_snapshot
from scarlet_gambit.vision.coordinates import SHOP_SLOT_BOXES
from scarlet_gambit.vision.generic_card_parser import parse_generic_card
from scarlet_gambit.vision.ocr_worker import OcrResult
from scarlet_gambit.vision.rapid_ocr import HybridOcrEngine, RapidOcrEngine
from scarlet_gambit.vision.shop_vision import parse_shop_offers


def _ocr_line(text: str, x: int, y: int, w: int = 120, h: int = 24) -> dict:
    return {"text": text, "words": [{"text": text, "x": x, "y": y, "w": w, "h": h}]}


class _SeqFrameSource:
    def __init__(self, frames: list[FrameObservation]):
        self._frames = list(frames)
        self._idx = 0

    def capture(self, lang: str) -> FrameObservation:
        obs = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return obs

    def close(self) -> None:
        pass


class ChaosAndInvariantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = load_rules()
        self.card_db = CardDatabase.load()
        self.locales = load_all_locales()
        self.scoring = ScoringEngine(self.card_db, self.rules)
        self.planner = PlayPlanner(self.scoring, mc_samples=20)

    def test_lounge_tier_detects_real_tier_viii_name(self) -> None:
        lines = [_ocr_line("红藤深处", 1500, 110), _ocr_line("难度VIII", 1500, 145)]
        self.assertEqual(detect_lounge_tier_from_ocr(lines), "VIII")

    def test_lounge_titles_match_the_chinese_menu_and_identify_the_correct_tier(self) -> None:
        titles = {"I": "门外人大厅", "II": "公共休息室", "III": "静默廊道", "IV": "竞秘者沙龙",
                  "V": "圆桌小厅", "VI": "丝绒耳室", "VII": "烛照之台", "VIII": "红藤深处"}
        for tier, title in titles.items():
            lounge = self.rules["difficulties"][tier]["lounge"]
            with self.subTest(tier=tier, source="menu"):
                self.assertEqual(lounge["zh"], title)
            for text in (title, lounge["en"]):
                with self.subTest(tier=tier, source=text):
                    self.assertEqual(detect_lounge_tier_from_ocr([_ocr_line(text, 1500, 110)]), tier)
        for alias, tier in (("外客大厅", "I"), ("静谧长廊", "III"), ("竞逐休息室", "IV"), ("烛光高台", "VII")):
            with self.subTest(alias=alias):
                self.assertEqual(detect_lounge_tier_from_ocr([alias]), tier)

    def test_cross_line_round_banner_parses_target_score(self) -> None:
        lines = [
            _ocr_line("回合开始", 400, 506),
            _ocr_line("回合13/14", 410, 566),
            _ocr_line("对手得分", 1290, 516, w=110, h=26),
            _ocr_line("25000", 1563, 517, w=83, h=23),
        ]
        hud = parse_hud_snapshot(lines, screen_state="round_banner")
        self.assertEqual(hud.round_num, 13)
        self.assertEqual(hud.total_rounds, 14)
        self.assertEqual(hud.score_target, 25000)

    def test_glancing_at_alf_never_downgrades_red_rose_difficulty_viii(self) -> None:
        """Chaos regression: starting on Alf's menu page then entering Red Rose VIII must NOT mutate VIII -> III."""
        frames = [
            # Frame 1: User started while game was showing 02 阿芙 level select
            FrameObservation(
                frame_rgb=None,
                ocr_lines=[
                    _ocr_line("关卡选择", 120, 60),
                    _ocr_line("02阿芙", 480, 640),
                    _ocr_line("红藤深处", 1520, 110),
                ],
            ),
            # Frame 2: User switched back to 01 红蔷薇 round 13/14 banner (no lounge name on banner)
            FrameObservation(
                frame_rgb=None,
                ocr_lines=[
                    _ocr_line("红蔷薇", 1260, 440),
                    _ocr_line("回合开始", 400, 506),
                    _ocr_line("回合13/14", 410, 566),
                ],
            ),
        ]
        cfg = RunnerConfig(opponent_id="red_rose", difficulty="VIII", dry_run=True, save_unknown_cards=False)
        bot = ScarletGambitAssistant(
            cfg,
            frame_source=_SeqFrameSource(frames),
            input_sink=FakeInputSink(),
            card_db=self.card_db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot.step_once()
        self.assertEqual(bot.opponent.id, "alf")
        self.assertEqual(bot._effective_difficulty_tier(), "VIII")

        bot.step_once()
        self.assertEqual(bot.opponent.id, "red_rose")
        self.assertEqual(bot.cfg.difficulty, "VIII")
        self.assertEqual(bot._effective_difficulty_tier(), "VIII")
        self.assertEqual(bot._estimate_next_threshold(13), 25000)

    def test_invariant_self_heals_mismatched_tier_from_14_rounds_and_target(self) -> None:
        """Chaos regression: if tier somehow drifts to III while HUD shows 14 rounds / 25000, auto-heal to VIII."""
        cfg = RunnerConfig(opponent_id="red_rose", difficulty="III", dry_run=True, save_unknown_cards=False)
        bot = ScarletGambitAssistant(
            cfg,
            frame_source=_SeqFrameSource([FrameObservation(frame_rgb=None, ocr_lines=[])]),
            input_sink=FakeInputSink(),
            card_db=self.card_db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot._effective_difficulty_tier(), "III")
        bot._reconcile_difficulty_invariants(round_num=13, total_rounds=14, score_target=None)
        self.assertIn(bot._effective_difficulty_tier(), ("VII", "VIII"))
        bot._reconcile_difficulty_invariants(round_num=13, total_rounds=14, score_target=25000)
        self.assertEqual(bot._effective_difficulty_tier(), "VIII")

    def test_play_planner_never_downgrades_pair_to_high_card_under_stale_target_or_score(self) -> None:
        """Chaos regression of the exact Round 13 play 3 & 4 failure: never throw K/J when pairs exist."""
        opp = OpponentConfig.from_rules(self.rules, "red_rose")
        infs = [
            OwnedInformant(card_id="inf_gemini_chips_crown"),
            OwnedInformant(card_id="inf_twin_crown"),
            OwnedInformant(card_id="inf_high_society", edition="cunning"),
            OwnedInformant(card_id="inf_cornered_crown"),
        ]
        hand_p3 = [
            PlayingCard(rank=r, suit=s, uid=i)
            for i, (r, s) in enumerate(
                [
                    ("A", "moon"),
                    ("A", "feather"),
                    ("K", "feather"),
                    ("J", "moon"),
                    ("10", "moon"),
                    ("10", "snowflake"),
                    ("9", "snowflake"),
                    ("5", "feather"),
                ]
            )
        ]
        # Case A: target unverified + stale cur=8450 vs wrong estimated target=9450
        st_unverified = RoundState(
            hand=hand_p3,
            deck_remaining=[],
            hand_levels={"one_pair": 6, "high_card": 2},
            informants=infs,
            score_current=8450,
            score_target=9450,
            plays_left=2,
            discards_left=2,
            round_num=13,
            total_rounds=14,
            clues=36,
            opponent=opp,
            difficulty="III",
            score_target_verified=False,
        )
        dec_u = self.planner.choose_action(st_unverified)
        self.assertEqual(dec_u.action, "play")
        self.assertEqual(dec_u.hand_type, "one_pair")

        # Case B: even if target IS verified with small deficit=1000, still never downgrade Pair (8000+) to High Card (1680)
        st_verified = RoundState(
            hand=hand_p3,
            deck_remaining=[],
            hand_levels={"one_pair": 6, "high_card": 2},
            informants=infs,
            score_current=8450,
            score_target=9450,
            plays_left=2,
            discards_left=2,
            round_num=13,
            total_rounds=14,
            clues=36,
            opponent=opp,
            difficulty="VIII",
            score_target_verified=True,
        )
        dec_v = self.planner.choose_action(st_verified)
        self.assertEqual(dec_v.action, "play")
        self.assertEqual(dec_v.hand_type, "one_pair")


class GenericCardCompilerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = load_rules()
        self.card_db = CardDatabase.load()
        self.locales = load_all_locales()
        self.locale_list = list(self.locales.values())
        self.scoring = ScoringEngine(self.card_db, self.rules)
        self.shop_planner = ShopPlanner(self.scoring, self.card_db, self.rules)

    def test_compile_and_score_unseen_odd_retrigger_card(self) -> None:
        """Unregistered '奇数至上' auto-compiles to odd retrigger and doubles odd-card chip triggers."""
        cdef = parse_generic_card(
            raw_name="奇数至上",
            effect_body="计分时，打出的奇数传闻（A、9、7、5、3）将额外触发1次 宿命：无法卖出或摧毁",
            category_hint="informant",
            price=8,
            rarity="uncommon",
            locales=self.locale_list,
        )
        self.assertIsNotNone(cdef)
        assert cdef is not None
        self.card_db.register_dynamic(cdef)
        cards = [PlayingCard("A", "moon", uid=0), PlayingCard("A", "rose", uid=1)]
        base = self.scoring.score_play(cards, informants=[])
        boosted = self.scoring.score_play(cards, informants=[OwnedInformant(cdef.id, fated=True)])
        # Pair of Aces (11+11=22) retriggered once -> +22 extra chips
        self.assertEqual(boosted.chips, base.chips + 22)

    def test_compile_and_score_unseen_disjoint_set_card(self) -> None:
        """The generic disjoint-set rule awards +60 chips for distinct scoring ranks."""
        cdef = parse_generic_card(
            raw_name="互斥集",
            effect_body="若打出的可计分传闻不少于2张且点数各不相同时 +60传闻 狡猾：可信度+10",
            category_hint="informant",
            price=6,
            rarity="common",
            locales=self.locale_list,
        )
        self.assertIsNotNone(cdef)
        assert cdef is not None
        # Edition '狡猾：可信度+10' must be stripped from base effects (avoid double counting with ShopOffer.edition)
        self.assertEqual(len(cdef.effects), 1)
        self.card_db.register_dynamic(cdef)

        straight = [
            PlayingCard("10", "moon", uid=0),
            PlayingCard("9", "rose", uid=1),
            PlayingCard("8", "snowflake", uid=2),
            PlayingCard("7", "feather", uid=3),
            PlayingCard("6", "moon", uid=4),
        ]
        pair = [PlayingCard("A", "moon", uid=0), PlayingCard("A", "rose", uid=1)]
        br_st_base = self.scoring.score_play(straight, informants=[])
        br_st = self.scoring.score_play(straight, informants=[OwnedInformant(cdef.id)])
        br_pr_base = self.scoring.score_play(pair, informants=[])
        br_pr = self.scoring.score_play(pair, informants=[OwnedInformant(cdef.id)])
        self.assertEqual(br_st.chips, br_st_base.chips + 60)
        self.assertEqual(br_pr.chips, br_pr_base.chips)

    def test_wrapped_condition_and_edition_cannot_become_flat_bonuses(self) -> None:
        body = "若打出的可计分传闻不少于2张且点数各不相同时 +60传闻 狡猾：可信度+10"
        for split in range(1, len(body)):
            with self.subTest(split=split):
                rule = parse_generic_card(raw_name="互斥集", effect_body=body[:split] + " " + body[split:],
                                          category_hint="informant", locales=self.locale_list)
                self.assertIsNotNone(rule)
                self.assertEqual(len(rule.effects), 1)
                self.assertEqual(rule.effects[0].get("condition"), {"distinct_scoring_ranks_min": 2})
                self.assertEqual(rule.effects[0]["value"], 60)
        self.card_db.register_dynamic(rule)
        owned = [OwnedInformant(rule.id, edition="cunning"), OwnedInformant("inf_privilege")]
        pairs = [PlayingCard(r, s) for r in ("10", "8") for s in ("rose", "moon")]
        ace = [PlayingCard("A", "feather")]
        self.assertEqual(self.scoring.score_play(pairs, informants=owned).total_score, 912)
        self.assertEqual(self.scoring.score_play(ace, informants=owned).total_score, 231)

    def test_unreadable_play_condition_never_defaults_to_unconditional_scoring(self) -> None:
        for body in ("打出的传闻包含未知类型 +60传闻", "若传闻满足…时 x2可信度", "If ??? +10 Mult"):
            with self.subTest(body=body):
                self.assertIsNone(parse_generic_card(raw_name="未知条件", effect_body=body,
                                                     category_hint="informant", locales=self.locale_list))

    def test_compile_privilege_lurker_chaos_summon_and_delight_seal(self) -> None:
        """Verify all other unseen cards from live run compile cleanly without manual ingestion."""
        priv = parse_generic_card(
            raw_name="特权",
            effect_body="手牌上限+1 恐惧：传闻+50",
            category_hint="informant",
            price=6,
            locales=self.locale_list,
        )
        self.assertIsNotNone(priv)
        assert priv is not None
        self.card_db.register_dynamic(priv)
        mods = self.scoring.active_rules([OwnedInformant(priv.id, edition="fear")])
        self.assertEqual(mods["hand_size_delta"], 1)

        lurker = parse_generic_card(
            raw_name="蛰伏者",
            effect_body="牌组中每有2张印记传闻 x0.15可信度 当前可信度x1 狡猾：可信度+10",
            category_hint="informant",
            price=10,
            rarity="uncommon",
            locales=self.locale_list,
        )
        self.assertIsNotNone(lurker)
        assert lurker is not None
        self.assertEqual(lurker.effects[0]["op"], "mul_scaled_mult")
        self.assertTrue(lurker.requires_observation)
        self.assertEqual(lurker.effects[0]["every"], 2)
        self.card_db.register_dynamic(lurker)

        # No evidence of new marked cards means there is no additional multiplier to credit.
        proj = self.shop_planner._project_informant_for_valuation(
            OwnedInformant(lurker.id, edition="cunning"), remaining_rounds=5, all_informants=[]
        )
        self.assertEqual(proj.scaled_mul_mult, 1.0)

        chaos = parse_generic_card(
            raw_name="混沌召唤",
            effect_body="回合开始时，增加1张混沌印记传闻到牌组中",
            category_hint="informant",
            price=6,
            locales=self.locale_list,
        )
        self.assertIsNotNone(chaos)
        assert chaos is not None
        self.assertEqual(chaos.effects[0]["op"], "add_chaos_to_deck")

        delight_seal = parse_generic_card(
            raw_name="取悦",
            effect_body="为1张选定传闻添加愉悦效果（愉悦：×1.5可信度）",
            category_hint="seal",
            price=7,
            locales=self.locale_list,
        )
        self.assertIsNotNone(delight_seal)
        assert delight_seal is not None
        self.assertEqual(delight_seal.category, "seal")
        self.assertEqual(delight_seal.effects[0]["insignia"], "delight")

        # Unintelligible / empty text still returns None so real unknown queue keeps working
        self.assertIsNone(parse_generic_card(raw_name="神秘卡", effect_body="未知的古老低语", locales=self.locale_list))

    def test_parse_shop_offers_auto_registers_unseen_card_end_to_end(self) -> None:
        sx0, sy0, sx1, sy1 = SHOP_SLOT_BOXES[0]
        ocr_lines = [
            _ocr_line("未收录数列", sx0 + 170, sy0 + 14, w=90, h=24),
            _ocr_line("普通", sx0 + 380, sy0 + 14, w=50, h=20),
            _ocr_line("若打出的可计分传闻不少于2张且点数各不相同时", sx0 + 170, sy0 + 60, w=290, h=22),
            _ocr_line("+60传闻", sx0 + 170, sy0 + 88, w=90, h=22),
            _ocr_line("狡猾：可信度+10", sx0 + 170, sy0 + 120, w=140, h=22),
            _ocr_line("6 | 购买", sx0 + 360, sy0 + 185, w=110, h=26),
        ]
        offers = parse_shop_offers(ocr_lines, self.card_db, self.locale_list)
        off0 = offers[0]
        self.assertFalse(off0.sold_out)
        self.assertIsNotNone(off0.card_id)
        self.assertTrue(str(off0.card_id).startswith("dyn_inf_"))
        self.assertEqual(off0.edition, "cunning")
        self.assertEqual(off0.price, 6)
        self.assertIsNotNone(self.card_db.get(off0.card_id))

        # Verify ShopPlanner can evaluate and choose to buy this unseen dynamic card
        sstate = ShopState(
            clues=15,
            informants=[],
            max_informant_slots=5,
            hand_levels={"one_pair": 1, "straight": 1, "flush": 1, "high_card": 1},
            offers=[off0],
            round_completed=3,
            total_rounds=14,
            next_round_target=1500,
            opponent=OpponentConfig.from_rules(self.rules, "red_rose"),
            difficulty="VIII",
        )
        dec = self.shop_planner.choose_action(sstate)
        self.assertEqual(dec.action, "buy")
        self.assertEqual(dec.slot_index, 0)


class HybridOcrEngineTests(unittest.TestCase):
    def test_english_opponent_progress_is_confirmed_from_the_challenge_panel(self) -> None:
        from scarlet_gambit.runner.state_machine import detect_opponent_from_ocr, parse_opponent_clear_progress
        from scarlet_gambit.vision.rapid_ocr import OPPONENT_NAMEPLATE_ZONE

        rapid = mock.MagicMock(spec=RapidOcrEngine)
        rapid.is_available.return_value = True
        rapid.recognize_lines_batch.return_value = {}
        rapid.recognize_crop.side_effect = lambda rgb, box: (
            [_ocr_line("Alf", 278, 380)] if box == OPPONENT_NAMEPLATE_ZONE else
            [_ocr_line("Challenge", 1650, 936), _ocr_line("Cleared:3/3", 1650, 985)]
        )
        winrt = mock.MagicMock()
        engine = HybridOcrEngine(rapid=rapid, winrt=winrt)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        for text, expected, scans in (("Clcarcd: 3 / 3", (3, 3), 2), ("Cleared: 2/3", (2, 3), 1)):
            rapid.recognize_crop.reset_mock()
            lines = [_ocr_line("Scarlet Gambit", 65, 40), _ocr_line("Challenge", 1640, 942),
                     _ocr_line(text, 1650, 990)]
            winrt.recognize_rgb.return_value = OcrResult("en-US", 1920, 1080, 50, lines)
            result = engine.recognize_rgb(frame, lang="en-US").lines
            self.assertEqual(detect_opponent_from_ocr(result, left_only=True), "alf")
            self.assertEqual(parse_opponent_clear_progress(result), expected)
            self.assertEqual(rapid.recognize_crop.call_count, scans)
            self.assertEqual(sum(line["text"] == "Challenge" for line in result), 1)

    def test_shop_balance_keeps_all_digits_and_excludes_book_highlights(self) -> None:
        for left, widths in [(351, (11, 11)), (316, (4, 11, 11)), (351, (4,))]:
            with self.subTest(left=left, widths=widths):
                frame = np.full((1080, 1920, 3), 30, dtype=np.uint8)
                frame[48:56, left-40:left-37] = 220
                frame[56, left-48] = 220
                for i, width in enumerate(widths):
                    x = left + i * 13
                    frame[55:72, x:x+width] = 230
                rapid = mock.MagicMock(spec=RapidOcrEngine)
                rapid.recognize_crop.return_value = []
                rapid.recognize_lines_batch.return_value = {}
                engine = HybridOcrEngine(rapid=rapid, enable_winrt_fallback=False)
                engine._read_shop_hud_zones_cached(frame)
                zones = dict(rapid.recognize_lines_batch.call_args.args[1])
                x0, y0, x1, y1 = zones["shop_top_bar"]
                self.assertTrue(left - 36 < x0 <= left)
                self.assertGreaterEqual(x1, left + 13 * (len(widths) - 1) + widths[-1])
                self.assertTrue(y0 <= 55 and y1 >= 72)

    def test_in_game_uses_rapid_batch_without_invoking_winrt(self) -> None:
        fake_rapid = mock.MagicMock(spec=RapidOcrEngine)
        fake_rapid.is_available.return_value = True
        fake_rapid.recognize_lines_batch.return_value = {
            "round": _ocr_line("回合13/14", 1625, 70),
            "score_me": _ocr_line("我方：20200", 1500, 140),
            "score_opp": _ocr_line("对方：25000", 1735, 140),
            "btn_discard": _ocr_line("弃牌(2)", 640, 675),
            "btn_play": _ocr_line("出牌(2)", 1175, 675),
        }
        fake_winrt = mock.MagicMock()
        eng = HybridOcrEngine(rapid=fake_rapid, winrt=fake_winrt)
        rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
        res = eng.recognize_rgb(rgb)
        fake_winrt.recognize_rgb.assert_not_called()
        hud = parse_hud_snapshot(res.lines)
        self.assertEqual(hud.round_num, 13)
        self.assertEqual(hud.total_rounds, 14)
        self.assertEqual(hud.score_current, 20200)
        self.assertEqual(hud.score_target, 25000)

    def test_shop_caches_unchanged_slots_across_ticks(self) -> None:
        fake_rapid = mock.MagicMock(spec=RapidOcrEngine)
        fake_rapid.is_available.return_value = True
        fake_rapid.recognize_lines_batch.return_value = {
            "shop_title": _ocr_line("桌边服务", 430, 220),
            "btn_next_round": _ocr_line("下一回合", 1100, 960),
            "clues": _ocr_line("35", 380, 50),
        }
        fake_rapid.recognize_crop.return_value = [_ocr_line("蛰伏者", 600, 300)]
        fake_winrt = mock.MagicMock()
        eng = HybridOcrEngine(rapid=fake_rapid, winrt=fake_winrt)
        rgb = np.full((1080, 1920, 3), 40, dtype=np.uint8)

        _ = eng.recognize_rgb(rgb)
        first_calls = fake_rapid.recognize_crop.call_count
        # 4 wide shop HUD zones (no white text on flat gray -> det fallback) + 4 shop card slots = 8
        self.assertEqual(first_calls, 8)
        # Second identical shop frame reuses all cached zones & slots -> 0 extra recognize_crop calls!
        _ = eng.recognize_rgb(rgb)
        self.assertEqual(fake_rapid.recognize_crop.call_count, first_calls)
        # Changing a single local title strip inside slot 2 MUST penetrate the strict block-diff cache!
        rgb_changed = rgb.copy()
        rgb_changed[522:548, 600:740] = 240
        _ = eng.recognize_rgb(rgb_changed)
        self.assertEqual(fake_rapid.recognize_crop.call_count, first_calls + 1)
        # Explicit invalidate_shop_cache forces fresh scan on all zones & slots
        eng.invalidate_shop_cache()
        _ = eng.recognize_rgb(rgb_changed)
        self.assertEqual(fake_rapid.recognize_crop.call_count, first_calls * 2 + 1)
        fake_winrt.recognize_rgb.assert_not_called()

    def test_shop_cache_checks_portrait_short_title_and_price_separately(self) -> None:
        from scarlet_gambit.vision.coordinates import SHOP_SLOT_BOXES

        rapid = mock.MagicMock(spec=RapidOcrEngine)
        rapid.recognize_crop.return_value = []
        eng = HybridOcrEngine(rapid=rapid, enable_winrt_fallback=False)
        frame = np.full((1080, 1920, 3), 30, dtype=np.uint8)
        x, y = SHOP_SLOT_BOXES[3][:2]
        eng._read_shop_slots_cached(frame)
        self.assertEqual(rapid.recognize_crop.call_count, 4)
        for dx, dy, w, h in [(34, 70, 40, 40), (165, 24, 5, 14), (387, 188, 6, 14)]:
            rapid.recognize_crop.reset_mock()
            frame[y+dy:y+dy+h, x+dx:x+dx+w] = 200
            eng._read_shop_slots_cached(frame)
            eng._read_shop_slots_cached(frame)
            self.assertEqual(rapid.recognize_crop.call_count, 1)

    def test_menu_screen_falls_back_to_winrt_and_merges_rapid_hud(self) -> None:
        fake_rapid = mock.MagicMock(spec=RapidOcrEngine)
        fake_rapid.is_available.return_value = True
        fake_rapid.recognize_lines_batch.return_value = {}
        fake_winrt = mock.MagicMock()
        fake_winrt.recognize_rgb.return_value = OcrResult(
            language="zh-Hans-CN",
            width=1920,
            height=1080,
            ocr_ms=90,
            lines=[_ocr_line("关卡选择", 120, 60)],
        )
        eng = HybridOcrEngine(rapid=fake_rapid, winrt=fake_winrt)
        rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
        res = eng.recognize_rgb(rgb)
        fake_winrt.recognize_rgb.assert_called_once()
        self.assertTrue(any("关卡选择" in ln["text"] for ln in res.lines))


class HandGeometryOutfitImmunityTests(unittest.TestCase):
    def test_bright_outfit_above_hand_does_not_shift_clean_top_or_fake_selected(self) -> None:
        """Regression for Bentham's white coat bleeding into y=785..804 above unselected cards."""
        from scarlet_gambit.vision.cards_vision import HandVisionReader

        hr = HandVisionReader()
        # Synthetic 1080p frame: dark green table + clean 8-card hand at y=805..977, x=526..1412
        rgb = np.full((1080, 1920, 3), (25, 45, 30), dtype=np.uint8)
        rgb[805:978, 526:1413] = (240, 240, 236)
        # Simulate Bentham's white coat/sleeve hugging y=783..804 (~180px wide across middle slots)
        rgb[783:805, 860:1040] = (232, 230, 228)

        geom = hr.detect_hand_geometry(rgb)
        self.assertIsNotNone(geom)
        assert geom is not None
        self.assertEqual(geom["layout"], "clean")
        self.assertEqual(geom["top"], 805)
        self.assertEqual(geom["height"], 173)

        # Now raise 1 real card (~100px wide) up to y=735 -> must still detect layout='selected'
        rgb_sel = rgb.copy()
        rgb_sel[735:805, 640:745] = (242, 242, 238)
        geom_sel = hr.detect_hand_geometry(rgb_sel)
        self.assertIsNotNone(geom_sel)
        assert geom_sel is not None
        self.assertEqual(geom_sel["layout"], "selected")
        self.assertEqual(geom_sel["top"], 735)

    def test_updater_semver_supports_optional_fourth_hotfix_segment(self) -> None:
        from scarlet_gambit.updater import is_newer_version, parse_semver

        self.assertIsNotNone(parse_semver("v1.0.4.1"))
        self.assertTrue(is_newer_version("v1.0.4.1", "1.0.4"))
        self.assertTrue(is_newer_version("v1.0.4.2", "v1.0.4.1"))
        self.assertTrue(is_newer_version("v1.0.5", "v1.0.4.9"))
        self.assertFalse(is_newer_version("v1.0.4.0", "1.0.4"))


class ClosedLoopAndSuitMergeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db = CardDatabase.load()
        self.rules = load_rules()
        self.locales = load_all_locales()
        self.scoring = ScoringEngine(self.db, self.rules)

    def test_alliance_merged_suits_parse_score_plan_and_shop_value(self) -> None:
        """End-to-end: '同盟' compiles via generic parser, enables mixed rose+moon flush, and earns high shop value."""
        loc_list = list(self.locales.values())
        dyn = parse_generic_card(
            raw_name="同盟",
            effect_body="月牙和蔷薇视为同一花色，雪花和羽毛视为同一花色。 狡猾：可信度+10 宿命：无法卖出或摧毁",
            category_hint="informant",
            price=10,
            rarity="uncommon",
            locales=loc_list,
        )
        self.assertIsNotNone(dyn)
        assert dyn is not None
        self.db.register_dynamic(dyn)
        alliance = OwnedInformant(card_id=dyn.id, edition="cunning", fated=True, buy_price=10)

        # Mixed Moon + Rose 5-card hand becomes a legal Flush under 同盟!
        mixed_flush = [
            PlayingCard("A", "moon"),
            PlayingCard("K", "rose"),
            PlayingCard("10", "moon"),
            PlayingCard("7", "rose"),
            PlayingCard("3", "moon"),
        ]
        br_without = self.scoring.score_play(mixed_flush, informants=[])
        br_with = self.scoring.score_play(mixed_flush, informants=[alliance])
        self.assertEqual(br_without.hand_type, "high_card")
        self.assertEqual(br_with.hand_type, "flush")

        # ShopPlanner naturally values 同盟 on a Flush-focused build without any hardcoded ID
        opp = OpponentConfig.from_rules(self.rules, "red_rose")
        planner = ShopPlanner(self.scoring, self.db, self.rules)
        st = ShopState(
            round_completed=10,
            total_rounds=14,
            opponent=opp,
            difficulty="VIII",
            clues=35,
            reroll_cost=4,
            rerolls_used=0,
            offers=[ShopOffer(0, dyn.id, "informant", 10, edition="cunning", fated=True, raw_name="同盟")],
            informants=[OwnedInformant("inf_bloodline_crown", buy_price=4)],
            hand_levels={**default_hand_levels(), "flush": 4},
            next_round_target=12000,
        )
        dec = planner.choose_action(st, allow_reorder=False)
        self.assertEqual(dec.action, "buy")
        self.assertEqual(dec.slot_index, 0)

    def test_final_play_guaranteed_loss_discards_for_win_probability(self) -> None:
        """On plays_left==1 with best_play < deficit (0% win), discard whenever any candidate has win_rate > 0."""
        opp = OpponentConfig.from_rules(self.rules, "red_rose")
        planner = PlayPlanner(self.scoring, mc_samples=120)
        # Hand has a guaranteed-loss Straight (A 5 4 3 2 -> ~1750 < 1829) while deck has flush outs!
        infs = [
            OwnedInformant("inf_bloodline_crown", edition="cunning"),
            OwnedInformant("inf_rhythm_crown", fated=True, scaled_chips=45.0),
        ]
        hand = [
            PlayingCard("A", "moon"),
            PlayingCard("A", "rose"),
            PlayingCard("K", "rose"),
            PlayingCard("8", "feather"),
            PlayingCard("5", "feather"),
            PlayingCard("4", "snowflake"),
            PlayingCard("3", "rose"),
            PlayingCard("2", "moon"),
        ]
        deck = [
            PlayingCard("Q", "rose"),
            PlayingCard("J", "rose"),
            PlayingCard("10", "rose"),
            PlayingCard("9", "rose"),
            PlayingCard("6", "rose"),
            PlayingCard("2", "snowflake"),
            PlayingCard("3", "snowflake"),
            PlayingCard("6", "snowflake"),
            PlayingCard("7", "snowflake"),
            PlayingCard("9", "feather"),
            PlayingCard("10", "feather"),
            PlayingCard("J", "feather"),
        ]
        st = RoundState(
            round_num=11,
            total_rounds=14,
            opponent=opp,
            difficulty="VIII",
            score_target=12000,
            score_current=10171,
            plays_left=1,
            discards_left=1,
            hand=hand,
            deck_remaining=deck,
            informants=infs,
            hand_levels={**default_hand_levels(), "one_pair": 2, "two_pair": 3, "flush": 4},
            score_target_verified=True,
        )
        dec = planner.choose_action(st)
        self.assertEqual(dec.action, "discard")

    def test_visual_fated_hourglass_and_popup_closed_loop_resync(self) -> None:
        """Shop detects purple hourglass Fated icons and rebuilds ghost Informants via tooltip popup."""
        from scarlet_gambit.vision.shop_vision import detect_fated_informant_slots, parse_informant_popup
        from scarlet_gambit.runner.state_sync import InformantSyncTracker

        # Synthesize shop frame: slot 0 dark (not fated), slot 1 purple hourglass + bright white core (fated)
        rgb = np.full((1080, 1920, 3), (20, 18, 22), dtype=np.uint8)
        # Slot 1 center y=343 -> badge at x=254..284, y=323..363
        rgb[326:360, 256:282] = (140, 80, 155)  # purple frame
        rgb[334:352, 264:274] = (240, 238, 242)  # bright white hourglass core
        flags = detect_fated_informant_slots(rgb, total_owned=2, in_shop=True)
        self.assertFalse(flags[0])
        self.assertTrue(flags[1])

        # Parse live tooltip popup for unseen '投机者' + live stack + Fated
        pop_lines = [
            _ocr_line("出售", 492, 456, 40, 24),
            _ocr_line("投机者", 512, 497, 72, 28),
            _ocr_line("罕见", 530, 524, 38, 20),
            _ocr_line("每成功触发1次契机印记，", 436, 554, 190, 20),
            _ocr_line("这名知情者获得x0.2可信度", 435, 582, 210, 20),
            _ocr_line("当前可信度×1.6", 434, 615, 114, 20),
            _ocr_line("宿命：无法卖出或摧毁", 434, 648, 172, 20),
        ]
        inst = parse_informant_popup(pop_lines, self.db, list(self.locales.values()))
        self.assertIsNotNone(inst)
        assert inst is not None
        self.assertTrue(inst.fated)
        self.assertAlmostEqual(inst.scaled_mul_mult, 1.6, places=2)

        # InformantSyncTracker flags shop resync on score drift or count mismatch
        tracker = InformantSyncTracker()
        rep = tracker.record_score_observation(expected_score=2400.0, actual_delta=1750)
        self.assertTrue(rep.drifted)
        want, why = tracker.should_resync_in_shop([inst], hud_owned=1)
        self.assertTrue(want)
        self.assertIn("score_drift", why)

        # Assistant in live shop with 5 ghost informants vs screen '知情者4/5' triggers closed-loop popup resync
        class _PopupCapableSource:
            def __init__(self, obs_list: list[FrameObservation]):
                self._obs = list(obs_list)
                self._idx = 0
                self.invalidated = 0

            def capture(self, lang: str) -> FrameObservation:
                item = self._obs[min(self._idx, len(self._obs) - 1)]
                self._idx += 1
                return item

            def capture_rgb(self) -> np.ndarray:
                return rgb

            def invalidate_shop_cache(self) -> None:
                self.invalidated += 1

            def recognize_informant_popup(self, frame: np.ndarray, slot_cy: int) -> list[dict]:
                return pop_lines

        shop_ocr = [
            _ocr_line("桌边服务", 430, 220),
            _ocr_line("知情者4/5", 260, 220),
            _ocr_line("28", 355, 55),
            _ocr_line("下一回合", 1120, 960),
            _ocr_line("苦修", 1144, 298),
            _ocr_line("至高", 1389, 302),
            _ocr_line("回合结束时，若剩余弃牌次数大于等于3次，这名知情者获得x0.3可信度", 1144, 331),
            _ocr_line("8", 1370, 469),
            _ocr_line("购买", 1413, 467),
        ]
        src = _PopupCapableSource([
            FrameObservation(frame_rgb=rgb, ocr_lines=shop_ocr),
            FrameObservation(frame_rgb=rgb, ocr_lines=shop_ocr),
        ])
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="VIII", auto_shop=True, save_unknown_cards=False),
            src,
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        # Inject 5 ghost informants (memory thinks 5/5 full while screen clearly says 4/5!)
        bot.informants = [OwnedInformant("inf_bloodline_crown") for _ in range(5)]
        out1 = bot.step_once()
        self.assertEqual(out1, "shop_resync_informants")
        self.assertEqual(len(bot.informants), 4)
        self.assertTrue(all(x.fated for x in bot.informants))
        # Next tick: with true 4/5 slots restored, bot buys 苦修 directly instead of trying to sell Fated cards!
        out2 = bot.step_once()
        self.assertEqual(out2, "shop_buy")
        self.assertGreaterEqual(src.invalidated, 2)

    def test_bentham_opponent_select_prose_and_wax_seal_zone_regressions(self) -> None:
        """Live-caught regressions: Bentham passive prose containing '出牌/弃牌' stays opponent_select; shop zone covers Wax Seal Use button."""
        from scarlet_gambit.runner.state_machine import classify_screen_state, detect_opponent_from_ocr
        from scarlet_gambit.vision.rapid_ocr import OPPONENT_NAMEPLATE_ZONE, SHOP_HUD_DET_ZONES

        bentham_menu_lines = [
            _ocr_line("红藤秘弈", 50, 40, 140, 30),
            _ocr_line("边沁", 275, 365, 110, 45),
            _ocr_line("回合结束时，根据剩余出牌与弃", 245, 430, 280, 22),
            _ocr_line("牌次数，获得对应数量的秘密线", 245, 455, 280, 22),
            _ocr_line("索；不再获得额外线索", 245, 480, 200, 22),
            _ocr_line("挑战", 1640, 930, 80, 32),
            _ocr_line("已通关 1/3", 1630, 980, 100, 24),
        ]
        st = classify_screen_state(bentham_menu_lines, list(self.locales.values()))
        self.assertEqual(st, "opponent_select")
        self.assertEqual(detect_opponent_from_ocr(bentham_menu_lines), "bentham")

        # Verify shop_right_header zone covers expanded Wax Seal '使用' button at y≈494
        zone_map = dict(SHOP_HUD_DET_ZONES)
        rx0, ry0, rx1, ry1 = zone_map["shop_right_header"]
        self.assertLessEqual(rx0, 1570)
        self.assertGreaterEqual(rx1, 1650)
        self.assertLessEqual(ry0, 372)
        self.assertGreaterEqual(ry1, 520)

        # Verify HybridOcrEngine augments opponent_select menu with RapidOCR nameplate zone
        fake_rapid = mock.MagicMock(spec=RapidOcrEngine)
        fake_rapid.is_available.return_value = True
        fake_rapid.recognize_lines_batch.return_value = {}
        fake_rapid.recognize_crop.return_value = [_ocr_line("边沁", 275, 365, 110, 45)]
        fake_winrt = mock.MagicMock()
        fake_winrt.recognize_rgb.return_value = OcrResult(
            language="zh-Hans-CN",
            width=1920,
            height=1080,
            ocr_ms=80,
            lines=[_ocr_line("红 藤 秘 弈", 50, 40), _ocr_line("挑 战", 1640, 930)],
        )
        eng = HybridOcrEngine(rapid=fake_rapid, winrt=fake_winrt)
        res = eng.recognize_rgb(np.zeros((1080, 1920, 3), dtype=np.uint8))
        fake_rapid.recognize_crop.assert_called_once()
        self.assertEqual(fake_rapid.recognize_crop.call_args.args[1], OPPONENT_NAMEPLATE_ZONE)
        self.assertEqual(detect_opponent_from_ocr(res.lines), "bentham")

        # Also verify official ZH names & ability strings caught live for 03 劳伦, 05 尔阁, 06 库拉蒂
        self.assertEqual(detect_opponent_from_ocr([_ocr_line("劳伦", 260, 360)]), "lorin")
        self.assertEqual(detect_opponent_from_ocr([_ocr_line("尔阁", 260, 360)]), "argos")
        self.assertEqual(detect_opponent_from_ocr([_ocr_line("库拉蒂", 260, 360)]), "gratia")
        self.assertEqual(
            detect_opponent_from_ocr([_ocr_line("开局时，牌组中有26张月亮牌和26张羽毛牌", 240, 440)]),
            "gratia",
        )
        # WinRT dropping '红藤秘弈' header leaving only '挑战' must still trigger RapidOCR nameplate scan
        fake_rapid2 = mock.MagicMock(spec=RapidOcrEngine)
        fake_rapid2.is_available.return_value = True
        fake_rapid2.recognize_lines_batch.return_value = {}
        fake_rapid2.recognize_crop.return_value = [_ocr_line("劳伦", 260, 360)]
        fake_winrt2 = mock.MagicMock()
        fake_winrt2.recognize_rgb.return_value = OcrResult(
            language="zh-Hans-CN",
            width=1920,
            height=1080,
            ocr_ms=80,
            lines=[_ocr_line("挑 战", 1640, 930)],
        )
        eng2 = HybridOcrEngine(rapid=fake_rapid2, winrt=fake_winrt2)
        res2 = eng2.recognize_rgb(np.zeros((1080, 1920, 3), dtype=np.uint8))
        fake_rapid2.recognize_crop.assert_called_once()
        self.assertEqual(detect_opponent_from_ocr(res2.lines), "lorin")


if __name__ == "__main__":
    unittest.main()
