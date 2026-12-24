"""Seam 2: End-to-end headless Runner + Vision + Data tests (zero live window / zero OS mouse)."""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

from scarlet_gambit.data_loader import (
    CardDatabase,
    UnknownQueueDeduper,
    load_all_locales,
    load_rules,
)
from scarlet_gambit.runner.assistant import FrameObservation, RunnerConfig, ScarletGambitAssistant
from scarlet_gambit.runner.input_driver import FailsafeTriggered, FakeInputSink
from scarlet_gambit.runner.state_machine import (
    SessionClueLedger,
    classify_screen_state,
    compute_shop_snapshot,
    is_stage_locked,
    parse_clue_balance,
    parse_hud_snapshot,
    parse_round,
    parse_victory_clue_gain,
)
from scarlet_gambit.vision.cards_vision import GlyphTemplateBank, HandVisionReader, _merge_candidates, load_rgb_image
from scarlet_gambit.vision.coordinates import ViewportTransform
from scarlet_gambit.vision.shop_vision import (
    CardIconBank,
    HudDigitBank,
    classify_card_border_category,
    parse_shop_offers,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
TMP_TEST_DIR = REPO_ROOT / "tmp" / "unit_tests"


class ScriptedFrameSource:
    def __init__(self, observations: list[FrameObservation]):
        self._obs = list(observations)
        self._idx = 0
        self.capture_count = 0
        self.closed = False

    def capture(self, lang: str) -> FrameObservation:
        self.capture_count += 1
        if self._idx < len(self._obs):
            obs = self._obs[self._idx]
            self._idx += 1
            return obs
        return self._obs[-1]

    def close(self) -> None:
        self.closed = True


_SYNTH_SUIT_RGB: dict[str, tuple[int, int, int]] = {
    "moon": (210, 175, 45),
    "feather": (40, 145, 130),
    "snowflake": (45, 70, 140),
    "rose": (115, 22, 32),
}


def make_readable_hand_frame(
    cards: list[tuple[str, str]],
    *,
    bank: GlyphTemplateBank | None = None,
    raised_slots: set[int] | None = None,
    shift_x: int = 0,
    top_y: int = 804,
) -> "np.ndarray":
    """Render a realistic 1080p table frame readable by the real unmodified HandVisionReader."""
    import numpy as np

    gb = bank or GlyphTemplateBank.load()
    raised = raised_slots or set()
    img = np.full((1080, 1920, 3), (38, 22, 24), dtype=np.uint8)
    n = len(cards)
    if n == 0:
        return img
    slot_w = 110.0
    total_w = int(round(n * slot_w))
    left = 960 - total_w // 2 + shift_x
    for i, (rank, suit) in enumerate(cards):
        sx0 = int(round(left + i * slot_w))
        sx1 = int(round(left + (i + 1) * slot_w))
        y0 = top_y - (70 if i in raised else 0)
        y1 = min(1078, y0 + 174)
        # Cream card paper with subtle dark divider between cards
        img[y0:y1, sx0 + 2 : sx1 - 2] = (238, 236, 232)
        # Draw real rank template glyph inside rank corner ROI (dx=0..46, dy=6..50)
        tpl = gb.features[gb.labels.index(rank)]
        mask = tpl > 0.45
        ys, xs = np.where(mask)
        sub = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        gh, gw = sub.shape
        gy0, gx0 = y0 + 10, sx0 + 10
        img[gy0 : gy0 + gh, gx0 : gx0 + gw][sub] = (25, 25, 25)
        # Draw calibrated HSV suit patch in both corner & center suit ROIs
        rgb_suit = _SYNTH_SUIT_RGB[suit]
        img[y0 + 50 : y0 + 78, sx0 + 14 : sx0 + 42] = rgb_suit
        img[y0 + 82 : y0 + 124, sx0 + 34 : sx0 + 76] = rgb_suit
    return img


class TestRunnerVisionDataSeam(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_parent_existed = TMP_TEST_DIR.parent.exists()
        cls.db = CardDatabase.load()
        cls.rules = load_rules()
        cls.locales = load_all_locales()
        cls.locale_list = list(cls.locales.values())
        cls.icon_bank = CardIconBank.load()

    def tearDown(self) -> None:
        if TMP_TEST_DIR.exists():
            shutil.rmtree(TMP_TEST_DIR, ignore_errors=True)
        tmp_parent = REPO_ROOT / "tmp"
        if not self._tmp_parent_existed and tmp_parent.exists() and not any(tmp_parent.iterdir()):
            tmp_parent.rmdir()

    def test_bug1_parse_round_never_reads_52_from_next_round_and_deck(self) -> None:
        """Cross-line '下一回合' + '52/52' must NEVER produce round=52."""
        lines = [
            {"text": "桌边服务", "words": []},
            {"text": "下一回合", "words": []},
            {"text": "52/52", "words": []},
        ]
        self.assertIsNone(parse_round(lines))
        self.assertEqual(parse_round([{"text": "回合 7/12", "words": []}]), (7, 12))
        self.assertEqual(parse_round([{"text": "Round 12/12", "words": []}]), (12, 12))

    def test_bug2_finale_choice_12_of_12_real_fixture_and_english(self) -> None:
        """Diff IV 12/12 dual-button screen classifies as finale_choice (NOT victory) and clicks Tally."""
        fx = json.loads((FIXTURES_DIR / "finale_choice_12_of_12.ocr.json").read_text(encoding="utf-8"))
        state = classify_screen_state(fx, self.locale_list)
        self.assertEqual(state, "finale_choice")
        # Victory clue gain must also parse accurately (+10 on 057)
        self.assertEqual(parse_victory_clue_gain(fx), 10)

        # End-to-end Runner click on Tally (结算)
        sink = FakeInputSink()
        src = ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=fx["lines"])])
        cfg = RunnerConfig(save_unknown_cards=False, enter_finale=False)
        bot = ScarletGambitAssistant(cfg, src, sink, card_db=self.db, rules=self.rules, locales=self.locales, logger=lambda _: None)
        outcome = bot.step_once()
        self.assertEqual(outcome, "finale_tally")
        self.assertEqual(len(sink.actions), 1)
        # Tally button is on the left half (x ~ 696, y ~ 970)
        self.assertLess(sink.actions[0].coords[0], 960)
        self.assertGreater(sink.actions[0].coords[1], 900)

        # English client equivalent
        en_lines = [
            {"text": "Success", "words": []},
            {"text": "Round 12/12", "words": []},
            {"text": "Obtained Insider Info 10", "words": []},
            {"text": "Tally", "words": [{"text": "Tally", "x": 660, "y": 950, "w": 80, "h": 30}]},
            {"text": "Scarlet Finale", "words": [{"text": "Scarlet", "x": 1160, "y": 950, "w": 120, "h": 30}]},
        ]
        self.assertEqual(classify_screen_state(en_lines, self.locale_list), "finale_choice")

    def test_bug4_shop_snapshot_ignores_live_ping_and_uid(self) -> None:
        """1ms ping drift (49ms -> 50ms) must NOT mutate shop snapshot fingerprint."""
        fx = json.loads((FIXTURES_DIR / "shop_ocr" / "045_回合7商店_14线索.json").read_text(encoding="utf-8"))
        lines_a = list(fx["lines"]) + [{"text": "49ms", "words": [{"text": "49ms", "x": 220, "y": 1050, "w": 50, "h": 20}]}]
        lines_b = list(fx["lines"]) + [{"text": "50ms", "words": [{"text": "50ms", "x": 220, "y": 1050, "w": 50, "h": 20}]}]

        offs_a = parse_shop_offers(lines_a, self.db, self.locale_list)
        offs_b = parse_shop_offers(lines_b, self.db, self.locale_list)
        snap_a = compute_shop_snapshot(offs_a, parse_clue_balance(lines_a, "shop"), 4)
        snap_b = compute_shop_snapshot(offs_b, parse_clue_balance(lines_b, "shop"), 4)
        self.assertEqual(snap_a, snap_b)

        # Real clue decrease DOES change snapshot
        snap_c = compute_shop_snapshot(offs_a, 10, 4)
        self.assertNotEqual(snap_a, snap_c)

    def test_bug5_session_clue_ledger_never_leaks_stale_balance(self) -> None:
        """Leaving shop marks balance stale; missing OCR in next shop returns None unless victory gain observed."""
        ledger = SessionClueLedger(initial_clues=15)
        ledger.on_spend(1)
        self.assertEqual(ledger.current, 14)
        ledger.on_leave_shop()
        # Missing OCR on next shop entry must NOT return stale 14!
        self.assertIsNone(ledger.observe_ocr(None))
        # Observing victory gain (+9) synthesizes fresh 23 when next shop OCR misses
        ledger.on_victory_gain(9)
        self.assertEqual(ledger.observe_ocr(None), 23)
        # Live OCR always overrides authoritatively
        self.assertEqual(ledger.observe_ocr(27), 27)

    def test_bug6_real_shop_fixtures_title_rarity_price_and_bilingual_en(self) -> None:
        """Parses real trace3/120 (孤行之冠 price 11 + 狡猾, 结品 -> seal_frost_over) & English shop."""
        fx120 = json.loads((FIXTURES_DIR / "shop_ocr_trace3" / "120_shop.ocr.json").read_text(encoding="utf-8"))
        offs = parse_shop_offers(fx120["lines"], self.db, self.locale_list)
        by_id = {o.card_id: o for o in offs if o.card_id}
        self.assertIn("inf_solitary_crown", by_id)
        # Price must be 11 (NOT truncated to 1!) and edition 'cunning' detected
        self.assertEqual(by_id["inf_solitary_crown"].price, 11)
        self.assertEqual(by_id["inf_solitary_crown"].edition, "cunning")
        # OCR typo '结品' resolves cleanly to seal_frost_over
        self.assertIn("seal_frost_over", by_id)

        # Real 045 shop fixture: 储君之冠, 三位之冠, 三花拉格, 衰变
        fx045 = json.loads((FIXTURES_DIR / "shop_ocr" / "045_回合7商店_14线索.json").read_text(encoding="utf-8"))
        offs45 = parse_shop_offers(fx045["lines"], self.db, self.locale_list)
        ids45 = [o.card_id for o in offs45]
        self.assertEqual(ids45, ["inf_heir_crown", "inf_triad_crown", "lager_triple_brew", "seal_decay"])

        # English Table Service shop
        en_shop = [
            {"text": "Table Service", "words": [{"text": "Table", "x": 450, "y": 230, "w": 120, "h": 30}]},
            {"text": "Synergy Crown", "words": [{"text": "Synergy", "x": 605, "y": 300, "w": 140, "h": 28}]},
            {"text": "Common", "words": [{"text": "Common", "x": 855, "y": 300, "w": 75, "h": 24}]},
            {"text": "Delight: x1.5 Integrity", "words": [{"text": "Delight", "x": 605, "y": 390, "w": 180, "h": 24}]},
            {"text": "9 Purchase", "words": [{"text": "9", "x": 830, "y": 465, "w": 90, "h": 26}]},
            {"text": "Five Moons Lager", "words": [{"text": "Five", "x": 1145, "y": 300, "w": 150, "h": 28}]},
            {"text": "3 Purchase", "words": [{"text": "3", "x": 1370, "y": 465, "w": 90, "h": 26}]},
            {"text": "Next Round", "words": [{"text": "Next", "x": 1180, "y": 955, "w": 120, "h": 30}]},
        ]
        self.assertEqual(classify_screen_state(en_shop, self.locale_list), "shop")
        en_offs = parse_shop_offers(en_shop, self.db, self.locale_list)
        self.assertEqual(en_offs[0].card_id, "inf_synergy_crown")
        self.assertEqual(en_offs[0].edition, "delight")
        self.assertEqual(en_offs[0].price, 9)
        self.assertEqual(en_offs[1].card_id, "lager_five_moons")

        # Sold-out slot ("暫 无 道 具" / "Sold Out") MUST be marked sold_out=True, never unknown card
        sold_lines = [
            {"text": "暫 无 道 具", "words": [{"text": "暫", "x": 666, "y": 446, "w": 80, "h": 24}]},
            {"text": "Sold Out", "words": [{"text": "Sold", "x": 1200, "y": 446, "w": 80, "h": 24}]},
        ]
        sold_offs = parse_shop_offers(sold_lines, self.db, self.locale_list)
        self.assertTrue(sold_offs[0].sold_out)
        self.assertTrue(sold_offs[1].sold_out)

        # Pure visual HUD digit bank covers all 10 digits 0..9
        digit_bank = HudDigitBank.load()
        self.assertIsNotNone(digit_bank)
        assert digit_bank is not None
        self.assertEqual(set(digit_bank.labels), set("0123456789"))

    def test_bug7_and_bug8_lock_detection_and_bbox_merge(self) -> None:
        """Stage modifiers with '锁' don't trigger false lock; _merge_candidates preserves right/bottom edges."""
        # '连锁' contains '锁' but is NOT locked
        self.assertFalse(is_stage_locked([{"text": "特殊规则：连锁计分加成", "words": []}], self.locale_list))
        self.assertTrue(is_stage_locked([{"text": "难度 V 未解锁", "words": []}], self.locale_list))
        self.assertTrue(is_stage_locked([{"text": "Stage Locked", "words": []}], self.locale_list))

        # Out-of-order components that previously truncated right edge on merge
        merged = _merge_candidates([(110, 200, 14, 28, 120), (100, 200, 8, 28, 80)])
        self.assertEqual(len(merged), 1)
        bx, by, bw, bh, _ = merged[0]
        self.assertEqual((bx, by, bx + bw, by + bh), (100, 200, 124, 228))

    def test_visual_icon_bank_and_border_classifier(self) -> None:
        """Compact card artwork icons (data/card_icons/) match accurately without OCR."""
        self.assertIsNotNone(self.icon_bank)
        assert self.icon_bank is not None
        self.assertGreaterEqual(len(self.icon_bank.card_ids), 40)

        for cid, exp_cat in [
            ("inf_asceticism", "informant"),
            ("inf_bloodline_crown", "informant"),
            ("lager_five_moons", "lager"),
            ("seal_opportunity", "seal"),
            ("seal_deterrence", "seal"),
        ]:
            icon_path = REPO_ROOT / "data" / "card_icons" / f"{cid}.png"
            self.assertTrue(icon_path.exists(), f"Missing icon {icon_path}")
            rgb = load_rgb_image(icon_path)
            self.assertEqual(classify_card_border_category(rgb), exp_cat)
            m = self.icon_bank.match(rgb, category_hint=exp_cat)
            self.assertIsNotNone(m)
            assert m is not None
            self.assertEqual(m["card_id"], cid)
            self.assertTrue(m["ok"])

    def test_unknown_queue_multilevel_dedup_and_viewport_scaling_and_failsafe(self) -> None:
        """Empty-title unknown cards dedup via effect similarity & color pHash; 16:9 scaling & failsafe work."""
        qpath = TMP_TEST_DIR / "queue.jsonl"
        deduper = UnknownQueueDeduper(qpath)
        r1 = deduper.enqueue(
            name_guess="",
            category_hint="seal",
            price=3,
            effect_ocr="为1张选定传闾添加未知测试印记（测试：+99传闻）",
            color_phash="a1b2c3d4e5f60718",
            round_num=2,
            slot_index=3,
        )
        self.assertIsNotNone(r1)
        # Same card with OCR jitter & different slot -> MUST dedup!
        r2 = deduper.enqueue(
            name_guess="",
            category_hint="seal",
            price=3,
            effect_ocr="为1张选定传闻添加未知测试印记（测试：十99传闻）",
            color_phash="a1b2c3d4e5f60719",
            round_num=3,
            slot_index=1,
        )
        self.assertIsNone(r2)

        # 16:9 multi-resolution scaling (1440p & 4K & windowed offset)
        vp_4k = ViewportTransform(0, 0, 3840, 2160)
        self.assertEqual(vp_4k.to_physical(960, 540), (1920, 1080))
        vp_win = ViewportTransform(100, 50, 1280, 720)
        self.assertEqual(vp_win.to_physical(1920, 1080), (1380, 770))

        # Unfocused window pauses gracefully without stealing focus; failsafe stops immediately
        sink_unfocused = FakeInputSink(focused=False)
        src = ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=[])])
        bot = ScarletGambitAssistant(
            RunnerConfig(save_unknown_cards=False),
            src,
            sink_unfocused,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "paused_unfocused")
        self.assertEqual(len(sink_unfocused.physical_clicks), 0)

        sink_fs = FakeInputSink(failsafe_armed=True)
        bot_fs = ScarletGambitAssistant(
            RunnerConfig(save_unknown_cards=False),
            src,
            sink_fs,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        with self.assertRaises(FailsafeTriggered):
            bot_fs.step_once()

    def test_all_55_historical_state_ocr_fixtures_classify_cleanly(self) -> None:
        """All 55 redacted historical state OCR payloads classify accurately against ground-truth labels."""
        raw = json.loads((FIXTURES_DIR / "state_ocr_texts.json").read_text(encoding="utf-8"))
        screens = raw["screens"]
        self.assertGreaterEqual(len(screens), 50)
        # Map legacy label names onto our normalized FSM state names
        label_map = {
            "round_start": "round_banner",
            "victory_banner": "victory",
            "victory": "victory",
            "hand": "in_game",
            "in_game": "in_game",
            "shop": "shop",
            "level_select": "level_select",
            "opponent_select": "opponent_select",
            "clear_summary": "clear_summary",
            "clear_rewards": "clear_rewards",
            "clear_first_reward": "clear_first_reward",
        }
        mismatches = []
        for fname, entry in screens.items():
            exp = entry["expected"]
            got = classify_screen_state(entry["lines"], self.locale_list)
            mapped_exp = label_map.get(exp, exp)
            if mapped_exp in ("shop", "level_select", "opponent_select", "clear_summary", "clear_rewards", "clear_first_reward", "victory", "in_game"):
                if got != mapped_exp:
                    mismatches.append((fname, exp, got))
        self.assertEqual(mismatches, [], f"State mismatches on 55 fixtures: {mismatches}")

    def test_in_game_opponent_select_and_noisy_ocr_regressions(self) -> None:
        """Guards against regressions caught in full real-screenshot audit:
        - _handle_in_game must never raise NameError on telemetry emission
        - opponent_select must work with OpponentConfig.index (including Argos page-next)
        - Noisy OCR on clear_rewards ('竟秘奖励'/'空闲行程'), clear_first_reward ('获得道具'+'退出'),
          and round_start ('回合开始'+'胜利奖励') must classify and act cleanly.
        """
        # 1. Noisy OCR state classification
        noisy_rewards = [
            {"text": "竞 彘 功", "words": []},
            {"text": "有 竟 秘 奖 励 需 要 耗 费 空 闲 行 程 领 取", "words": []},
            {"text": "领 取 奖 励", "words": [{"text": "领", "x": 1170, "y": 978, "w": 87, "h": 22}]},
            {"text": "跳 过", "words": [{"text": "跳", "x": 684, "y": 978, "w": 44, "h": 22}]},
        ]
        self.assertEqual(classify_screen_state(noisy_rewards, self.locale_list), "clear_rewards")

        noisy_first_clear = [
            {"text": "竞 彘 功", "words": []},
            {"text": "获 得 道 具", "words": []},
            {"text": "重 新 挑 战", "words": [{"text": "重", "x": 1170, "y": 978, "w": 88, "h": 22}]},
            {"text": "退 出", "words": [{"text": "退", "x": 685, "y": 978, "w": 41, "h": 22}]},
        ]
        self.assertEqual(classify_screen_state(noisy_first_clear, self.locale_list), "clear_first_reward")

        round_start_with_reward_preview = [
            {"text": "回 合 开 始", "words": []},
            {"text": "回 合 1 / 8", "words": []},
            {"text": "对 手 得 分", "words": []},
            {"text": "- 胜 利 奖 励", "words": []},
        ]
        self.assertEqual(classify_screen_state(round_start_with_reward_preview, self.locale_list), "round_banner")

        # 2. _handle_in_game executes cleanly without NameError and emits screen_state='in_game'
        telemetry_events: list[dict] = []
        in_game_lines = [
            {"text": "对方：150", "words": []},
            {"text": "出牌（4）", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌（4）", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
        ]
        sink_ig = FakeInputSink()
        bot_ig = ScarletGambitAssistant(
            RunnerConfig(save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=in_game_lines)]),
            sink_ig,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
            on_telemetry=lambda d: telemetry_events.append(d),
        )
        self.assertEqual(bot_ig.step_once(), "waiting_frame")
        self.assertTrue(any(ev.get("screen_state") == "in_game" for ev in telemetry_events))

        # 3. Argos (index 5) needs a fresh highlight confirmation after turning the page.
        opp_lines = [
            {"text": "红 藤 漫 游 3", "words": []},
            {"text": "挑 战", "words": [{"text": "挑", "x": 1645, "y": 930, "w": 70, "h": 35}]},
        ]
        sink_argos = FakeInputSink()
        bot_argos = ScarletGambitAssistant(
            RunnerConfig(opponent_id="argos", difficulty="VI", auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=opp_lines),
                FrameObservation(frame_rgb=None, ocr_lines=opp_lines + [{"text": "阿戈斯", "words": []}]),
            ]),
            sink_argos,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_argos.step_once(), "opponent_select_switch")
        self.assertEqual([a.reason for a in sink_argos.actions if a.kind == "click"], ["opponent_page_next"])
        self.assertEqual(bot_argos.step_once(), "opponent_challenge")
        reasons = [a.reason for a in sink_argos.actions if a.kind == "click"]
        self.assertIn("opponent_page_next", reasons)
        self.assertIn("opponent_challenge", reasons)

    def test_live_playtest_regressions_locale_modal_level_select_and_spaced_score(self) -> None:
        """Guards against real live-game bugs caught during Red Rose Diff V clear:
        - Loading frame with only 'UID' + '50ms' must NOT flip auto-locale from zh_CN to en_US
        - Tutorial modal mentioning '桌边服务' with bottom '确定' classifies as modal_confirm (NOT shop)
        - Level select with '开始竞秘' + '首通奖励' classifies as level_select (NOT clear_first_reward)
        - Spaced target score '对方：5 250' parses as 5250, while truncated '对方：5' (<100) is rejected.
        """
        from scarlet_gambit.runner.state_machine import detect_locale_from_ocr, parse_hud_snapshot

        loading_lines = [
            {"text": "UID: <REDACTED>", "words": []},
            {"text": "lll 49 ms", "words": []},
        ]
        self.assertEqual(detect_locale_from_ocr(loading_lines, self.locales, current="zh_CN"), "zh_CN")

        tutorial_modal = [
            {"text": "红藤秘弈 - 内幕交换", "words": []},
            {"text": "解锁后的知情者将有概率在桌边服务中被收买。", "words": []},
            {"text": "确 定", "words": [{"text": "确", "x": 939, "y": 1000, "w": 42, "h": 21}]},
        ]
        self.assertEqual(classify_screen_state(tutorial_modal, self.locale_list), "modal_confirm")

        level_sel = [
            {"text": "圆 桌 小 厅", "words": []},
            {"text": "常 规 回 合 数", "words": []},
            {"text": "首 通 奖 励", "words": []},
            {"text": "开 始 竞 秘", "words": [{"text": "开", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        self.assertEqual(classify_screen_state(level_sel, self.locale_list), "level_select")

        hud_spaced = parse_hud_snapshot([{"text": "对 方 ： 5 250", "words": []}], screen_state="in_game")
        self.assertEqual(hud_spaced.score_target, 5250)
        hud_trunc = parse_hud_snapshot([{"text": "对 方 ： 5", "words": []}], screen_state="in_game")
        self.assertIsNone(hud_trunc.score_target)

    def test_auto_progress_stage_vision_and_sequential_flow(self) -> None:
        """Auto-progression scans cleared green checkmarks / unlocked / locked rows and stops at 8/8."""
        import numpy as np
        from scarlet_gambit.runner.state_machine import parse_opponent_clear_progress
        from scarlet_gambit.vision.coordinates import RED_ROSE_DIFFICULTY_ROWS
        from scarlet_gambit.vision.stage_vision import inspect_level_select_stages, pick_next_uncleared_stage

        def make_level_select_rgb(statuses: list[str]) -> np.ndarray:
            rgb = np.full((1080, 1920, 3), 24, dtype=np.uint8)
            for (_, (_, ry)), st in zip(RED_ROSE_DIFFICULTY_ROWS.items(), statuses):
                if st == "cleared":
                    # Bright green circular checkmark badge
                    rgb[ry - 12 : ry + 12, 92:116] = (130, 210, 60)
                elif st == "locked":
                    # Neutral grey padlock outline (~7% of badge core on dark background)
                    rgb[ry - 8 : ry + 8, 96:102] = (150, 150, 150)
                elif st == "unlocked_selected":
                    # Bright glowing selected unlocked row (must NEVER be misread as locked!)
                    rgb[ry - 41 : ry + 41, 75:245] = (165, 160, 145)
            return rgb

        # 1. I..V cleared, VI unlocked, VII..VIII locked -> picks VI
        frame_vi = make_level_select_rgb(["cleared"] * 5 + ["unlocked", "locked", "locked"])
        stages = inspect_level_select_stages(frame_vi, opponent_id="red_rose")
        self.assertEqual([s.status for s in stages], ["cleared"] * 5 + ["unlocked", "locked", "locked"])
        nxt = pick_next_uncleared_stage(stages)
        self.assertIsNotNone(nxt)
        assert nxt is not None
        self.assertEqual(nxt.difficulty, "VI")

        # 2. Assistant step 1 (right pane still shows Diff I) -> clicks VI row; step 2 (shows VI) -> starts VI!
        level_ocr_on_i = [
            {"text": "关卡选择", "words": []},
            {"text": "难度 I", "words": []},
            {"text": "常规回合数", "words": []},
            {"text": "开始竞秘", "words": [{"text": "开", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        level_ocr_on_vi = [
            {"text": "关卡选择", "words": []},
            {"text": "丝绒耳室", "words": []},
            {"text": "难度 VI", "words": []},
            {"text": "常规回合数", "words": []},
            {"text": "房间效果", "words": []},
            {"text": "桌边服务中会提供带有宿命效果（无法卖出或摧毁）的知情者", "words": []},
            {"text": "开始竞秘", "words": [{"text": "开", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        self.assertEqual(classify_screen_state(level_ocr_on_vi, self.locale_list), "level_select")
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="I", auto_progress=True, save_unknown_cards=False),
            ScriptedFrameSource(
                [
                    FrameObservation(frame_rgb=frame_vi, ocr_lines=level_ocr_on_i),
                    FrameObservation(frame_rgb=frame_vi, ocr_lines=level_ocr_on_vi),
                ]
            ),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "select_stage")
        self.assertEqual(bot.cfg.difficulty, "VI")
        self.assertEqual(bot.step_once(), "level_start")
        click_reasons = [a.reason for a in sink.actions if a.kind == "click"]
        self.assertEqual(click_reasons, ["select_difficulty_VI", "start_stage_VI"])

        # 3. All 8 stages cleared -> stops cleanly with 'all_stages_cleared'
        frame_all = make_level_select_rgb(["cleared"] * 8)
        sink_done = FakeInputSink()
        bot_done = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", auto_progress=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=frame_all, ocr_lines=level_ocr_on_vi)]),
            sink_done,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_done.step_once(), "all_stages_cleared")
        self.assertEqual(len(sink_done.physical_clicks), 0)

        # 4. Opponent select '已通关 8 / 8' also stops cleanly without clicking Challenge
        self.assertEqual(parse_opponent_clear_progress([{"text": "已 通 关 5 / 8", "words": []}]), (5, 8))
        self.assertEqual(parse_opponent_clear_progress([{"text": "已 通 关 8 / 8", "words": []}]), (8, 8))
        sink_opp = FakeInputSink()
        bot_opp = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", auto_progress=True, save_unknown_cards=False),
            ScriptedFrameSource(
                [
                    FrameObservation(
                        frame_rgb=None,
                        ocr_lines=[
                            {"text": "红 藤 漫 游 8", "words": []},
                            {"text": "挑 战", "words": [{"text": "挑", "x": 1645, "y": 930, "w": 70, "h": 35}]},
                            {"text": "已 通 关 8 / 8", "words": []},
                        ],
                    )
                ]
            ),
            sink_opp,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_opp.step_once(), "all_stages_cleared")
        self.assertEqual(len(sink_opp.physical_clicks), 0)

    def test_diff_vi_to_viii_live_regressions(self) -> None:
        """Guards against real live-game bugs discovered during the Diff VI -> VII -> VIII clear:
        1. round_banner target ('对手得分 20000') is parsed & cached so subsequent in_game frames keep it.
        2. Per-round plays_left/discards_left respect Diff VII/VIII -1 discard delta & don't jump back to 4
           when OCR misses narrow digit '1'; monotonic score_current ignores mid-animation partial digits.
        3. Final-round defeat (14/14 straight to clear_summary without finale_choice) increments _stage_failures,
           whereas a real clear (finale_choice -> clear_summary) resets _stage_failures to 0.
        4. Shop deferred sell verification marks unsellable Fated informants fated=True if HUD count stays unchanged.
        """
        from scarlet_gambit.engine.models import OwnedInformant
        from scarlet_gambit.runner.state_machine import parse_hud_snapshot

        # 1. Rules updated to real 14 regular rounds for Diff VII & VIII
        self.assertEqual(self.rules["difficulties"]["VII"]["regular_rounds"], 14)
        self.assertEqual(self.rules["difficulties"]["VIII"]["regular_rounds"], 14)

        # 2. round_banner '对手得分 20000' parsed & cached into in_game
        hud_banner = parse_hud_snapshot(
            [{"text": "回 合 12 / 14", "words": []}, {"text": "对 手 得 分 20 000", "words": []}],
            screen_state="round_banner",
        )
        self.assertEqual(hud_banner.score_target, 20000)

        banner_obs = FrameObservation(
            frame_rgb=None,
            ocr_lines=[
                {"text": "回 合 开 始", "words": []},
                {"text": "回 合 12 / 14", "words": []},
                {"text": "对 手 得 分 20000", "words": []},
            ],
        )
        # In-game frame where OCR misses target & narrow digit plays_left='1' and shows truncated score '5'
        ig_obs_1 = FrameObservation(
            frame_rgb=None,
            ocr_lines=[
                {"text": "我方：17560", "words": []},
                {"text": "出牌（2）", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
                {"text": "弃牌（3）", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            ],
        )
        ig_obs_2 = FrameObservation(
            frame_rgb=None,
            ocr_lines=[
                {"text": "我方：5", "words": []},
                {"text": "出牌", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
                {"text": "弃牌", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            ],
        )
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="VIII", auto_progress=True, save_unknown_cards=False),
            ScriptedFrameSource([banner_obs, ig_obs_1, ig_obs_2]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot._round_discards_left, 3)  # Diff VIII has -1 discard!
        self.assertEqual(bot.step_once(), "banner_continue")
        self.assertEqual(bot._round_target_cache, 20000)
        self.assertEqual(bot.step_once(), "waiting_frame")
        self.assertEqual(bot._round_plays_left, 2)
        self.assertEqual(bot._round_score_max, 17560)
        # Simulate local decrement after a play, then next frame drops plays_left OCR & shows rolling '5'
        bot._round_plays_left = 1
        self.assertEqual(bot.step_once(), "waiting_frame")
        self.assertEqual(bot._round_plays_left, 1)  # Must NOT jump back to 4!
        self.assertEqual(bot._round_score_max, 17560)  # Must NOT regress to 5!
        self.assertEqual(bot._last_telemetry.get("score_target"), 20000)

        # 3. Final-round 14/14 defeat (no finale_choice) increments _stage_failures; real clear resets it
        summary_lines = [
            {"text": "单次出牌最高传闻值 12000", "words": []},
            {"text": "最常打出的传闻类型 成对", "words": []},
            {"text": "点击任意处继续", "words": []},
        ]
        finale_lines = [
            {"text": "竞秘成功", "words": []},
            {"text": "结算", "words": [{"text": "结", "x": 760, "y": 960, "w": 60, "h": 24}]},
            {"text": "红藤尽头", "words": [{"text": "红", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]
        sink_fin = FakeInputSink()
        bot_fin = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="VIII", auto_progress=True, save_unknown_cards=False),
            ScriptedFrameSource(
                [
                    FrameObservation(frame_rgb=None, ocr_lines=summary_lines),
                    FrameObservation(frame_rgb=None, ocr_lines=finale_lines),
                    FrameObservation(frame_rgb=None, ocr_lines=summary_lines),
                ]
            ),
            sink_fin,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot_fin.current_round = 14
        bot_fin.total_rounds = 14
        bot_fin._in_active_run = True
        bot_fin._saw_clear_victory = False
        self.assertEqual(bot_fin.step_once(), "clear_summary_continue")
        self.assertEqual(bot_fin._stage_failures, 1)  # Loss on R14 MUST count as failure!

        bot_fin._in_active_run = True
        self.assertEqual(bot_fin.step_once(), "finale_tally")
        self.assertTrue(bot_fin._saw_clear_victory)
        self.assertEqual(bot_fin.step_once(), "clear_summary_continue")
        self.assertEqual(bot_fin._stage_failures, 0)  # Real clear resets failures!

        # 4. Deferred sell verification marks unsellable Fated slot when HUD count stays unchanged
        shop_lines_unchanged = [
            {"text": "桌边服务", "words": []},
            {"text": "知情者 2/5", "words": []},
            {"text": "20", "words": [{"text": "20", "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": "下一回合", "words": [{"text": "下", "x": 1680, "y": 970, "w": 90, "h": 24}]},
        ]
        sink_shop = FakeInputSink()
        bot_shop = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="VI", auto_shop=False, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=shop_lines_unchanged)]),
            sink_shop,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot_shop.informants = [
            OwnedInformant(card_id="inf_twin_crown", buy_price=4, fated=False),
            OwnedInformant(card_id="inf_high_society", buy_price=4, fated=False),
        ]
        bot_shop._in_shop = True
        bot_shop._last_sell_idx = 0
        bot_shop._last_sell_owned_before = 2
        self.assertEqual(bot_shop.step_once(), "shop_next_round")
        self.assertEqual(len(bot_shop.informants), 2)
        self.assertTrue(bot_shop.informants[0].fated)

    def test_visual_card_selection_verify_repair_and_reset(self) -> None:
        """Issue #1 root fix: verify raised cards visually, repair missed/extra picks, reset on persistent failure."""
        import numpy as np
        from scarlet_gambit.vision.cards_vision import CardVisionResult, HandVisionReader

        clean_geom = {"layout": "clean", "top": 808, "bottom": 960, "left": 526, "right": 1412, "width": 886, "height": 152, "estimated_count": 8}

        def make_hand_frame(raised_slots: set[int]) -> np.ndarray:
            frame = np.full((1080, 1920, 3), (38, 22, 24), dtype=np.uint8)
            # Simulate warm rosy skin behind slot 5 above clean_top (must NOT fool neutral-paper check!)
            frame[750:804, 1080:1190] = (232, 182, 166)
            sw = clean_geom["width"] / 8.0
            for i in range(8):
                x0 = clean_geom["left"] + int(round(i * sw)) + 4
                x1 = clean_geom["left"] + int(round((i + 1) * sw)) - 4
                y_top = clean_geom["top"] - 70 if i in raised_slots else clean_geom["top"]
                frame[y_top : y_top + 152, x0:x1] = (238, 236, 232)
            return frame

        # 1. Pure HandVisionReader.detect_selected_slots accuracy (immune to rosy skin behind slot 5)
        hr = HandVisionReader()
        base_frame = make_hand_frame(set())
        raised_frame = make_hand_frame({0, 1, 2, 3, 4})
        detected, ratios = hr.detect_selected_slots(raised_frame, clean_geom, 8, baseline_rgb=base_frame)
        self.assertEqual(detected, {0, 1, 2, 3, 4})
        self.assertGreater(ratios[0], 0.90)
        self.assertLess(ratios[5], 0.10)  # Rosy skin behind unselected slot 5 rejected!

        # Helper stub HandReader returning deterministic Full House hand (A, A, A, K, K, 5, 4, 2)
        class StubHandReader(HandVisionReader):
            def __init__(self, layout: str = "clean"):
                self._layout = layout

            def detect_hand_geometry(self, rgb_any: np.ndarray):
                return dict(clean_geom, layout=self._layout)

            def read_hand(self, rgb_any: np.ndarray, expected_count: int | None = None):
                ranks = ["A", "A", "A", "K", "K", "5", "4", "2"]
                suits = ["moon", "rose", "snowflake", "moon", "feather", "rose", "feather", "snowflake"]
                sw = clean_geom["width"] / 8.0
                cards = [
                    CardVisionResult(
                        slot=i,
                        rank=ranks[i],
                        suit=suits[i],
                        center_x=clean_geom["left"] + int(round((i + 0.5) * sw)),
                        center_y=clean_geom["top"] + 76,
                        rank_distance=10.0,
                        rank_margin=50.0,
                        suit_votes=100,
                    )
                    for i in range(8)
                ]
                return cards, {"layout": self._layout, "card_count": 8, "geom": dict(clean_geom)}

        class VerifiableFrameSource:
            def __init__(self, obs_list: list[FrameObservation], verify_frames: list[np.ndarray]):
                self._obs = list(obs_list)
                self._verify = list(verify_frames)

            def capture(self, lang: str) -> FrameObservation:
                return self._obs.pop(0)

            def capture_rgb(self) -> np.ndarray:
                return self._verify.pop(0) if len(self._verify) > 1 else self._verify[0]

            def close(self) -> None:
                pass

        in_game_ocr = [
            {"text": "回合 1/8", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：500", "words": []},
            {"text": "出牌(4)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(4)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "重置", "words": [{"text": "重置", "x": 310, "y": 805, "w": 45, "h": 22}]},
        ]

        # 2. Repair missed 2 cards + extra 1 card (simulates Full House reduced to 1 pair + stray card!)
        sink_fix = FakeInputSink()
        src_fix = VerifiableFrameSource(
            [FrameObservation(frame_rgb=base_frame, ocr_lines=in_game_ocr)],
            verify_frames=[
                base_frame,  # Pre-click live stability check confirms clean 8-card hand
                make_hand_frame({0, 3, 4, 6}),  # Missed slots 1 & 2, accidentally clicked slot 6!
                make_hand_frame({0, 1, 2, 3, 4}),  # After repair: exact Full House selected!
            ],
        )
        bot_fix = ScarletGambitAssistant(
            RunnerConfig(click_delay_ms=100, verify_card_selection=True, max_selection_retries=3, save_unknown_cards=False),
            src_fix,
            sink_fix,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            hand_reader=StubHandReader("clean"),
            logger=lambda _: None,
        )
        self.assertEqual(bot_fix.step_once(), "in_game_play")
        reasons = [a.reason for a in sink_fix.actions if a.kind == "click"]
        self.assertIn("repair_select_card_1", reasons)
        self.assertIn("repair_select_card_2", reasons)
        self.assertIn("repair_deselect_card_6", reasons)
        self.assertEqual(reasons[-1], "confirm_play")
        self.assertEqual(bot_fix._round_plays_left, 4)  # Await game acknowledgement.

        # 3. Persistent mismatch after max retries -> REFUSE to play broken hand, click Reset instead!
        sink_rst = FakeInputSink()
        src_rst = VerifiableFrameSource(
            [FrameObservation(frame_rgb=base_frame, ocr_lines=in_game_ocr)],
            verify_frames=[make_hand_frame({0, 3, 4})],  # Stuck missing slots 1 & 2 forever
        )
        bot_rst = ScarletGambitAssistant(
            RunnerConfig(click_delay_ms=60, verify_card_selection=True, max_selection_retries=2, save_unknown_cards=False),
            src_rst,
            sink_rst,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            hand_reader=StubHandReader("clean"),
            logger=lambda _: None,
        )
        self.assertEqual(bot_rst.step_once(), "in_game_select_reset")
        reasons_rst = [a.reason for a in sink_rst.actions if a.kind == "click"]
        self.assertNotIn("confirm_play", reasons_rst)
        self.assertEqual(reasons_rst[-1], "reset_failed_selection")
        self.assertEqual(bot_rst._round_plays_left, 4)  # Did NOT burn play!

        # 4. Dry-run skips live pixel re-verification (never loops on unchanged frame)
        sink_dry = FakeInputSink()
        src_dry = VerifiableFrameSource(
            [FrameObservation(frame_rgb=base_frame, ocr_lines=in_game_ocr)],
            verify_frames=[base_frame],
        )
        bot_dry = ScarletGambitAssistant(
            RunnerConfig(dry_run=True, verify_card_selection=True, save_unknown_cards=False),
            src_dry,
            sink_dry,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            hand_reader=StubHandReader("clean"),
            logger=lambda _: None,
        )
        self.assertEqual(bot_dry.step_once(), "in_game_play")
        self.assertNotIn("reset_failed_selection", [a.reason for a in sink_dry.actions])

        # 5. A selection made outside the runner's click sequence belongs to the player.
        sink_stuck = FakeInputSink()
        bot_stuck = ScarletGambitAssistant(
            RunnerConfig(save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=raised_frame, ocr_lines=in_game_ocr),
                FrameObservation(frame_rgb=raised_frame, ocr_lines=in_game_ocr),
            ]),
            sink_stuck,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            hand_reader=StubHandReader("selected"),
            logger=lambda _: None,
        )
        self.assertEqual(bot_stuck.step_once(), "waiting_manual_selection")
        self.assertEqual(bot_stuck.step_once(), "waiting_manual_selection")
        self.assertFalse(sink_stuck.actions)

    def test_optional_free_time_claim_count_drain_and_refill_guard(self) -> None:
        """Issue #1 part 2: default off; count limit; drain with [-] adjustment; ironclad anti-crystal popup guard."""
        from scarlet_gambit.runner.state_machine import parse_free_time, parse_reward_claim_info

        # 1. Exact parser checks (including ticket-icon OCR noise '消耗：030' / '消耗：830')
        reward_ocr_full = [
            {"text": "（0，孬279/300+", "words": []},
            {"text": "获得道具", "words": []},
            {"text": "6/6", "words": []},
            {"text": "有竟秘奖励需要耗费空闲行程领取，可能获得", "words": []},
            {"text": "消耗：030", "words": []},
            {"text": "领取奖励", "words": [{"text": "领取奖励", "x": 1150, "y": 958, "w": 120, "h": 28}]},
            {"text": "跳过", "words": [{"text": "跳过", "x": 670, "y": 975, "w": 70, "h": 28}]},
        ]
        self.assertEqual(parse_free_time(reward_ocr_full), (279, 300))
        info = parse_reward_claim_info(reward_ocr_full)
        self.assertEqual(info["selected_chests"], 6)
        self.assertEqual(info["cost"], 30)
        self.assertEqual(info["free_time"], 279)

        # Even if icon OCRs as '8' -> '消耗：830', chest ratio 6/6 overrides reliably to 30!
        noisy = [dict(x, text="消耗：830") if "消耗" in x["text"] else x for x in reward_ocr_full]
        self.assertEqual(parse_reward_claim_info(noisy)["cost"], 30)

        obtained_rechallenge_ocr = [
            {"text": "249/300+", "words": []},
            {"text": "竞秘成功", "words": []},
            {"text": "获得道具", "words": []},
            {"text": "退出", "words": [{"text": "退出", "x": 670, "y": 975, "w": 70, "h": 28}]},
            {"text": "重新挑战", "words": [{"text": "重新挑战", "x": 1160, "y": 975, "w": 110, "h": 28}]},
        ]

        # 2. Default mode ('off') ALWAYS skips, NEVER claims!
        sink_off = FakeInputSink()
        bot_off = ScarletGambitAssistant(
            RunnerConfig(save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=reward_ocr_full)]),
            sink_off,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_off.cfg.claim_rewards_mode, "off")
        self.assertEqual(bot_off.step_once(), "clear_rewards_skip")
        self.assertEqual(bot_off._rewards_claimed_runs, 0)

        # 3. Mode 'count' (limit=1): claims once, then exits & stops cleanly on Obtained Items screen
        sink_cnt = FakeInputSink()
        bot_cnt = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="count", claim_rewards_limit=1, auto_progress=False, auto_continue=False, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=reward_ocr_full),
                FrameObservation(frame_rgb=None, ocr_lines=obtained_rechallenge_ocr),
            ]),
            sink_cnt,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_cnt.step_once(), "clear_rewards_claim")
        self.assertEqual(bot_cnt._rewards_claimed_runs, 0)
        self.assertEqual(bot_cnt.step_once(), "stopped_rewards_done")
        self.assertEqual(bot_cnt._rewards_claimed_runs, 1)
        self.assertEqual([a.reason for a in sink_cnt.actions if a.kind == "click"], ["clear_rewards_claim", "first_clear_exit"])

        # 4. Mode 'drain': partial stamina (15 < 30) clicks [-] until batch fits (3/6 = 15), claims, then stops at <5
        reward_partial_30 = [
            {"text": "15/300+", "words": []},
            {"text": "6/6", "words": []},
            {"text": "有竞秘奖励需要耗费空闲行程领取", "words": []},
            {"text": "消耗：030", "words": []},
            {"text": "领取奖励", "words": [{"text": "领取奖励", "x": 1150, "y": 958, "w": 120, "h": 28}]},
            {"text": "跳过", "words": [{"text": "跳过", "x": 670, "y": 975, "w": 70, "h": 28}]},
        ]
        reward_partial_15 = [
            {"text": "15/300+", "words": []},
            {"text": "3/6", "words": []},
            {"text": "有竞秘奖励需要耗费空闲行程领取", "words": []},
            {"text": "消耗：015", "words": []},
            {"text": "领取奖励", "words": [{"text": "领取奖励", "x": 1150, "y": 958, "w": 120, "h": 28}]},
            {"text": "跳过", "words": [{"text": "跳过", "x": 670, "y": 975, "w": 70, "h": 28}]},
        ]
        obtained_empty = [
            {"text": "0/300+", "words": []},
            {"text": "竞秘成功", "words": []},
            {"text": "获得道具", "words": []},
            {"text": "退出", "words": [{"text": "退出", "x": 670, "y": 975, "w": 70, "h": 28}]},
            {"text": "重新挑战", "words": [{"text": "重新挑战", "x": 1160, "y": 975, "w": 110, "h": 28}]},
        ]
        sink_dr = FakeInputSink()
        bot_dr = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="drain", auto_progress=False, auto_continue=False, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=reward_partial_30),
                FrameObservation(frame_rgb=None, ocr_lines=reward_partial_15),
                FrameObservation(frame_rgb=None, ocr_lines=obtained_empty),
            ]),
            sink_dr,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_dr.step_once(), "clear_rewards_adjust_minus")
        self.assertEqual(bot_dr.step_once(), "clear_rewards_claim")
        self.assertEqual(bot_dr.step_once(), "stopped_stamina_empty")
        self.assertEqual(
            [a.reason for a in sink_dr.actions if a.kind == "click"],
            ["clear_rewards_minus", "clear_rewards_claim", "first_clear_exit"],
        )

        # 5. Ironclad anti-crystal guard: stamina refill popup NEVER clicks Confirm, always Cancels & stops claiming
        refill_popup_ocr = [
            {"text": "空闲行程不足", "words": []},
            {"text": "是否消耗反应堆结晶补充空闲行程？", "words": []},
            {"text": "取消", "words": [{"text": "取消", "x": 680, "y": 720, "w": 80, "h": 30}]},
            {"text": "确定", "words": [{"text": "确定", "x": 1160, "y": 720, "w": 80, "h": 30}]},
        ]
        self.assertEqual(classify_screen_state(refill_popup_ocr, self.locale_list), "stamina_popup")
        sink_pop = FakeInputSink()
        bot_pop = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="drain", save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=refill_popup_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=reward_ocr_full),
            ]),
            sink_pop,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_pop.step_once(), "stamina_popup_cancel")
        self.assertTrue(bot_pop._stamina_exhausted)
        # Once exhausted, subsequent clear_rewards MUST skip instead of claiming again!
        self.assertEqual(bot_pop.step_once(), "clear_rewards_skip")
        self.assertEqual([a.reason for a in sink_pop.actions if a.kind == "click"], ["stamina_popup_cancel", "clear_rewards_skip"])

    def test_dry_run_hint_mode_never_stacks_unbought_shop_items(self) -> None:
        """Regression guard for dry-run hint mode bug:
        1. Sitting in shop for 6 consecutive ticks while bot recommends buying a Lager / Informant
           MUST NOT speculatively increment hand_levels, informants, rerolls, or exit shop.
        2. Once the human ACTUALLY buys slot 0 (slot flips to '暂无道具' + clues drop 12 -> 9),
           the upgrade is committed EXACTLY ONCE and stays stable across subsequent ticks.
        3. Live mode also defers committing buys until the next frame confirms the slot is sold out.
        """
        shop_unsold = [
            {"text": "桌边服务", "words": []},
            {"text": "知情者 0/5", "words": []},
            {"text": "12", "words": [{"text": "12", "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": "琥珀拉格", "words": [{"text": "琥珀拉格", "x": 620, "y": 310, "w": 110, "h": 26}]},
            {"text": "成对+15传闻 +2可信度", "words": [{"text": "成对+15传闻", "x": 620, "y": 360, "w": 160, "h": 22}]},
            {"text": "购买 3", "words": [{"text": "购买", "x": 790, "y": 465, "w": 80, "h": 24}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]
        shop_bought = [
            {"text": "桌边服务", "words": []},
            {"text": "知情者 0/5", "words": []},
            {"text": "9", "words": [{"text": "9", "x": 380, "y": 55, "w": 22, "h": 24}]},
            {"text": "暂无道具", "words": [{"text": "暂无道具", "x": 620, "y": 360, "w": 110, "h": 26}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]

        # 1. Dry-run: 6 ticks staring at unbought Golden Lager -> level stays 1! Then human buys -> level becomes 2 ONCE!
        sink_dry = FakeInputSink()
        bot_dry = ScarletGambitAssistant(
            RunnerConfig(dry_run=True, auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=shop_unsold),
                FrameObservation(frame_rgb=None, ocr_lines=shop_unsold),
                FrameObservation(frame_rgb=None, ocr_lines=shop_unsold),
                FrameObservation(frame_rgb=None, ocr_lines=shop_unsold),
                FrameObservation(frame_rgb=None, ocr_lines=shop_unsold),
                FrameObservation(frame_rgb=None, ocr_lines=shop_unsold),
                FrameObservation(frame_rgb=None, ocr_lines=shop_bought),
                FrameObservation(frame_rgb=None, ocr_lines=shop_bought),
            ]),
            sink_dry,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        for _ in range(6):
            out = bot_dry.step_once()
            self.assertEqual(out, "shop_buy")
            self.assertEqual(bot_dry.hand_levels["one_pair"], 1)  # NEVER stacks while unbought!
            self.assertEqual(bot_dry.lagers_used, 0)
            self.assertTrue(bot_dry._in_shop)

        # Now human clicks buy -> slot 0 becomes '暂无道具' and clues drop 12 -> 9
        bot_dry.step_once()
        self.assertEqual(bot_dry.hand_levels["one_pair"], 2)  # Committed EXACTLY ONCE!
        self.assertEqual(bot_dry.lagers_used, 1)
        # Subsequent tick with same sold-out shop must NOT double-commit
        bot_dry.step_once()
        self.assertEqual(bot_dry.hand_levels["one_pair"], 2)
        self.assertEqual(bot_dry.lagers_used, 1)

        # 2. Live mode deferred buy verification: dropped buy click (slot stays unsold) does NOT stack hand_levels!
        sink_live = FakeInputSink()
        bot_live = ScarletGambitAssistant(
            RunnerConfig(dry_run=False, auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=shop_unsold),
                FrameObservation(frame_rgb=None, ocr_lines=shop_unsold),  # Buy click missed!
                FrameObservation(frame_rgb=None, ocr_lines=shop_bought),  # Second buy click landed!
            ]),
            sink_live,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_live.step_once(), "shop_buy")
        self.assertEqual(bot_live.hand_levels["one_pair"], 1)  # Deferred until verified!
        self.assertEqual(bot_live.step_once(), "shop_buy")
        self.assertEqual(bot_live.hand_levels["one_pair"], 1)  # Missed click NOT committed!
        bot_live.step_once()
        self.assertEqual(bot_live.hand_levels["one_pair"], 2)  # Confirmed sold-out -> committed ONCE!

    def test_code_review_critical_and_major_regression_guards(self) -> None:
        """Guards every Critical (C1-C7) and Major (M2-M8) bug caught by independent code review."""
        import numpy as np
        from scarlet_gambit.engine.models import OwnedInformant
        from scarlet_gambit.runner.state_machine import parse_free_time, parse_reward_claim_info
        from scarlet_gambit.vision.cards_vision import CardVisionResult, HandVisionReader

        hr = HandVisionReader()

        # C1: Bright Play button at y=665..720 + single raised card + non-adjacent raised cards MUST yield layout="selected"
        def make_realistic_frame(raised: set[int], light_bg_slot: int | None = None) -> np.ndarray:
            frame = np.full((1080, 1920, 3), (38, 22, 24), dtype=np.uint8)
            # Draw bright cream Play button right above hand (y=665..720, x=1071..1380)
            frame[665:720, 1071:1380] = (232, 224, 194)
            left, top, width = 526, 805, 886
            sw = width / 8.0
            if light_bg_slot is not None:
                lx0 = left + int(round(light_bg_slot * sw)) + 8
                lx1 = left + int(round((light_bg_slot + 1) * sw)) - 8
                frame[top - 52 : top - 8, lx0:lx1] = (210, 210, 210)
            for i in range(8):
                x0 = left + int(round(i * sw)) + 4
                x1 = left + int(round((i + 1) * sw)) - 4
                yt = top - 70 if i in raised else top
                frame[yt : yt + 172, x0:x1] = (238, 236, 232)
            return frame

        g_clean = hr.detect_hand_geometry(make_realistic_frame(set()))
        self.assertIsNotNone(g_clean)
        self.assertEqual(g_clean["layout"], "clean")

        g_one = hr.detect_hand_geometry(make_realistic_frame({2}))
        self.assertIsNotNone(g_one)
        self.assertEqual(g_one["layout"], "selected")

        g_nonadj = hr.detect_hand_geometry(make_realistic_frame({0, 1, 3, 4}))
        self.assertIsNotNone(g_nonadj)
        self.assertEqual(g_nonadj["layout"], "selected")
        _, meta_sel = hr.read_hand(make_realistic_frame({0, 1, 3, 4}))
        self.assertEqual(meta_sel.get("layout"), "selected")

        # M4: Neutral-bright opponent outfit behind slot 6 (identical in baseline & after) must NOT false-positive!
        base_light = make_realistic_frame(set(), light_bg_slot=6)
        after_light = make_realistic_frame({0, 1}, light_bg_slot=6)
        sel_slots, _ = hr.detect_selected_slots(after_light, g_clean, 8, baseline_rgb=base_light)
        self.assertEqual(sel_slots, {0, 1})

        # C4 + C5: Repair loop deselects extra BEFORE missing; after_rgb=None fails closed (never confirms play!)
        class StubHR(HandVisionReader):
            def detect_hand_geometry(self, rgb_any: np.ndarray):
                return dict(g_clean)

            def read_hand(self, rgb_any: np.ndarray, expected_count: int | None = None):
                ranks = ["A", "A", "A", "K", "K", "5", "4", "2"]
                suits = ["moon", "rose", "snowflake", "moon", "feather", "rose", "feather", "snowflake"]
                sw = g_clean["width"] / 8.0
                cards = [
                    CardVisionResult(i, ranks[i], suits[i], g_clean["left"] + int(round((i + 0.5) * sw)), 885, 10.0, 50.0, 100)
                    for i in range(8)
                ]
                return cards, {"layout": "clean", "card_count": 8, "geom": dict(g_clean)}

        in_game_500 = [
            {"text": "回合 1/8", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：500", "words": []},
            {"text": "出牌(4)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(4)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
        ]

        class VerifySeqSource:
            def __init__(self, obs: FrameObservation, frames: list[np.ndarray | None]):
                self._obs = obs
                self._frames = list(frames)

            def capture(self, lang: str) -> FrameObservation:
                return self._obs

            def capture_rgb(self) -> np.ndarray | None:
                return self._frames.pop(0) if self._frames else None

            def close(self) -> None:
                pass

        # C4: 5-card cap full with wrong slot 5 instead of 4 -> MUST deselect 5 BEFORE selecting 4!
        sink_ord = FakeInputSink()
        bot_ord = ScarletGambitAssistant(
            RunnerConfig(click_delay_ms=20, verify_card_selection=True, save_unknown_cards=False),
            VerifySeqSource(
                FrameObservation(frame_rgb=make_realistic_frame(set()), ocr_lines=in_game_500),
                [
                    make_realistic_frame(set()),  # Pre-click stability check
                    make_realistic_frame({0, 1, 2, 3, 5}),
                    make_realistic_frame({0, 1, 2, 3, 4}),
                ],
            ),
            sink_ord,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            hand_reader=StubHR(),
            logger=lambda _: None,
        )
        self.assertEqual(bot_ord.step_once(), "in_game_play")
        click_reasons = [a.reason for a in sink_ord.actions if a.kind == "click"]
        self.assertLess(click_reasons.index("repair_deselect_card_5"), click_reasons.index("repair_select_card_4"))

        # C5: capture_rgb returning None fails closed (no confirm_play!)
        sink_none = FakeInputSink()
        bot_none = ScarletGambitAssistant(
            RunnerConfig(click_delay_ms=0, verify_card_selection=True, save_unknown_cards=False),
            VerifySeqSource(
                FrameObservation(frame_rgb=make_realistic_frame(set()), ocr_lines=in_game_500),
                [make_realistic_frame(set()), None],
            ),
            sink_none,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            hand_reader=StubHR(),
            logger=lambda _: None,
        )
        self.assertEqual(bot_none.step_once(), "waiting_clean_hand")
        self.assertNotIn("confirm_play", [a.reason for a in sink_none.actions])

        # C2: ft < cost after 12 [-] attempts MUST skip (never claim!), and missing ft/cost fails closed after wait
        rew_low = [
            {"text": "15/300+", "words": []},
            {"text": "6/6", "words": []},
            {"text": "有竞秘奖励需要耗费空闲行程领取", "words": []},
            {"text": "消耗：030", "words": []},
            {"text": "领取奖励", "words": [{"text": "领取奖励", "x": 1150, "y": 975, "w": 120, "h": 28}]},
            {"text": "跳过", "words": [{"text": "跳过", "x": 670, "y": 975, "w": 70, "h": 28}]},
        ]
        sink_c2 = FakeInputSink()
        bot_c2 = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="drain", save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=rew_low)]),
            sink_c2,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot_c2._reward_adjust_clicks = 16
        self.assertEqual(bot_c2.step_once(), "clear_rewards_skip_empty")
        self.assertEqual(bot_c2._rewards_claimed_runs, 0)

        rew_unreadable = [
            {"text": "有竞秘奖励需要耗费空闲行程领取", "words": []},
            {"text": "领取奖励", "words": [{"text": "领取奖励", "x": 1150, "y": 975, "w": 120, "h": 28}]},
            {"text": "跳过", "words": [{"text": "跳过", "x": 670, "y": 975, "w": 70, "h": 28}]},
        ]
        sink_unr = FakeInputSink()
        bot_unr = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="drain", save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=rew_unreadable)] * 3),
            sink_unr,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_unr.step_once(), "clear_rewards_wait_ocr")
        self.assertEqual(bot_unr.step_once(), "clear_rewards_wait_ocr")
        self.assertEqual(bot_unr.step_once(), "clear_rewards_skip_unreadable")
        self.assertEqual(bot_unr._rewards_claimed_runs, 0)

        # C3: Expanded wording ('空闲行程补充') + generic Cancel+Confirm dialog NEVER classify as modal_confirm!
        generic_dual = [
            {"text": "确认消耗道具继续操作？", "words": []},
            {"text": "取消", "words": [{"text": "取消", "x": 680, "y": 900, "w": 80, "h": 30}]},
            {"text": "确定", "words": [{"text": "确定", "x": 1160, "y": 900, "w": 80, "h": 30}]},
        ]
        self.assertEqual(classify_screen_state(generic_dual, self.locale_list), "stamina_popup")
        self.assertEqual(classify_screen_state([{"text": "空闲行程补充", "words": []}], self.locale_list), "stamina_popup")
        # Rollback claim count & cap popup retries
        sink_c3 = FakeInputSink()
        bot_c3 = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="count", claim_rewards_limit=2, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=generic_dual)] * 4),
            sink_c3,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot_c3._claimed_this_settlement = True
        bot_c3._rewards_claimed_runs = 1
        self.assertEqual(bot_c3.step_once(), "stamina_popup_cancel")
        self.assertEqual(bot_c3._rewards_claimed_runs, 1)  # Keep prior confirmed claims.
        self.assertEqual(bot_c3.step_once(), "stamina_popup_cancel")
        self.assertEqual(bot_c3.step_once(), "stamina_popup_cancel")
        self.assertEqual(bot_c3.step_once(), "stopped_stamina_empty")  # Retry cap stops cleanly!

        # C7: Single-frame OCR drop '回合 1/12' mid-run with informants owned MUST NOT wipe informants/hand_levels!
        sink_c7 = FakeInputSink()
        bot_c7 = ScarletGambitAssistant(
            RunnerConfig(save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(
                    frame_rgb=None,
                    ocr_lines=[
                        {"text": "回合 1/12", "words": []},
                        {"text": "知情者 2/5", "words": []},
                        {"text": "对方：15000", "words": []},
                        {"text": "出牌(4)", "words": []},
                        {"text": "弃牌(3)", "words": []},
                    ],
                )
            ]),
            sink_c7,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot_c7.current_round = 11
        bot_c7.informants = [OwnedInformant("inf_bandit"), OwnedInformant("inf_radiation")]
        bot_c7.hand_levels["one_pair"] = 5
        bot_c7.tracker.draw(30)
        bot_c7._round_score_max = 4530
        bot_c7.step_once()
        self.assertEqual(bot_c7.current_round, 11)
        self.assertEqual(len(bot_c7.tracker.remaining), 22)
        self.assertEqual(bot_c7._round_score_max, 4530)
        self.assertEqual(len(bot_c7.informants), 2)
        self.assertEqual(bot_c7.hand_levels["one_pair"], 5)

        # M2 + M3: count mode stops cleanly at free_time < 5 even if OCR drops X/300 on Obtained Items after 30-30=0!
        rew_exact_30 = [
            {"text": "030/300+", "words": []},
            {"text": "6/6", "words": []},
            {"text": "有竞秘奖励需要耗费空闲行程领取", "words": []},
            {"text": "Cost 30", "words": []},
            {"text": "领取奖励", "words": [{"text": "领取奖励", "x": 1150, "y": 975, "w": 120, "h": 28}]},
            {"text": "跳过", "words": [{"text": "跳过", "x": 670, "y": 975, "w": 70, "h": 28}]},
        ]
        self.assertEqual(parse_free_time(rew_exact_30), (30, 300))
        self.assertEqual(parse_reward_claim_info(rew_exact_30)["cost"], 30)
        obtained_no_ft = [
            {"text": "竞秘成功", "words": []},
            {"text": "获得道具", "words": []},
            {"text": "退出", "words": [{"text": "退出", "x": 670, "y": 975, "w": 70, "h": 28}]},
            {"text": "重新挑战", "words": [{"text": "重新挑战", "x": 1160, "y": 975, "w": 110, "h": 28}]},
        ]
        sink_m2 = FakeInputSink()
        bot_m2 = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="count", claim_rewards_limit=5, auto_progress=False, auto_continue=False, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=rew_exact_30),
                FrameObservation(frame_rgb=None, ocr_lines=obtained_no_ft),
            ]),
            sink_m2,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_m2.step_once(), "clear_rewards_claim")
        self.assertEqual(bot_m2.step_once(), "stopped_stamina_empty")
        self.assertEqual([a.reason for a in sink_m2.actions if a.kind == "click"], ["clear_rewards_claim", "first_clear_exit"])

        # M7: Dry-run on opponent_select 8/8 stays idle instead of terminating run
        sink_m7 = FakeInputSink()
        bot_m7 = ScarletGambitAssistant(
            RunnerConfig(dry_run=True, auto_progress=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=[{"text": "红藤漫游 8", "words": []}, {"text": "已通关 8/8", "words": []}])
            ]),
            sink_m7,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_m7.step_once(), "idle_opponent_select")

        # M8: level_select enforces max_stage_retries when auto_progress=False and claim_rewards_mode='drain'
        sink_m8 = FakeInputSink()
        bot_m8 = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="drain", auto_progress=False, max_stage_retries=3, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=[{"text": "关卡选择", "words": []}, {"text": "开始竞秘", "words": []}])
            ]),
            sink_m8,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot_m8._stage_failures = 3
        self.assertEqual(bot_m8.step_once(), "stopped_failure")

    def test_tier1_tracker_reset_verified_shop_ops_and_scoring_wait(self) -> None:
        """Guards Tier-1 systemic fixes:
        1. DeckTracker incremental mark_observed_hand never double-drains same hand (even on Gratia 2-copy deck)
           and resets cleanly on round transition via _reset_round_trackers().
        2. Shop reorder verifies slot tile swap via capture_rgb (failed drag preserves order & disables after 2 fails);
           reroll & sell never mutate optimistically when clicks miss or HUD count is unreadable.
        3. Active score-roll animation after a play returns 'waiting_scoring_animation' instead of premature clicks.
        """
        import numpy as np
        from scarlet_gambit.engine.deck_tracker import DeckTracker
        from scarlet_gambit.engine.models import OpponentConfig, OwnedInformant, PlayingCard
        from scarlet_gambit.vision.coordinates import INFORMANT_SLOT_CENTERS

        # 1. DeckTracker idempotent observation on Gratia's 2-copy deck (26 Moon + 26 Feather)
        gratia = OpponentConfig.from_rules(self.rules, "gratia")
        dt = DeckTracker.for_opponent(gratia)
        self.assertEqual(len(dt.remaining), 52)
        hand1 = [
            PlayingCard("A", "moon"), PlayingCard("K", "moon"), PlayingCard("Q", "moon"), PlayingCard("J", "moon"),
            PlayingCard("10", "feather"), PlayingCard("9", "feather"), PlayingCard("8", "feather"), PlayingCard("7", "feather"),
        ]
        for _ in range(5):
            dt.mark_observed_hand(hand1)
        self.assertEqual(len(dt.remaining), 44)  # Must NEVER drain the 2nd copy of A:moon on repeated polls!
        # Keep 4 moon cards + draw 4 new (including 2nd copy of A:moon!)
        hand2 = hand1[:4] + [
            PlayingCard("A", "moon"), PlayingCard("6", "feather"), PlayingCard("5", "feather"), PlayingCard("4", "feather"),
        ]
        dt.mark_observed_hand(hand2)
        self.assertEqual(len(dt.remaining), 40)

        # Round transition on round_banner MUST call tracker.start_round() back to 52!
        sink_rt = FakeInputSink()
        bot_rt = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=[{"text": "回合开始", "words": []}, {"text": "回合 2/8", "words": []}]),
            ]),
            sink_rt,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot_rt.tracker.mark_observed_hand(hand1)
        self.assertEqual(len(bot_rt.tracker.remaining), 44)
        self.assertEqual(bot_rt.step_once(), "banner_continue")
        self.assertEqual(bot_rt.current_round, 2)
        self.assertEqual(len(bot_rt.tracker.remaining), 52)  # Reshuffled cleanly for Round 2!

        # 2a. Shop reorder visual verification: failed drag preserves order & disables reorder after 2 failures
        def make_shop_slots_frame(slot_colors: list[tuple[int, int, int]]) -> np.ndarray:
            frame = np.full((1080, 1920, 3), (20, 14, 18), dtype=np.uint8)
            for idx, color in enumerate(slot_colors):
                cx, cy = INFORMANT_SLOT_CENTERS[idx]
                frame[cy - 24 : cy + 24, cx - 52 : cx + 52] = color
            return frame

        frame_orig = make_shop_slots_frame([(220, 40, 40), (40, 210, 60)])
        frame_swapped = make_shop_slots_frame([(40, 210, 60), (220, 40, 40)])
        shop_reorder_ocr = [
            {"text": "桌边服务", "words": []},
            {"text": "知情者 2/5", "words": []},
            {"text": "15", "words": [{"text": "15", "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": "暂无道具", "words": [{"text": "暂无道具", "x": 620, "y": 360, "w": 110, "h": 26}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]

        class DragVerifySource:
            def __init__(self, obs_frames: list[np.ndarray], post_drag_frames: list[np.ndarray]):
                self._obs = list(obs_frames)
                self._post = list(post_drag_frames)

            def capture(self, lang: str) -> FrameObservation:
                f = self._obs.pop(0) if len(self._obs) > 1 else self._obs[0]
                return FrameObservation(frame_rgb=f, ocr_lines=shop_reorder_ocr)

            def capture_rgb(self) -> np.ndarray:
                return self._post.pop(0) if len(self._post) > 1 else self._post[0]

            def close(self) -> None:
                pass

        # Suboptimal order: xMult (Delight) above +Mult -> shop_planner wants to reorder [1, 0]
        # Failed drags (frame stays frame_orig) -> MUST keep original order, then disable reorder on 2nd failure!
        sink_re = FakeInputSink()
        bot_re = ScarletGambitAssistant(
            RunnerConfig(auto_shop=True, save_unknown_cards=False),
            DragVerifySource([frame_orig, frame_orig, frame_orig], [frame_orig, frame_orig]),
            sink_re,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot_re.informants = [
            OwnedInformant("inf_bandit", edition="delight", buy_price=8),
            OwnedInformant("inf_twin_crown", edition=None, buy_price=4),
        ]
        self.assertEqual(bot_re.step_once(), "shop_reorder")
        self.assertEqual([i.card_id for i in bot_re.informants], ["inf_bandit", "inf_twin_crown"])  # Unchanged!
        self.assertEqual(bot_re._shop_reorder_failures, 1)
        self.assertEqual(bot_re.step_once(), "shop_reorder")
        self.assertEqual([i.card_id for i in bot_re.informants], ["inf_bandit", "inf_twin_crown"])
        self.assertTrue(bot_re._shop_reorder_disabled)

        # Successful drag (post_drag returns frame_swapped) -> commits order swap cleanly!
        sink_re_ok = FakeInputSink()
        bot_re_ok = ScarletGambitAssistant(
            RunnerConfig(auto_shop=True, save_unknown_cards=False),
            DragVerifySource([frame_orig], [frame_swapped]),
            sink_re_ok,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot_re_ok.informants = [
            OwnedInformant("inf_bandit", edition="delight", buy_price=8),
            OwnedInformant("inf_twin_crown", edition=None, buy_price=4),
        ]
        self.assertEqual(bot_re_ok.step_once(), "shop_reorder")
        self.assertEqual([i.card_id for i in bot_re_ok.informants], ["inf_twin_crown", "inf_bandit"])

        # 2b. Deferred reroll & sell: missed reroll does NOT inflate reroll_cost; unreadable sell does NOT blind-pop!
        shop_reroll_same = [
            {"text": "桌边服务", "words": []},
            {"text": "知情者 1/5", "words": []},
            {"text": "30", "words": [{"text": "30", "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": "琥珀拉格", "words": [{"text": "琥珀拉格", "x": 620, "y": 310, "w": 110, "h": 26}]},
            {"text": "购买 3", "words": [{"text": "购买", "x": 790, "y": 465, "w": 80, "h": 24}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]
        shop_reroll_done = [
            {"text": "桌边服务", "words": []},
            {"text": "知情者 1/5", "words": []},
            {"text": "26", "words": [{"text": "26", "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": "三花拉格", "words": [{"text": "三花拉格", "x": 620, "y": 310, "w": 110, "h": 26}]},
            {"text": "购买 3", "words": [{"text": "购买", "x": 790, "y": 465, "w": 80, "h": 24}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]
        sink_rr = FakeInputSink()
        bot_rr = ScarletGambitAssistant(
            RunnerConfig(auto_shop=False, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=shop_reroll_same),
                FrameObservation(frame_rgb=None, ocr_lines=shop_reroll_done),
            ]),
            sink_rr,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        # Simulate pending missed reroll (clues stayed 30, cards unchanged) -> reroll_cost stays 4!
        bot_rr._in_shop = True
        bot_rr._pending_reroll = True
        bot_rr._pending_reroll_clues_before = 30
        bot_rr.step_once()
        self.assertEqual(bot_rr.rerolls_used, 0)
        self.assertEqual(bot_rr.reroll_cost, 4)

        # Simulate confirmed reroll (clues dropped 30 -> 26) -> reroll_cost increments 4 -> 5!
        bot_rr._in_shop = True
        bot_rr._pending_reroll = True
        bot_rr._pending_reroll_clues_before = 30
        bot_rr.step_once()
        self.assertEqual(bot_rr.rerolls_used, 1)
        self.assertEqual(bot_rr.reroll_cost, 5)

        # Unreadable sell (HUD count missing & clues unchanged) must NOT blindly pop!
        shop_no_count = [
            {"text": "桌边服务", "words": []},
            {"text": "20", "words": [{"text": "20", "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]
        bot_sell = ScarletGambitAssistant(
            RunnerConfig(auto_shop=False, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=shop_no_count)]),
            FakeInputSink(),
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot_sell.informants = [OwnedInformant("inf_bandit", buy_price=6)]
        bot_sell._in_shop = True
        bot_sell._last_sell_idx = 0
        bot_sell._last_sell_owned_before = 1
        bot_sell._last_sell_clues_before = 20
        bot_sell.step_once()
        self.assertEqual(len(bot_sell.informants), 1)  # Conservatively kept!

        # 3. Active score-roll after a play returns 'waiting_scoring_animation' instead of starting a premature 2nd play
        bot_anim = ScarletGambitAssistant(
            RunnerConfig(save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(
                    frame_rgb=np.zeros((1080, 1920, 3), dtype=np.uint8),
                    ocr_lines=[
                        {"text": "我方：850", "words": []},
                        {"text": "对方：2000", "words": []},
                        {"text": "出牌(3)", "words": []},
                        {"text": "弃牌(4)", "words": []},
                    ],
                )
            ]),
            FakeInputSink(),
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot_anim._last_play_ts = 1.0  # Simulate play just occurred in this round
        bot_anim._round_score_max = 400
        self.assertEqual(bot_anim.step_once(), "waiting_scoring_animation")

    # ------------------------------------------------------------------
    # Batch-1 Focused Public-Seam Behavioral Slices (TDD Red -> Green)
    # ------------------------------------------------------------------

    @staticmethod
    def _defeat_3btn_ocr(
        *,
        ft_text: str = "226/300",
        cost_text: str = "消 耗 ： 0 60",
        include_retry: bool = True,
        include_claim: bool = True,
        retry_x: int = 931,
    ) -> list[dict]:
        lines = [
            {"text": "竞 谶 败", "words": []},
            {"text": "获 得 道 具", "words": []},
            {"text": "12 / 12", "words": [{"text": "12/12", "x": 922, "y": 589, "w": 76, "h": 29}]},
            {"text": "有 竞 秘 奖 励 需 要 耗 费 空 闲 行 程 领 取", "words": []},
            {"text": f"（ 0 ` 孬 {ft_text} +", "words": [{"text": ft_text, "x": 1650, "y": 45, "w": 180, "h": 24}]},
            {"text": cost_text, "words": []},
            {"text": "退 出", "words": [{"text": "退 出", "x": 605, "y": 978, "w": 42, "h": 22}]},
        ]
        if include_retry:
            lines.append({"text": "重 新 挑 战", "words": [{"text": "重 新 挑 战", "x": retry_x, "y": 978, "w": 88, "h": 22}]})
        if include_claim:
            lines.append({"text": "领 取 奖 励", "words": [{"text": "领 取 奖 励", "x": 1264, "y": 978, "w": 87, "h": 22}]})
        return lines

    def test_p0_defeat_3btn_rejects_retry_coord_inside_claim_hitbox(self) -> None:
        """P0-1a: Mis-OCR'd retry center inside Claim button hitbox (x=1150 < 1187 but >= 1148) must fall back to (960, 988)."""
        # retry word x=1110, w=88 -> center x=1154 (inside Claim visual box 1148..1470!)
        ocr = self._defeat_3btn_ocr(retry_x=1110)
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", claim_rewards_mode="off", auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=ocr)]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "failure_retry")
        clicks = [a for a in sink.actions if a.kind == "click"]
        self.assertEqual(len(clicks), 1)
        self.assertEqual(clicks[0].coords, (960, 988))

    def test_p0_defeat_3btn_dropped_claim_and_retry_falls_back_safely_to_center(self) -> None:
        """P0-1b: When OCR drops both Claim and Retry on 3-button defeat, Cost / 12-12 / left-shifted Exit cues block BTN_RETRY (1220)."""
        cases = [
            (
                "en_cost_cue",
                [
                    {"text": "Contention Failed", "words": []},
                    {"text": "Cost: 60", "words": []},
                    {"text": "Exit", "words": [{"text": "Exit", "x": 685, "y": 978, "w": 42, "h": 22}]},
                ],
            ),
            (
                "chest_selector_cue",
                [
                    {"text": "竞 谶 败", "words": []},
                    {"text": "12 / 12", "words": [{"text": "12/12", "x": 922, "y": 589, "w": 76, "h": 29}]},
                    {"text": "退 出", "words": [{"text": "退 出", "x": 685, "y": 978, "w": 42, "h": 22}]},
                ],
            ),
            (
                "left_shifted_exit_cue",
                [
                    {"text": "竞 谶 败", "words": []},
                    {"text": "获 得 道 具", "words": []},
                    {"text": "退 出", "words": [{"text": "退 出", "x": 605, "y": 978, "w": 42, "h": 22}]},
                ],
            ),
        ]
        for label, ocr in cases:
            with self.subTest(case=label):
                sink = FakeInputSink()
                bot = ScarletGambitAssistant(
                    RunnerConfig(opponent_id="alf", difficulty="I", claim_rewards_mode="off", auto_continue=True, save_unknown_cards=False),
                    ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=ocr)]),
                    sink,
                    card_db=self.db,
                    rules=self.rules,
                    locales=self.locales,
                    logger=lambda _: None,
                )
                self.assertEqual(bot.step_once(), "failure_retry")
                clicks = [a for a in sink.actions if a.kind == "click"]
                self.assertEqual(len(clicks), 1)
                self.assertEqual(clicks[0].coords, (960, 988))

    def test_p0_defeat_post_claim_dropped_failure_banner_never_exits_or_resets_failures(self) -> None:
        """P0-2: Defeat 2-button post-claim where OCR drops '竞秘失败' stays in defeat handler (no Exit to Red Rose, no failure wipe)."""
        hand8 = [
            ("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"),
            ("9", "moon"), ("7", "rose"), ("5", "snowflake"), ("2", "feather"),
        ]
        frame8 = make_readable_hand_frame(hand8)
        in_game_ocr = [
            {"text": "回合 11/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：12000", "words": []},
            {"text": "出牌(1)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(0)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "20 / 52", "words": [{"text": "20/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]
        # Sub-screen 3 where stylized '竞 谶 败' dropped completely from WinRT OCR!
        defeat_2btn_no_banner = [
            {"text": "获 得 道 具", "words": []},
            {"text": "166 / 300", "words": [{"text": "166/300", "x": 1650, "y": 45, "w": 180, "h": 24}]},
            {"text": "退 出", "words": [{"text": "退 出", "x": 685, "y": 978, "w": 41, "h": 22}]},
            {"text": "重 新 挑 战", "words": [{"text": "重 新 挑 战", "x": 1170, "y": 978, "w": 88, "h": 22}]},
        ]
        telemetry_log: list[dict] = []
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="alf",
                difficulty="I",
                claim_rewards_mode="count",
                claim_rewards_limit=1,
                auto_continue=False,
                auto_progress=False,
                verify_card_selection=False,
                save_unknown_cards=False,
            ),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=frame8, ocr_lines=in_game_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=self._defeat_3btn_ocr()),
                FrameObservation(frame_rgb=None, ocr_lines=defeat_2btn_no_banner),
            ]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telemetry_log.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "in_game_play")
        self.assertEqual(bot.step_once(), "failure_rewards_claim")
        self.assertEqual(telemetry_log[-1]["rewards_claimed"], 0)
        clicks_before = len(sink.physical_clicks)
        self.assertEqual(bot.step_once(), "stopped_rewards_done")
        self.assertEqual(telemetry_log[-1]["rewards_claimed"], 1)
        # Zero clicks on post-claim defeat screen (must NOT click Exit to 01 Red Rose!)
        self.assertEqual(len(sink.physical_clicks), clicks_before)

        # Also prove dropped banner on 2-button defeat does NOT wipe failure streak across max_stage_retries=2
        defeat_summary = [
            {"text": "竞 谶 败", "words": []},
            {"text": "知 情 者 组 合", "words": []},
            {"text": "点 击 空 白 处 继 续", "words": []},
        ]
        sink2 = FakeInputSink()
        bot2 = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="alf",
                difficulty="I",
                claim_rewards_mode="off",
                auto_progress=True,
                max_stage_retries=2,
                verify_card_selection=False,
                save_unknown_cards=False,
            ),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=frame8, ocr_lines=in_game_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=defeat_summary),
                FrameObservation(frame_rgb=None, ocr_lines=defeat_2btn_no_banner),
                FrameObservation(frame_rgb=frame8, ocr_lines=in_game_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=defeat_summary),
                FrameObservation(frame_rgb=None, ocr_lines=defeat_2btn_no_banner),
            ]),
            sink2,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot2.step_once(), "in_game_play")
        self.assertEqual(bot2.step_once(), "failure_summary_continue")
        self.assertEqual(bot2.step_once(), "failure_retry")
        self.assertEqual(bot2.step_once(), "in_game_play")
        self.assertEqual(bot2.step_once(), "failure_summary_continue")
        self.assertEqual(bot2.step_once(), "stopped_failure")

    def test_p1_parse_clue_balance_rejects_signed_delta_strings(self) -> None:
        """P1-4a: Signed shop spend/gain deltas ('-8', '-4', '+3', unicode minus) must never parse as balance."""
        for bad in ("-8", "-4", "+3", "−8", "－4", "–6"):
            with self.subTest(raw=bad):
                lines = [{"text": bad, "words": [{"text": bad, "x": 380, "y": 55, "w": 30, "h": 24}]}]
                self.assertIsNone(parse_clue_balance(lines, "shop"))
        ok_lines = [{"text": "12", "words": [{"text": "12", "x": 380, "y": 55, "w": 30, "h": 24}]}]
        self.assertEqual(parse_clue_balance(ok_lines, "shop"), 12)

    def test_p1_shop_mid_spend_red_delta_triggers_wait_without_premature_exit(self) -> None:
        """P1-4b: Buying in shop then seeing red '-4' spend delta triggers shop_waiting_clues (no stale buy, no early exit)."""
        shop_t1 = [
            {"text": "桌边服务", "words": []},
            {"text": "知情者 0/6", "words": []},
            {"text": "20", "words": [{"text": "20", "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": "挑剔", "words": [{"text": "挑剔", "x": 605, "y": 299, "w": 40, "h": 21}]},
            {"text": "普通", "words": [{"text": "普通", "x": 849, "y": 301, "w": 30, "h": 16}]},
            {"text": "弃牌次数+1", "words": [{"text": "弃牌", "x": 603, "y": 331, "w": 88, "h": 17}]},
            {"text": "4 购买", "words": [{"text": "4", "x": 833, "y": 466, "w": 77, "h": 21}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]
        # Tick 2: red '-4' delta overlays top-left clue area during spend animation
        shop_t2_delta = [
            {"text": "桌边服务", "words": []},
            {"text": "知情者 1/6", "words": []},
            {"text": "-4", "words": [{"text": "-4", "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": "暂无道具", "words": [{"text": "暂无道具", "x": 620, "y": 360, "w": 110, "h": 26}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]
        # Tick 3: delta fades and real balance '16' appears
        shop_t3_settled = [
            {"text": "桌边服务", "words": []},
            {"text": "知情者 1/6", "words": []},
            {"text": "16", "words": [{"text": "16", "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": "暂无道具", "words": [{"text": "暂无道具", "x": 620, "y": 360, "w": 110, "h": 26}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]
        telem: list[dict] = []
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=shop_t1),
                FrameObservation(frame_rgb=None, ocr_lines=shop_t2_delta),
                FrameObservation(frame_rgb=None, ocr_lines=shop_t3_settled),
            ]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "shop_buy")
        clicks_after_buy = len(sink.physical_clicks)
        self.assertEqual(bot.step_once(), "shop_waiting_clues")
        self.assertEqual(len(sink.physical_clicks), clicks_after_buy)
        self.assertEqual(bot.step_once(), "shop_next_round")
        self.assertEqual([i["card_id"] for i in telem[-1]["informants"]], ["inf_picky"])
        self.assertEqual(telem[-1]["clues"], 16)

    def test_p1_paused_menu_wins_even_when_dimmed_play_bleeds_through(self) -> None:
        """P1-5: Pause overlay with dimmed '出牌(3)' bleeding through still classifies as paused_menu with 0 clicks."""
        ocr = [
            {"text": "0 暂 停 中", "words": []},
            {"text": "暂 时 离 开", "words": []},
            {"text": "出牌(3)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
        ]
        self.assertEqual(classify_screen_state(ocr, self.locale_list), "paused_menu")
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=ocr)]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "paused_menu")
        self.assertEqual(len(sink.physical_clicks), 0)

    def test_p1_empty_deck_small_hand_mismatch_waits_for_deal(self) -> None:
        """P1-6a: When deck is 0/52 and HUD says 5/8, mismatched card counts (4 or 6 visible) must wait as waiting_hand_deal."""
        cards_6 = [
            ("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"),
            ("9", "moon"), ("7", "rose"),
        ]
        ocr = [
            {"text": "回合 11/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：12000", "words": []},
            {"text": "出牌(2)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(0)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "5 / 8", "words": [{"text": "5/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "0 / 52", "words": [{"text": "0/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]
        for k in (4, 6):
            with self.subTest(visible_cards=k):
                sink = FakeInputSink()
                bot = ScarletGambitAssistant(
                    RunnerConfig(opponent_id="alf", difficulty="I", verify_card_selection=False, save_unknown_cards=False),
                    ScriptedFrameSource([FrameObservation(frame_rgb=make_readable_hand_frame(cards_6[:k]), ocr_lines=ocr)]),
                    sink,
                    card_db=self.db,
                    rules=self.rules,
                    locales=self.locales,
                    logger=lambda _: None,
                )
                self.assertEqual(bot.step_once(), "waiting_hand_deal")
                self.assertEqual(len(sink.physical_clicks), 0)

    def test_p1_dropped_deck_counter_small_hand_escapes_after_four_stable_ticks(self) -> None:
        """P1-6b: If OCR drops '0/52' on a genuine 5/8 endgame hand, 4 identical stable ticks escape and play."""
        frame5 = make_readable_hand_frame([
            ("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"), ("9", "moon"),
        ])
        ocr = [
            {"text": "回合 11/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：12000", "words": []},
            {"text": "出牌(2)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(0)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "5 / 8", "words": [{"text": "5/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
        ]
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", verify_card_selection=False, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=frame5, ocr_lines=ocr)] * 4),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        for _ in range(3):
            self.assertEqual(bot.step_once(), "waiting_hand_deal")
        self.assertEqual(len(sink.physical_clicks), 0)
        self.assertEqual(bot.step_once(), "in_game_play")
        self.assertGreater(len(sink.physical_clicks), 0)

    def test_p1_waiting_hand_stable_parks_cursor_neutral_to_break_hover_loop(self) -> None:
        """P1-6c: Pre-click geometry shift aborts with 0 clicks AND parks cursor at (960, 620) to clear hover zoom."""
        hand8 = [
            ("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"),
            ("9", "moon"), ("7", "rose"), ("5", "snowflake"), ("2", "feather"),
        ]
        frame_base = make_readable_hand_frame(hand8, shift_x=0)
        frame_shifted = make_readable_hand_frame(hand8, shift_x=40)
        ocr = [
            {"text": "回合 2/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：225", "words": []},
            {"text": "出牌(3)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(4)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "44 / 52", "words": [{"text": "44/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]

        class RealShiftSource:
            def capture(self, lang: str) -> FrameObservation:
                return FrameObservation(frame_rgb=frame_base, ocr_lines=ocr)

            def capture_rgb(self):
                return frame_shifted

            def close(self) -> None:
                pass

        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", save_unknown_cards=False),
            RealShiftSource(),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "waiting_hand_stable")
        self.assertEqual(len(sink.physical_clicks), 0)
        self.assertTrue(any(a.kind == "move" and a.coords == (960, 620) for a in sink.actions))

    def test_p1_opponent_select_ignores_substring_badge_and_word_fragment_false_hits(self) -> None:
        """P1-7: Right-side '0/2' or 'Half' must NOT false-hit badge '02' / EN 'Alf'; falls back to card center (1245, 460)."""
        ocr = [
            {"text": "红 藤 秘 弈", "words": []},
            {"text": "开 局 时 ， 額 外 获 得 10 则 秘 密 线", "words": [{"text": "开", "x": 244, "y": 433, "w": 267, "h": 21}]},
            {"text": "红 藤 漫 游 16", "words": []},
            {"text": "Half", "words": [{"text": "Half", "x": 1450, "y": 440, "w": 60, "h": 24}]},
            {"text": "0/2", "words": [{"text": "0/2", "x": 1680, "y": 440, "w": 44, "h": 24}]},
            {"text": "挑 战", "words": [{"text": "挑 战", "x": 1645, "y": 931, "w": 70, "h": 34}]},
            {"text": "已 通 关 8 / 8", "words": [{"text": "已通关", "x": 1635, "y": 981, "w": 96, "h": 21}]},
        ]
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=ocr)]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "opponent_select_switch")
        clicks = [a for a in sink.actions if a.kind == "click"]
        self.assertEqual(len(clicks), 1)
        self.assertEqual(clicks[0].coords, (1245, 460))

    def test_p2_reward_minus_cap_allows_up_to_16_adjustments_for_14_round_stages(self) -> None:
        """P2-8: 14-round Diff VII/VIII needs up to 13 [-] clicks (14/14 -> 1/14); cap is 16 before fail-closed stop."""
        ocr_low = self._defeat_3btn_ocr(ft_text="15/300", cost_text="消 耗 ： 0 70")
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="II", claim_rewards_mode="drain", save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=ocr_low)] * 17),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        for tick in range(16):
            self.assertEqual(bot.step_once(), "failure_rewards_adjust_minus", f"failed at adjust tick {tick + 1}")
        # 17th tick hits cap -> fail-closed stop, NEVER clicking Claim Rewards!
        self.assertEqual(bot.step_once(), "stopped_stamina_empty")
        reasons = [a.reason for a in sink.actions if a.kind == "click"]
        self.assertEqual(len(reasons), 16)
        self.assertNotIn("failure_rewards_claim", reasons)

    def test_p2_picky_increases_round_start_discards_when_ocr_drops_counter(self) -> None:
        """P2-9: Owning inf_picky (+1 discard) raises round-start fallback discards_left from 4 to 5 in telemetry."""
        shop_buy_picky = [
            {"text": "桌边服务", "words": []},
            {"text": "知情者 0/6", "words": []},
            {"text": "20", "words": [{"text": "20", "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": "挑剔", "words": [{"text": "挑剔", "x": 605, "y": 299, "w": 40, "h": 21}]},
            {"text": "普通", "words": [{"text": "普通", "x": 849, "y": 301, "w": 30, "h": 16}]},
            {"text": "弃牌次数+1", "words": [{"text": "弃牌", "x": 603, "y": 331, "w": 88, "h": 17}]},
            {"text": "4 购买", "words": [{"text": "4", "x": 833, "y": 466, "w": 77, "h": 21}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]
        shop_sold = [
            {"text": "桌边服务", "words": []},
            {"text": "知情者 1/6", "words": []},
            {"text": "16", "words": [{"text": "16", "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": "暂无道具", "words": [{"text": "暂无道具", "x": 620, "y": 360, "w": 110, "h": 26}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]
        hand8 = [
            ("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"),
            ("9", "moon"), ("7", "rose"), ("5", "snowflake"), ("2", "feather"),
        ]
        # Round 2 in_game OCR omits discard count -> must fall back to opponent(4) + inf_picky(1) == 5!
        ig_r2_no_disc = [
            {"text": "回合 2/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：150", "words": []},
            {"text": "出牌(3)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "44 / 52", "words": [{"text": "44/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]
        telem: list[dict] = []
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_shop=True, verify_card_selection=False, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=shop_buy_picky),
                FrameObservation(frame_rgb=None, ocr_lines=shop_sold),
                FrameObservation(frame_rgb=make_readable_hand_frame(hand8), ocr_lines=ig_r2_no_disc),
            ]),
            FakeInputSink(),
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "shop_buy")
        self.assertEqual(bot.step_once(), "shop_next_round")
        self.assertEqual(bot.step_once(), "in_game_play")
        self.assertEqual(telem[-1]["discards_left"], 5)

    def test_p2_hover_park_skipped_when_focus_lost_mid_selection(self) -> None:
        """P2-10: _park_cursor_neutral must NOT move cursor if focus is lost right after selecting the last card."""
        hand8 = [
            ("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"),
            ("9", "moon"), ("7", "rose"), ("5", "snowflake"), ("2", "feather"),
        ]
        ocr = [
            {"text": "回合 1/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：150", "words": []},
            {"text": "出牌(3)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(4)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "44 / 52", "words": [{"text": "44/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]

        class LoseFocusAfterCardClicksSink(FakeInputSink):
            def click(self, lx: float, ly: float, reason: str = "") -> None:
                super().click(lx, ly, reason)
                if reason.startswith("select_card_"):
                    # Two Pair A+A+K+K has 4 cards; lose focus right as the 4th card click finishes
                    if sum(1 for a in self.actions if a.kind == "click" and a.reason.startswith("select_card_")) >= 4:
                        self.focused = False

        sink = LoseFocusAfterCardClicksSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", verify_card_selection=False, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=make_readable_hand_frame(hand8), ocr_lines=ocr)]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "paused_unfocused")
        self.assertEqual([a for a in sink.actions if a.kind == "move"], [])

    def test_p2_informant_slot_center_exact_eight_slots_and_bounds(self) -> None:
        """P2-11: Exact worked coordinates for all 8 slots when total_owned=8, and None when slot_idx >= total_owned."""
        from scarlet_gambit.vision.coordinates import get_informant_slot_center

        expected_8 = [
            (340, 278), (340, 317), (340, 355), (340, 394),
            (340, 432), (340, 471), (340, 509), (340, 548),
        ]
        actual_8 = [get_informant_slot_center(i, 8) for i in range(8)]
        self.assertEqual(actual_8, expected_8)
        self.assertEqual(get_informant_slot_center(0, 6), (340, 278))
        self.assertEqual(get_informant_slot_center(5, 6), (340, 548))
        self.assertIsNone(get_informant_slot_center(6, 6))
        self.assertIsNone(get_informant_slot_center(3, 2))
        self.assertIsNone(get_informant_slot_center(-1, 5))
        self.assertIsNone(get_informant_slot_center(8, 8))

    def test_p2_seal_offer_clears_fated_and_detects_selected_card_heuristic(self) -> None:
        """P2-13: Wax Seal never inherits fated=True or edition, and '选定传闻'/'selected card' triggers seal heuristic."""
        seal_zh_unknown = [
            {"text": "桌边服务", "words": []},
            {"text": "未知印章", "words": [{"text": "未知印章", "x": 605, "y": 299, "w": 80, "h": 21}]},
            {"text": "为1张选定传闻添加狡猾效果（无法卖出）", "words": [{"text": "为", "x": 603, "y": 331, "w": 220, "h": 18}]},
            {"text": "6 购买", "words": [{"text": "6", "x": 833, "y": 466, "w": 77, "h": 21}]},
            {"text": "Unknown Seal", "words": [{"text": "Unknown", "x": 1145, "y": 299, "w": 110, "h": 21}]},
            {"text": "Add Cunning to 1 selected card (Cannot be sold)", "words": [{"text": "Add", "x": 1143, "y": 331, "w": 240, "h": 18}]},
            {"text": "6 Buy", "words": [{"text": "6", "x": 1350, "y": 466, "w": 77, "h": 21}]},
        ]
        offs = parse_shop_offers(seal_zh_unknown, self.db, self.locale_list)
        for idx in (0, 1):
            with self.subTest(slot=idx):
                self.assertEqual(offs[idx].category, "seal")
                self.assertIsNone(offs[idx].edition)
                self.assertFalse(offs[idx].fated)

    # ------------------------------------------------------------------
    # Defeat 3-Button Safety Matrix (#16)
    # ------------------------------------------------------------------

    def test_defeat_3btn_count_mode_at_limit_refuses_claim_and_clicks_middle_retry(self) -> None:
        """After claiming 1/1 in count mode, a subsequent defeat 3-button refuses Claim and clicks middle Rechallenge."""
        hand8 = [
            ("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"),
            ("9", "moon"), ("7", "rose"), ("5", "snowflake"), ("2", "feather"),
        ]
        frame8 = make_readable_hand_frame(hand8)
        ig_ocr = [
            {"text": "回合 11/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：12000", "words": []},
            {"text": "出牌(1)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(0)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "20 / 52", "words": [{"text": "20/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]
        defeat_2btn = [
            {"text": "竞 谶 败", "words": []},
            {"text": "获 得 道 具", "words": []},
            {"text": "166 / 300", "words": [{"text": "166/300", "x": 1650, "y": 45, "w": 180, "h": 24}]},
            {"text": "退 出", "words": [{"text": "退 出", "x": 685, "y": 978, "w": 41, "h": 22}]},
            {"text": "重 新 挑 战", "words": [{"text": "重 新 挑 战", "x": 1170, "y": 978, "w": 88, "h": 22}]},
        ]
        telem: list[dict] = []
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="alf",
                difficulty="I",
                claim_rewards_mode="count",
                claim_rewards_limit=1,
                auto_continue=True,
                verify_card_selection=False,
                save_unknown_cards=False,
            ),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=frame8, ocr_lines=ig_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=self._defeat_3btn_ocr()),
                FrameObservation(frame_rgb=None, ocr_lines=defeat_2btn),
                FrameObservation(frame_rgb=frame8, ocr_lines=ig_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=self._defeat_3btn_ocr(ft_text="166/300")),
            ]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "in_game_play")
        self.assertEqual(bot.step_once(), "failure_rewards_claim")
        self.assertEqual(telem[-1]["rewards_claimed"], 0)
        self.assertEqual(bot.step_once(), "failure_retry")
        self.assertEqual(bot.step_once(), "in_game_play")
        # Limit 1/1 already reached -> MUST refuse Claim and click middle Rechallenge (x < 1130)!
        self.assertEqual(bot.step_once(), "failure_retry")
        last_click = [a for a in sink.actions if a.kind == "click"][-1]
        self.assertEqual(last_click.reason, "failure_retry")
        self.assertLess(last_click.coords[0], 1130)
        self.assertEqual(telem[-1]["rewards_claimed"], 1)

    def test_defeat_3btn_drain_mode_low_stamina_ft3_skips_claim_and_stops(self) -> None:
        """Drain mode with ft=3 (<5) on defeat 3-button refuses Claim and stops cleanly as stopped_stamina_empty."""
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", claim_rewards_mode="drain", save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=self._defeat_3btn_ocr(ft_text="3/300"))]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "stopped_stamina_empty")
        self.assertEqual(len(sink.physical_clicks), 0)

    def test_defeat_3btn_unreadable_ft_and_cost_waits_two_ticks_then_refuses_claim(self) -> None:
        """Drain mode with unreadable Free Time/Cost waits 2 ticks then refuses blind Claim on tick 3."""
        ocr_unreadable = [
            {"text": "竞 谶 败", "words": []},
            {"text": "获 得 道 具", "words": []},
            {"text": "退 出", "words": [{"text": "退 出", "x": 605, "y": 978, "w": 42, "h": 22}]},
            {"text": "重 新 挑 战", "words": [{"text": "重 新 挑 战", "x": 931, "y": 978, "w": 88, "h": 22}]},
            {"text": "领 取 奖 励", "words": [{"text": "领 取 奖 励", "x": 1264, "y": 978, "w": 87, "h": 22}]},
        ]
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="alf",
                difficulty="I",
                claim_rewards_mode="drain",
                auto_continue=True,
                save_unknown_cards=False,
            ),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=ocr_unreadable)] * 3),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "failure_rewards_wait_ocr")
        self.assertEqual(bot.step_once(), "failure_rewards_wait_ocr")
        self.assertEqual(len(sink.physical_clicks), 0)
        # Tick 3: refuses blind Claim, falls through to middle Rechallenge (x < 1130)
        self.assertEqual(bot.step_once(), "failure_retry")
        clicks = [a for a in sink.actions if a.kind == "click"]
        self.assertEqual(len(clicks), 1)
        self.assertLess(clicks[0].coords[0], 1130)

    def test_defeat_3btn_stamina_popup_cancels_rolls_back_claim_and_blocks_reclaim(self) -> None:
        """If clicking Claim triggers a crystal refill popup, cancel rolls back rewards_claimed and blocks subsequent Claim."""
        stamina_modal = [
            {"text": "空闲行程不足，是否消耗结晶补充？", "words": []},
            {"text": "取消", "words": [{"text": "取消", "x": 760, "y": 660, "w": 70, "h": 28}]},
            {"text": "确定", "words": [{"text": "确定", "x": 1100, "y": 660, "w": 70, "h": 28}]},
        ]
        telem: list[dict] = []
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="alf",
                difficulty="I",
                claim_rewards_mode="count",
                claim_rewards_limit=2,
                auto_continue=False,
                save_unknown_cards=False,
            ),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=self._defeat_3btn_ocr()),
                FrameObservation(frame_rgb=None, ocr_lines=stamina_modal),
                FrameObservation(frame_rgb=None, ocr_lines=self._defeat_3btn_ocr()),
            ]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "failure_rewards_claim")
        self.assertEqual(telem[-1]["rewards_claimed"], 0)
        self.assertEqual(bot.step_once(), "stamina_popup_cancel")
        # Subsequent defeat 3-button sees stamina exhausted, rolls back count to 0, and stops without clicking Claim!
        self.assertEqual(bot.step_once(), "stopped_stamina_empty")
        self.assertEqual(telem[-1]["rewards_claimed"], 0)
        click_reasons = [a.reason for a in sink.actions if a.kind == "click"]
        self.assertEqual(click_reasons, ["failure_rewards_claim", "stamina_popup_cancel"])

    def test_defeat_3btn_english_client_respects_claim_off_and_claim_count(self) -> None:
        """English defeat 3-button ('Contention Failed') clicks Challenge Again when off and Claim Rewards when enabled."""
        en_3btn = [
            {"text": "Contention Failed", "words": []},
            {"text": "Obtained Items", "words": []},
            {"text": "12 / 12", "words": [{"text": "12/12", "x": 922, "y": 589, "w": 76, "h": 29}]},
            {"text": "220 / 300", "words": [{"text": "220/300", "x": 1650, "y": 45, "w": 120, "h": 24}]},
            {"text": "Cost: 60", "words": []},
            {"text": "Exit", "words": [{"text": "Exit", "x": 605, "y": 978, "w": 42, "h": 22}]},
            {"text": "Challenge Again", "words": [{"text": "Challenge Again", "x": 910, "y": 978, "w": 130, "h": 22}]},
            {"text": "Claim Rewards", "words": [{"text": "Claim Rewards", "x": 1245, "y": 978, "w": 120, "h": 22}]},
        ]
        self.assertEqual(classify_screen_state(en_3btn, self.locale_list), "failure")

        # Mode off + auto_continue=True -> clicks Challenge Again (x=975), NEVER Claim Rewards
        sink_off = FakeInputSink()
        bot_off = ScarletGambitAssistant(
            RunnerConfig(locale="en_US", opponent_id="alf", difficulty="I", claim_rewards_mode="off", auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=en_3btn)]),
            sink_off,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_off.step_once(), "failure_retry")
        self.assertEqual(sink_off.actions[-1].coords, (975, 989))

        # Mode count (limit=1) -> safely clicks Claim Rewards (x=1305)
        sink_on = FakeInputSink()
        bot_on = ScarletGambitAssistant(
            RunnerConfig(locale="en_US", opponent_id="alf", difficulty="I", claim_rewards_mode="count", claim_rewards_limit=1, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=en_3btn)]),
            sink_on,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_on.step_once(), "failure_rewards_claim")
        self.assertEqual(sink_on.actions[-1].coords, (1305, 989))

    def test_real_failure_settlement_fixture_classifies_and_advances(self) -> None:
        """Real OCR fixture tests/fixtures/failure_settlement.ocr.json classifies as failure and clicks blank area."""
        fx = json.loads((FIXTURES_DIR / "failure_settlement.ocr.json").read_text(encoding="utf-8"))
        self.assertEqual(classify_screen_state(fx, self.locale_list), "failure")
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="IV", auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=fx["lines"])]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "failure_summary_continue")
        self.assertEqual([a.reason for a in sink.actions if a.kind == "click"], ["failure_summary_continue"])

    def test_three_consecutive_in_game_failures_reach_stopped_failure_via_step_once(self) -> None:
        """Three consecutive in_game -> failure runs stop at max_stage_retries=3 purely via public step_once()."""
        hand8 = [
            ("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"),
            ("9", "moon"), ("7", "rose"), ("5", "snowflake"), ("2", "feather"),
        ]
        frame8 = make_readable_hand_frame(hand8)
        ig_ocr = [
            {"text": "回合 11/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：12000", "words": []},
            {"text": "出牌(1)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(0)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "20 / 52", "words": [{"text": "20/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]
        defeat_3btn = self._defeat_3btn_ocr()
        obs_seq = [
            FrameObservation(frame_rgb=frame8, ocr_lines=ig_ocr),
            FrameObservation(frame_rgb=None, ocr_lines=defeat_3btn),
            FrameObservation(frame_rgb=frame8, ocr_lines=ig_ocr),
            FrameObservation(frame_rgb=None, ocr_lines=defeat_3btn),
            FrameObservation(frame_rgb=frame8, ocr_lines=ig_ocr),
            FrameObservation(frame_rgb=None, ocr_lines=defeat_3btn),
        ]
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="alf",
                difficulty="I",
                claim_rewards_mode="off",
                auto_progress=True,
                max_stage_retries=3,
                verify_card_selection=False,
                save_unknown_cards=False,
            ),
            ScriptedFrameSource(obs_seq),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "in_game_play")
        self.assertEqual(bot.step_once(), "failure_retry")
        self.assertEqual(bot.step_once(), "in_game_play")
        self.assertEqual(bot.step_once(), "failure_retry")
        self.assertEqual(bot.step_once(), "in_game_play")
        self.assertEqual(bot.step_once(), "stopped_failure")

    # ------------------------------------------------------------------
    # Partial Deal Rejection (Real HandVisionReader) & Hover-Park (#17)
    # ------------------------------------------------------------------

    def test_hud_parses_hand_and_deck_counters_immune_to_free_time_and_round(self) -> None:
        """HUD parser distinguishes bottom-center hand counter (8/8) and deck counter (34/52) from 226/300 & 11/12."""
        hud_lines = [
            {"text": "226 / 300 +", "words": [{"text": "226", "x": 1650, "y": 45, "w": 110, "h": 24}]},
            {"text": "回合 11 / 12", "words": [{"text": "回合", "x": 1640, "y": 78, "w": 95, "h": 22}]},
            {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "34 / 52", "words": [{"text": "34/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]
        hud = parse_hud_snapshot(hud_lines, screen_state="in_game")
        self.assertEqual((hud.hand_count, hud.hand_max), (8, 8))
        self.assertEqual((hud.deck_left, hud.deck_total), (34, 52))

    def test_partial_deal_4_to_7_cards_rejected_by_real_hand_vision_reader(self) -> None:
        """Real HandVisionReader rejects 4, 5, 6, and 7-card mid-deal frames with 0 clicks when HUD expects 8/8."""
        full8 = [
            ("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"),
            ("9", "moon"), ("7", "rose"), ("5", "snowflake"), ("2", "feather"),
        ]
        ocr_8_of_8 = [
            {"text": "回合 11/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：12000", "words": []},
            {"text": "出牌(3)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(2)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "31 / 52", "words": [{"text": "31/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]
        for k in (4, 5, 6, 7):
            with self.subTest(dealt_cards=k):
                sink = FakeInputSink()
                bot = ScarletGambitAssistant(
                    RunnerConfig(opponent_id="alf", difficulty="I", verify_card_selection=False, save_unknown_cards=False),
                    ScriptedFrameSource([FrameObservation(frame_rgb=make_readable_hand_frame(full8[:k]), ocr_lines=ocr_8_of_8)]),
                    sink,
                    card_db=self.db,
                    rules=self.rules,
                    locales=self.locales,
                    logger=lambda _: None,
                )
                self.assertEqual(bot.step_once(), "waiting_hand_deal")
                self.assertEqual(len(sink.physical_clicks), 0)

    def test_hud_6_of_8_with_nonempty_deck_waits_while_verified_empty_deck_5_of_8_plays(self) -> None:
        """HUD 6/8 with 30/52 deck remaining waits; verified 5/8 with 0/52 deck remaining plays immediately."""
        full6 = [
            ("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"),
            ("9", "moon"), ("7", "rose"),
        ]
        ocr_6_of_8 = [
            {"text": "回合 11/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：12000", "words": []},
            {"text": "出牌(3)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(2)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "6 / 8", "words": [{"text": "6/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "30 / 52", "words": [{"text": "30/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]
        sink_wait = FakeInputSink()
        bot_wait = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", verify_card_selection=False, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=make_readable_hand_frame(full6), ocr_lines=ocr_6_of_8)]),
            sink_wait,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_wait.step_once(), "waiting_hand_deal")
        self.assertEqual(len(sink_wait.physical_clicks), 0)

        ocr_endgame = [
            {"text": "回合 11/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：12000", "words": []},
            {"text": "出牌(2)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(0)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "5 / 8", "words": [{"text": "5/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "0 / 52", "words": [{"text": "0/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]
        sink_play = FakeInputSink()
        bot_play = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", verify_card_selection=False, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=make_readable_hand_frame(full6[:5]), ocr_lines=ocr_endgame)]),
            sink_play,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_play.step_once(), "in_game_play")
        self.assertGreater(len(sink_play.physical_clicks), 0)

    def test_hover_park_fires_before_verify_capture_and_after_repair_clicks(self) -> None:
        """Cursor parks at (960, 620) BEFORE post-click verify capture AND again AFTER repair clicks."""
        hand8 = [
            ("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"),
            ("9", "moon"), ("7", "rose"), ("5", "snowflake"), ("2", "feather"),
        ]
        frame_clean = make_readable_hand_frame(hand8)
        # Optimal play on target=150 is Two Pair A+A+K+K -> slots {0, 1, 2, 3}.
        # First verify frame misses slot 3 ({0, 1, 2}); second verify frame shows all {0, 1, 2, 3}!
        frame_missed = make_readable_hand_frame(hand8, raised_slots={0, 1, 2})
        frame_fixed = make_readable_hand_frame(hand8, raised_slots={0, 1, 2, 3})
        ocr = [
            {"text": "回合 1/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：150", "words": []},
            {"text": "出牌(3)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(4)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "44 / 52", "words": [{"text": "44/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]
        events: list[str] = []

        class OrderingSink(FakeInputSink):
            def click(self, lx: float, ly: float, reason: str = "") -> None:
                super().click(lx, ly, reason)
                events.append(f"click:{reason}")

            def move_to(self, lx: float, ly: float, reason: str = "") -> None:
                super().move_to(lx, ly, reason)
                events.append(f"move:{int(lx)},{int(ly)}")

        class OrderingSource:
            def __init__(self) -> None:
                # 1st capture_rgb: pre-click stability -> clean; 2nd: verify #1 -> missed; 3rd: verify #2 -> fixed
                self._fast = [frame_clean, frame_missed, frame_fixed]

            def capture(self, lang: str) -> FrameObservation:
                return FrameObservation(frame_rgb=frame_clean, ocr_lines=ocr)

            def capture_rgb(self):
                events.append("capture_rgb")
                return self._fast.pop(0) if len(self._fast) > 1 else self._fast[0]

            def close(self) -> None:
                pass

        sink = OrderingSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", verify_card_selection=True, click_delay_ms=0, save_unknown_cards=False),
            OrderingSource(),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "in_game_play")
        # Sequence must show: stability capture_rgb -> card clicks -> move:960,620 -> verify1 capture_rgb -> repair click -> move:960,620 -> verify2 capture_rgb -> confirm_play -> move:960,620
        move_idxs = [i for i, e in enumerate(events) if e == "move:960,620"]
        cap_idxs = [i for i, e in enumerate(events) if e == "capture_rgb"]
        repair_idxs = [i for i, e in enumerate(events) if e.startswith("click:repair_select_")]
        confirm_idxs = [i for i, e in enumerate(events) if e == "click:confirm_play"]
        self.assertEqual(len(cap_idxs), 3)
        self.assertEqual(len(move_idxs), 3)
        self.assertEqual(len(repair_idxs), 1)
        self.assertEqual(len(confirm_idxs), 1)
        self.assertLess(move_idxs[0], cap_idxs[1])
        self.assertLess(cap_idxs[1], repair_idxs[0])
        self.assertLess(repair_idxs[0], move_idxs[1])
        self.assertLess(move_idxs[1], cap_idxs[2])
        self.assertLess(confirm_idxs[0], move_idxs[2])

    def test_hover_park_fires_on_discard_and_is_skipped_in_dry_run(self) -> None:
        """Hover-park (960, 620) fires on live discard, and emits ZERO move actions in dry_run mode."""
        # Weak high-card hand with 4 moons chasing flush against high target -> chooses discard
        hand8 = [
            ("K", "moon"), ("10", "moon"), ("7", "moon"), ("4", "moon"),
            ("9", "rose"), ("6", "snowflake"), ("3", "feather"), ("2", "rose"),
        ]
        frame8 = make_readable_hand_frame(hand8)
        ocr = [
            {"text": "回合 2/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：800", "words": []},
            {"text": "出牌(3)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(4)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "44 / 52", "words": [{"text": "44/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]
        sink_live = FakeInputSink()
        bot_live = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", verify_card_selection=False, mc_seed=42, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=frame8, ocr_lines=ocr)]),
            sink_live,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_live.step_once(), "in_game_discard")
        self.assertTrue(any(a.kind == "move" and a.coords == (960, 620) for a in sink_live.actions))

        sink_dry = FakeInputSink()
        bot_dry = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", dry_run=True, mc_seed=42, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=frame8, ocr_lines=ocr)]),
            sink_dry,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_dry.step_once(), "in_game_discard")
        self.assertEqual([a for a in sink_dry.actions if a.kind == "move"], [])

    # ------------------------------------------------------------------
    # Live Scaling, Ecstatic 7/8th Slots, OCR, Alf Auto-Detect & Nav (#18)
    # ------------------------------------------------------------------

    @staticmethod
    def _single_offer_shop_ocr(
        title: str,
        body: str,
        price: int,
        *,
        clues: int = 30,
        owned_str: str = "0/6",
        extra_body: str = "",
    ) -> list[dict]:
        lines = [
            {"text": "桌边服务", "words": []},
            {"text": f"知情者 {owned_str}", "words": []},
            {"text": str(clues), "words": [{"text": str(clues), "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": title, "words": [{"text": title, "x": 605, "y": 299, "w": 80, "h": 21}]},
            {"text": body, "words": [{"text": body[:4], "x": 603, "y": 355, "w": 190, "h": 18}]},
            {"text": f"{price} 购买", "words": [{"text": str(price), "x": 833, "y": 466, "w": 77, "h": 21}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]
        if extra_body:
            lines.insert(5, {"text": extra_body, "words": [{"text": extra_body[:4], "x": 603, "y": 388, "w": 170, "h": 18}]})
        return lines

    @staticmethod
    def _sold_shop_ocr(*, clues: int = 20, owned_str: str = "1/6") -> list[dict]:
        return [
            {"text": "桌边服务", "words": []},
            {"text": f"知情者 {owned_str}", "words": []},
            {"text": str(clues), "words": [{"text": str(clues), "x": 380, "y": 55, "w": 30, "h": 24}]},
            {"text": "暂无道具", "words": [{"text": "暂无道具", "x": 620, "y": 360, "w": 110, "h": 26}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 960, "w": 90, "h": 24}]},
        ]

    @staticmethod
    def _in_game_ocr(
        round_num: int,
        target: int,
        *,
        plays: int = 3,
        discards: int = 4,
        total_rounds: int = 12,
    ) -> list[dict]:
        return [
            {"text": f"回合 {round_num}/{total_rounds}", "words": []},
            {"text": "我方：0", "words": []},
            {"text": f"对方：{target}", "words": []},
            {"text": f"出牌({plays})", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": f"弃牌({discards})", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "44 / 52", "words": [{"text": "44/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]

    def test_live_betrayer_discard_scaling_face_ensemble_and_dry_run_guard(self) -> None:
        """Live discard scales Betrayer (+5 chips per face card; all non-chaos with Ensemble); dry_run does not mutate."""
        # Discard hand: 4 moons + 4 non-moon (3 faces K/Q/J + 2 -> discards 3 faces = +15 chips!)
        disc_face_frame = make_readable_hand_frame([
            ("A", "moon"), ("9", "moon"), ("7", "moon"), ("4", "moon"),
            ("K", "rose"), ("Q", "feather"), ("J", "snowflake"), ("2", "rose"),
        ])
        # Discard hand with 0 regular faces (4 moons + 8/6/3/2 -> with Ensemble, 4 faces = +20 chips!)
        disc_nonface_frame = make_readable_hand_frame([
            ("A", "moon"), ("9", "moon"), ("7", "moon"), ("4", "moon"),
            ("8", "rose"), ("6", "feather"), ("3", "snowflake"), ("2", "rose"),
        ])
        # Probe play hand: strictly Pair of Aces (no straight/flush; A+A = 22 + 30 base = 52 chips * 2 mult = 104 base)
        pair_a_frame = make_readable_hand_frame([
            ("A", "moon"), ("A", "rose"), ("9", "feather"), ("8", "snowflake"),
            ("7", "moon"), ("4", "rose"), ("3", "feather"), ("2", "snowflake"),
        ])

        # 1. Live Betrayer discarding 3 regular face cards -> Pair of Aces rises from 104 to (52+15)*2 = 134.0!
        telem1: list[dict] = []
        bot1 = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_shop=True, verify_card_selection=False, mc_seed=42, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=self._single_offer_shop_ocr("背叛者", "每次弃掉人物牌+5传闻", 5, clues=30, owned_str="0/6")),
                FrameObservation(frame_rgb=None, ocr_lines=self._sold_shop_ocr(clues=25, owned_str="1/6")),
                FrameObservation(frame_rgb=disc_face_frame, ocr_lines=self._in_game_ocr(2, 800, plays=3, discards=4)),
                FrameObservation(frame_rgb=pair_a_frame, ocr_lines=self._in_game_ocr(3, 100, plays=3, discards=3)),
            ]),
            FakeInputSink(),
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem1.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot1.step_once(), "shop_buy")
        self.assertEqual(bot1.step_once(), "shop_next_round")
        self.assertEqual(bot1.step_once(), "in_game_discard")
        self.assertEqual(bot1.step_once(), "in_game_play")
        self.assertEqual(telem1[-1]["last_decision"]["expected_score"], 134.0)

        # 2. Live Betrayer + Ensemble discarding 4 non-face cards -> Pair of Aces rises from 104 to (52+20)*2 = 144 (with Debut = 1008)!
        telem2: list[dict] = []
        bot2 = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_shop=True, verify_card_selection=False, mc_seed=42, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=self._single_offer_shop_ocr("背叛者", "每次弃掉人物牌+5传闻", 5, clues=15, owned_str="0/6")),
                FrameObservation(frame_rgb=None, ocr_lines=self._sold_shop_ocr(clues=2, owned_str="1/6")),
                FrameObservation(frame_rgb=None, ocr_lines=self._single_offer_shop_ocr("首秀", "人物牌+6可信度", 5, clues=15, owned_str="1/6")),
                FrameObservation(frame_rgb=None, ocr_lines=self._sold_shop_ocr(clues=2, owned_str="2/6")),
                FrameObservation(frame_rgb=None, ocr_lines=self._single_offer_shop_ocr("群像", "所有传闻均视为人物传闻", 5, clues=15, owned_str="2/6", extra_body="狂热：知情者上限+1")),
                FrameObservation(frame_rgb=None, ocr_lines=self._sold_shop_ocr(clues=2, owned_str="3/7")),
                FrameObservation(frame_rgb=None, ocr_lines=self._sold_shop_ocr(clues=2, owned_str="3/7")),
                FrameObservation(frame_rgb=disc_nonface_frame, ocr_lines=self._in_game_ocr(2, 4000, plays=3, discards=4)),
                FrameObservation(frame_rgb=pair_a_frame, ocr_lines=self._in_game_ocr(3, 900, plays=3, discards=3)),
            ]),
            FakeInputSink(),
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem2.append,
            logger=lambda _: None,
        )
        for expected_out in ("shop_buy", "shop_next_round", "shop_buy", "shop_next_round", "shop_buy", "shop_reorder_unconfirmed", "shop_next_round", "in_game_discard", "in_game_play"):
            self.assertEqual(bot2.step_once(), expected_out)
        self.assertFalse(any(a.kind == "drag" for a in bot2.input_sink.actions))
        # Pair of Aces with Debut + Ensemble (2 face triggers * +6 = +12 mult -> 14 mult) + Betrayer (+20 chips -> 72 chips) = 72 * 14 = 1008.0!
        self.assertEqual(telem2[-1]["last_decision"]["expected_score"], 1008.0)

        # 3. dry_run=True: buying passively observed Betrayer then recommending discard MUST NOT mutate Betrayer!
        telem3: list[dict] = []
        bot3 = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", dry_run=True, auto_shop=True, mc_seed=42, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=self._single_offer_shop_ocr("背叛者", "每次弃掉人物牌+5传闻", 5, clues=30, owned_str="0/6")),
                FrameObservation(frame_rgb=None, ocr_lines=self._sold_shop_ocr(clues=25, owned_str="1/6")),
                FrameObservation(frame_rgb=disc_face_frame, ocr_lines=self._in_game_ocr(2, 800, plays=3, discards=4)),
                FrameObservation(frame_rgb=pair_a_frame, ocr_lines=self._in_game_ocr(3, 100, plays=3, discards=4)),
            ]),
            FakeInputSink(),
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem3.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot3.step_once(), "shop_buy")
        self.assertEqual(bot3.step_once(), "shop_next_round")
        self.assertEqual(bot3.step_once(), "in_game_discard")
        self.assertEqual(bot3.step_once(), "in_game_play")
        # Unmutated Pair of Aces = 52 * 2 = 104.0 (NOT 134.0!)
        self.assertEqual(telem3[-1]["last_decision"]["expected_score"], 104.0)

    def test_live_asceticism_scaling_victory_finale_below3_and_dry_run(self) -> None:
        """Asceticism scales +0.3x ONCE per round on victory or finale_choice when discards>=3; never when <3 or dry_run."""
        pair_a_frame = make_readable_hand_frame([
            ("A", "moon"), ("A", "rose"), ("9", "feather"), ("8", "snowflake"),
            ("7", "moon"), ("4", "rose"), ("3", "feather"), ("2", "snowflake"),
        ])
        vic_ocr = [{"text": "竞秘成功", "words": []}, {"text": "获得秘密线索 7", "words": []}]
        fin_ocr = [
            {"text": "竞秘成功", "words": []},
            {"text": "结算", "words": [{"text": "结算", "x": 690, "y": 970, "w": 70, "h": 24}]},
            {"text": "红藤尽头", "words": [{"text": "红藤尽头", "x": 1200, "y": 970, "w": 90, "h": 24}]},
        ]

        def run_case(
            *, discards_left: int, end_ocr: list[dict], expected_end_outcome: str, dry_run: bool = False
        ) -> float:
            telem: list[dict] = []
            bot = ScarletGambitAssistant(
                RunnerConfig(opponent_id="alf", difficulty="I", dry_run=dry_run, auto_shop=True, verify_card_selection=False, save_unknown_cards=False),
                ScriptedFrameSource([
                    FrameObservation(frame_rgb=None, ocr_lines=self._single_offer_shop_ocr("苦修", "回合结束剩余弃牌>=3则倍率+0.3", 7, clues=30, owned_str="0/6")),
                    FrameObservation(frame_rgb=None, ocr_lines=self._sold_shop_ocr(clues=23, owned_str="1/6")),
                    FrameObservation(frame_rgb=pair_a_frame, ocr_lines=self._in_game_ocr(2, 100, plays=3, discards=discards_left)),
                    FrameObservation(frame_rgb=None, ocr_lines=end_ocr),
                    FrameObservation(frame_rgb=None, ocr_lines=end_ocr),  # Polled twice in same round!
                    FrameObservation(frame_rgb=pair_a_frame, ocr_lines=self._in_game_ocr(3, 100, plays=3, discards=4)),
                ]),
                FakeInputSink(),
                card_db=self.db,
                rules=self.rules,
                locales=self.locales,
                on_telemetry=telem.append,
                logger=lambda _: None,
            )
            outcomes = [bot.step_once() for _ in range(6)]
            self.assertEqual(outcomes[3], expected_end_outcome)
            self.assertEqual(outcomes[4], expected_end_outcome)
            return float(telem[-1]["last_decision"]["expected_score"])

        # Base Pair of Aces = 52 * 2 = 104.0; after 1x Asceticism (+0.3x) = round(52 * 2 * 1.3) = 135.0
        self.assertEqual(run_case(discards_left=4, end_ocr=vic_ocr, expected_end_outcome="victory_continue", dry_run=False), 135.0)
        self.assertEqual(run_case(discards_left=3, end_ocr=fin_ocr, expected_end_outcome="finale_tally", dry_run=False), 135.0)
        self.assertEqual(run_case(discards_left=2, end_ocr=vic_ocr, expected_end_outcome="victory_continue", dry_run=False), 104.0)
        self.assertEqual(run_case(discards_left=4, end_ocr=vic_ocr, expected_end_outcome="victory_continue", dry_run=True), 104.0)

    def test_live_bijection_crown_play_scaling_persists_across_plays(self) -> None:
        """Playing Two Pair with Bijection Crown persists +5 mult across subsequent plays in live mode."""
        two_pair_frame = make_readable_hand_frame([
            ("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"),
            ("9", "moon"), ("7", "rose"), ("5", "snowflake"), ("2", "feather"),
        ])
        telem: list[dict] = []
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_shop=True, verify_card_selection=False, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=self._single_offer_shop_ocr("双射之冠", "打出两对时可信度+5", 6, clues=30, owned_str="0/6")),
                FrameObservation(frame_rgb=None, ocr_lines=self._sold_shop_ocr(clues=24, owned_str="1/6")),
                FrameObservation(frame_rgb=two_pair_frame, ocr_lines=self._in_game_ocr(2, 550, plays=3, discards=4)),
                FrameObservation(frame_rgb=two_pair_frame, ocr_lines=self._in_game_ocr(3, 950, plays=3, discards=4)),
            ]),
            FakeInputSink(),
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "shop_buy")
        self.assertEqual(bot.step_once(), "shop_next_round")
        self.assertEqual(bot.step_once(), "in_game_play")
        # Play 1: Two Pair A+A+K+K = (40+42) * (2 + 8) = 82 * 10 = 820.0
        self.assertEqual(telem[-1]["last_decision"]["expected_score"], 820.0)
        self.assertEqual(bot.step_once(), "in_game_play")
        # Play 2: persisted +8 mult + another +8 trigger = 82 * (2 + 8 + 8) = 1476.0!
        self.assertEqual(telem[-1]["last_decision"]["expected_score"], 1476.0)

    def test_live_ecstatic_commits_7th_and_8th_informant_slots_in_shop(self) -> None:
        """Live shop buys 6 regular informants plus 2 Ecstatic (+1 slot) informants, reaching 7 and 8 owned slots."""
        # Ordered strictly in ascending optimal tier (T0 -> T1 -> T3) so no reorder interrupts the 8-buy sequence
        buys = [
            ("背叛者", "每次弃掉人物牌+5传闻", 5, ""),
            ("辐射", "所有打出的牌均计分", 3, ""),
            ("首秀", "人物牌+6可信度", 5, ""),
            ("双子之冠", "对子+8可信度", 3, ""),
            ("双射之冠", "两对+5可信度", 5, ""),
            ("穷途之冠", "剩余弃牌>=2时可信度+15", 5, ""),
            ("最后一战", "每回合的最后一次出牌 ×3可信度", 11, "狂热：知情者上限+1"),
            ("苦修", "回合结束剩余弃牌>=3则倍率+0.3", 13, "狂热：知情者上限+1"),
        ]
        obs_seq: list[FrameObservation] = [
            # Advance to Round 11/12 so final-round shop has interest_floor == 0 and high target
            FrameObservation(
                frame_rgb=None,
                ocr_lines=[{"text": "回合开始", "words": []}, {"text": "回合 11/12", "words": []}, {"text": "对方：12000", "words": []}],
            ),
        ]
        cap = 6
        for idx, (title, body, price, extra) in enumerate(buys):
            obs_seq.append(
                FrameObservation(
                    frame_rgb=None,
                    ocr_lines=self._single_offer_shop_ocr(title, body, price, clues=price + 2, owned_str=f"{idx}/{cap}", extra_body=extra),
                )
            )
            if "狂热" in extra:
                cap += 1
            obs_seq.append(
                FrameObservation(
                    frame_rgb=None,
                    ocr_lines=self._sold_shop_ocr(clues=2, owned_str=f"{idx + 1}/{cap}"),
                )
            )
        telem: list[dict] = []
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource(obs_seq),
            FakeInputSink(),
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "banner_continue")
        for i in range(len(buys)):
            # Allow an optional shop_reorder if tier ordering shifts, then buy and exit
            out = bot.step_once()
            if out == "shop_reorder":
                out = bot.step_once()
            self.assertEqual(out, "shop_buy", f"expected buy on card #{i + 1}")
            self.assertEqual(bot.step_once(), "shop_next_round")
        self.assertEqual(len(telem[-1]["informants"]), 8)
        self.assertEqual(telem[-1]["informants"][6]["card_id"], "inf_last_stand")
        self.assertEqual(telem[-1]["informants"][6]["edition"], "ecstatic")
        self.assertEqual(telem[-1]["informants"][7]["card_id"], "inf_asceticism")
        self.assertEqual(telem[-1]["informants"][7]["edition"], "ecstatic")

    def test_shop_ocr_ecstatic_dropped_keyword_english_fallbacks_and_zh_names(self) -> None:
        """Shop OCR parses Ecstatic with dropped '狂热' keyword, EN Ecstatic/Cannot-be-sold fallbacks, and filled ZH names."""
        shop_mixed = [
            {"text": "桌边服务", "words": []},
            # Slot 0: dropped '狂热' keyword ('：知情者上限+1') AND dropped '宿命' ('：无氵去卖出或港毁')
            {"text": "群像", "words": [{"text": "群像", "x": 605, "y": 299, "w": 41, "h": 21}]},
            {"text": "所有传闻均视为人物传回", "words": [{"text": "所有", "x": 603, "y": 331, "w": 192, "h": 18}]},
            {"text": "：知情者上限+1", "words": [{"text": "知情者", "x": 604, "y": 368, "w": 130, "h": 15}]},
            {"text": "：无氵去卖出或港毁", "words": [{"text": "无", "x": 638, "y": 394, "w": 126, "h": 15}]},
            {"text": "10 购买", "words": [{"text": "10", "x": 833, "y": 466, "w": 77, "h": 21}]},
            # Slot 1: English client fallback (+1 Informant slot + Cannot be sold)
            {"text": "Picky", "words": [{"text": "Picky", "x": 1145, "y": 299, "w": 55, "h": 21}]},
            {"text": "+1 Discard", "words": [{"text": "+1", "x": 1143, "y": 331, "w": 90, "h": 17}]},
            {"text": "+1 Informant slot", "words": [{"text": "+1", "x": 1143, "y": 368, "w": 140, "h": 16}]},
            {"text": "Cannot be sold", "words": [{"text": "Cannot", "x": 1143, "y": 394, "w": 120, "h": 16}]},
            {"text": "9 Buy", "words": [{"text": "9", "x": 1350, "y": 465, "w": 80, "h": 23}]},
        ]
        offs = parse_shop_offers(shop_mixed, self.db, self.locale_list)
        self.assertEqual((offs[0].card_id, offs[0].edition, offs[0].fated, offs[0].price), ("inf_ensemble", "ecstatic", True, 10))
        self.assertEqual((offs[1].card_id, offs[1].edition, offs[1].fated, offs[1].price), ("inf_picky", "ecstatic", True, 9))

        for zh_name, expected_id in (
            ("镜中之冠", "inf_mirror_crown"),
            ("交易", "inf_the_deal"),
            ("初衷之冠", "inf_steadfast_crown"),
            ("跳跃", "inf_leap"),
            ("全成就者", "inf_completionist"),
        ):
            with self.subTest(zh=zh_name):
                cdef = self.db.lookup(zh_name)
                self.assertIsNotNone(cdef)
                assert cdef is not None
                self.assertEqual(cdef.id, expected_id)

    def test_alf_stage_vision_level_select_and_round_banner_auto_detect(self) -> None:
        """inspect_level_select_stages returns ['I','II','III'] for Alf; level_select & round_banner auto-detect Alf."""
        import numpy as np
        from scarlet_gambit.vision.stage_vision import inspect_level_select_stages

        blank = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        stages = inspect_level_select_stages(blank, opponent_id="alf")
        self.assertEqual([s.difficulty for s in stages], ["I", "II", "III"])

        # level_select (t=0.5s): starts as red_rose/II -> auto-syncs to alf/I (12 rounds) in telemetry
        lvl_alf = [
            {"text": "关 卡 选 择", "words": []},
            {"text": "丝 绒 耳 室", "words": []},
            {"text": "难 度 丨", "words": []},
            {"text": "常 规 回 合 数", "words": []},
            {"text": "可 收 买 知 情 者 的 数 量 上 限 + 1 ，", "words": []},
            {"text": "每 回 合 出 牌 次 数 ． 1", "words": []},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        telem_ls: list[dict] = []
        bot_ls = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="II", save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=lvl_alf)]),
            FakeInputSink(),
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem_ls.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot_ls.step_once(), "level_start")
        self.assertEqual(telem_ls[-1]["opponent_id"], "alf")
        self.assertEqual(telem_ls[-1]["difficulty"], "I")
        self.assertEqual(telem_ls[-1]["total_rounds"], 12)

        # round_banner (t=12s): starts as red_rose/II -> auto-syncs to alf (12 rounds) in telemetry
        banner_alf = [
            {"text": "回合开始", "words": []},
            {"text": "丝绒耳室", "words": []},
            {"text": "阿芙", "words": []},
            {"text": "回合 1/12", "words": []},
            {"text": "对方：150", "words": []},
        ]
        telem_rb: list[dict] = []
        bot_rb = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="II", save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=banner_alf)]),
            FakeInputSink(),
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem_rb.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot_rb.step_once(), "banner_continue")
        self.assertEqual(telem_rb[-1]["opponent_id"], "alf")
        self.assertEqual(telem_rb[-1]["total_rounds"], 12)

    def test_corroborated_r1_reset_positive_target_150_and_negative_target_none_or_12000(self) -> None:
        """round_banner '1/12' preserves informants when target is None or 12000, and resets ONLY when target <= 300."""
        telem: list[dict] = []
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                # Buy inf_debut in shop
                FrameObservation(frame_rgb=None, ocr_lines=self._single_offer_shop_ocr("首秀", "人物牌+6可信度", 5, clues=30, owned_str="0/6")),
                FrameObservation(frame_rgb=None, ocr_lines=self._sold_shop_ocr(clues=25, owned_str="1/6")),
                # Advance to Round 11
                FrameObservation(frame_rgb=None, ocr_lines=[{"text": "回合开始", "words": []}, {"text": "回合 11/12", "words": []}, {"text": "对方：12000", "words": []}]),
                # Glitched OCR '1/12' with target=None -> MUST preserve informants!
                FrameObservation(frame_rgb=None, ocr_lines=[{"text": "回合开始", "words": []}, {"text": "回合 1/12", "words": []}]),
                # Glitched OCR '1/12' with target=12000 -> MUST preserve informants!
                FrameObservation(frame_rgb=None, ocr_lines=[{"text": "回合开始", "words": []}, {"text": "回合 1/12", "words": []}, {"text": "对方：12000", "words": []}]),
                # Real new run R1 '1/12' with target=150 (<= 300) -> resets run cleanly!
                FrameObservation(frame_rgb=None, ocr_lines=[{"text": "回合开始", "words": []}, {"text": "回合 1/12", "words": []}, {"text": "对方：150", "words": []}]),
            ]),
            FakeInputSink(),
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "shop_buy")
        self.assertEqual(bot.step_once(), "shop_next_round")
        self.assertEqual(bot.step_once(), "banner_continue")
        self.assertEqual(len(telem[-1]["informants"]), 1)
        self.assertEqual(telem[-1]["round_num"], 11)

        # Negative 1: target=None
        self.assertEqual(bot.step_once(), "banner_continue")
        self.assertEqual(len(telem[-1]["informants"]), 1)
        self.assertEqual(telem[-1]["round_num"], 11)

        # Negative 2: target=12000 (> 300)
        self.assertEqual(bot.step_once(), "banner_continue")
        self.assertEqual(len(telem[-1]["informants"]), 1)
        self.assertEqual(telem[-1]["round_num"], 11)

        # Positive: target=150 (<= 300)
        self.assertEqual(bot.step_once(), "banner_continue")
        self.assertEqual(len(telem[-1]["informants"]), 0)
        self.assertEqual(telem[-1]["round_num"], 1)

    def test_opponent_select_direct_ocr_hit_page_nav_tick2_and_mismatch_cap(self) -> None:
        """opponent_select clicks direct OCR hit, paginates NEXT/PREV, challenges on tick 2, and caps at 5 retries."""
        rr_left = [
            {"text": "红 藤 秘 弈", "words": []},
            {"text": "开 局 时 ， 額 外 获 得 10 则 秘 密 线", "words": [{"text": "开", "x": 244, "y": 433, "w": 267, "h": 21}]},
            {"text": "红 藤 漫 游 16", "words": []},
            {"text": "挑 战", "words": [{"text": "挑 战", "x": 1645, "y": 931, "w": 70, "h": 34}]},
            {"text": "已 通 关 8 / 8", "words": [{"text": "已通关", "x": 1635, "y": 981, "w": 96, "h": 21}]},
        ]
        alf_left = [
            {"text": "红 藤 秘 弈", "words": []},
            {"text": "可 收 买 知 情 者 的 数 量 上 限 + 1", "words": [{"text": "可", "x": 244, "y": 433, "w": 267, "h": 21}]},
            {"text": "红 藤 漫 游 16", "words": []},
            {"text": "挑 战", "words": [{"text": "挑 战", "x": 1645, "y": 931, "w": 70, "h": 34}]},
            {"text": "已 通 关 0 / 3", "words": [{"text": "已通关", "x": 1635, "y": 981, "w": 96, "h": 21}]},
        ]
        argos_left = [
            {"text": "红 藤 秘 弈", "words": []},
            {"text": "阿 戈 斯", "words": [{"text": "阿戈斯", "x": 244, "y": 320, "w": 110, "h": 28}]},
            {"text": "红 藤 漫 游 16", "words": []},
            {"text": "挑 战", "words": [{"text": "挑 战", "x": 1645, "y": 931, "w": 70, "h": 34}]},
            {"text": "已 通 关 0 / 3", "words": [{"text": "已通关", "x": 1635, "y": 981, "w": 96, "h": 21}]},
        ]

        # 1. Direct OCR hit on right card ('02 阿芙' at x=1471)
        sink_hit = FakeInputSink()
        bot_hit = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(
                    frame_rgb=None,
                    ocr_lines=rr_left + [{"text": "02 阿芙", "words": [{"text": "02", "x": 1441, "y": 440, "w": 60, "h": 24}]}],
                )
            ]),
            sink_hit,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_hit.step_once(), "opponent_select_switch")
        self.assertEqual(sink_hit.actions[0].coords, (1471, 460))

        # 2. PAGE_NEXT (01 Red Rose -> 05 Argos, delta=4 > 3 -> clicks (1853, 531))
        sink_next = FakeInputSink()
        bot_next = ScarletGambitAssistant(
            RunnerConfig(opponent_id="argos", difficulty="I", auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=rr_left)]),
            sink_next,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_next.step_once(), "opponent_select_switch")
        self.assertEqual(sink_next.actions[0].coords, (1853, 531))

        # 3. PAGE_PREV (05 Argos -> 02 Alf, delta=-3 < 1 -> clicks (65, 531))
        sink_prev = FakeInputSink()
        bot_prev = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=argos_left)]),
            sink_prev,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_prev.step_once(), "opponent_select_switch")
        self.assertEqual(sink_prev.actions[0].coords, (65, 531))

        # 4. Tick-2 switch completion: tick 1 switches Red Rose -> Alf, tick 2 challenges Alf!
        sink_t2 = FakeInputSink()
        bot_t2 = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_progress=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=rr_left),
                FrameObservation(frame_rgb=None, ocr_lines=alf_left),
            ]),
            sink_t2,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_t2.step_once(), "opponent_select_switch")
        self.assertEqual(bot_t2.step_once(), "opponent_challenge")
        self.assertEqual([a.reason for a in sink_t2.actions if a.kind == "click"], ["opponent_select_switch_alf", "opponent_challenge"])

        # 5. 5-attempt mismatch cap fails closed without launching wrong opponent
        sink_cap = FakeInputSink()
        bot_cap = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_progress=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=rr_left)] * 6),
            sink_cap,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        for _ in range(5):
            self.assertEqual(bot_cap.step_once(), "opponent_select_switch")
        self.assertEqual(bot_cap.step_once(), "opponent_select_mismatch")
        self.assertNotIn("opponent_challenge", [a.reason for a in sink_cap.actions if a.kind == "click"])

    def test_defeat_2btn_english_post_claim_clicks_challenge_again_at_1214(self) -> None:
        """English 2-button defeat ('Contention Failed', no Claim) must click Challenge Again (x=1214), NOT (960, 988)."""
        en_2btn = [
            {"text": "Contention Failed", "words": []},
            {"text": "Obtained Items", "words": []},
            {"text": "166 / 300", "words": [{"text": "166/300", "x": 1650, "y": 45, "w": 120, "h": 24}]},
            {"text": "Exit", "words": [{"text": "Exit", "x": 685, "y": 978, "w": 41, "h": 22}]},
            {"text": "Challenge Again", "words": [{"text": "Challenge Again", "x": 1154, "y": 978, "w": 120, "h": 22}]},
        ]
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(locale="en_US", opponent_id="alf", difficulty="I", claim_rewards_mode="off", auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=en_2btn)]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "failure_retry")
        clicks = [a for a in sink.actions if a.kind == "click"]
        self.assertEqual(len(clicks), 1)
        self.assertEqual(clicks[0].coords, (1214, 989))

    def test_victory_after_prior_defeat_clears_defeat_settlement_routing(self) -> None:
        """Seeing victory after a prior defeat clears defeat-settlement state so genuine clear_first_reward stays in victory flow."""
        defeat_summary = [
            {"text": "竞 谶 败", "words": []},
            {"text": "知 情 者 组 合", "words": []},
            {"text": "点 击 空 白 处 继 续", "words": []},
        ]
        victory_ocr = [{"text": "竞秘成功", "words": []}, {"text": "获得秘密线索 7", "words": []}]
        genuine_clear_reward = [
            {"text": "获 得 道 具", "words": []},
            {"text": "退 出", "words": [{"text": "退 出", "x": 685, "y": 978, "w": 41, "h": 22}]},
            {"text": "重 新 挑 战", "words": [{"text": "重 新 挑 战", "x": 1170, "y": 978, "w": 88, "h": 22}]},
        ]
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", claim_rewards_mode="off", auto_continue=False, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=defeat_summary),
                FrameObservation(frame_rgb=None, ocr_lines=victory_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=genuine_clear_reward),
            ]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "failure_summary_continue")
        self.assertEqual(bot.step_once(), "victory_continue")
        self.assertEqual(bot.step_once(), "first_clear_exit")

    def test_small_hand_escape_tolerates_aa_jitter_and_badge_hit_uses_word_center(self) -> None:
        """4-tick small-hand escape tolerates <=6px left/right AA jitter; multi-word badge line clicks matched word x-center."""
        hand5 = [("A", "moon"), ("A", "rose"), ("K", "snowflake"), ("K", "feather"), ("9", "moon")]
        ocr_5 = [
            {"text": "回合 11/12", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "对方：12000", "words": []},
            {"text": "出牌(2)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(0)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "5 / 8", "words": [{"text": "5/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
        ]
        jitter_frames = [
            FrameObservation(frame_rgb=make_readable_hand_frame(hand5, shift_x=dx), ocr_lines=ocr_5)
            for dx in (0, 2, -1, 1)
        ]
        sink_j = FakeInputSink()
        bot_j = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", verify_card_selection=False, save_unknown_cards=False),
            ScriptedFrameSource(jitter_frames),
            sink_j,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        for _ in range(3):
            self.assertEqual(bot_j.step_once(), "waiting_hand_deal")
        self.assertEqual(bot_j.step_once(), "in_game_play")

        # Multi-word badge line '02 03 04' spanning x=1225..1718 -> must click '02' word center (1245, 460), NOT line center 1471!
        opp_multi = [
            {"text": "红 藤 秘 弈", "words": []},
            {"text": "开 局 时 ， 額 外 获 得 10 则 秘 密 线", "words": [{"text": "开", "x": 244, "y": 433, "w": 267, "h": 21}]},
            {"text": "红 藤 漫 游 16", "words": []},
            {
                "text": "02 03 04",
                "words": [
                    {"text": "02", "x": 1225, "y": 440, "w": 40, "h": 24},
                    {"text": "03", "x": 1451, "y": 440, "w": 40, "h": 24},
                    {"text": "04", "x": 1678, "y": 440, "w": 40, "h": 24},
                ],
            },
            {"text": "挑 战", "words": [{"text": "挑 战", "x": 1645, "y": 931, "w": 70, "h": 34}]},
            {"text": "已 通 关 8 / 8", "words": [{"text": "已通关", "x": 1635, "y": 981, "w": 96, "h": 21}]},
        ]
        sink_b = FakeInputSink()
        bot_b = ScarletGambitAssistant(
            RunnerConfig(opponent_id="alf", difficulty="I", auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=opp_multi)]),
            sink_b,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_b.step_once(), "opponent_select_switch")
        self.assertEqual(sink_b.actions[0].coords, (1245, 460))

    # ------------------------------------------------------------------
    # Pending-Queue Card Ingestion Slices (Double Dealer, Devouring Crown, Transformation icon)
    # ------------------------------------------------------------------

    def test_newly_ingested_icons_load_and_match_in_card_icon_bank(self) -> None:
        """All 3 newly ingested card icons (inf_double_dealer, inf_devouring_crown, seal_transformation) match cleanly."""
        import cv2
        import numpy as np
        from scarlet_gambit.vision.shop_vision import CardIconBank, classify_card_border_category

        bank = CardIconBank.load()
        self.assertIsNotNone(bank)
        assert bank is not None
        self.assertGreaterEqual(len(bank.card_ids), 47)

        expected = [
            ("inf_double_dealer", "informant"),
            ("inf_devouring_crown", "informant"),
            ("seal_transformation", "seal"),
        ]
        icons_dir = REPO_ROOT / "data" / "card_icons"
        for cid, expected_cat in expected:
            with self.subTest(card_id=cid):
                png = icons_dir / f"{cid}.png"
                self.assertTrue(png.is_file(), f"Missing icon file: {png}")
                bgr = cv2.imdecode(np.frombuffer(png.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(bgr)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self.assertEqual(rgb.shape[:2], (128, 96))
                self.assertEqual(classify_card_border_category(rgb), expected_cat)
                res = bank.match(rgb, category_hint=expected_cat)
                self.assertIsNotNone(res)
                assert res is not None
                self.assertTrue(res["ok"], f"Icon match failed for {cid}: {res}")
                self.assertEqual(res["card_id"], cid)

    def test_shop_ocr_recovers_transformation_when_ocr_drops_title_via_icon_bank(self) -> None:
        """When WinRT drops Transformation's title/body ('0 3 》 购 头'), visual icon matching recovers seal_transformation."""
        import cv2
        import numpy as np
        from scarlet_gambit.vision.coordinates import SHOP_PORTRAIT_REL, SHOP_SLOT_BOXES
        from scarlet_gambit.vision.shop_vision import CardIconBank

        png = REPO_ROOT / "data" / "card_icons" / "seal_transformation.png"
        self.assertTrue(png.is_file())
        bgr = cv2.imdecode(np.frombuffer(png.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb_icon = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        sx0, sy0, _, _ = SHOP_SLOT_BOXES[1]
        px0, py0, px1, py1 = SHOP_PORTRAIT_REL
        resized = cv2.resize(rgb_icon, (px1 - px0, py1 - py0), interpolation=cv2.INTER_CUBIC)
        frame[sy0 + py0 : sy0 + py1, sx0 + px0 : sx0 + px1] = resized

        # Exact garbled OCR captured in live pending queue (r7_s1_b0890ff0)
        ocr = [
            {"text": "0 3 》 购 头", "words": [{"text": "3", "x": sx0 + 380, "y": sy0 + 180, "w": 85, "h": 22}]},
        ]
        offers = parse_shop_offers(ocr, self.db, list(self.locales.values()), frame_rgb=frame, icon_bank=CardIconBank.load())
        slot1 = next((o for o in offers if o.slot_index == 1), None)
        self.assertIsNotNone(slot1)
        assert slot1 is not None
        self.assertEqual(slot1.card_id, "seal_transformation")
        self.assertEqual(slot1.category, "seal")
        self.assertEqual(slot1.price, 3)

    def test_shop_ocr_parses_double_dealer_and_devouring_crown_with_garbled_fated(self) -> None:
        """Shop OCR parses both ZH/EN Double Dealer and Devouring Crown (including WinRT '：无法卖出或毁' Fated fallback)."""
        ocr_zh = [
            # Slot 0: Double Dealer (两面派, 5)
            {"text": "两 面 派", "words": [{"text": "两面派", "x": 605, "y": 300, "w": 84, "h": 24}]},
            {"text": "若 1 次 出 牌 即 获 得 胜 利 ， 这 名 知 情 者 获 得 xO ． 1 可 信 度", "words": [{"text": "若1次", "x": 605, "y": 345, "w": 280, "h": 20}]},
            {"text": "5 》 购 头", "words": [{"text": "5", "x": 830, "y": 465, "w": 80, "h": 22}]},
            # Slot 1: Devouring Crown (吞噬之冠, 7) with real garbled Fated OCR '：无法卖出或毁'
            {"text": "吞 噬 之 冠", "words": [{"text": "吞噬之冠", "x": 1145, "y": 300, "w": 100, "h": 24}]},
            {"text": "计 分 时 ， 每 打 出 1 张 印 记 传 闻 ， 移 除 该 传 闻 的 印 记 效 果", "words": [{"text": "计分时", "x": 1145, "y": 345, "w": 280, "h": 20}]},
            {"text": "： 无 法 卖 出 或 毁", "words": [{"text": "无法卖出或毁", "x": 1145, "y": 430, "w": 180, "h": 20}]},
            {"text": "7 》 购 头", "words": [{"text": "7", "x": 1370, "y": 465, "w": 80, "h": 22}]},
        ]
        offers_zh = {o.slot_index: o for o in parse_shop_offers(ocr_zh, self.db, list(self.locales.values()))}
        self.assertEqual(offers_zh[0].card_id, "inf_double_dealer")
        self.assertEqual(offers_zh[0].price, 5)
        self.assertFalse(offers_zh[0].fated)
        self.assertEqual(offers_zh[1].card_id, "inf_devouring_crown")
        self.assertEqual(offers_zh[1].price, 7)
        self.assertTrue(offers_zh[1].fated)

        ocr_en = [
            {"text": "Double Dealer", "words": [{"text": "Double", "x": 605, "y": 300, "w": 120, "h": 24}]},
            {"text": "5 Buy", "words": [{"text": "5", "x": 830, "y": 465, "w": 80, "h": 22}]},
            {"text": "Devouring Crown", "words": [{"text": "Devouring", "x": 1145, "y": 300, "w": 140, "h": 24}]},
            {"text": "7 Buy", "words": [{"text": "7", "x": 1370, "y": 465, "w": 80, "h": 22}]},
        ]
        offers_en = {o.slot_index: o for o in parse_shop_offers(ocr_en, self.db, list(self.locales.values()))}
        self.assertEqual(offers_en[0].card_id, "inf_double_dealer")
        self.assertEqual(offers_en[1].card_id, "inf_devouring_crown")

    def test_live_double_dealer_scales_on_one_play_victory_only(self) -> None:
        """Double Dealer (两面派) scales +0.1x via step_once() ONLY when winning a round in 1 play (not 2 plays)."""
        flush_8 = [
            ("A", "rose"), ("K", "rose"), ("Q", "rose"), ("J", "rose"), ("9", "rose"),
            ("2", "moon"), ("3", "feather"), ("4", "snowflake"),
        ]
        pair_8 = [
            ("A", "rose"), ("A", "moon"), ("9", "feather"), ("7", "snowflake"),
            ("5", "rose"), ("3", "moon"), ("2", "feather"), ("4", "snowflake"),
        ]
        flush_rgb = make_readable_hand_frame(flush_8)
        pair_rgb = make_readable_hand_frame(pair_8)

        shop_buy_ocr = [
            {"text": "桌边服务", "words": [{"text": "桌边服务", "x": 880, "y": 140, "w": 110, "h": 28}]},
            {"text": "20", "words": [{"text": "20", "x": 380, "y": 50, "w": 36, "h": 24}]},
            {"text": "两面派", "words": [{"text": "两面派", "x": 605, "y": 300, "w": 80, "h": 24}]},
            {"text": "5 购买", "words": [{"text": "5 购买", "x": 830, "y": 465, "w": 80, "h": 22}]},
            {"text": "刷新", "words": [{"text": "刷新", "x": 690, "y": 950, "w": 60, "h": 28}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 950, "w": 110, "h": 28}]},
            {"text": "0 / 5", "words": [{"text": "0/5", "x": 270, "y": 215, "w": 50, "h": 20}]},
        ]
        shop_after_ocr = [
            {"text": "桌边服务", "words": [{"text": "桌边服务", "x": 880, "y": 140, "w": 110, "h": 28}]},
            {"text": "15", "words": [{"text": "15", "x": 380, "y": 50, "w": 36, "h": 24}]},
            {"text": "暂无道具", "words": [{"text": "暂无道具", "x": 660, "y": 380, "w": 100, "h": 24}]},
            {"text": "刷新", "words": [{"text": "刷新", "x": 690, "y": 950, "w": 60, "h": 28}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 950, "w": 110, "h": 28}]},
            {"text": "1 / 5", "words": [{"text": "1/5", "x": 270, "y": 215, "w": 50, "h": 20}]},
        ]
        def _ig_ocr(round_num: int, score_cur: int, target: int, plays_left: int, discards_left: int = 4) -> list[dict]:
            return [
                {"text": f"回合 {round_num}/8", "words": [{"text": f"{round_num}/8", "x": 1620, "y": 55, "w": 70, "h": 24}]},
                {"text": f"对方：{target}", "words": [{"text": str(target), "x": 1620, "y": 100, "w": 90, "h": 24}]},
                {"text": f"我方：{score_cur}", "words": [{"text": str(score_cur), "x": 1620, "y": 145, "w": 90, "h": 24}]},
                {"text": f"出牌({plays_left})", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
                {"text": f"弃牌({discards_left})", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
                {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 40, "h": 19}]},
                {"text": "44 / 52", "words": [{"text": "44/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
            ]
        vic_ocr = [
            {"text": "竞秘成功", "words": [{"text": "竞秘成功", "x": 860, "y": 210, "w": 180, "h": 40}]},
            {"text": "点击空白处继续", "words": [{"text": "继续", "x": 880, "y": 960, "w": 160, "h": 24}]},
        ]

        def _run_scenario(two_plays: bool) -> float:
            from unittest import mock

            telem_scores: list[float] = []
            def _on_tel(t: dict) -> None:
                ld = t.get("last_decision")
                if ld and ld.get("action") == "play" and ld.get("expected_score") is not None:
                    telem_scores.append(float(ld["expected_score"]))

            obs_list = [
                FrameObservation(frame_rgb=None, ocr_lines=shop_buy_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=shop_after_ocr),
            ]
            if two_plays:
                # Round 2 takes 2 plays (pair -> score-settle tick -> flush), then victory, then Round 3 probe flush
                obs_list.extend([
                    FrameObservation(frame_rgb=pair_rgb, ocr_lines=_ig_ocr(2, 0, 400, 4, discards_left=0)),
                    FrameObservation(frame_rgb=flush_rgb, ocr_lines=_ig_ocr(2, 104, 400, 3, discards_left=0)),
                    FrameObservation(frame_rgb=flush_rgb, ocr_lines=_ig_ocr(2, 104, 400, 3, discards_left=0)),
                    FrameObservation(frame_rgb=None, ocr_lines=vic_ocr),
                    FrameObservation(frame_rgb=flush_rgb, ocr_lines=_ig_ocr(3, 0, 800, 4, discards_left=0)),
                ])
            else:
                # Round 2 wins in 1 play (flush 600 >= 300), then victory, then Round 3 probe flush
                obs_list.extend([
                    FrameObservation(frame_rgb=flush_rgb, ocr_lines=_ig_ocr(2, 0, 300, 4, discards_left=0)),
                    FrameObservation(frame_rgb=None, ocr_lines=vic_ocr),
                    FrameObservation(frame_rgb=flush_rgb, ocr_lines=_ig_ocr(3, 0, 800, 4, discards_left=0)),
                ])

            sink = FakeInputSink()
            now = [100.0]
            with mock.patch("scarlet_gambit.runner.assistant.time.monotonic", side_effect=lambda: now[0]):
                bot = ScarletGambitAssistant(
                    RunnerConfig(opponent_id="red_rose", difficulty="II", verify_card_selection=False, save_unknown_cards=False),
                    ScriptedFrameSource(obs_list),
                    sink,
                    card_db=self.db,
                    rules=self.rules,
                    locales=self.locales,
                    logger=lambda _: None,
                    on_telemetry=_on_tel,
                )
                outcomes = []
                for _ in range(len(obs_list)):
                    now[0] += 2.0
                    outcomes.append(bot.step_once())
            self.assertEqual(outcomes[0], "shop_buy")
            self.assertEqual(outcomes.count("in_game_play"), 3 if two_plays else 2)
            self.assertEqual(outcomes[-2], "victory_continue")
            self.assertEqual(outcomes[-1], "in_game_play")
            return telem_scores[-1]

        # Rose Flush (A,K,Q,J,9): base 50c/6m + (11+10+10+10+9=50c) = 100c * 6m = 600; with 1.1x Double Dealer = 660.0!
        self.assertAlmostEqual(_run_scenario(two_plays=False), 660.0, places=1)
        self.assertAlmostEqual(_run_scenario(two_plays=True), 600.0, places=1)

    def test_shop_fade_in_transient_unknown_waits_and_recovers_without_polluting_queues(self) -> None:
        """Transient fade-in garbled shop slot waits 1 frame without clicking or polluting pending/anomaly queues."""
        from scarlet_gambit.feedback.collector import AnomalyCollector

        pending_dir = TMP_TEST_DIR / "shop_fade_in_pending"
        anomaly_dir = TMP_TEST_DIR / "shop_fade_in_anomaly"
        collector = AnomalyCollector(queue_dir=anomaly_dir, enabled=True)

        frame1_ocr = [
            {"text": "桌边服务", "words": [{"text": "桌边服务", "x": 880, "y": 140, "w": 110, "h": 28}]},
            {"text": "20", "words": [{"text": "20", "x": 380, "y": 50, "w": 36, "h": 24}]},
            {"text": "0 / 5", "words": [{"text": "0/5", "x": 270, "y": 215, "w": 50, "h": 20}]},
            # Slot 0: known card 首秀 (4 购买)
            {"text": "首秀", "words": [{"text": "首秀", "x": 605, "y": 300, "w": 60, "h": 24}]},
            {"text": "4 购买", "words": [{"text": "4", "x": 830, "y": 465, "w": 80, "h": 22}]},
            # Slot 1: mid-fade-in garbled OCR ("0 3 》 购 头") with no title
            {"text": "0 3 》 购 头", "words": [{"text": "3", "x": 1370, "y": 465, "w": 85, "h": 22}]},
            {"text": "刷新", "words": [{"text": "刷新", "x": 690, "y": 950, "w": 60, "h": 28}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 950, "w": 110, "h": 28}]},
        ]
        frame2_ocr = [
            {"text": "桌边服务", "words": [{"text": "桌边服务", "x": 880, "y": 140, "w": 110, "h": 28}]},
            {"text": "20", "words": [{"text": "20", "x": 380, "y": 50, "w": 36, "h": 24}]},
            {"text": "0 / 5", "words": [{"text": "0/5", "x": 270, "y": 215, "w": 50, "h": 20}]},
            # Slot 0: known card 首秀 (4 购买)
            {"text": "首秀", "words": [{"text": "首秀", "x": 605, "y": 300, "w": 60, "h": 24}]},
            {"text": "4 购买", "words": [{"text": "4", "x": 830, "y": 465, "w": 80, "h": 22}]},
            # Slot 1: settled into 嬗变 (3 购买)
            {"text": "嬗变", "words": [{"text": "嬗变", "x": 1145, "y": 300, "w": 60, "h": 24}]},
            {"text": "3 购买", "words": [{"text": "3", "x": 1370, "y": 465, "w": 80, "h": 22}]},
            {"text": "刷新", "words": [{"text": "刷新", "x": 690, "y": 950, "w": 60, "h": 28}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 950, "w": 110, "h": 28}]},
        ]

        sink = FakeInputSink()
        src = ScriptedFrameSource([
            FrameObservation(frame_rgb=None, ocr_lines=frame1_ocr),
            FrameObservation(frame_rgb=None, ocr_lines=frame2_ocr),
        ])
        cfg = RunnerConfig(
            opponent_id="red_rose",
            difficulty="II",
            auto_shop=True,
            save_unknown_cards=True,
            pending_dir=pending_dir,
        )
        bot = ScarletGambitAssistant(
            cfg,
            src,
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
            anomaly_collector=collector,
        )

        # Frame 1: transient unknown slot waits for settle, no clicks, no queue pollution
        self.assertEqual(bot.step_once(), "shop_waiting_settle")
        self.assertEqual(len(sink.physical_clicks), 0)
        qpath = pending_dir / "queue.jsonl"
        self.assertFalse(qpath.exists() and qpath.read_text(encoding="utf-8").strip())
        self.assertEqual(collector.list_items(), [])

        # Frame 2: settled frame buys 首秀 immediately, still zero queue pollution
        self.assertEqual(bot.step_once(), "shop_buy")
        self.assertEqual(len(sink.physical_clicks), 1)
        self.assertFalse(qpath.exists() and qpath.read_text(encoding="utf-8").strip())
        self.assertEqual(collector.list_items(), [])

    def test_shop_genuine_unknown_confirms_on_second_frame_and_jitter_is_bounded(self) -> None:
        """Genuine unknown slot confirms on frame 2 without re-waiting on frame 3; jittering OCR escapes cap cleanly."""
        from scarlet_gambit.feedback.collector import AnomalyCollector

        # Sub-case 1: identical unknown slot across Frame 1 & Frame 2 confirms on Tick 2, then Tick 3 doesn't re-wait
        pending_dir = TMP_TEST_DIR / "shop_genuine_unknown_pending"
        anomaly_dir = TMP_TEST_DIR / "shop_genuine_unknown_anomaly"
        collector = AnomalyCollector(queue_dir=anomaly_dir, enabled=True)

        def _shop_with_unknown_and_lager(clues: int, slot1_sold_out: bool = False) -> list[dict]:
            lines = [
                {"text": "桌边服务", "words": [{"text": "桌边服务", "x": 880, "y": 140, "w": 110, "h": 28}]},
                {"text": str(clues), "words": [{"text": str(clues), "x": 380, "y": 50, "w": 36, "h": 24}]},
                {"text": "0 / 5", "words": [{"text": "0/5", "x": 270, "y": 215, "w": 50, "h": 20}]},
                # Slot 0: genuine unknown card
                {"text": "神秘未知线人", "words": [{"text": "神秘未知线人", "x": 605, "y": 300, "w": 130, "h": 24}]},
                {"text": "6 购买", "words": [{"text": "6", "x": 830, "y": 465, "w": 80, "h": 22}]},
                {"text": "刷新", "words": [{"text": "刷新", "x": 690, "y": 950, "w": 60, "h": 28}]},
                {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 950, "w": 110, "h": 28}]},
            ]
            if slot1_sold_out:
                lines.append({"text": "暂无道具", "words": [{"text": "暂无道具", "x": 1180, "y": 380, "w": 100, "h": 24}]})
            else:
                lines.extend([
                    {"text": "琥珀拉格", "words": [{"text": "琥珀拉格", "x": 1145, "y": 300, "w": 90, "h": 24}]},
                    {"text": "3 购买", "words": [{"text": "3", "x": 1370, "y": 465, "w": 80, "h": 22}]},
                ])
            return lines

        sink = FakeInputSink()
        src = ScriptedFrameSource([
            FrameObservation(frame_rgb=None, ocr_lines=_shop_with_unknown_and_lager(8, slot1_sold_out=False)),
            FrameObservation(frame_rgb=None, ocr_lines=_shop_with_unknown_and_lager(8, slot1_sold_out=False)),
            FrameObservation(frame_rgb=None, ocr_lines=_shop_with_unknown_and_lager(5, slot1_sold_out=True)),
        ])
        cfg = RunnerConfig(
            opponent_id="red_rose",
            difficulty="II",
            auto_shop=True,
            save_unknown_cards=True,
            pending_dir=pending_dir,
        )
        bot = ScarletGambitAssistant(
            cfg,
            src,
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
            anomaly_collector=collector,
        )
        bot.current_round = 3

        # Tick 1: waits for settle, zero pollution
        self.assertEqual(bot.step_once(), "shop_waiting_settle")
        qpath = pending_dir / "queue.jsonl"
        self.assertFalse(qpath.exists() and qpath.read_text(encoding="utf-8").strip())
        self.assertEqual(collector.list_items(), [])

        # Tick 2: identical signature confirms unknown -> records 1 pending + 1 anomaly, buys 琥珀拉格
        self.assertEqual(bot.step_once(), "shop_buy")
        pending_lines = [ln for ln in qpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(pending_lines), 1)
        anomaly_items = collector.list_items()
        self.assertEqual(len(anomaly_items), 1)
        self.assertEqual(anomaly_items[0]["kind"], "unknown_shop_card")

        # Tick 3: slot 1 sold out + slot 0 still same confirmed unknown -> NO extra settle wait, buys confirmed
        self.assertEqual(bot.step_once(), "shop_next_round")
        self.assertEqual(bot.hand_levels["one_pair"], 2)

        # Sub-case 2: Jittering unknown OCR across 3 frames escapes SHOP_MAX_SETTLE_WAITS cap cleanly
        def _jitter_shop(name: str) -> list[dict]:
            return [
                {"text": "桌边服务", "words": [{"text": "桌边服务", "x": 880, "y": 140, "w": 110, "h": 28}]},
                {"text": "3", "words": [{"text": "3", "x": 380, "y": 50, "w": 36, "h": 24}]},
                {"text": "0 / 5", "words": [{"text": "0/5", "x": 270, "y": 215, "w": 50, "h": 20}]},
                {"text": name, "words": [{"text": name, "x": 605, "y": 300, "w": 100, "h": 24}]},
                {"text": "6 购买", "words": [{"text": "6", "x": 830, "y": 465, "w": 80, "h": 22}]},
                {"text": "刷新", "words": [{"text": "刷新", "x": 690, "y": 950, "w": 60, "h": 28}]},
                {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 950, "w": 110, "h": 28}]},
            ]

        sink_j = FakeInputSink()
        src_j = ScriptedFrameSource([
            FrameObservation(frame_rgb=None, ocr_lines=_jitter_shop("未知甲")),
            FrameObservation(frame_rgb=None, ocr_lines=_jitter_shop("未知乙")),
            FrameObservation(frame_rgb=None, ocr_lines=_jitter_shop("未知丙")),
        ])
        bot_j = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            src_j,
            sink_j,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_j.step_once(), "shop_waiting_settle")
        self.assertEqual(bot_j.step_once(), "shop_waiting_settle")
        self.assertEqual(bot_j.step_once(), "shop_next_round")

    def test_shop_blank_entry_and_post_reroll_settle_preserve_pending_state_and_dry_run(self) -> None:
        """Blank shop entry, post-reroll fade-in, dry-run fade-in, and anti-loop retry budget all work cleanly."""
        from scarlet_gambit.feedback.collector import AnomalyCollector

        def _blank_shop(clues: int, *, with_sold_out: bool = False) -> list[dict]:
            lines = [
                {"text": "桌边服务", "words": [{"text": "桌边服务", "x": 880, "y": 140, "w": 110, "h": 28}]},
                {"text": str(clues), "words": [{"text": str(clues), "x": 380, "y": 50, "w": 36, "h": 24}]},
                {"text": "0 / 5", "words": [{"text": "0/5", "x": 270, "y": 215, "w": 50, "h": 20}]},
                {"text": "刷新", "words": [{"text": "刷新", "x": 690, "y": 950, "w": 60, "h": 28}]},
                {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 950, "w": 110, "h": 28}]},
            ]
            if with_sold_out:
                lines.append({"text": "暂无道具", "words": [{"text": "暂无道具", "x": 660, "y": 380, "w": 100, "h": 24}]})
            return lines

        def _offer_shop(clues: int, title: str, price_txt: str) -> list[dict]:
            return [
                {"text": "桌边服务", "words": [{"text": "桌边服务", "x": 880, "y": 140, "w": 110, "h": 28}]},
                {"text": str(clues), "words": [{"text": str(clues), "x": 380, "y": 50, "w": 36, "h": 24}]},
                {"text": "0 / 5", "words": [{"text": "0/5", "x": 270, "y": 215, "w": 50, "h": 20}]},
                {"text": title, "words": [{"text": title, "x": 605, "y": 300, "w": 90, "h": 24}]},
                {"text": price_txt, "words": [{"text": price_txt.split()[0], "x": 830, "y": 465, "w": 80, "h": 22}]},
                {"text": "刷新", "words": [{"text": "刷新", "x": 690, "y": 950, "w": 60, "h": 28}]},
                {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 950, "w": 110, "h": 28}]},
            ]

        # 1. Blank fresh shop entry (no "暂无道具") -> Tick 1 waits, Tick 2 buys 琥珀拉格
        sink1 = FakeInputSink()
        bot1 = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_blank_shop(8, with_sold_out=False)),
                FrameObservation(frame_rgb=None, ocr_lines=_offer_shop(8, "琥珀拉格", "3 购买")),
            ]),
            sink1,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot1.current_round = 3
        self.assertEqual(bot1.step_once(), "shop_waiting_settle")
        self.assertEqual(len(sink1.physical_clicks), 0)
        self.assertEqual(bot1.step_once(), "shop_buy")
        self.assertEqual(len(sink1.physical_clicks), 1)

        # 2. Post-reroll fade-in: Tick 1 triggers shop_reroll -> Tick 2 blank waits (preserving _pending_reroll & counters)
        #    -> Tick 3 clean 首秀 reconciles reroll (rerolls_used=1, reroll_cost=5) and buys 首秀!
        sink2 = FakeInputSink()
        bot2 = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_blank_shop(35, with_sold_out=True)),
                FrameObservation(frame_rgb=None, ocr_lines=_blank_shop(31, with_sold_out=False)),
                FrameObservation(frame_rgb=None, ocr_lines=_offer_shop(31, "首秀", "5 购买")),
            ]),
            sink2,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot2.step_once(), "shop_reroll")
        self.assertEqual(bot2.rerolls_used, 0)
        self.assertEqual(bot2.reroll_cost, 4)

        self.assertEqual(bot2.step_once(), "shop_waiting_settle")
        self.assertEqual(bot2.rerolls_used, 0)
        self.assertEqual(bot2.reroll_cost, 4)

        self.assertEqual(bot2.step_once(), "shop_buy")
        self.assertEqual(bot2.rerolls_used, 1)
        self.assertEqual(bot2.reroll_cost, 5)

        # 3. Dry-run fade-in: Frame 1 garbled waits without queue pollution; Frame 2 clean recommends shop_buy with 0 clicks
        dry_pending = TMP_TEST_DIR / "shop_dry_fade_pending"
        dry_anomaly = TMP_TEST_DIR / "shop_dry_fade_anomaly"
        dry_collector = AnomalyCollector(queue_dir=dry_anomaly, enabled=True)
        dry_garbled = [
            {"text": "桌边服务", "words": [{"text": "桌边服务", "x": 880, "y": 140, "w": 110, "h": 28}]},
            {"text": "8", "words": [{"text": "8", "x": 380, "y": 50, "w": 36, "h": 24}]},
            {"text": "0 / 5", "words": [{"text": "0/5", "x": 270, "y": 215, "w": 50, "h": 20}]},
            {"text": "0 3 》 购 头", "words": [{"text": "3", "x": 1370, "y": 465, "w": 85, "h": 22}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 950, "w": 110, "h": 28}]},
        ]
        sink3 = FakeInputSink()
        bot3 = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="red_rose",
                difficulty="II",
                auto_shop=True,
                dry_run=True,
                save_unknown_cards=True,
                pending_dir=dry_pending,
            ),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=dry_garbled),
                FrameObservation(frame_rgb=None, ocr_lines=_offer_shop(8, "琥珀拉格", "3 购买")),
            ]),
            sink3,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
            anomaly_collector=dry_collector,
        )
        bot3.current_round = 3
        self.assertEqual(bot3.step_once(), "shop_waiting_settle")
        self.assertEqual(len(sink3.physical_clicks), 0)
        q3 = dry_pending / "queue.jsonl"
        self.assertFalse(q3.exists() and q3.read_text(encoding="utf-8").strip())
        self.assertEqual(dry_collector.list_items(), [])

        self.assertEqual(bot3.step_once(), "shop_buy")
        self.assertEqual(len(sink3.physical_clicks), 0)
        self.assertFalse(q3.exists() and q3.read_text(encoding="utf-8").strip())
        self.assertEqual(dry_collector.list_items(), [])

        # 3b. Dry-run player reroll introducing a confirmed unknown slot must NOT trigger a spurious extra settle wait on Frame 4
        dry_before_reroll = [
            {"text": "桌边服务", "words": [{"text": "桌边服务", "x": 880, "y": 140, "w": 110, "h": 28}]},
            {"text": "20", "words": [{"text": "20", "x": 380, "y": 50, "w": 36, "h": 24}]},
            {"text": "0 / 5", "words": [{"text": "0/5", "x": 270, "y": 215, "w": 50, "h": 20}]},
            {"text": "首秀", "words": [{"text": "首秀", "x": 605, "y": 300, "w": 60, "h": 24}]},
            {"text": "5 购买", "words": [{"text": "5", "x": 830, "y": 465, "w": 80, "h": 22}]},
            {"text": "琥珀拉格", "words": [{"text": "琥珀拉格", "x": 1145, "y": 300, "w": 90, "h": 24}]},
            {"text": "3 购买", "words": [{"text": "3", "x": 1370, "y": 465, "w": 80, "h": 22}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 950, "w": 110, "h": 28}]},
        ]
        dry_after_reroll_unk = [
            {"text": "桌边服务", "words": [{"text": "桌边服务", "x": 880, "y": 140, "w": 110, "h": 28}]},
            {"text": "16", "words": [{"text": "16", "x": 380, "y": 50, "w": 36, "h": 24}]},
            {"text": "0 / 5", "words": [{"text": "0/5", "x": 270, "y": 215, "w": 50, "h": 20}]},
            {"text": "神秘未知线人", "words": [{"text": "神秘未知线人", "x": 605, "y": 300, "w": 130, "h": 24}]},
            {"text": "6 购买", "words": [{"text": "6", "x": 830, "y": 465, "w": 80, "h": 22}]},
            {"text": "双生之冠", "words": [{"text": "双生之冠", "x": 1145, "y": 300, "w": 90, "h": 24}]},
            {"text": "4 购买", "words": [{"text": "4", "x": 1370, "y": 465, "w": 80, "h": 22}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 950, "w": 110, "h": 28}]},
        ]
        bot3b = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="II", auto_shop=True, dry_run=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=dry_before_reroll),
                FrameObservation(frame_rgb=None, ocr_lines=dry_after_reroll_unk),
                FrameObservation(frame_rgb=None, ocr_lines=dry_after_reroll_unk),
                FrameObservation(frame_rgb=None, ocr_lines=dry_after_reroll_unk),
            ]),
            FakeInputSink(),
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot3b.step_once(), "shop_buy")
        self.assertEqual(bot3b.step_once(), "shop_waiting_settle")
        self.assertNotEqual(bot3b.step_once(), "shop_waiting_settle")
        self.assertEqual(bot3b.rerolls_used, 1)
        self.assertNotEqual(bot3b.step_once(), "shop_waiting_settle")

        # 4. Anti-loop retry budget preserved: 2 blank settle waits followed by clean 琥珀拉格 -> Tick 3 buys (not forced exit),
        #    while 3 consecutive blank frames escape cap safely with shop_next_round.
        sink4 = FakeInputSink()
        bot4 = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_blank_shop(8, with_sold_out=False)),
                FrameObservation(frame_rgb=None, ocr_lines=_blank_shop(8, with_sold_out=False)),
                FrameObservation(frame_rgb=None, ocr_lines=_offer_shop(8, "琥珀拉格", "3 购买")),
            ]),
            sink4,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        bot4.current_round = 3
        self.assertEqual(bot4.step_once(), "shop_waiting_settle")
        self.assertEqual(bot4.step_once(), "shop_waiting_settle")
        self.assertEqual(bot4.step_once(), "shop_buy")

        sink5 = FakeInputSink()
        bot5 = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_blank_shop(3, with_sold_out=False)),
                FrameObservation(frame_rgb=None, ocr_lines=_blank_shop(3, with_sold_out=False)),
                FrameObservation(frame_rgb=None, ocr_lines=_blank_shop(3, with_sold_out=False)),
            ]),
            sink5,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot5.step_once(), "shop_waiting_settle")
        self.assertEqual(bot5.step_once(), "shop_waiting_settle")
        self.assertEqual(bot5.step_once(), "shop_next_round")

    def test_single_run_mode_starts_from_level_select_preserving_difficulty_and_from_opponent_select(self) -> None:
        """Single-run mode (auto_progress=False, auto_continue=False, claim_rewards_mode='off') launches from level_select & opponent_select while preserving target difficulty."""
        # 1. Red Rose level_select defaulting to 外客大厅 / 难度 I while user chose difficulty='VIII'
        level_sel_i = [
            {"text": "关 卡 选 择", "words": []},
            {"text": "外 客 大 厅", "words": []},
            {"text": "难 度 I", "words": []},
            {"text": "常 规 回 合 数", "words": []},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        level_sel_viii = [
            {"text": "关 卡 选 择", "words": []},
            {"text": "难 度 VIII", "words": [{"text": "难度VIII", "x": 1460, "y": 140, "w": 110, "h": 28}]},
            {"text": "常 规 回 合 数", "words": []},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        sink_ls = FakeInputSink()
        bot_ls = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="red_rose",
                difficulty="VIII",
                auto_progress=False,
                auto_continue=False,
                claim_rewards_mode="off",
                save_unknown_cards=False,
            ),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=level_sel_i),
                FrameObservation(frame_rgb=None, ocr_lines=level_sel_viii),
            ]),
            sink_ls,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_ls.step_once(), "select_stage")
        self.assertEqual(bot_ls.step_once(), "level_start")
        self.assertEqual(bot_ls.cfg.difficulty, "VIII")
        clicks_ls = [a for a in sink_ls.actions if a.kind == "click"]
        self.assertEqual([c.reason for c in clicks_ls], ["select_difficulty_VIII", "start_stage"])
        self.assertEqual(clicks_ls[0].coords, (180, 947))

        # 2. opponent_select: Alf highlighted -> switches to Red Rose -> sees '已通关 8 / 8' -> still clicks 挑战 -> enters level_select -> level_start
        opp_alf = [
            {"text": "红 藤 秘 弈", "words": []},
            {"text": "阿 芙", "words": [{"text": "阿芙", "x": 244, "y": 320, "w": 80, "h": 28}]},
            {"text": "可 收 买 知 情 者 的 数 量 上 限 + 1", "words": [{"text": "可", "x": 244, "y": 433, "w": 267, "h": 21}]},
            {"text": "01 红蔷薇", "words": [{"text": "01", "x": 1245, "y": 440, "w": 90, "h": 24}]},
            {"text": "红 藤 漫 游 16", "words": []},
            {"text": "挑 战", "words": [{"text": "挑 战", "x": 1645, "y": 931, "w": 70, "h": 34}]},
            {"text": "已 通 关 0 / 3", "words": [{"text": "已通关", "x": 1635, "y": 981, "w": 96, "h": 21}]},
        ]
        opp_rr_cleared = [
            {"text": "红 藤 秘 弈", "words": []},
            {"text": "红 蔷 薇", "words": [{"text": "红蔷薇", "x": 244, "y": 320, "w": 90, "h": 28}]},
            {"text": "开 局 时 ， 额 外 获 得 10 则 秘 密 线 索", "words": [{"text": "开", "x": 244, "y": 433, "w": 267, "h": 21}]},
            {"text": "红 藤 漫 游 16", "words": []},
            {"text": "挑 战", "words": [{"text": "挑 战", "x": 1645, "y": 931, "w": 70, "h": 34}]},
            {"text": "已 通 关 8 / 8", "words": [{"text": "已通关", "x": 1635, "y": 981, "w": 96, "h": 21}]},
        ]
        sink_opp = FakeInputSink()
        bot_opp = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="red_rose",
                difficulty="VIII",
                auto_progress=False,
                auto_continue=False,
                claim_rewards_mode="off",
                save_unknown_cards=False,
            ),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=opp_alf),
                FrameObservation(frame_rgb=None, ocr_lines=opp_rr_cleared),
                FrameObservation(frame_rgb=None, ocr_lines=level_sel_i),
                FrameObservation(frame_rgb=None, ocr_lines=level_sel_viii),
            ]),
            sink_opp,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_opp.step_once(), "opponent_select_switch")
        self.assertEqual(bot_opp.step_once(), "opponent_challenge")
        self.assertEqual(bot_opp.step_once(), "select_stage")
        self.assertEqual(bot_opp.step_once(), "level_start")
        self.assertEqual(bot_opp.cfg.difficulty, "VIII")
        click_reasons = [a.reason for a in sink_opp.actions if a.kind == "click"]
        self.assertEqual(
            click_reasons,
            ["opponent_select_switch_red_rose", "opponent_challenge", "select_difficulty_VIII", "start_stage"],
        )

    def test_single_run_mode_stops_cleanly_after_completing_one_run_from_menu_or_mid_run(self) -> None:
        """Single-run mode tolerates menu fade-out lag, stops cleanly once a run finishes (from menu or mid-run), and honors hot-toggling auto_continue."""
        level_sel_ii = [
            {"text": "关 卡 选 择", "words": []},
            {"text": "难 度 II", "words": []},
            {"text": "常 规 回 合 数", "words": []},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        round_banner = [
            {"text": "回合开始", "words": []},
            {"text": "回合 1/8", "words": []},
            {"text": "对方：150", "words": []},
        ]
        clear_first = [
            {"text": "竞秘成功", "words": []},
            {"text": "获得道具", "words": []},
            {"text": "退出", "words": [{"text": "退出", "x": 705, "y": 989, "w": 55, "h": 24}]},
            {"text": "重新挑战", "words": [{"text": "重新挑战", "x": 1216, "y": 989, "w": 90, "h": 24}]},
        ]
        opp_rr = [
            {"text": "红 藤 秘 弈", "words": []},
            {"text": "红 蔷 薇", "words": [{"text": "红蔷薇", "x": 244, "y": 320, "w": 90, "h": 28}]},
            {"text": "红 藤 漫 游 16", "words": []},
            {"text": "挑 战", "words": [{"text": "挑 战", "x": 1645, "y": 931, "w": 70, "h": 34}]},
            {"text": "已 通 关 8 / 8", "words": [{"text": "已通关", "x": 1635, "y": 981, "w": 96, "h": 21}]},
        ]
        shop_empty = [
            {"text": "桌边服务", "words": [{"text": "桌边服务", "x": 880, "y": 140, "w": 110, "h": 28}]},
            {"text": "3", "words": [{"text": "3", "x": 380, "y": 50, "w": 36, "h": 24}]},
            {"text": "暂无道具", "words": [{"text": "暂无道具", "x": 660, "y": 380, "w": 100, "h": 24}]},
            {"text": "下一回合", "words": [{"text": "下一回合", "x": 1160, "y": 950, "w": 110, "h": 28}]},
        ]

        # 1. Menu launch -> 1-tick fade-out lag (still level_start!) -> round_banner -> clear_first_reward -> level_select -> stopped_single_run_done
        telem_1: list[dict] = []
        logs_1: list[str] = []
        sink_1 = FakeInputSink()
        src_1 = ScriptedFrameSource([
            FrameObservation(frame_rgb=None, ocr_lines=level_sel_ii),
            FrameObservation(frame_rgb=None, ocr_lines=level_sel_ii),  # 1-tick menu fade-out lag
            FrameObservation(frame_rgb=None, ocr_lines=round_banner),
            FrameObservation(frame_rgb=None, ocr_lines=clear_first),
            FrameObservation(frame_rgb=None, ocr_lines=level_sel_ii),
            FrameObservation(frame_rgb=None, ocr_lines=level_sel_ii),  # must NEVER be reached!
        ])
        bot_1 = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="red_rose",
                difficulty="II",
                auto_progress=False,
                auto_continue=False,
                claim_rewards_mode="off",
                poll_interval_s=0.0,
                max_steps=10,
                save_unknown_cards=False,
            ),
            src_1,
            sink_1,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=logs_1.append,
            on_telemetry=telem_1.append,
        )
        self.assertEqual(bot_1.run(), 0)
        # Terminated cleanly on step 5 (never consumed frame 6 or hit max_steps=10)
        self.assertEqual(src_1.capture_count, 5)
        self.assertEqual(telem_1[-1]["screen_state"], "single_run_done")
        self.assertEqual(telem_1[-1]["last_outcome"], "stopped_single_run_done")
        self.assertTrue(any("安全停机" in m for m in logs_1), f"Expected 安全停机 in {logs_1}")
        # Exact 4 clicks across steps 1..4 (start_stage, start_stage, banner_continue, first_clear_exit) and 0 clicks on step 5!
        click_reasons_1 = [a.reason for a in sink_1.actions if a.kind == "click"]
        self.assertEqual(click_reasons_1, ["start_stage", "start_stage", "banner_continue", "first_clear_exit"])

        # 2. Mid-run start (shop -> clear_first_reward -> opponent_select) -> stops cleanly with 0 clicks on opponent_select
        sink_2 = FakeInputSink()
        bot_2 = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="red_rose",
                difficulty="II",
                auto_progress=False,
                auto_continue=False,
                claim_rewards_mode="off",
                save_unknown_cards=False,
            ),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=shop_empty),
                FrameObservation(frame_rgb=None, ocr_lines=clear_first),
                FrameObservation(frame_rgb=None, ocr_lines=opp_rr),
            ]),
            sink_2,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_2.step_once(), "shop_next_round")
        self.assertEqual(bot_2.step_once(), "first_clear_exit")
        clicks_before_opp = len(sink_2.physical_clicks)
        self.assertEqual(bot_2.step_once(), "stopped_single_run_done")
        self.assertEqual(len(sink_2.physical_clicks), clicks_before_opp)

        # 3a. Hot-toggle auto_continue ON -> OFF mid-run: stops cleanly on level_select after run
        sink_3a = FakeInputSink()
        bot_3a = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="red_rose",
                difficulty="II",
                auto_progress=False,
                auto_continue=True,
                claim_rewards_mode="off",
                save_unknown_cards=False,
            ),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=round_banner),
                FrameObservation(frame_rgb=None, ocr_lines=clear_first),
                FrameObservation(frame_rgb=None, ocr_lines=level_sel_ii),
            ]),
            sink_3a,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_3a.step_once(), "banner_continue")
        bot_3a.cfg.auto_continue = False
        self.assertEqual(bot_3a.step_once(), "first_clear_exit")
        clicks_before_stop = len(sink_3a.physical_clicks)
        self.assertEqual(bot_3a.step_once(), "stopped_single_run_done")
        self.assertEqual(len(sink_3a.physical_clicks), clicks_before_stop)

        # 3b. Hot-toggle auto_continue OFF -> ON mid-run: continues into next run on level_select
        sink_3b = FakeInputSink()
        bot_3b = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="red_rose",
                difficulty="II",
                auto_progress=False,
                auto_continue=False,
                claim_rewards_mode="off",
                save_unknown_cards=False,
            ),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=round_banner),
                FrameObservation(frame_rgb=None, ocr_lines=level_sel_ii),
            ]),
            sink_3b,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_3b.step_once(), "banner_continue")
        bot_3b.cfg.auto_continue = True
        self.assertEqual(bot_3b.step_once(), "level_start")

    def test_dry_run_still_idles_with_zero_clicks_on_level_and_opponent_select(self) -> None:
        """Dry-run mode ALWAYS returns idle_level_select / idle_opponent_select with 0 clicks even after seeing round_banner/in_game."""
        level_sel = [
            {"text": "关 卡 选 择", "words": []},
            {"text": "难 度 II", "words": []},
            {"text": "常 规 回 合 数", "words": []},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        opp_sel = [
            {"text": "红 藤 秘 弈", "words": []},
            {"text": "红 蔷 薇", "words": [{"text": "红蔷薇", "x": 244, "y": 320, "w": 90, "h": 28}]},
            {"text": "红 藤 漫 游 16", "words": []},
            {"text": "挑 战", "words": [{"text": "挑 战", "x": 1645, "y": 931, "w": 70, "h": 34}]},
            {"text": "已 通 关 8 / 8", "words": [{"text": "已通关", "x": 1635, "y": 981, "w": 96, "h": 21}]},
        ]
        round_banner = [
            {"text": "回合开始", "words": []},
            {"text": "回合 1/8", "words": []},
            {"text": "对方：150", "words": []},
        ]
        in_game = [
            {"text": "回合 1/8", "words": []},
            {"text": "对方：150", "words": []},
            {"text": "我方：0", "words": []},
            {"text": "出牌（4）", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌（4）", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
        ]

        sink = FakeInputSink()
        src = ScriptedFrameSource([
            FrameObservation(frame_rgb=None, ocr_lines=level_sel),
            FrameObservation(frame_rgb=None, ocr_lines=round_banner),
            FrameObservation(frame_rgb=None, ocr_lines=in_game),
            FrameObservation(frame_rgb=None, ocr_lines=level_sel),
            FrameObservation(frame_rgb=None, ocr_lines=opp_sel),
        ])
        bot = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="red_rose",
                difficulty="II",
                dry_run=True,
                auto_progress=False,
                auto_continue=False,
                claim_rewards_mode="off",
                poll_interval_s=0.0,
                max_steps=5,
                save_unknown_cards=False,
            ),
            src,
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "idle_level_select")
        self.assertEqual(len(sink.physical_clicks), 0)
        self.assertEqual(bot.step_once(), "banner_continue")
        self.assertEqual(bot.step_once(), "waiting_frame")
        clicks_before_menus = len(sink.physical_clicks)
        self.assertEqual(bot.step_once(), "idle_level_select")
        self.assertEqual(bot.step_once(), "idle_opponent_select")
        self.assertEqual(len(sink.physical_clicks), clicks_before_menus)

    def test_single_run_done_preserves_difficulty_viii_and_14_rounds_telemetry(self) -> None:
        """Returning to default level_select (外客大厅 / 难度 I) on single_run_done must NOT clobber difficulty='VIII' or total_rounds=14."""
        banner_r14 = [
            {"text": "回合开始", "words": []},
            {"text": "回合 14/14", "words": []},
            {"text": "对方：35000", "words": []},
        ]
        clear_first = [
            {"text": "竞秘成功", "words": []},
            {"text": "获得道具", "words": []},
            {"text": "退出", "words": [{"text": "退出", "x": 705, "y": 989, "w": 55, "h": 24}]},
            {"text": "重新挑战", "words": [{"text": "重新挑战", "x": 1216, "y": 989, "w": 90, "h": 24}]},
        ]
        level_sel_default_i = [
            {"text": "关 卡 选 择", "words": []},
            {"text": "外 客 大 厅", "words": []},
            {"text": "难 度 I", "words": []},
            {"text": "常 规 回 合 数", "words": []},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        telem: list[dict] = []
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="red_rose",
                difficulty="VIII",
                auto_progress=False,
                auto_continue=False,
                claim_rewards_mode="off",
                save_unknown_cards=False,
            ),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=banner_r14),
                FrameObservation(frame_rgb=None, ocr_lines=clear_first),
                FrameObservation(frame_rgb=None, ocr_lines=level_sel_default_i),
            ]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "banner_continue")
        self.assertEqual(bot.step_once(), "first_clear_exit")
        self.assertEqual(bot.step_once(), "stopped_single_run_done")
        self.assertEqual(telem[-1]["screen_state"], "single_run_done")
        self.assertEqual(telem[-1]["difficulty"], "VIII")
        self.assertEqual(telem[-1]["total_rounds"], 14)

    def test_stamina_goal_done_takes_precedence_over_single_run_done_on_menu_screens(self) -> None:
        """When claim_rewards_mode='count' hits limit=1, returning to level_select/opponent_select emits stopped_rewards_done (stamina_done), NOT stopped_single_run_done."""
        banner = [
            {"text": "回合开始", "words": []},
            {"text": "回合 1/8", "words": []},
            {"text": "对方：150", "words": []},
        ]
        clear_rewards_claimable = [
            {"text": "竞秘成功", "words": []},
            {"text": "空闲行程 100 / 300", "words": []},
            {"text": "有竞秘奖励需要耗费空闲行程领取", "words": []},
            {"text": "消耗 20", "words": []},
            {"text": "跳过", "words": [{"text": "跳过", "x": 706, "y": 989, "w": 60, "h": 24}]},
            {"text": "领取奖励", "words": [{"text": "领取奖励", "x": 1214, "y": 988, "w": 96, "h": 24}]},
        ]
        level_sel = [
            {"text": "80 / 300", "words": []},
            {"text": "关 卡 选 择", "words": []},
            {"text": "难 度 II", "words": []},
            {"text": "常 规 回 合 数", "words": []},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        opp_sel = [
            {"text": "80 / 300", "words": []},
            {"text": "红 藤 秘 弈", "words": []},
            {"text": "红 蔷 薇", "words": [{"text": "红蔷薇", "x": 244, "y": 320, "w": 90, "h": 28}]},
            {"text": "红 藤 漫 游 16", "words": []},
            {"text": "挑 战", "words": [{"text": "挑 战", "x": 1645, "y": 931, "w": 70, "h": 34}]},
            {"text": "已 通 关 8 / 8", "words": [{"text": "已通关", "x": 1635, "y": 981, "w": 96, "h": 21}]},
        ]

        for label, menu_ocr in (("level_select", level_sel), ("opponent_select", opp_sel)):
            with self.subTest(menu=label):
                telem: list[dict] = []
                sink = FakeInputSink()
                bot = ScarletGambitAssistant(
                    RunnerConfig(
                        opponent_id="red_rose",
                        difficulty="II",
                        auto_progress=False,
                        auto_continue=False,
                        claim_rewards_mode="count",
                        claim_rewards_limit=1,
                        save_unknown_cards=False,
                    ),
                    ScriptedFrameSource([
                        FrameObservation(frame_rgb=None, ocr_lines=banner),
                        FrameObservation(frame_rgb=None, ocr_lines=clear_rewards_claimable),
                        FrameObservation(frame_rgb=None, ocr_lines=menu_ocr),
                    ]),
                    sink,
                    card_db=self.db,
                    rules=self.rules,
                    locales=self.locales,
                    on_telemetry=telem.append,
                    logger=lambda _: None,
                )
                self.assertEqual(bot.step_once(), "banner_continue")
                self.assertEqual(bot.step_once(), "clear_rewards_claim")
                clicks_before_menu = len(sink.physical_clicks)
                self.assertEqual(bot.step_once(), "stopped_rewards_done")
                self.assertEqual(len(sink.physical_clicks), clicks_before_menu)
                self.assertEqual(telem[-1]["screen_state"], "stamina_done")
                self.assertEqual(telem[-1]["last_outcome"], "stopped_rewards_done")

    # ------------------------------------------------------------------
    # Commit D: Settlement / Stage / Misread-Round Hardening Seam Tests
    # ------------------------------------------------------------------

    def test_misread_round_1_in_game_preserves_deck_tracker_and_round_score_max(self) -> None:
        """Misread Round 1 mid-run never resets deck tracker, _round_score_max, or Ouroboros counter; live play updates discards_gained and genuine round advance resets counter."""
        from types import SimpleNamespace
        import numpy as np
        from scarlet_gambit.engine.models import OwnedInformant

        ouro = OwnedInformant("inf_ouroboros_crown", counter=1)
        seed_r11_ocr = [
            {"text": "回合 11/12", "words": []},
            {"text": "知情者 2/5", "words": []},
            {"text": "我方：4530", "words": []},
            {"text": "对方：15000", "words": []},
            {"text": "出牌(4)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(0)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
        ]
        misread_ocr = [
            {"text": "回合 1/12", "words": []},
            {"text": "知情者 2/5", "words": []},
            {"text": "对方：15000", "words": []},
            {"text": "出牌(4)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(0)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
        ]
        real_r11_ocr = [
            {"text": "回合 11/12", "words": []},
            {"text": "知情者 2/5", "words": []},
            {"text": "我方：4530", "words": []},
            {"text": "对方：15000", "words": []},
            {"text": "出牌(4)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌(0)", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
            {"text": "8 / 8", "words": [{"text": "8/8", "x": 946, "y": 998, "w": 28, "h": 19}]},
            {"text": "22 / 52", "words": [{"text": "22/52", "x": 1573, "y": 1012, "w": 51, "h": 20}]},
        ]
        post_play_probe_ocr = [
            {"text": "回合 11/12", "words": []},
            {"text": "知情者 2/5", "words": []},
            {"text": "对方：15000", "words": []},
            {"text": "出牌(3)", "words": [{"text": "出牌", "x": 1192, "y": 681, "w": 70, "h": 24}]},
            {"text": "弃牌", "words": [{"text": "弃牌", "x": 657, "y": 681, "w": 70, "h": 24}]},
        ]
        r12_banner = [
            {"text": "回合开始", "words": []},
            {"text": "回合 12/12", "words": []},
            {"text": "对方：20000", "words": []},
        ]

        class _MarkedHandReader:
            def detect_hand_geometry(self, rgb):
                return {"layout": "clean", "estimated_count": 8, "left": 450, "right": 1470, "bottom": 940}

            def read_hand(self, rgb, expected_count=None):
                # Pair of Aces with 'seize' insignia guarantees playing >= 1 insignia card (counter 1 + 2 = 3 -> +1 discard, rem=1)
                cards = [
                    SimpleNamespace(slot=0, rank="A", suit="moon", insignia="seize", center_x=540, center_y=830),
                    SimpleNamespace(slot=1, rank="A", suit="rose", insignia="seize", center_x=660, center_y=830),
                    SimpleNamespace(slot=2, rank="9", suit="feather", insignia=None, center_x=780, center_y=830),
                    SimpleNamespace(slot=3, rank="7", suit="snowflake", insignia=None, center_x=900, center_y=830),
                    SimpleNamespace(slot=4, rank="5", suit="moon", insignia=None, center_x=1020, center_y=830),
                    SimpleNamespace(slot=5, rank="4", suit="rose", insignia=None, center_x=1140, center_y=830),
                    SimpleNamespace(slot=6, rank="3", suit="feather", insignia=None, center_x=1260, center_y=830),
                    SimpleNamespace(slot=7, rank="2", suit="snowflake", insignia=None, center_x=1380, center_y=830),
                ]
                return cards, {"layout": "clean", "geom": self.detect_hand_geometry(rgb)}

        dummy_rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
        telem: list[dict] = []
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(verify_card_selection=False, save_unknown_cards=False, click_delay_ms=0, mc_seed=7),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=seed_r11_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=misread_ocr),
                FrameObservation(frame_rgb=dummy_rgb, ocr_lines=real_r11_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=post_play_probe_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=r12_banner),
            ]),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            hand_reader=_MarkedHandReader(),
            on_telemetry=telem.append,
            logger=lambda _: None,
        )
        bot.current_round = 11
        bot.informants = [ouro, OwnedInformant("inf_bandit")]
        bot.hand_levels["one_pair"] = 5
        bot.tracker.draw(30)

        # 0. Seed Round 11 score (4530) via public step_once()
        self.assertEqual(bot.step_once(), "waiting_frame")
        self.assertEqual(telem[-1]["score_current"], 4530)

        # 1. Misread Round 1 in_game preserves current_round, deck tracker, score_current telemetry, and ouro.counter
        self.assertEqual(bot.step_once(), "waiting_frame")
        self.assertEqual(bot.current_round, 11)
        self.assertEqual(len(bot.tracker.remaining), 22)
        self.assertEqual(telem[-1]["round_num"], 11)
        self.assertEqual(telem[-1]["score_current"], 4530)
        self.assertEqual(ouro.counter, 1)

        # 2. Live play with marked cards updates ouro.counter and increments discards_left via br_live.discards_gained
        self.assertEqual(bot.step_once(), "in_game_play")
        self.assertEqual(ouro.counter, 1)  # (1 + 2) % 2 == 1
        self.assertEqual(bot.step_once(), "waiting_frame")
        self.assertEqual(telem[-1]["discards_left"], 1)  # 0 + 1 from Ouroboros!

        # 3. Genuine round advance to Round 12 resets Ouroboros counter to 0
        self.assertEqual(bot.step_once(), "banner_continue")
        self.assertEqual(bot.current_round, 12)
        self.assertEqual(ouro.counter, 0)

    def test_post_capture_focus_loss_or_stop_discards_frame_with_zero_clicks(self) -> None:
        """Losing focus or setting stop_event during frame capture discards the frame with 0 clicks."""
        import threading

        victory_ocr = [
            {"text": "竞秘成功", "words": []},
            {"text": "胜利奖励", "words": []},
            {"text": "点击空白处继续", "words": []},
        ]

        # Case 1: Focus lost mid-capture
        sink1 = FakeInputSink(focused=True)

        class _DropFocusSource:
            def capture(self, lang: str) -> FrameObservation:
                sink1.focused = False
                return FrameObservation(frame_rgb=None, ocr_lines=victory_ocr)

            def close(self) -> None:
                pass

        bot1 = ScarletGambitAssistant(
            RunnerConfig(save_unknown_cards=False),
            _DropFocusSource(),
            sink1,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot1.step_once(), "paused_unfocused")
        self.assertEqual([a for a in sink1.actions if a.kind == "click"], [])

        # Case 2: stop_event set mid-capture
        sink2 = FakeInputSink(focused=True)
        stop_ev = threading.Event()

        class _SetStopSource:
            def capture(self, lang: str) -> FrameObservation:
                stop_ev.set()
                return FrameObservation(frame_rgb=None, ocr_lines=victory_ocr)

            def close(self) -> None:
                pass

        bot2 = ScarletGambitAssistant(
            RunnerConfig(save_unknown_cards=False),
            _SetStopSource(),
            sink2,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            stop_event=stop_ev,
            logger=lambda _: None,
        )
        self.assertEqual(bot2.step_once(), "paused_unfocused")
        self.assertEqual([a for a in sink2.actions if a.kind == "click"], [])

    def test_pending_claim_tolerates_plus1_regen_single_button_and_blocks_unchanged_reclick(self) -> None:
        """Pending claim blocks unchanged re-click (cap 6), tolerates +1 FT regen, confirms single-button clear_first_reward, rejects unchanged level_select FT, and never blind-clicks missing Claim."""
        reward_ocr = [
            {"text": "279/300+", "words": []},
            {"text": "6/6", "words": []},
            {"text": "有竞秘奖励需要耗费空闲行程领取", "words": []},
            {"text": "消耗：30", "words": []},
            {"text": "领取奖励", "words": [{"text": "领取奖励", "x": 1220, "y": 958, "w": 120, "h": 28}]},
            {"text": "跳过", "words": [{"text": "跳过", "x": 670, "y": 975, "w": 70, "h": 28}]},
        ]

        # 1. Unchanged frame x6 after Claim click -> waiting x5 then stopped_unconfirmed, ONLY 1 click total
        telem1: list[dict] = []
        sink1 = FakeInputSink()
        bot1 = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="count", claim_rewards_limit=1, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=reward_ocr)] * 7),
            sink1,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem1.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot1.step_once(), "clear_rewards_claim")
        for _ in range(5):
            self.assertEqual(bot1.step_once(), "waiting_claim_confirmation")
        self.assertEqual(bot1.step_once(), "stopped_unconfirmed")
        self.assertEqual(len([a for a in sink1.actions if a.kind == "click"]), 1)
        self.assertEqual(telem1[-1]["rewards_claimed"], 0)

        # 2. +1 natural FT regen (279 - 30 = 249 -> displays 250/300) confirms cleanly
        level_sel_250 = [
            {"text": "250/300+", "words": []},
            {"text": "关 卡 选 择", "words": []},
            {"text": "难 度 II", "words": []},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        telem2: list[dict] = []
        sink2 = FakeInputSink()
        bot2 = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="count", claim_rewards_limit=1, auto_progress=False, auto_continue=False, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=reward_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=level_sel_250),
            ]),
            sink2,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem2.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot2.step_once(), "clear_rewards_claim")
        self.assertEqual(bot2.step_once(), "stopped_rewards_done")
        self.assertEqual(telem2[-1]["rewards_claimed"], 1)
        self.assertEqual(telem2[-1]["free_time"], 250)

        # 3. Single-button clear_first_reward (Exit only, no Rechallenge) confirms cleanly
        single_btn_first = [
            {"text": "249/300+", "words": []},
            {"text": "竞秘成功", "words": []},
            {"text": "获得道具", "words": []},
            {"text": "退出", "words": [{"text": "退出", "x": 930, "y": 975, "w": 70, "h": 28}]},
        ]
        telem3: list[dict] = []
        sink3 = FakeInputSink()
        bot3 = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="count", claim_rewards_limit=1, auto_progress=False, auto_continue=False, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=reward_ocr),
                FrameObservation(frame_rgb=None, ocr_lines=single_btn_first),
            ]),
            sink3,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem3.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot3.step_once(), "clear_rewards_claim")
        self.assertEqual(bot3.step_once(), "stopped_rewards_done")
        self.assertEqual(telem3[-1]["rewards_claimed"], 1)

        # 4. Unchanged FT (279/300) on level_select rejects confirmation -> stopped_unconfirmed after 6 ticks
        level_sel_unchanged = [
            {"text": "279/300+", "words": []},
            {"text": "关 卡 选 择", "words": []},
            {"text": "难 度 II", "words": []},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        telem4: list[dict] = []
        sink4 = FakeInputSink()
        bot4 = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="count", claim_rewards_limit=1, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=reward_ocr)] + [FrameObservation(frame_rgb=None, ocr_lines=level_sel_unchanged)] * 6),
            sink4,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem4.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot4.step_once(), "clear_rewards_claim")
        for _ in range(5):
            self.assertEqual(bot4.step_once(), "waiting_claim_confirmation")
        self.assertEqual(bot4.step_once(), "stopped_unconfirmed")
        self.assertEqual(telem4[-1]["rewards_claimed"], 0)

        # 5. Missing Claim button on clear_rewards -> stopped_unconfirmed with 0 blind clicks
        missing_claim_ocr = [
            {"text": "279/300+", "words": []},
            {"text": "6/6", "words": []},
            {"text": "有竞秘奖励需要耗费空闲行程领取", "words": []},
            {"text": "消耗：30", "words": []},
            {"text": "跳过", "words": [{"text": "跳过", "x": 670, "y": 975, "w": 70, "h": 28}]},
        ]
        sink5 = FakeInputSink()
        bot5 = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="count", claim_rewards_limit=1, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=missing_claim_ocr)]),
            sink5,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot5.step_once(), "stopped_unconfirmed")
        self.assertEqual([a for a in sink5.actions if a.kind == "click"], [])

        # 6. Defeat 3-button with mispositioned Claim button (outside x in [1130, 1470]) stops unconfirmed with 0 clicks
        misplaced_defeat_claim = [
            {"text": "竞 秘 失 败", "words": []},
            {"text": "279/300+", "words": []},
            {"text": "6/6", "words": []},
            {"text": "消耗：30", "words": []},
            {"text": "退 出", "words": [{"text": "退 出", "x": 605, "y": 978, "w": 42, "h": 22}]},
            {"text": "重 新 挑 战", "words": [{"text": "重 新 挑 战", "x": 931, "y": 978, "w": 88, "h": 22}]},
            {"text": "领 取 奖 励", "words": [{"text": "领 取 奖 励", "x": 1550, "y": 978, "w": 87, "h": 22}]},
        ]
        telem6: list[dict] = []
        sink6 = FakeInputSink()
        bot6 = ScarletGambitAssistant(
            RunnerConfig(claim_rewards_mode="count", claim_rewards_limit=1, auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=misplaced_defeat_claim)]),
            sink6,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem6.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot6.step_once(), "stopped_unconfirmed")
        self.assertEqual(telem6[-1]["screen_state"], "stopped_unconfirmed")
        self.assertEqual([a for a in sink6.actions if a.kind == "click"], [])

    def test_retry_pending_blocks_double_click_accepts_dropped_round_banner_and_preserves_single_run_flag(self) -> None:
        """_retry_pending blocks repeated defeat clicks (cap 12), accepts round_banner with dropped round_num preserving _session_run_entered, and dedups clear_first_reward rechallenge."""
        defeat_2btn = [
            {"text": "竞 秘 失 败", "words": []},
            {"text": "获 得 道 具", "words": []},
            {"text": "退 出", "words": [{"text": "退 出", "x": 700, "y": 978, "w": 45, "h": 22}]},
            {"text": "重 新 挑 战", "words": [{"text": "重 新 挑 战", "x": 1200, "y": 978, "w": 88, "h": 22}]},
        ]

        # 1. Repeated defeat frames blocked with 0 extra clicks; cap 12 -> stopped_unconfirmed
        sink1 = FakeInputSink()
        bot1 = ScarletGambitAssistant(
            RunnerConfig(auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=defeat_2btn)] * 13),
            sink1,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot1.step_once(), "failure_retry")
        for _ in range(11):
            self.assertEqual(bot1.step_once(), "waiting_retry")
        self.assertEqual(bot1.step_once(), "stopped_unconfirmed")
        self.assertEqual(len([a for a in sink1.actions if a.kind == "click"]), 1)

        # 2. Dropped round_num on round_banner accepted cleanly without hang while preserving single-run completion behavior
        dropped_banner = [
            {"text": "回合开始", "words": []},
            {"text": "点击空白处继续", "words": []},
        ]
        level_sel_after = [
            {"text": "关 卡 选 择", "words": []},
            {"text": "难 度 II", "words": []},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        sink2 = FakeInputSink()
        bot2 = ScarletGambitAssistant(
            RunnerConfig(auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=defeat_2btn),
                FrameObservation(frame_rgb=None, ocr_lines=dropped_banner),
                FrameObservation(frame_rgb=None, ocr_lines=level_sel_after),
            ]),
            sink2,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot2.step_once(), "failure_retry")
        self.assertEqual(bot2.step_once(), "banner_continue")
        # Turn off auto_continue -> returning to level_select MUST emit stopped_single_run_done (proves run entry persisted!)
        bot2.cfg.auto_continue = False
        self.assertEqual(bot2.step_once(), "stopped_single_run_done")

        # 3. 2-button clear_first_reward rechallenge deduped by _retry_pending
        clear_2btn = [
            {"text": "竞秘成功", "words": []},
            {"text": "获得道具", "words": []},
            {"text": "退出", "words": [{"text": "退出", "x": 700, "y": 978, "w": 55, "h": 24}]},
            {"text": "重新挑战", "words": [{"text": "重新挑战", "x": 1200, "y": 978, "w": 90, "h": 24}]},
        ]
        sink3 = FakeInputSink()
        bot3 = ScarletGambitAssistant(
            RunnerConfig(auto_continue=True, auto_progress=False, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=clear_2btn)] * 2),
            sink3,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot3.step_once(), "rechallenge_next_run")
        self.assertEqual(bot3.step_once(), "waiting_retry")
        self.assertEqual(len([a for a in sink3.actions if a.kind == "click"]), 1)

    def test_separate_claim_and_defeat_layout_counters_never_bleed(self) -> None:
        """4 claim-wait ticks followed by confirmation still grant the full 3-tick waiting_retry_layout budget with 0 blind BTN_RETRY clicks."""
        reward_ocr = [
            {"text": "279/300+", "words": []},
            {"text": "6/6", "words": []},
            {"text": "有竞秘奖励需要耗费空闲行程领取", "words": []},
            {"text": "消耗：30", "words": []},
            {"text": "领取奖励", "words": [{"text": "领取奖励", "x": 1220, "y": 958, "w": 120, "h": 28}]},
            {"text": "跳过", "words": [{"text": "跳过", "x": 670, "y": 975, "w": 70, "h": 28}]},
        ]
        single_btn_first = [
            {"text": "249/300+", "words": []},
            {"text": "竞秘成功", "words": []},
            {"text": "获得道具", "words": []},
            {"text": "退出", "words": [{"text": "退出", "x": 930, "y": 975, "w": 70, "h": 28}]},
        ]
        missing_btn_defeat = [
            {"text": "竞秘失败", "words": []},
        ]
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(
                claim_rewards_mode="count",
                claim_rewards_limit=2,
                auto_continue=True,
                auto_progress=False,
                save_unknown_cards=False,
            ),
            ScriptedFrameSource(
                [FrameObservation(frame_rgb=None, ocr_lines=reward_ocr)] * 5
                + [FrameObservation(frame_rgb=None, ocr_lines=single_btn_first)]
                + [FrameObservation(frame_rgb=None, ocr_lines=missing_btn_defeat)] * 3
            ),
            sink,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot.step_once(), "clear_rewards_claim")
        for _ in range(4):
            self.assertEqual(bot.step_once(), "waiting_claim_confirmation")
        self.assertEqual(bot.step_once(), "first_clear_exit")
        clicks_before_defeat = len([a for a in sink.actions if a.kind == "click"])
        # Full 3-tick budget before stopped_unconfirmed, with 0 blind BTN_RETRY clicks
        self.assertEqual(bot.step_once(), "waiting_retry_layout")
        self.assertEqual(bot.step_once(), "waiting_retry_layout")
        self.assertEqual(bot.step_once(), "stopped_unconfirmed")
        self.assertEqual(len([a for a in sink.actions if a.kind == "click"]), clicks_before_defeat)

    def test_level_select_detail_x960_reverify_and_auto_progress_false_visual_lounge_fallbacks(self) -> None:
        """Left nav row x<960 cannot confirm wrong right detail; 2 failed switches stop unconfirmed; auto_progress=False falls back to lounge OCR & visual highlight when Roman numerals drop."""
        import numpy as np
        from scarlet_gambit.vision.coordinates import RED_ROSE_DIFFICULTY_ROWS

        # 1. Left nav x=150 says '难度 I', right detail x=1500 says '难度 VIII' -> cannot confirm I; 2 switches -> stopped_unconfirmed
        mismatched_detail = [
            {"text": "关 卡 选 择", "words": []},
            {"text": "难 度 I", "words": [{"text": "难度I", "x": 150, "y": 212, "w": 80, "h": 24}]},
            {"text": "难 度 VIII", "words": [{"text": "难度VIII", "x": 1500, "y": 140, "w": 110, "h": 28}]},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        sink1 = FakeInputSink()
        bot1 = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="I", auto_progress=False, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=mismatched_detail)] * 3),
            sink1,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot1.step_once(), "select_stage")
        self.assertEqual(bot1.step_once(), "select_stage")
        self.assertEqual(bot1.step_once(), "stopped_unconfirmed")
        self.assertEqual([a.reason for a in sink1.actions if a.kind == "click"], ["select_difficulty_I", "select_difficulty_I"])

        # 2. auto_progress=False with dropped Roman numerals falls back to detect_lounge_tier_from_ocr
        lounge_only_ocr = [
            {"text": "关 卡 选 择", "words": []},
            {"text": "丝 绒 耳 室", "words": []},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        sink2 = FakeInputSink()
        bot2 = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="VI", auto_progress=False, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=lounge_only_ocr)]),
            sink2,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot2.step_once(), "level_start")
        self.assertEqual([a.reason for a in sink2.actions if a.kind == "click"], ["start_stage"])

        # 3. auto_progress=False with dropped Roman numerals & dropped lounge falls back to inspect_level_select_stages visual highlight
        # Also include a malformed OCR word lacking "x" to ensure _detail_difficulties never raises ValueError
        visual_rgb = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        _, ry_ii = RED_ROSE_DIFFICULTY_ROWS["II"]
        # Glow top/bottom border strip around row II so border_v >= 78.0 -> selected=True
        visual_rgb[ry_ii - 41 : ry_ii - 33, 75:245] = (140, 140, 140)
        visual_rgb[ry_ii + 33 : ry_ii + 41, 75:245] = (140, 140, 140)
        no_diff_no_lounge_ocr = [
            {"text": "关 卡 选 择", "words": [{"text": "关卡选择"}]},
            {"text": "开 始 竞 秘", "words": [{"text": "开 始 竞 秘", "x": 1624, "y": 978, "w": 87, "h": 22}]},
        ]
        sink3 = FakeInputSink()
        bot3 = ScarletGambitAssistant(
            RunnerConfig(opponent_id="red_rose", difficulty="II", auto_progress=False, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=visual_rgb, ocr_lines=no_diff_no_lounge_ocr)]),
            sink3,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot3.step_once(), "level_start")
        self.assertEqual([a.reason for a in sink3.actions if a.kind == "click"], ["start_stage"])

        # 4. auto_progress=True all-cleared stamina mode normalizes legacy tier difficulty ('VI' -> 'I' on Alf) for selected_visually
        from scarlet_gambit.vision.coordinates import HIGH_OPPONENT_DIFFICULTY_ROWS

        alf_all_cleared_rgb = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        for roman, (_, ry) in HIGH_OPPONENT_DIFFICULTY_ROWS.items():
            # Bright green checkmark in badge x in [75..135], y in [ry-24..ry+24] -> cleared
            alf_all_cleared_rgb[ry - 12 : ry + 12, 85:115] = (40, 220, 40)
            if roman == "I":
                alf_all_cleared_rgb[ry - 41 : ry - 33, 75:245] = (140, 140, 140)
                alf_all_cleared_rgb[ry + 33 : ry + 41, 75:245] = (140, 140, 140)
        sink4 = FakeInputSink()
        bot4 = ScarletGambitAssistant(
            RunnerConfig(
                opponent_id="alf",
                difficulty="VI",
                auto_progress=True,
                claim_rewards_mode="count",
                claim_rewards_limit=1,
                save_unknown_cards=False,
            ),
            ScriptedFrameSource([FrameObservation(frame_rgb=alf_all_cleared_rgb, ocr_lines=no_diff_no_lounge_ocr)]),
            sink4,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot4.step_once(), "level_start")

    def test_opponent_select_classifies_dropped_teng_secret_trade_and_challenge_progress(self) -> None:
        """Robust opponent_select handles dropped '藤' ('红 漫 游'), '秘 密 交 易', headerless Challenge+Cleared progress, negative guards, and ui.use parity."""
        # 1. Exact live 02 Alf lines where WinRT dropped '藤'
        alf_live_lines = ["红 漫 游 17", "秘 密 交 易", "挑 战", "已 通 关 1 / 3", "125/300"]
        self.assertEqual(classify_screen_state(alf_live_lines, self.locale_list), "opponent_select")

        # 2. Standalone & headerless positive cases (ZH + EN, including Red Rose w/ Insider Info / 秘密线索)
        for label, lines in (
            ("dropped_teng_only", ["红 漫 游 17"]),
            ("secret_trade_only", ["秘 密 交 易"]),
            ("headerless_zh_challenge_progress", ["挑 战", "已 通 关 1 / 3"]),
            ("headerless_en_challenge_progress", ["Challenge", "Cleared 1/3"]),
            ("en_title_challenge", ["Scarlet Gambit", "Challenge"]),
            ("en_red_rose_challenge_not_victory", ["Scarlet Gambit", "Red Rose", "Extra 10 Insider Info", "Challenge"]),
            ("zh_red_rose_challenge_not_victory", ["红藤秘弈", "红蔷薇", "开局时，额外获得10则秘密线索", "挑战"]),
        ):
            with self.subTest(positive=label):
                self.assertEqual(classify_screen_state(lines, self.locale_list), "opponent_select")

        # 3. Negative guards: in_game, level_select, and Rechallenge/Challenge+Exit must NOT classify as opponent_select
        self.assertEqual(
            classify_screen_state(["红 漫 游 17", "出牌（4）", "弃牌（3）"], self.locale_list),
            "in_game",
        )
        self.assertEqual(
            classify_screen_state(["红 漫 游 17", "开 始 竞 秘"], self.locale_list),
            "level_select",
        )
        self.assertNotEqual(
            classify_screen_state(["重新挑战", "退出"], self.locale_list),
            "opponent_select",
        )
        self.assertNotEqual(
            classify_screen_state(["Challenge Again", "Exit"], self.locale_list),
            "opponent_select",
        )
        self.assertNotEqual(
            classify_screen_state(["Challenge", "Exit"], self.locale_list),
            "opponent_select",
        )

        # 4. Locale UI 'use' key parity for Wax Seal activation
        self.assertEqual(self.locales["zh_CN"].ui.get("use"), ["使用"])
        self.assertEqual(self.locales["en_US"].ui.get("use"), ["Use"])

    def test_wax_seal_slot_center_one_and_two_owned_and_bounds(self) -> None:
        """Wax Seal right-tray coordinates resolve exact centers for 1/2 and 2/2 owned and reject out-of-bounds inputs."""
        from scarlet_gambit.vision.coordinates import (
            WAX_SEAL_SLOTS_BY_COUNT,
            WAX_SEAL_USE_DY,
            get_wax_seal_slot_center,
        )

        self.assertEqual(WAX_SEAL_SLOTS_BY_COUNT, {1: [(1609, 372)], 2: [(1570, 372), (1647, 372)]})
        self.assertEqual(WAX_SEAL_USE_DY, 122)
        self.assertEqual(get_wax_seal_slot_center(0, 1), (1609, 372))
        self.assertEqual(get_wax_seal_slot_center(0, 2), (1570, 372))
        self.assertEqual(get_wax_seal_slot_center(1, 2), (1647, 372))
        for bad_idx, bad_total in ((-1, 1), (1, 1), (0, 0), (-1, 2), (2, 2), (0, 3), (0, -1)):
            with self.subTest(slot_idx=bad_idx, total_owned=bad_total):
                self.assertIsNone(get_wax_seal_slot_center(bad_idx, bad_total))

    def test_live_shop_buys_opens_uses_data_leak_single_and_second_slot_without_queue_pollution(self) -> None:
        """Live shop buys Data Leak, opens 1/2 (1609,372) or 2/2 (1647,372), clicks Use (y>=465) without polluting unknown/anomaly queues, scales inf_wax_collector, and proceeds."""
        from scarlet_gambit.engine.models import OwnedInformant
        from scarlet_gambit.feedback.collector import AnomalyCollector

        def _line(text: str, cx: int, cy: int, w: int = 80, h: int = 24) -> dict:
            return {
                "text": text,
                "words": [{"text": text, "x": cx - w // 2, "y": cy - h // 2, "w": w, "h": h}],
            }

        # --- Sub-case A: ZH 0/2 -> 1/2 + inf_wax_collector + overlapping tooltip + garbled slot OCR ---
        pending_dir = TMP_TEST_DIR / "dl_pending"
        feedback_dir = TMP_TEST_DIR / "dl_feedback"
        collector = AnomalyCollector(queue_dir=feedback_dir, enabled=True)

        zh_slot0_asceticism = [
            _line("苦修", 660, 308, w=80, h=26),
            _line("至高", 870, 308, w=60, h=22),
            _line("愉悦：×1.5可信度", 700, 390, w=180, h=24),
            _line("13 购买", 860, 472, w=100, h=26),
        ]
        zh_base_header = [
            _line("桌边服务", 520, 230, w=120, h=30),
            _line("知情者 1/5", 340, 220, w=110, h=24),
            _line("暂无道具", 1220, 390, w=100, h=24),
            _line("暂无道具", 680, 610, w=100, h=24),
            _line("下一回合", 1204, 968, w=120, h=28),
        ]
        zh_tick1 = (
            zh_base_header
            + zh_slot0_asceticism
            + [
                _line("16", 385, 55, w=36, h=24),
                _line("火漆印章 0/2", 1609, 436, w=120, h=24),
                _line("溢流", 1200, 530, w=70, h=26),
                _line("秘密线索数量加倍，最高20", 1260, 590, w=220, h=24),
                _line("4 购买", 1410, 694, w=90, h=26),
            ]
        )
        zh_tick2 = (
            zh_base_header
            + zh_slot0_asceticism
            + [
                _line("12", 385, 55, w=36, h=24),
                _line("火漆印章 1/2", 1609, 436, w=120, h=24),
                _line("暂无道具", 1220, 610, w=100, h=24),
            ]
        )
        # Tick 3: popup open with sell pill at (1609,439) occluding '火漆印章 1/2' (hud.seals_owned is None!),
        # Use at (1609,494), tooltip overlapping slots 1 & 3 + garbled slot OCR
        zh_tick3_popup = [
            _line("桌边服务", 520, 230, w=120, h=30),
            _line("知情者 1/5", 340, 220, w=110, h=24),
            _line("12", 385, 55, w=36, h=24),
            _line("乱码卡片甲", 1180, 310, w=100, h=24),
            _line("5 购买", 1410, 472, w=80, h=24),
            _line("乱码卡片乙", 1180, 530, w=100, h=24),
            _line("7 购买", 1410, 694, w=80, h=24),
            # Wax Seal tooltip strictly in right-side tooltip region (x0 >= 1200, 1220 <= cx <= 1565, 420 <= cy <= 570)
            _line("溢流", 1320, 448, w=70, h=26),
            _line("秘密线索数量加倍，最高20", 1390, 500, w=240, h=24),
            # Sell pill above y=465 (occluding real y=436 seal label) and Use pill at (1609, 494)
            _line("2 | 出售", 1609, 439, w=88, h=24),
            _line("使用", 1609, 494, w=60, h=24),
            _line("下一回合", 1204, 968, w=120, h=28),
        ]
        zh_tick4 = (
            zh_base_header
            + zh_slot0_asceticism
            + [
                _line("24", 385, 55, w=36, h=24),
                _line("火漆印章 0/2", 1609, 436, w=120, h=24),
                _line("暂无道具", 1220, 610, w=100, h=24),
            ]
        )

        telem_a: list[dict] = []
        sink_a = FakeInputSink()
        bot_a = ScarletGambitAssistant(
            RunnerConfig(
                locale="zh_CN",
                opponent_id="red_rose",
                difficulty="II",
                auto_shop=True,
                save_unknown_cards=True,
                pending_dir=pending_dir,
            ),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=zh_tick1),
                FrameObservation(frame_rgb=None, ocr_lines=zh_tick2),
                FrameObservation(frame_rgb=None, ocr_lines=zh_tick3_popup),
                FrameObservation(frame_rgb=None, ocr_lines=zh_tick4),
            ]),
            sink_a,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem_a.append,
            anomaly_collector=collector,
            logger=lambda _: None,
        )
        bot_a.informants = [OwnedInformant(card_id="inf_wax_collector", buy_price=6)]

        # Tick 1: buys Slot 3 Data Leak without premature doubling or seals_used bump
        self.assertEqual(bot_a.step_once(), "shop_buy")
        clicks_a = [a for a in sink_a.actions if a.kind == "click"]
        self.assertEqual(len(clicks_a), 1)
        self.assertIn("buy_slot_3_seal_data_leak", clicks_a[0].reason)
        self.assertEqual(bot_a.seals_used, 0)
        self.assertAlmostEqual(bot_a.informants[0].scaled_mul_mult, 1.0)
        self.assertEqual(bot_a.clue_ledger.current, 12)

        # Tick 2: confirms buy and immediately opens 1/2 seal center (1609, 372)
        self.assertEqual(bot_a.step_once(), "shop_open_data_leak")
        clicks_a = [a for a in sink_a.actions if a.kind == "click"]
        self.assertEqual(len(clicks_a), 2)
        self.assertEqual(clicks_a[1].coords, (1609, 372))
        self.assertEqual(bot_a.seals_used, 0)

        # Tick 3: clicks Use at (1609, 494) (y >= 465), ZERO unknown queue & ZERO anomaly pollution
        self.assertEqual(bot_a.step_once(), "shop_use_data_leak")
        clicks_a = [a for a in sink_a.actions if a.kind == "click"]
        self.assertEqual(len(clicks_a), 3)
        self.assertEqual(clicks_a[2].coords, (1609, 494))
        self.assertGreaterEqual(clicks_a[2].coords[1], 465)
        self.assertEqual(bot_a.deduper.entries, [])
        self.assertEqual(collector.count(), 0)
        self.assertEqual(bot_a.seals_used, 0)

        # Tick 4: confirms activation (seals_used==1, inf_wax_collector==1.1, clues==24) & falls through to buy Slot 0
        self.assertEqual(bot_a.step_once(), "shop_buy")
        self.assertEqual(bot_a.seals_used, 1)
        self.assertAlmostEqual(bot_a.informants[0].scaled_mul_mult, 1.1)
        self.assertEqual(telem_a[-1]["clues"], 24)
        clicks_a = [a for a in sink_a.actions if a.kind == "click"]
        self.assertEqual(len(clicks_a), 4)
        self.assertIn("buy_slot_0_inf_asceticism", clicks_a[3].reason)
        self.assertEqual(bot_a.clue_ledger.current, 11)  # 24 - 13 after immediate fall-through buy

        # --- Sub-case B: EN 1/2 -> 2/2 (right slot 1647,372 + "Use" + "Data Leak") + 1-frame HUD lag & seals_dropped credit ---
        en_slot0 = [
            _line("Asceticism", 680, 308, w=120, h=26),
            _line("Supreme", 870, 308, w=90, h=22),
            _line("Delight: x1.5 Integrity", 700, 390, w=190, h=24),
            _line("13 Purchase", 860, 472, w=110, h=26),
        ]
        en_base = [
            _line("Table Service", 520, 230, w=140, h=30),
            _line("Informants 0/5", 340, 220, w=130, h=24),
            _line("Sold Out", 1220, 390, w=90, h=24),
            _line("Sold Out", 680, 610, w=90, h=24),
            _line("Next Round", 1204, 968, w=120, h=28),
        ]
        en_tick1 = (
            en_base
            + en_slot0
            + [
                _line("16", 385, 55, w=36, h=24),
                _line("Wax Seals 1/2", 1609, 436, w=130, h=24),
                _line("Data Leak", 1220, 530, w=110, h=26),
                _line("Double Insider Info (max +20)", 1260, 590, w=220, h=24),
                _line("4 Purchase", 1410, 694, w=110, h=26),
            ]
        )
        # Simulate 1-frame HUD lag on Tick 2 (clues still read 16 while Wax Seals already 2/2 at real y=436)
        en_tick2 = (
            en_base
            + en_slot0
            + [
                _line("16", 385, 55, w=36, h=24),
                _line("Wax Seals 2/2", 1609, 436, w=130, h=24),
                _line("Sold Out", 1220, 610, w=90, h=24),
            ]
        )
        # Tick 3: clues tighten to 12; right-slot popup opens occluding 'Wax Seals 2/2' behind '2 | Sell' (hud.seals_owned is None)
        en_tick3 = [
            _line("Table Service", 520, 230, w=140, h=30),
            _line("Informants 0/5", 340, 220, w=130, h=24),
            _line("12", 385, 55, w=36, h=24),
            _line("Data Leak", 1360, 448, w=110, h=26),
            _line("2 | Sell", 1647, 439, w=88, h=24),
            _line("Use", 1647, 494, w=50, h=24),
            _line("Next Round", 1204, 968, w=120, h=28),
        ]
        # Tick 4: Wax Seals drops 2/2 -> 1/2 BEFORE clues visually jump (HUD still reads 12) -> seals_dropped credits +12 -> 24 & buys Slot 0!
        en_tick4 = (
            en_base
            + en_slot0
            + [
                _line("12", 385, 55, w=36, h=24),
                _line("Wax Seals 1/2", 1609, 436, w=130, h=24),
                _line("Sold Out", 1220, 610, w=90, h=24),
            ]
        )

        telem_b: list[dict] = []
        sink_b = FakeInputSink()
        bot_b = ScarletGambitAssistant(
            RunnerConfig(locale="en_US", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=en_tick1),
                FrameObservation(frame_rgb=None, ocr_lines=en_tick2),
                FrameObservation(frame_rgb=None, ocr_lines=en_tick3),
                FrameObservation(frame_rgb=None, ocr_lines=en_tick4),
            ]),
            sink_b,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem_b.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot_b.step_once(), "shop_buy")
        self.assertEqual(bot_b.step_once(), "shop_open_data_leak")
        self.assertEqual(bot_b.step_once(), "shop_use_data_leak")
        self.assertEqual(bot_b.step_once(), "shop_buy")
        clicks_b = [a for a in sink_b.actions if a.kind == "click"]
        self.assertEqual(clicks_b[1].coords, (1647, 372))
        self.assertEqual(clicks_b[2].coords, (1647, 494))
        self.assertIn("buy_slot_0_inf_asceticism", clicks_b[3].reason)
        self.assertEqual(bot_b.seals_used, 1)
        self.assertEqual(telem_b[-1]["clues"], 24)

    def test_live_data_leak_guards_wrong_seal_abort_full_tray_block_timeout_and_dry_run(self) -> None:
        """Guards: wrong-seal tooltip abort, full 2/2 tray block, sell-pill immunity, exact-token Use matching, 4-tick anti-stall cap, leave-shop/reset cleanup, and dry_run."""
        from scarlet_gambit.vision.coordinates import NEUTRAL_CURSOR_POS

        def _line(text: str, cx: int, cy: int, w: int = 80, h: int = 24) -> dict:
            return {
                "text": text,
                "words": [{"text": text, "x": cx - w // 2, "y": cy - h // 2, "w": w, "h": h}],
            }

        def _shop_frame(
            *,
            clues: int | None,
            seals_text: str | None,
            include_data_leak: bool = False,
            extra_lines: list[dict] | None = None,
        ) -> list[dict]:
            lines = [
                _line("桌边服务", 520, 230, w=120, h=30),
                _line("知情者 0/5", 340, 220, w=110, h=24),
                _line("暂无道具", 680, 390, w=100, h=24),
                _line("暂无道具", 1220, 390, w=100, h=24),
                _line("暂无道具", 680, 610, w=100, h=24),
                _line("下一回合", 1204, 968, w=120, h=28),
            ]
            if clues is not None:
                lines.append(_line(str(clues), 385, 55, w=36, h=24))
            if seals_text:
                lines.append(_line(seals_text, 1609, 436, w=120, h=24))
            if include_data_leak:
                lines.extend([
                    _line("溢流", 1200, 530, w=70, h=26),
                    _line("秘密线索数量加倍，最高20", 1260, 590, w=220, h=24),
                    _line("4 购买", 1410, 694, w=90, h=26),
                ])
            else:
                lines.append(_line("暂无道具", 1220, 610, w=100, h=24))
            if extra_lines:
                lines.extend(extra_lines)
            return lines

        # 1. Wrong-seal tooltip (衰变 at x0>=1200, 1220<=cx<=1565, 420<=cy<=570) + 使用 at (1647, 494)
        #    -> aborts mismatch, clicks NEUTRAL_CURSOR_POS (960, 620), NEVER clicks Use/Sell, resumes normal shop next tick
        sink_mismatch = FakeInputSink()
        bot_mismatch = ScarletGambitAssistant(
            RunnerConfig(locale="zh_CN", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=16, seals_text="火漆印章 1/2", include_data_leak=True)),
                FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=12, seals_text="火漆印章 2/2")),
                FrameObservation(
                    frame_rgb=None,
                    ocr_lines=_shop_frame(
                        clues=12,
                        seals_text=None,  # Real UI: '2 | 出售' at y=439 occludes '火漆印章 2/2' at y=436
                        extra_lines=[
                            _line("衰变", 1320, 455, w=70, h=26),
                            _line("2 | 出售", 1647, 439, w=88, h=24),
                            _line("使用", 1647, 494, w=60, h=24),
                        ],
                    ),
                ),
                FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=12, seals_text="火漆印章 2/2")),
            ]),
            sink_mismatch,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_mismatch.step_once(), "shop_buy")
        self.assertEqual(bot_mismatch.step_once(), "shop_open_data_leak")
        self.assertEqual(bot_mismatch.step_once(), "shop_data_leak_abort_mismatch")
        mismatch_clicks = [a.coords for a in sink_mismatch.actions if a.kind == "click"]
        self.assertEqual(mismatch_clicks[-1], NEUTRAL_CURSOR_POS)
        self.assertNotIn((1647, 494), mismatch_clicks)
        self.assertNotIn((1647, 439), mismatch_clicks)
        self.assertEqual(bot_mismatch.seals_used, 0)
        self.assertEqual(bot_mismatch.step_once(), "shop_next_round")

        # 2. Full tray (火漆印章 2/2) blocks buying 溢流 -> shop_next_round
        sink_full = FakeInputSink()
        bot_full = ScarletGambitAssistant(
            RunnerConfig(locale="zh_CN", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=16, seals_text="火漆印章 2/2", include_data_leak=True)),
            ]),
            sink_full,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_full.step_once(), "shop_next_round")
        self.assertFalse(any("seal_data_leak" in a.reason for a in sink_full.actions if a.kind == "click"))

        # 3. Sell-pill immunity (ONLY '2 | 出售' at (1609,439)) & Exact-token Use ('house'/'used' at (1609,494) rejected)
        sink_tok = FakeInputSink()
        bot_tok = ScarletGambitAssistant(
            RunnerConfig(locale="en_US", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=16, seals_text="火漆印章 0/2", include_data_leak=True)),
                FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=12, seals_text="火漆印章 1/2")),
                FrameObservation(
                    frame_rgb=None,
                    ocr_lines=_shop_frame(
                        clues=12,
                        seals_text="火漆印章 1/2",
                        extra_lines=[_line("2 | 出售", 1609, 439, w=88, h=24)],
                    ),
                ),
                FrameObservation(
                    frame_rgb=None,
                    ocr_lines=_shop_frame(
                        clues=12,
                        seals_text="火漆印章 1/2",
                        extra_lines=[_line("house", 1609, 494, w=80, h=24)],
                    ),
                ),
                FrameObservation(
                    frame_rgb=None,
                    ocr_lines=_shop_frame(
                        clues=12,
                        seals_text="火漆印章 1/2",
                        extra_lines=[_line("used", 1609, 494, w=70, h=24)],
                    ),
                ),
            ]),
            sink_tok,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_tok.step_once(), "shop_buy")
        self.assertEqual(bot_tok.step_once(), "shop_open_data_leak")
        self.assertEqual(bot_tok.step_once(), "shop_open_data_leak")
        self.assertEqual(bot_tok.step_once(), "shop_open_data_leak")
        self.assertEqual(bot_tok.step_once(), "shop_open_data_leak")
        tok_clicks = [a.coords for a in sink_tok.actions if a.kind == "click"]
        self.assertNotIn((1609, 439), tok_clicks)
        self.assertNotIn((1609, 494), tok_clicks)

        # 4. 4-tick anti-stall cap (4 stuck clicks without burning _shop_no_change_retries,
        #    5th tick clicks NEUTRAL_CURSOR_POS & returns shop_data_leak_timeout, 6th tick executes shop_next_round)
        stuck_frame = _shop_frame(clues=12, seals_text="火漆印章 1/2")
        telem_cap: list[dict] = []
        sink_cap = FakeInputSink()
        bot_cap = ScarletGambitAssistant(
            RunnerConfig(locale="zh_CN", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource(
                [FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=16, seals_text="火漆印章 0/2", include_data_leak=True))]
                + [FrameObservation(frame_rgb=None, ocr_lines=stuck_frame)] * 6
            ),
            sink_cap,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem_cap.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot_cap.step_once(), "shop_buy")
        for _ in range(4):
            self.assertEqual(bot_cap.step_once(), "shop_open_data_leak")
        self.assertEqual(bot_cap.step_once(), "shop_data_leak_timeout")
        cap_clicks = [a.coords for a in sink_cap.actions if a.kind == "click"]
        self.assertEqual(cap_clicks[-1], NEUTRAL_CURSOR_POS)
        self.assertEqual(bot_cap.step_once(), "shop_next_round")
        self.assertEqual(telem_cap[-1]["last_decision"]["action"], "shop_next_round")
        self.assertIn("proceed", telem_cap[-1]["last_decision"]["reason"])
        self.assertEqual(bot_cap.seals_used, 0)

        # 4b. Activation confirmation beats the 4-tick cap on the 5th pending tick
        sink_beat_cap = FakeInputSink()
        bot_beat_cap = ScarletGambitAssistant(
            RunnerConfig(locale="zh_CN", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource(
                [FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=16, seals_text="火漆印章 0/2", include_data_leak=True))]
                + [FrameObservation(frame_rgb=None, ocr_lines=stuck_frame)] * 4
                + [FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=24, seals_text="火漆印章 0/2"))]
            ),
            sink_beat_cap,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_beat_cap.step_once(), "shop_buy")
        for _ in range(4):
            self.assertEqual(bot_beat_cap.step_once(), "shop_open_data_leak")
        # 5th tick confirms activation BEFORE cap and proceeds straight to shop_next_round
        self.assertEqual(bot_beat_cap.step_once(), "shop_next_round")
        self.assertEqual(bot_beat_cap.seals_used, 1)

        # 5. Cleanup on leaving shop (state == "in_game") and reset_run_state()
        in_game_lines = [
            _line("对方：150", 1680, 120, w=120, h=24),
            _line("出牌（4）", 1228, 692, w=90, h=24),
            _line("弃牌（4）", 690, 683, w=90, h=24),
        ]
        sink_leave = FakeInputSink()
        bot_leave = ScarletGambitAssistant(
            RunnerConfig(locale="zh_CN", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=16, seals_text="火漆印章 0/2", include_data_leak=True)),
                FrameObservation(frame_rgb=None, ocr_lines=stuck_frame),
                FrameObservation(frame_rgb=None, ocr_lines=in_game_lines),
                FrameObservation(frame_rgb=None, ocr_lines=stuck_frame),
            ]),
            sink_leave,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_leave.step_once(), "shop_buy")
        self.assertEqual(bot_leave.step_once(), "shop_open_data_leak")
        self.assertEqual(bot_leave.step_once(), "waiting_frame")
        self.assertEqual(bot_leave.step_once(), "shop_next_round")

        sink_reset = FakeInputSink()
        bot_reset = ScarletGambitAssistant(
            RunnerConfig(locale="zh_CN", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=16, seals_text="火漆印章 0/2", include_data_leak=True)),
                FrameObservation(frame_rgb=None, ocr_lines=stuck_frame),
                FrameObservation(frame_rgb=None, ocr_lines=stuck_frame),
            ]),
            sink_reset,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_reset.step_once(), "shop_buy")
        self.assertEqual(bot_reset.step_once(), "shop_open_data_leak")
        bot_reset.reset_run_state()
        self.assertEqual(bot_reset.step_once(), "shop_next_round")

        # 6. dry_run=True: recommends shop_buy on 溢流 with 0 clicks when 0/2; skips when 2/2
        sink_dry = FakeInputSink()
        telem_dry: list[dict] = []
        bot_dry = ScarletGambitAssistant(
            RunnerConfig(locale="zh_CN", opponent_id="red_rose", difficulty="II", auto_shop=True, dry_run=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=16, seals_text="火漆印章 0/2", include_data_leak=True)),
                FrameObservation(frame_rgb=None, ocr_lines=_shop_frame(clues=16, seals_text="火漆印章 2/2", include_data_leak=True)),
            ]),
            sink_dry,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem_dry.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot_dry.step_once(), "shop_buy")
        self.assertIn("Data Leak", telem_dry[-1]["last_decision"]["reason"])
        self.assertEqual(bot_dry.step_once(), "shop_next_round")
        self.assertEqual([a for a in sink_dry.actions if a.kind == "click"], [])

    def test_live_data_leak_hud_lag_auto_shop_toggle_unreadable_clues_and_noisy_tooltip(self) -> None:
        """Guards review regressions: Tick-2 seals HUD lag (0/2 & 1/2), auto_shop=False toggle, transient raw_clues=None, persistent clue-lag over-credit cap, snapshot reset, and noisy tooltip effect fallback."""
        from scarlet_gambit.vision.coordinates import NEUTRAL_CURSOR_POS

        def _line(text: str, cx: int, cy: int, w: int = 80, h: int = 24) -> dict:
            return {
                "text": text,
                "words": [{"text": text, "x": cx - w // 2, "y": cy - h // 2, "w": w, "h": h}],
            }

        def _shop(
            *,
            clues: int | None,
            seals_text: str | None,
            include_data_leak: bool = False,
            extra_lines: list[dict] | None = None,
        ) -> list[dict]:
            lines = [
                _line("桌边服务", 520, 230, w=120, h=30),
                _line("知情者 0/5", 340, 220, w=110, h=24),
                _line("暂无道具", 680, 390, w=100, h=24),
                _line("暂无道具", 1220, 390, w=100, h=24),
                _line("暂无道具", 680, 610, w=100, h=24),
                _line("下一回合", 1204, 968, w=120, h=28),
            ]
            if clues is not None:
                lines.append(_line(str(clues), 385, 55, w=36, h=24))
            if seals_text:
                lines.append(_line(seals_text, 1609, 436, w=120, h=24))
            if include_data_leak:
                lines.extend([
                    _line("溢流", 1200, 530, w=70, h=26),
                    _line("秘密线索数量加倍，最高20", 1260, 590, w=220, h=24),
                    _line("4 购买", 1410, 694, w=90, h=26),
                ])
            else:
                lines.append(_line("暂无道具", 1220, 610, w=100, h=24))
            if extra_lines:
                lines.extend(extra_lines)
            return lines

        # 1. P0-A: 0/2 Tick-2 HUD lag (slot_gone=True while '火漆印章 0/2' still lags on Tick 2 & Tick 3)
        #    MUST open (1609, 372) and click Use (1609, 494) — NEVER phantom-confirm before Use!
        sink_lag0 = FakeInputSink()
        bot_lag0 = ScarletGambitAssistant(
            RunnerConfig(locale="zh_CN", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=16, seals_text="火漆印章 0/2", include_data_leak=True)),
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=12, seals_text="火漆印章 0/2")),
                FrameObservation(
                    frame_rgb=None,
                    ocr_lines=_shop(
                        clues=12,
                        seals_text="火漆印章 0/2",
                        extra_lines=[
                            _line("溢流", 1320, 448, w=70, h=26),
                            _line("使用", 1609, 494, w=60, h=24),
                        ],
                    ),
                ),
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=24, seals_text="火漆印章 0/2")),
            ]),
            sink_lag0,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_lag0.step_once(), "shop_buy")
        self.assertEqual(bot_lag0.step_once(), "shop_open_data_leak")
        self.assertEqual(bot_lag0.seals_used, 0)
        self.assertEqual(bot_lag0.step_once(), "shop_use_data_leak")
        self.assertEqual(bot_lag0.seals_used, 0)
        self.assertEqual(bot_lag0.step_once(), "shop_next_round")
        self.assertEqual(bot_lag0.seals_used, 1)
        clicks_lag0 = [a.coords for a in sink_lag0.actions if a.kind == "click"]
        self.assertEqual(clicks_lag0[1], (1609, 372))
        self.assertEqual(clicks_lag0[2], (1609, 494))

        # 2. P0-B + P2-6: 1/2 Tick-2 HUD lag ('火漆印章 1/2' lags on Tick 2) -> MUST target slot 1 (1647, 372)!
        #    Also test persistent pre-buy clue lag (clues stay 16 all the way to Tick 4 when seals drop 2/2->1/2):
        #    MUST cap credit_base at expected_post_buy (12) so telemetry clues == 24 (NEVER 28 or 32)!
        slot0_cost13 = [
            _line("苦修", 660, 308, w=80, h=26),
            _line("至高", 870, 308, w=60, h=22),
            _line("愉悦：×1.5可信度", 700, 390, w=180, h=24),
            _line("13 购买", 860, 472, w=100, h=26),
        ]
        telem_lag1: list[dict] = []
        sink_lag1 = FakeInputSink()
        bot_lag1 = ScarletGambitAssistant(
            RunnerConfig(locale="zh_CN", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=16, seals_text="火漆印章 1/2", include_data_leak=True)),
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=16, seals_text="火漆印章 1/2")),
                FrameObservation(
                    frame_rgb=None,
                    ocr_lines=_shop(
                        clues=16,
                        seals_text=None,  # Occluded behind '2 | 出售'
                        extra_lines=[
                            _line("溢流", 1320, 448, w=70, h=26),
                            _line("2 | 出售", 1647, 439, w=88, h=24),
                            _line("使用", 1647, 494, w=60, h=24),
                        ],
                    ),
                ),
                # Tick 4: seals_owned=1 (< 2) confirms via use_clicked while HUD clues still lag at pre-buy 16!
                FrameObservation(
                    frame_rgb=None,
                    ocr_lines=[
                        _line("桌边服务", 520, 230, w=120, h=30),
                        _line("知情者 0/5", 340, 220, w=110, h=24),
                        _line("16", 385, 55, w=36, h=24),
                        _line("火漆印章 1/2", 1609, 436, w=120, h=24),
                        _line("暂无道具", 1220, 390, w=100, h=24),
                        _line("暂无道具", 680, 610, w=100, h=24),
                        _line("暂无道具", 1220, 610, w=100, h=24),
                        _line("下一回合", 1204, 968, w=120, h=28),
                    ] + slot0_cost13,
                ),
            ]),
            sink_lag1,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem_lag1.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot_lag1.step_once(), "shop_buy")
        self.assertEqual(bot_lag1.step_once(), "shop_open_data_leak")
        self.assertEqual(bot_lag1.seals_used, 0)
        self.assertEqual(bot_lag1.step_once(), "shop_use_data_leak")
        self.assertEqual(bot_lag1.seals_used, 0)
        self.assertEqual(bot_lag1.step_once(), "shop_buy")
        self.assertEqual(bot_lag1.seals_used, 1)
        clicks_lag1 = [a.coords for a in sink_lag1.actions if a.kind == "click"]
        self.assertEqual(clicks_lag1[1], (1647, 372))
        self.assertEqual(clicks_lag1[2], (1647, 494))
        self.assertEqual(telem_lag1[-1]["clues"], 24)  # Capped at 12 + 12 = 24, NEVER 28 or 32!

        # 3. P1-3: Toggling auto_shop=False mid-pending immediately resets & exits shop without clicking Wax Seal tray
        sink_toggle = FakeInputSink()
        bot_toggle = ScarletGambitAssistant(
            RunnerConfig(locale="zh_CN", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=16, seals_text="火漆印章 0/2", include_data_leak=True)),
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=12, seals_text="火漆印章 1/2")),
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=12, seals_text="火漆印章 1/2")),
            ]),
            sink_toggle,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_toggle.step_once(), "shop_buy")
        self.assertEqual(bot_toggle.step_once(), "shop_open_data_leak")
        bot_toggle.cfg.auto_shop = False
        self.assertEqual(bot_toggle.step_once(), "shop_next_round")
        toggle_reasons = [a.reason for a in sink_toggle.actions if a.kind == "click"]
        self.assertEqual(toggle_reasons[-1], "shop_next_round")

        # 4. P1-4: Transient unreadable raw_clues=None on Tick 3 & Tick 4 waits safely without burning _pending_data_leak_ticks
        popup_no_clues = _shop(
            clues=None,
            seals_text=None,
            extra_lines=[
                _line("溢流", 1320, 448, w=70, h=26),
                _line("2 | 出售", 1609, 439, w=88, h=24),
                _line("使用", 1609, 494, w=60, h=24),
            ],
        )
        popup_with_clues = _shop(
            clues=12,
            seals_text=None,
            extra_lines=[
                _line("溢流", 1320, 448, w=70, h=26),
                _line("2 | 出售", 1609, 439, w=88, h=24),
                _line("使用", 1609, 494, w=60, h=24),
            ],
        )
        sink_unrd = FakeInputSink()
        bot_unrd = ScarletGambitAssistant(
            RunnerConfig(locale="zh_CN", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=16, seals_text="火漆印章 0/2", include_data_leak=True)),
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=12, seals_text="火漆印章 1/2")),
                FrameObservation(frame_rgb=None, ocr_lines=popup_no_clues),
                FrameObservation(frame_rgb=None, ocr_lines=popup_no_clues),
                FrameObservation(frame_rgb=None, ocr_lines=popup_with_clues),
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=None, seals_text="火漆印章 0/2")),
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=24, seals_text="火漆印章 0/2")),
            ]),
            sink_unrd,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
        self.assertEqual(bot_unrd.step_once(), "shop_buy")
        self.assertEqual(bot_unrd.step_once(), "shop_open_data_leak")
        clicks_before_wait = len([a for a in sink_unrd.actions if a.kind == "click"])
        self.assertEqual(bot_unrd.step_once(), "shop_waiting_clues")
        self.assertEqual(bot_unrd.step_once(), "shop_waiting_clues")
        self.assertEqual(len([a for a in sink_unrd.actions if a.kind == "click"]), clicks_before_wait)
        self.assertEqual(bot_unrd.step_once(), "shop_use_data_leak")
        self.assertEqual(bot_unrd.step_once(), "shop_waiting_clues")
        self.assertEqual(bot_unrd.step_once(), "shop_next_round")
        self.assertEqual(bot_unrd.seals_used, 1)

        # 5. P2-7 + P2-5: Dropped wrong-seal title + Slot 1 '9 | 购买' & '火漆印章 1/2' noise inside tooltip box
        #    MUST still match '摧毁最多2张选定传闻' -> seal_decay -> abort_mismatch + reset snapshot/retries!
        telem_noisy: list[dict] = []
        sink_noisy = FakeInputSink()
        bot_noisy = ScarletGambitAssistant(
            RunnerConfig(locale="zh_CN", opponent_id="red_rose", difficulty="II", auto_shop=True, save_unknown_cards=False),
            ScriptedFrameSource([
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=16, seals_text="火漆印章 1/2", include_data_leak=True)),
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=12, seals_text="火漆印章 2/2")),
                FrameObservation(
                    frame_rgb=None,
                    ocr_lines=_shop(
                        clues=12,
                        seals_text=None,
                        extra_lines=[
                            # Slot 1 Purchase button + stray seal label leaking into tooltip box while '衰变' title dropped
                            _line("9 | 购买", 1410, 472, w=90, h=24),
                            _line("火漆印章 2/2", 1460, 436, w=110, h=24),
                            _line("摧毁最多2张选定传闻", 1380, 515, w=200, h=24),
                            _line("2 | 出售", 1647, 439, w=88, h=24),
                            _line("使用", 1647, 494, w=60, h=24),
                        ],
                    ),
                ),
                FrameObservation(frame_rgb=None, ocr_lines=_shop(clues=12, seals_text="火漆印章 2/2")),
            ]),
            sink_noisy,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            on_telemetry=telem_noisy.append,
            logger=lambda _: None,
        )
        self.assertEqual(bot_noisy.step_once(), "shop_buy")
        self.assertEqual(bot_noisy.step_once(), "shop_open_data_leak")
        self.assertEqual(bot_noisy.step_once(), "shop_data_leak_abort_mismatch")
        noisy_clicks = [a.coords for a in sink_noisy.actions if a.kind == "click"]
        self.assertEqual(noisy_clicks[-1], NEUTRAL_CURSOR_POS)
        self.assertNotIn((1647, 494), noisy_clicks)
        self.assertEqual(bot_noisy.step_once(), "shop_next_round")
        self.assertEqual(telem_noisy[-1]["last_decision"]["action"], "shop_next_round")
        self.assertIn("proceed", telem_noisy[-1]["last_decision"]["reason"])

    def test_shop_ocr_and_icon_bank_recognize_acquaintances_and_canvassing(self) -> None:
        """Real ZH shop OCR ('同 谋', '笼 络') and CardIconBank recover inf_acquaintances & inf_canvassing even with dropped titles."""
        import cv2
        import numpy as np
        from scarlet_gambit.vision.coordinates import SHOP_PORTRAIT_REL, SHOP_SLOT_BOXES

        # 1. Real ZH shop OCR with spaced WinRT tokens ('同 谋' price 4, '笼 络' price 5)
        ocr_zh = [
            {"text": "同 谋", "words": [{"text": "同", "x": 605, "y": 300, "w": 64, "h": 24}]},
            {"text": "每有1名知情者，这名知情者获得+3可信度", "words": [{"text": "每有1名", "x": 605, "y": 345, "w": 280, "h": 22}]},
            {"text": "4 | 购 买", "words": [{"text": "4", "x": 830, "y": 465, "w": 80, "h": 22}]},
            {"text": "笼 络", "words": [{"text": "笼", "x": 1145, "y": 300, "w": 64, "h": 24}]},
            {"text": "若打出的传闻包含连环类型且有3张相同族色的传闻时，这名知情者获得+50传闻", "words": [{"text": "若打出", "x": 1145, "y": 345, "w": 290, "h": 22}]},
            {"text": "5 | 购 买", "words": [{"text": "5", "x": 1370, "y": 465, "w": 80, "h": 22}]},
        ]
        offers_zh = {o.slot_index: o for o in parse_shop_offers(ocr_zh, self.db, self.locale_list)}
        self.assertEqual(offers_zh[0].card_id, "inf_acquaintances")
        self.assertEqual(offers_zh[0].category, "informant")
        self.assertEqual(offers_zh[0].price, 4)
        self.assertEqual(offers_zh[1].card_id, "inf_canvassing")
        self.assertEqual(offers_zh[1].category, "informant")
        self.assertEqual(offers_zh[1].price, 5)

        # 2. CardIconBank contains both icons (>= 49 total) and matches each portrait directly
        bank = CardIconBank.load()
        self.assertIsNotNone(bank)
        assert bank is not None
        self.assertGreaterEqual(len(bank.card_ids), 49)

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        px0, py0, px1, py1 = SHOP_PORTRAIT_REL
        icons_dir = REPO_ROOT / "data" / "card_icons"
        for slot_idx, cid in [(0, "inf_acquaintances"), (1, "inf_canvassing")]:
            with self.subTest(card_id=cid):
                png = icons_dir / f"{cid}.png"
                self.assertTrue(png.is_file(), f"Missing icon file: {png}")
                self.assertLessEqual(png.stat().st_size, 100 * 1024)
                rgb = load_rgb_image(png)
                self.assertEqual(rgb.shape[:2], (128, 96))
                self.assertEqual(classify_card_border_category(rgb), "informant")
                m = bank.match(rgb, category_hint="informant")
                self.assertIsNotNone(m)
                assert m is not None
                self.assertTrue(m["ok"], f"Direct icon match failed for {cid}: {m}")
                self.assertEqual(m["card_id"], cid)

                # Embed into 1080p shop slot portrait box for dropped-title recovery test
                sx0, sy0, _, _ = SHOP_SLOT_BOXES[slot_idx]
                resized = cv2.resize(rgb, (px1 - px0, py1 - py0), interpolation=cv2.INTER_CUBIC)
                frame[sy0 + py0 : sy0 + py1, sx0 + px0 : sx0 + px1] = resized

        # 3. Dropped-title shop OCR -> CardIconBank recovers BOTH inf_acquaintances & inf_canvassing!
        dropped_ocr = [
            {"text": "4 | 购 买", "words": [{"text": "4", "x": SHOP_SLOT_BOXES[0][0] + 380, "y": SHOP_SLOT_BOXES[0][1] + 180, "w": 85, "h": 22}]},
            {"text": "5 | 购 买", "words": [{"text": "5", "x": SHOP_SLOT_BOXES[1][0] + 380, "y": SHOP_SLOT_BOXES[1][1] + 180, "w": 85, "h": 22}]},
        ]
        recovered = {
            o.slot_index: o
            for o in parse_shop_offers(dropped_ocr, self.db, self.locale_list, frame_rgb=frame, icon_bank=bank)
        }
        self.assertEqual(recovered[0].card_id, "inf_acquaintances")
        self.assertEqual(recovered[0].category, "informant")
        self.assertEqual(recovered[0].price, 4)
        self.assertEqual(recovered[1].card_id, "inf_canvassing")
        self.assertEqual(recovered[1].category, "informant")
        self.assertEqual(recovered[1].price, 5)


if __name__ == "__main__":
    unittest.main()
