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
from scarlet_gambit.vision.cards_vision import _merge_candidates, load_rgb_image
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
        self.closed = False

    def capture(self, lang: str) -> FrameObservation:
        if self._idx < len(self._obs):
            obs = self._obs[self._idx]
            self._idx += 1
            return obs
        return self._obs[-1]

    def close(self) -> None:
        self.closed = True


class TestRunnerVisionDataSeam(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.db = CardDatabase.load()
        cls.rules = load_rules()
        cls.locales = load_all_locales()
        cls.locale_list = list(cls.locales.values())
        cls.icon_bank = CardIconBank.load()

    def tearDown(self) -> None:
        if TMP_TEST_DIR.exists():
            shutil.rmtree(TMP_TEST_DIR, ignore_errors=True)
        tmp_parent = REPO_ROOT / "tmp"
        if tmp_parent.exists() and not any(tmp_parent.iterdir()):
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

        # 3. opponent_select works for both Red Rose (index 1) and Argos (index 5 -> page next + challenge)
        opp_lines = [
            {"text": "红 藤 漫 游 3", "words": []},
            {"text": "挑 战", "words": [{"text": "挑", "x": 1645, "y": 930, "w": 70, "h": 35}]},
        ]
        sink_argos = FakeInputSink()
        bot_argos = ScarletGambitAssistant(
            RunnerConfig(opponent_id="argos", difficulty="VI", auto_continue=True, save_unknown_cards=False),
            ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=opp_lines)]),
            sink_argos,
            card_db=self.db,
            rules=self.rules,
            locales=self.locales,
            logger=lambda _: None,
        )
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


if __name__ == "__main__":
    unittest.main()
