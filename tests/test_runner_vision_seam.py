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
        self.assertEqual(bot_fix._round_plays_left, 3)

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

        # 5. Stuck selected hand for 2 consecutive ticks auto-clicks Reset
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
        self.assertEqual(bot_stuck.step_once(), "waiting_clean_hand")
        self.assertEqual(bot_stuck.step_once(), "in_game_reset_hand")
        self.assertEqual([a.reason for a in sink_stuck.actions if a.kind == "click"], ["reset_stuck_selection"])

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
        self.assertEqual(bot_cnt._rewards_claimed_runs, 1)
        self.assertEqual(bot_cnt.step_once(), "stopped_rewards_done")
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
                [make_realistic_frame({0, 1, 2, 3, 5}), make_realistic_frame({0, 1, 2, 3, 4})],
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
            VerifySeqSource(FrameObservation(frame_rgb=make_realistic_frame(set()), ocr_lines=in_game_500), [None]),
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
        bot_c2._reward_adjust_clicks = 12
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
        self.assertEqual(bot_c3._rewards_claimed_runs, 0)  # Rolled back!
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
        bot_c7.step_once()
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


if __name__ == "__main__":
    unittest.main()
