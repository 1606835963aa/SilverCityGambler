"""Offline regression cases from the v1.0.2 review."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scarlet_gambit.data_loader import CardDatabase, UnknownQueueDeduper, load_all_locales
from scarlet_gambit.gui.card_storage import PortableCards
from scarlet_gambit.gui.controller import GuiController, detect_game_window
from scarlet_gambit.runner.assistant import FrameObservation, RunnerConfig, ScarletGambitAssistant, _find_game_window
from scarlet_gambit.runner.input_driver import FakeInputSink, focus_game_window
from scarlet_gambit.runner.replay_recorder import ReplayConfig, ReplayRecorder
from scarlet_gambit.runner.state_machine import classify_screen_state, find_button_center, is_stage_locked
from test_runner_vision_seam import ScriptedFrameSource, make_readable_hand_frame


ROOT = Path(__file__).resolve().parents[1]
LOCALES = list(load_all_locales().values())


def line(text, x=960, y=500, w=80):
    return dict(text=text, words=[dict(text=text, x=x - w // 2, y=y - 12, w=w, h=24)])


def bot_for(*frames, **options):
    source = ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=f) for f in frames])
    sink = FakeInputSink()
    cfg = RunnerConfig(save_unknown_cards=False, mc_seed=2026, **options)
    return ScarletGambitAssistant(cfg, source, sink, logger=lambda _: None), sink


def shop(clues, seals=None, offer=False, popup=None):
    rows = [
        line("桌边服务", 520, 230), line("知情者 0/5", 340, 220),
        line("暂无道具", 680, 390), line("暂无道具", 1220, 390),
        line("暂无道具", 680, 610), line("下一回合", 1204, 968),
        line(str(clues), 385, 55, 36),
    ]
    if seals is not None:
        rows.append(line(f"火漆印章 {seals}/2", 1609, 436, 120))
    if offer:
        rows.extend([
            line("溢流", 1200, 530), line("秘密线索数量加倍，最高20", 1260, 590, 220),
            line("4 购买", 1410, 694),
        ])
    else:
        rows.append(line("暂无道具", 1220, 610))
    return rows + (popup or [])


class TestReviewV102(unittest.TestCase):
    def _controller(self, base):
        ctrl = GuiController(
            user_cards_dir=base, settings_path=base / "settings.json", pending_dir=base / "pending",
            feedback_queue_dir=base / "feedback", enable_hotkeys=False, enable_env_monitor=False,
        )
        self.addCleanup(ctrl.shutdown)
        return ctrl

    def _tempdir(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def test_window_selection(self):
        titles = {1: "白银之城客户端", 2: "OtherUnrealApp"}

        def rect(hwnd):
            return (0, 0, 1280 * hwnd, 720 * hwnd)

        windows = SimpleNamespace(
            EnumWindows=lambda cb, p: [cb(h, p) for h in titles],
            GetClassName=lambda h: "UnrealWindow", IsWindowVisible=lambda h: True,
            GetWindowText=titles.get, GetWindowRect=rect, GetClientRect=rect, GetForegroundWindow=lambda: 1,
        )
        with patch.dict(sys.modules, {"win32gui": windows}), patch.object(sys, "platform", "win32"):
            for title in ("白银之城客户端", "Silver Palace", "SilverPalace"):
                titles[1] = title
                self.assertEqual((detect_game_window()["hwnd"], _find_game_window()), (1, 1))
            titles[1] = "Silver Palace Helper"
            self.assertFalse(detect_game_window()["found"])
            self.assertFalse(focus_game_window(1))
            with self.assertRaises(RuntimeError):
                _find_game_window()
            titles.update({1: "白银之城", 2: "Silver Palace"})
            self.assertEqual(_find_game_window(), 1)
            windows.GetForegroundWindow = lambda: 3
            self.assertFalse(detect_game_window()["found"])

    def test_replay_prune_skips_unrelated_report(self):
        root = self._tempdir()
        for index, summary in enumerate(('{"kind":"benchmark"}', '{"schema_version":1}', "{")):
            report = root / f"20240101_12000{index}_report"
            report.mkdir()
            (report / "summary.json").write_text(summary, encoding="utf-8")
            (report / "timeline.jsonl").touch()
        rec = ReplayRecorder(ReplayConfig(enabled=True, max_dumps=1, output_dir=root))
        rec.record_tick(screen_state="shop")
        with patch("scarlet_gambit.runner.replay_recorder.shutil.rmtree") as remove, \
             patch.object(rec, "_write_video_or_fallback", return_value=(None, None, None)):
            self.assertIsNotNone(rec.dump("run_complete"))
            remove.assert_not_called()

    def test_do_not_overwrite_corrupt_db(self):
        base = self._tempdir()
        path = base / "user_cards.json"
        old = '{"existing":{"name":{"zh":"旧卡"}}'.encode()  # Missing final brace.
        path.write_bytes(old)
        ctrl = self._controller(base)
        payload = {"id": "local_card", "name_zh": "新卡"}
        result = ctrl.ingest_pending_card(payload)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "card_storage_read_failed")
        self.assertEqual(path.read_bytes(), old)
        self.assertIsNone(ctrl.card_db.get("local_card"))
        path.write_bytes(old + b"}")
        self.assertTrue(ctrl.ingest_pending_card(payload)["ok"])
        self.assertIn("existing", json.loads(path.read_bytes()))

    def test_malformed_category_in_official_patch(self):
        store = PortableCards(ROOT / "data/cards.json", self._tempdir())
        store.edits.write_text(json.dumps({"inf_canvassing": {"category": [], "base_price": 7}}), encoding="utf-8")
        card = store.load().get("inf_canvassing")
        self.assertEqual((card.category, card.base_price), ("informant", 7))
        self.assertTrue(any("inf_canvassing" in message for message in store.last_warnings))

    def test_missing_purchase_evidence(self):
        # Text disappears from one slot without a sold-out marker or a change in either HUD counter.
        blank_slot = shop(16, 1)[:-1]
        bot, sink = bot_for(shop(16, 1, offer=True), blank_slot, shop(12, 2))
        self.assertEqual(bot.step_once(), "shop_buy")
        self.assertEqual(bot.step_once(), "shop_waiting_purchase")
        self.assertFalse(any(a.reason.startswith("open_data_leak") for a in sink.actions))
        self.assertEqual(bot.step_once(), "shop_open_data_leak")

    def test_unknown_seal_in_other_slot(self):
        # The new seal belongs in slot 2 (1647, 372). Independently require the right name and slot.
        for x, titles in ((1570, []), (1647, []), (1570, ["溢流"]), (1647, ["溢流", "衰变"]), (1647, ["Data Lea"])):
            with self.subTest(x=x, titles=titles):
                popup = [line("2 | 出售", x, 439), line("使用", x, 494, 60)]
                popup.extend(line(title, 1320, 455) for title in titles)
                bot, sink = bot_for(shop(16, 1, offer=True), shop(12, 2), shop(12, popup=popup))
                self.assertEqual(bot.step_once(), "shop_buy")
                self.assertEqual(bot.step_once(), "shop_open_data_leak")
                self.assertEqual(bot.step_once(), "shop_data_leak_abort_mismatch")
                self.assertNotIn((x, 494), [a.coords for a in sink.actions if a.kind == "click"])

    def test_duplicate_seal_use(self):
        popup = [line("溢流", 1320, 455), line("使用", 1647, 494, 60)]
        bot, sink = bot_for(shop(16, 1, offer=True), shop(12, 2), shop(12, popup=popup))
        outcomes = [bot.step_once() for _ in range(6)]
        self.assertEqual(outcomes[:3], ["shop_buy", "shop_open_data_leak", "shop_use_data_leak"])
        self.assertEqual(outcomes[-1], "shop_data_leak_timeout")
        self.assertEqual(sum(a.reason == "use_data_leak" for a in sink.actions), 1)
        self.assertEqual(bot.seals_used, 0)

    def test_en_round_start(self):
        rows = [line("Round Start"), line("Round 1/8"), line("Opponent Score 300"), line("Victory Rewards")]
        bot, sink = bot_for(rows)
        self.assertEqual(bot.step_once(), "banner_continue", sink.actions)
        self.assertIsNone(find_button_center(rows, ["Start"]))
        self.assertEqual(find_button_center(rows + [line("Start", 1450, 910)], ["Start"]), (1450, 910))

    def test_en_score_banner(self):
        for labels in (["Opponent Score 300"], ["Opponent", "Score 300"], ["Round", "Start"]):
            self.assertEqual(classify_screen_state(["Round 1/8", *labels], LOCALES), "round_banner")
        self.assertEqual(classify_screen_state(["Select Opponent", "Challenge"], LOCALES), "opponent_select")

    def test_en_shop_card_text(self):
        self.assertEqual(classify_screen_state(["Table Service", "Purchase", "Next Round", "Start"], LOCALES), "shop")
        for card in CardDatabase.load().cards:
            rows = ["Table Service", "Reroll", "Next Round", "Purchase", card.name["en"], card.effect_text["en"]]
            with self.subTest(card=card.id):
                self.assertEqual(classify_screen_state(rows, LOCALES), "shop")

    def test_en_unlocked(self):
        self.assertFalse(is_stage_locked(["Difficulty II", "Unlocked", "Begin"], LOCALES))
        for marker in ("Not Unlocked", "Stage Locked"):
            self.assertTrue(is_stage_locked(["Difficulty II", marker], LOCALES))

    def test_ambiguous_opponent(self):
        menu = [line("红藤漫游", 240, 150), line("已通关 1/3", 1510, 834), line("挑战", 1490, 922)]
        detail = [line("关卡选择"), line("阿芙"), line("难度I", 1450, 530), line("开始竞秘", 1460, 912)]
        for rows, expected in ((menu, "opponent_select_switch"), (menu + [line("格拉蒂娅", 250)], "opponent_challenge")):
            bot, sink = bot_for(rows, detail, opponent_id="gratia", difficulty="I")
            self.assertEqual(bot.step_once(), expected)
            self.assertEqual(bot.step_once(), "opponent_select_mismatch")
            self.assertEqual((bot.opponent.id, bot.cfg.opponent_id), ("gratia", "gratia"))
            clicks = [a.reason for a in sink.actions if a.kind == "click"]
            self.assertEqual(clicks, ["opponent_page_next" if rows is menu else "opponent_challenge"])
        bot, sink = bot_for(menu, opponent_id="alf", difficulty="I")
        self.assertEqual([bot.step_once() for _ in range(6)], ["waiting_opponent"] * 5 + ["opponent_select_mismatch"])
        self.assertFalse(any(a.kind == "click" for a in sink.actions))

    def test_no_plays_left(self):
        cards = [
            ("A", "moon"), ("K", "moon"), ("Q", "moon"), ("J", "moon"), ("10", "moon"),
            ("2", "rose"), ("4", "feather"), ("6", "snowflake"),
        ]
        rgb = make_readable_hand_frame(cards)
        rows = [
            line("回合 1/8"), line("出牌(0)", 1228, 692), line("弃牌(0)", 690, 683),
            line("对手得分 300"), line("8/8", 960, 1000),
        ]
        source = ScriptedFrameSource([FrameObservation(frame_rgb=rgb, ocr_lines=rows)])
        sink = FakeInputSink()
        raised = make_readable_hand_frame(cards, raised_slots=set(range(5)))
        source.capture_rgb = lambda: raised if any(a.kind == "click" for a in sink.actions) else rgb
        bot = ScarletGambitAssistant(RunnerConfig(save_unknown_cards=False), source, sink, logger=lambda _: None)
        with patch("scarlet_gambit.runner.assistant.time.monotonic", return_value=100) as clock:
            self.assertEqual(bot.step_once(), "waiting_round_end")
            clock.return_value += bot.cfg.post_play_timeout_s
            self.assertEqual(bot.step_once(), "stopped_unconfirmed")
        self.assertFalse([a.reason for a in sink.actions if a.kind == "click"])
        self.assertEqual(bot._round_plays_used, 0)

    def test_pending_append_during_dismiss(self):
        base = self._tempdir()
        ctrl = self._controller(base)
        writer = UnknownQueueDeduper(base / "pending" / "queue.jsonl")
        old = writer.enqueue(name_guess="甲", category_hint="informant", price=3, effect_ocr="效果一")
        read = ctrl._read_queue_records

        def interleave():
            before = read()
            added = writer.enqueue(name_guess="乙", category_hint="informant", price=4, effect_ocr="other")
            self.assertIsNotNone(added)
            return before

        with patch.object(ctrl, "_read_queue_records", side_effect=interleave):
            self.assertTrue(ctrl.dismiss_pending_card(old["id"])["ok"])
        self.assertEqual([(r["name_guess"], r["status"]) for r in read()], [("甲", "dismissed"), ("乙", "pending")])
        new_id = read()[1]["id"]
        original = writer.queue_path.read_bytes()
        with patch("scarlet_gambit.pending_queue.os.replace", side_effect=OSError("busy")):
            self.assertEqual(ctrl.dismiss_pending_card(new_id)["error"], "queue_write_failed")
        self.assertEqual(writer.queue_path.read_bytes(), original)
        self.assertTrue(ctrl.ingest_pending_card({"id": "local_card", "name_zh": "乙", "queue_id": new_id})["ok"])
        self.assertFalse(ctrl.dismiss_pending_card(new_id)["ok"])
        self.assertEqual(read()[1]["status"], "ingested")
