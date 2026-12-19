"""Offline regression coverage for input safety, repeated frames and portable updates."""

import json
import random
import sys
import tempfile
import threading
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scarlet_gambit.data_loader import CardDatabase
from scarlet_gambit.engine.deck_tracker import DeckTracker
from scarlet_gambit.engine.models import OwnedInformant, PlayingCard, ShopOffer, automated_offers
from scarlet_gambit.engine.scoring import ScoringEngine
from scarlet_gambit.gui.card_storage import PortableCards
from scarlet_gambit.gui.controller import GuiController
from scarlet_gambit.runner.assistant import FrameObservation, RunnerConfig, ScarletGambitAssistant
from scarlet_gambit.runner.input_driver import (
    FakeInputSink, FailsafeTriggered, FocusLost, Win32InputDriver, find_game_window,
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
)
from scarlet_gambit.vision.cards_vision import CardVisionResult, read_insignia_labels
from scarlet_gambit.vision.ocr_worker import PersistentWinRTOcr
from tools import build_release


def line(text, x=0, y=970):
    return {"text": text, "words": [{"text": text, "x": x, "y": y, "w": 64, "h": 20}]}


def runner(lines, frame=None, **kwargs):
    source = Mock()
    source.capture.return_value = FrameObservation(frame, lines)
    return ScarletGambitAssistant(
        RunnerConfig(save_unknown_cards=False, **kwargs), source, FakeInputSink(), logger=lambda _: None,
    )


class SettlementTests(unittest.TestCase):
    def test_missing_defeat_buttons_never_click_claim_area(self):
        bot = runner([line("竞秘失败"), line("获得道具"), line("226/300", 1650, 45)], auto_progress=True)
        self.assertEqual([bot.step_once() for _ in range(3)], ["waiting_retry_layout"] * 2 + ["stopped_unconfirmed"])
        self.assertEqual(bot.input_sink.physical_clicks, [])

    def test_repeated_defeat_counts_once_and_never_retries_twice(self):
        bot = runner([line("竞秘失败"), line("重新挑战", 940), line("领取奖励", 1250)], auto_progress=True)
        bot._in_active_run = True
        self.assertEqual(bot.step_once(), "failure_retry")
        for _ in range(3):
            self.assertEqual(bot.step_once(), "waiting_retry")
        self.assertEqual(bot._stage_failures, 1)
        self.assertEqual(len(bot.input_sink.physical_clicks), 1)

    def test_unchanged_claim_is_not_retried_or_counted(self):
        for title in ("竞秘失败", "跳过"):
            with self.subTest(title=title):
                bot = runner([line(title), line("279/300", 1650, 45), line("消耗：30"), line("领取奖励", 1210)],
                             claim_rewards_mode="count", claim_rewards_limit=1)
                self.assertTrue(bot.step_once().endswith("_claim"))
                for _ in range(5):
                    self.assertEqual(bot.step_once(), "waiting_claim_confirmation")
                self.assertEqual(bot.step_once(), "stopped_unconfirmed")
                self.assertEqual(bot._rewards_claimed_runs, 0)
                self.assertEqual(len(bot.input_sink.physical_clicks), 1)

    def test_balance_hud_and_repeated_victory_or_defeat(self):
        for title, action in (("竞秘成功", "rechallenge_next_run"), ("竞秘失败", "failure_retry")):
            with self.subTest(title=title):
                bot = runner([line(title), line("获得道具"), line("空闲行程 155/300", 1540, 50),
                              line("退出", 675), line("重新挑战", 1180)], auto_continue=True)
                self.assertEqual(bot.step_once(), action)
                self.assertEqual(bot.step_once(), "waiting_retry")
                self.assertEqual(bot.input_sink.physical_clicks, [(1212, 980)])

    def test_stage_change_needs_positive_confirmation(self):
        for auto in (True, False):
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            frame[164:206, 84:124] = (15, 200, 40)
            bot = runner([line("关卡选择"), line("难度 I", 1460), line("开始竞秘", 1610)], frame,
                         auto_progress=auto, auto_continue=True, difficulty="II")
            self.assertEqual([bot.step_once() for _ in range(3)], ["select_stage"] * 2 + ["stopped_unconfirmed"])
            self.assertEqual(len(bot.input_sink.physical_clicks), 2)

    def test_left_stage_label_cannot_confirm_wrong_detail(self):
        bot = runner([line("关卡选择"), line("难度 II", 150), line("难度 I", 1500)],
                     auto_continue=True, difficulty="II")
        self.assertEqual(bot.step_once(), "select_stage")
        self.assertEqual(bot.input_sink.actions[0].reason, "select_difficulty_II")
        self.assertEqual(bot._detail_difficulties([{"text": "难度 I"}, {"text": "难度 II"}]), {"I", "II"})

    def test_focus_or_stop_during_ocr_discards_frame(self):
        for stop in (True, False):
            bot = runner([line("竞秘失败"), line("重新挑战", 940)], auto_progress=True)
            bot.stop_event = threading.Event()

            def capture(lang):
                if stop:
                    bot.stop_event.set()
                else:
                    bot.input_sink.focused = False
                return bot.frame_source.capture.return_value

            bot.frame_source.capture.side_effect = capture
            self.assertEqual(bot.step_once(), "paused_unfocused")
            self.assertFalse(bot.input_sink.physical_clicks)


class InputSafetyTests(unittest.TestCase):
    def test_window_identity_and_ambiguity(self):
        win = Mock()
        win.EnumWindows.side_effect = lambda cb, _: [cb(i, None) for i in titles]
        win.GetWindowText.side_effect = lambda i: titles[i]
        win.GetClassName.return_value = "UnrealWindow"
        titles = {1: "Unrelated Unreal App"}
        with patch.dict(sys.modules, win32gui=win):
            with self.assertRaises(RuntimeError):
                find_game_window()
            titles[2] = "Silver Palace"
            self.assertEqual(find_game_window(), 2)
            titles[3] = "白银之城"
            with self.assertRaises(RuntimeError):
                find_game_window()

    def driver(self):
        driver = Win32InputDriver.__new__(Win32InputDriver)
        driver.check_failsafe = Mock()
        driver.is_game_focused = Mock(return_value=True)
        driver.get_viewport = Mock(return_value=FakeInputSink().viewport)
        driver._user32 = Mock()
        driver._send_mouse_flag = Mock(return_value=True)
        driver.dry_run = False
        driver.jitter_px = 0
        driver._rng = random.Random(1)
        return driver

    @patch("scarlet_gambit.runner.input_driver.time.sleep")
    def test_drag_interrupt_always_releases(self, _):
        driver = self.driver()
        driver.check_failsafe.side_effect = [None, None, None, FailsafeTriggered()]
        with self.assertRaises(FailsafeTriggered):
            driver.drag(10, 20, 30, 40)
        self.assertEqual([c.args[0] for c in driver._send_mouse_flag.call_args_list],
                         [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP])

    @patch("scarlet_gambit.runner.input_driver.time.sleep")
    def test_focus_loss_before_down_and_rejected_input(self, _):
        driver = self.driver()
        driver.is_game_focused.side_effect = [True, False]
        with self.assertRaises(FocusLost):
            driver.click(100, 200)
        driver._send_mouse_flag.assert_not_called()
        driver = self.driver()
        driver._send_mouse_flag.return_value = False
        with self.assertRaises(FailsafeTriggered):
            driver.click(100, 200)

    def test_stop_while_starting_and_overlapping_start(self):
        entered, proceed = threading.Event(), threading.Event()
        factory = Mock()
        ctrl = GuiController(enable_hotkeys=False, enable_env_monitor=False, runner_factory=factory)
        self.addCleanup(ctrl.shutdown)

        def refresh():
            entered.set()
            proceed.wait(3)
            return {"game_window": {"found": True, "focused": True}, "is_admin": True}

        ctrl.refresh_environment = refresh
        thread = threading.Thread(target=ctrl.start_runner)
        thread.start()
        try:
            self.assertTrue(entered.wait(2))
            self.assertTrue(ctrl.is_runner_active())
            self.assertEqual(ctrl.start_runner()["status"], "standby")
            ctrl.stop_runner()
        finally:
            proceed.set()
            thread.join(3)
        self.assertFalse(ctrl.is_runner_active())
        factory.assert_not_called()

    def test_runtime_uses_settings_changed_during_window_detection(self):
        started = threading.Event()
        factory = Mock()
        ctrl = GuiController(enable_hotkeys=False, enable_env_monitor=False, runner_factory=factory)
        self.addCleanup(ctrl.shutdown)
        ctrl.update_config({"dry_run": False, "claim_rewards_mode": "drain"})

        def refresh():
            ctrl.update_config({"dry_run": True, "claim_rewards_mode": "off"})
            return {"game_window": {"found": True, "focused": True}, "is_admin": True}

        def run():
            started.set()
            factory.call_args.args[-1].wait(3)

        factory.return_value.run.side_effect = run
        ctrl.refresh_environment = refresh
        ctrl.start_runner()
        self.assertTrue(started.wait(2))
        cfg = factory.call_args.args[0]
        self.assertTrue(cfg.dry_run)
        self.assertEqual(cfg.claim_rewards_mode, "off")
        self.assertTrue(ctrl.update_config({"dry_run": False})["dry_run"])

    def test_hung_worker_cancel_and_timeout(self):
        import subprocess
        spawn = subprocess.Popen
        script = """import time
print('{"ready":true}', flush=True)
time.sleep(60)
"""
        for cancel in (False, True):
            event = threading.Event()
            with tempfile.TemporaryDirectory() as root:
                worker = PersistentWinRTOcr(temp_dir=Path(root), stop_event=event, timeout_s=3)
                with patch("scarlet_gambit.vision.ocr_worker.subprocess.Popen",
                           side_effect=lambda cmd, **kw: spawn([sys.executable, "-c", script], **kw)):
                    with worker:
                        proc = worker._proc
                        worker._timeout_s = 0.15
                        if cancel:
                            event.set()
                        with self.assertRaises(InterruptedError if cancel else TimeoutError):
                            worker.recognize_rgb(np.zeros((10, 10, 3), dtype=np.uint8))
                        self.assertIsNotNone(proc.poll())
                        self.assertEqual(list(Path(root).iterdir()), [])


class EngineAndStorageTests(unittest.TestCase):
    def test_suited_straight_with_offsuit_high_or_duplicate(self):
        engine = ScoringEngine()
        core = [PlayingCard(r, "moon") for r in "2345"]
        for other in ("6", "3"):
            result = engine.score_play([PlayingCard(other, "rose"), *core], informants=[OwnedInformant("inf_clemency")])
            self.assertEqual(result.hand_type, "straight_flush")
            self.assertEqual(result.scoring_indices, (1, 2, 3, 4))

    def test_insignia_effects_respect_round_and_planning(self):
        engine = ScoringEngine()
        crown = OwnedInformant("inf_ouroboros_crown")
        unicorn = OwnedInformant("inf_unicorn_crown")
        marked = PlayingCard("A", "moon", "bind")
        self.assertEqual(engine.score_play([marked], informants=[unicorn]).random_insignia_indices, ())
        self.assertEqual(engine.score_play([replace(marked, insignia=None)], informants=[unicorn]).random_insignia_indices, (0,))
        engine.score_play([marked], informants=[crown])
        self.assertEqual(crown.counter, 0)
        for award in (0, 1, 0):
            br = engine.score_play([marked], informants=[crown], mutate_informants=True)
            self.assertEqual(br.discards_gained, award)
        engine.reset_round_counters([crown])
        self.assertEqual(crown.counter, 0)

    def test_insignia_labels_are_local_and_unambiguous(self):
        card = CardVisionResult(0, "A", "moon", 600, 880, 0, 0, 80)
        labels = [line("劫夺印记", 570, 850), line("Bind", 700, 850)]
        self.assertEqual(read_insignia_labels(labels, [card]), {0: "seize"})
        self.assertFalse(read_insignia_labels(labels + [line("Bind", 570, 850)], [card]))
        tracker = DeckTracker([PlayingCard("A", "moon", uid=1)])
        tracker.mark_observed_hand([PlayingCard("A", "moon", "seize")])
        tracker.start_round()
        self.assertEqual(tracker.draw(1)[0].insignia, "seize")

    def test_seals_are_manual_only(self):
        seal = ShopOffer(0, "seal_data_leak", "seal", 4)
        self.assertTrue(automated_offers([seal])[0].sold_out)
        self.assertFalse(seal.sold_out)

    def test_upgrade_preserves_local_edits_and_uses_new_rules(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / "cards.json"
            store = PortableCards(base, Path(root))
            original = CardDatabase.load().cards[0]
            CardDatabase([original]).save(base)
            custom = replace(original, id="custom")
            CardDatabase([replace(original, ocr_aliases={"zh": ["本地"]}), custom]).save(store.legacy)
            self.assertIsNotNone(store.load().get("custom"))
            store.save_card(replace(custom, name={"en": "Custom"}))
            store.save_card(replace(store.load().get(original.id), base_price=17))
            CardDatabase([replace(original, name={"en": "Official update"}, effects=[{"op": "new"}], ocr_aliases={"zh": ["官方"]})]).save(base)
            merged = store.load()
            self.assertEqual(merged.get("custom").name["en"], "Custom")
            self.assertEqual(merged.get(original.id).ocr_aliases["zh"], ["官方", "本地"])
            self.assertEqual(merged.get(original.id).base_price, 17)
            self.assertEqual(merged.get(original.id).name["en"], "Official update")
            self.assertEqual(merged.get(original.id).effects, [{"op": "new"}])
            self.assertIsNone(CardDatabase.load(base).get("custom"))

    def test_zip_only_rejects_runtime_data_or_modified_bundle(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(build_release, "REPO_ROOT", Path(tmp)):
            app = Path(tmp) / "dist" / build_release.APP_NAME
            app.mkdir(parents=True)
            exe = app / "SilverCityGambler.exe"
            exe.write_bytes(b"test")
            manifest = app.parent / "SilverCityGambler.files.json"
            manifest.write_text(json.dumps(build_release._inventory(app)), encoding="utf-8")
            for doc in ("LICENSE", "README.md"):
                (Path(tmp) / doc).write_text("test")
            archive, _ = build_release.build_release("v1", skip_pyinstaller=True)
            with zipfile.ZipFile(archive) as zf:
                self.assertIn("SilverCityGambler/SilverCityGambler.exe", zf.namelist())
                self.assertIsNone(zf.testzip())
            exe.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                build_release.build_release("v2", skip_pyinstaller=True)
            exe.write_bytes(b"test")
            (app / "pending_cards").mkdir()
            (app / "pending_cards/queue.jsonl").write_text("test")
            with self.assertRaises(ValueError):
                build_release.build_release("v2", skip_pyinstaller=True)
            self.assertFalse(list(app.parent.glob("*v2*.zip")))
