"""Coffee workshop behavior using synthetic observations, with no live mouse input."""

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scarlet_gambit.gui.controller import GuiController
from scarlet_gambit.runner.coffee import CoffeeAssistant, CoffeePlan, CoffeeSession
from scarlet_gambit.runner.input_driver import (
    FakeInputSink, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, Win32InputDriver,
)
from scarlet_gambit.vision.coffee import CoffeeFrame, read_coffee_frame, read_gauge, read_order
from scarlet_gambit.vision.coffee_menu import (
    DAILY_LEVELS, LEVELS, PEAK, level_center, menu_action, read_peak_quantity,
    read_peak_summary, read_settlement,
)
from tests.test_input_ocr_seam import _FakeWin32Env


ORDER = ("wine", "large", "caramel", "cream")


def menu_picture():
    screen = np.zeros((1080, 1920, 3), dtype=np.uint8)
    screen[103:141, 88:254] = 242
    screen[903:906, 1530:1800] = screen[958:961, 1530:1800] = 224
    screen[921:942, 1624:1709:3] = 237
    return screen


def menu_text(level, **other):
    names = {"workshop": "咖啡工坊", "daily": "日常营业", "ticket": level.zh,
             "peak": "峰值营业", "cost": str(level.cost),
             "stage": level.zh, "start": "开始制作", **other}
    return {key: {"text": value} for key, value in names.items()}


def panel(*selected, stage="beans", order=ORDER):
    return CoffeeFrame(stage, order, frozenset(selected), ready=bool(selected) or stage == "extras")


def heat(y=795):
    return CoffeeFrame("heat", ORDER, position=y, target=449)


class TestCoffeeWorkflow(unittest.TestCase):
    def setUp(self):
        self.plan = CoffeePlan()
        self.now = 0

    def observe(self, frame, count=2):
        actions = []
        for _ in range(count):
            self.now += 0.06
            action = self.plan.next(frame, self.now)
            if action.kind != "wait":
                actions.append((action.kind, action.item))
        return actions

    def prepare_heat(self):
        self.assertEqual(self.observe(panel("wine", "large")), [("click", "next")])
        self.assertEqual(self.observe(panel("caramel", "cream", stage="extras")), [("click", "next")])

    def test_no_repeat_until_visible_selection_and_no_extra_ingredient(self):
        self.assertEqual(self.observe(panel(), 1), [])
        self.assertEqual(self.observe(panel(), 8), [("click", "wine")])
        self.assertEqual(self.observe(panel("wine"), 6), [("click", "large")])
        self.assertEqual(self.observe(panel("wine", "large"), 5), [("click", "next")])
        self.assertEqual(self.observe(panel(stage="extras"), 6), [("click", "caramel")])
        self.assertEqual(self.observe(panel("caramel", stage="extras")), [("click", "cream")])
        self.assertEqual(self.observe(panel("cream", "caramel", stage="extras"), 5), [("click", "next")])

    def test_missed_click_retries_only_when_the_same_order_and_choices_are_visible(self):
        self.assertEqual(self.observe(panel()), [("click", "wine")])
        self.now += 1
        self.assertEqual(self.observe(CoffeeFrame()), [])
        self.assertEqual(self.observe(panel(order=("fruit",))), [])
        self.assertEqual(self.observe(panel("wood")), [])
        self.assertEqual(self.observe(panel(), 1), [])
        self.assertEqual(self.observe(panel(), 2), [("click", "wine")])
        self.now += 1
        self.assertEqual(self.observe(panel(), 3), [("click", "wine")])
        self.now += 1
        self.assertEqual(self.observe(panel(), 5), [])
        self.assertEqual(self.observe(panel("wine")), [("click", "large")])

    def test_next_retry_requires_enabled_button_and_cannot_cross_pages(self):
        correct = panel("wine", "large")
        self.assertEqual(self.observe(correct), [("click", "next")])
        self.now += 1
        self.assertEqual(self.observe(CoffeeFrame("beans", ORDER, correct.selected)), [])
        self.assertEqual(self.observe(correct), [("click", "next")])
        self.assertEqual(self.observe(panel(stage="extras")), [("click", "caramel")])
        self.now += 1
        self.assertEqual(self.observe(correct), [])
        self.assertEqual(self.observe(panel("caramel", stage="extras")), [("click", "cream")])

    def test_bean_only_skips_cup_and_toppings(self):
        order = ("wood",)
        self.assertEqual(self.observe(panel(order=order)), [("click", "wood")])
        self.assertEqual(self.observe(panel("wood", order=order)), [("click", "next")])
        self.assertEqual(self.observe(panel(stage="extras", order=order)), [("click", "next")])

    def test_direct_service_waits_for_a_clean_new_order_after_extras(self):
        first = ("fruit",)
        self.assertEqual(self.observe(panel("fruit", order=first)), [("click", "next")])
        self.assertEqual(self.observe(panel(stage="extras", order=first)), [("click", "next")])
        fresh = panel(order=("wood",))
        self.assertFalse(self.observe(fresh))
        self.now += 1
        self.assertFalse(self.observe(panel("wood", order=("wood",))))
        self.assertFalse(self.plan.served_directly)
        self.assertFalse(self.observe(fresh, 1))
        self.assertEqual(self.observe(fresh, 1), [("click", "wood")])
        self.assertTrue(self.plan.served_directly)

    def test_identical_tickets_can_follow_direct_service_but_not_skip_extras(self):
        order = ("wine",)
        self.assertEqual(self.observe(panel("wine", order=order)), [("click", "next")])
        self.now += 1
        self.assertFalse(self.observe(panel(order=order)))
        self.assertFalse(self.plan.served_directly)
        self.assertEqual(self.observe(panel(stage="extras", order=order)), [("click", "next")])
        self.now += 1
        self.assertEqual(self.observe(panel(order=order)), [("click", "wine")])

    def test_does_not_advance_with_conflicting_selection_changed_order_or_disabled_button(self):
        self.assertEqual(self.observe(panel("fruit")), [])
        self.assertEqual(self.observe(CoffeeFrame("beans", ORDER, frozenset(ORDER[:2]))), [])
        self.assertEqual(self.observe(panel("wine", "large")), [("click", "next")])
        self.assertEqual(self.observe(panel(stage="extras", order=("wine", "small"))), [])
        self.assertEqual(self.observe(panel("water", stage="extras")), [])
        self.assertEqual(self.observe(heat()), [])

    def test_wait_for_the_requested_cup_when_the_wrong_size_is_highlighted(self):
        order = ("wood", "medium", "vanilla", "cream")
        self.assertEqual(self.observe(panel("wood", order=order)), [("click", "medium")])
        self.assertEqual(self.observe(panel("wood", "large", order=order), 6), [])
        self.assertEqual(self.observe(panel("wood", "medium", order=order)), [("click", "next")])

    def test_requires_current_order_and_confirmed_pages_before_holding(self):
        self.assertEqual(self.observe(heat()), [])
        self.assertEqual(self.observe(panel(stage="extras")), [])
        self.assertEqual(self.observe(CoffeeFrame("beans", ("wine", "unknown"))), [])
        self.assertEqual(self.observe(CoffeeFrame("beans", ("wine", "wood"))), [])
        self.prepare_heat()
        self.assertEqual(self.observe(heat(), 4), [("hold", "heat")])
        self.assertEqual(self.observe(heat(510)), [])
        self.assertEqual(self.observe(heat(452), 4), [("release", "heat")])
        self.assertEqual(self.observe(heat()), [])
        self.assertEqual(self.observe(panel(order=("fruit",))), [("click", "fruit")])

    def test_frothing_tracks_moving_pointer_and_ends_on_unknown_picture(self):
        self.prepare_heat()
        self.observe(heat())
        self.observe(heat(448))
        def foam(y):
            return CoffeeFrame("froth", ORDER, position=y, target=460)
        self.assertEqual(self.observe(foam(350)), [])
        self.assertEqual(self.observe(foam(510)), [("hold", "froth")])
        self.assertEqual(self.observe(foam(450)), [("release", "froth")])
        self.assertEqual(self.observe(foam(500)), [("hold", "froth")])
        self.assertEqual(self.observe(CoffeeFrame(), 1), [("release", "froth")])
        self.assertEqual(self.observe(CoffeeFrame("complete"), 1), [("stop", "complete")])

    def test_froth_can_follow_confirmed_cream_when_the_gauge_is_skipped(self):
        foam = CoffeeFrame("froth", position=655, target=470)
        self.assertFalse(self.observe(foam))
        self.assertEqual(self.observe(panel("wine", "large")), [("click", "next")])
        self.assertFalse(self.observe(foam))
        self.assertEqual(self.observe(panel("caramel", stage="extras")), [("click", "cream")])
        self.assertFalse(self.observe(foam))
        self.assertEqual(self.observe(panel("caramel", "cream", stage="extras")), [("click", "next")])
        self.assertFalse(self.observe(foam, 1))
        self.assertEqual(self.observe(foam, 1), [("hold", "froth")])
        self.assertEqual(self.observe(CoffeeFrame("froth", position=469, target=470)), [("release", "froth")])
        self.assertEqual(self.observe(panel(order=("wood",))), [("click", "wood")])

    def test_direct_frothing_rejects_non_cream_orders(self):
        self.observe(panel("wine", order=("wine",)))
        self.observe(panel(stage="extras", order=("wine",)))
        self.assertFalse(self.observe(CoffeeFrame("froth", position=655, target=470)))

    def test_interruption_and_stalled_gauge_release_without_second_press(self):
        self.prepare_heat()
        self.observe(heat())
        self.now += 2
        self.assertEqual(self.observe(heat(), 5), [("release", "heat")])
        self.assertEqual(self.observe(panel("wine", "large")), [("click", "next")])
        self.observe(panel("cream", "caramel", stage="extras"))
        self.observe(heat())
        self.assertEqual(self.observe(CoffeeFrame(), 1), [("release", "heat")])
        self.assertEqual(self.observe(heat()), [])


class TestCoffeeVision(unittest.TestCase):
    def test_start_requires_workshop_stage_and_enabled_make_button(self):
        reader, screen = Mock(), menu_picture()
        for i, level in enumerate(DAILY_LEVELS):
            self.assertEqual(level_center(level), (252, 249 + i * 107))
            reader.recognize_lines_batch.return_value = menu_text(level)
            self.assertEqual(menu_action(reader, screen, level), "start")
            reader.recognize_lines_batch.return_value = menu_text(level, stage=DAILY_LEVELS[i-1].zh)
            self.assertEqual(menu_action(reader, screen, level), "select")
        for key, value in (("workshop", ""), ("ticket", "入门指南"), ("daily", "峰值营业"), ("cost", "2"), ("start", "领取奖励"),
                           ("start", "重新挑战"), ("start", "")):
            reader.recognize_lines_batch.return_value = menu_text(level, **{key: value})
            self.assertFalse(menu_action(reader, screen, level))
        reader.recognize_lines_batch.return_value = menu_text(level)
        for ys, xs in [(slice(901, 907), slice(1530, 1800)), (slice(916, 948), slice(1622, 1713)),
                       (slice(103, 141), slice(88, 254))]:
            blocked = screen.copy()
            blocked[ys, xs] = 0
            self.assertFalse(menu_action(reader, blocked, level))

    def test_reward_needs_full_layout_free_time_cost_and_balance(self):
        reader, screen = Mock(), menu_picture()
        screen[973:1005, 1174:1224] = 185
        names = dict(title="营业完成", skip="跳过并退出", retry="重新挑战",
                     claim="领取奖励", cost="20", label="消耗：", free="20/300")

        def read(**overrides):
            reader.recognize_lines_batch.return_value = {
                k: {"text": value} for k, value in {**names, **overrides}.items()
            }
            return read_settlement(reader, screen, DAILY_LEVELS[-1])

        self.assertIsNone(read())
        with patch("scarlet_gambit.vision.coffee_menu.read_coffee_frame", return_value=CoffeeFrame("complete")):
            self.assertEqual(read(), ("claim", 20))
            for level in LEVELS:
                read(cost=str(level.cost), quantity="1/8")
                self.assertEqual(read_settlement(reader, screen, level), ("claim", 20))
                read(cost=str(level.cost + 1))
                self.assertIsNone(read_settlement(reader, screen, level))
            for key in names:
                self.assertIsNone(read(**{key: ""}))
            for changed in (dict(free="19/300"), dict(free="220"), dict(free="220/800"),
                            dict(cost="200"), dict(cost="2O"), dict(claim="补充行程"), dict(title="充值")):
                self.assertIsNone(read(**changed))
            self.assertEqual(read(claim="", free="0/300", exit="退出", retry_after="重新挑战"), ("received", 0))
            screen[973:1005, 1174:1224] = 64
            self.assertIsNone(read())

    def test_peak_score_and_quantity_are_different_from_a_single_claim(self):
        reader, screen = Mock(), menu_picture()
        screen[523:527, 786:805] = 220
        screen[973:1005, 1174:1224] = 210
        def set_text(**labels):
            reader.recognize_lines_batch.return_value = {k: {"text": v} for k, v in labels.items()}

        score = dict(title="营业完成", score="经营评分", orders="完成订单数量", time="完成时间",
                     more="点击空白处继续", amount="4170", count="20", elapsed="1:24")
        payout = dict(title="营业完成", skip="跳过并退出", retry="重新挑战",
                      claim="领取奖励", label="消耗：", free="181/300")
        with patch("scarlet_gambit.vision.coffee_menu.read_coffee_frame", return_value=CoffeeFrame("complete")):
            set_text(**score)
            self.assertEqual(read_peak_summary(reader, screen), (4170, 20, "1:24"))
            self.assertIsNone(read_peak_quantity(reader, screen))
            for key in score:
                set_text(**{**score, key: ""})
                self.assertIsNone(read_peak_summary(reader, screen))
            for selected in range(8, 0, -1):
                set_text(**payout, quantity=f"{selected}/8", cost=str(selected * 2))
                self.assertEqual(read_peak_quantity(reader, screen), (selected, 8))
                self.assertEqual(read_settlement(reader, screen, PEAK), ("claim", 181) if selected == 1 else None)
            for qty, cost in (("8/8", "2"), ("1/8", "16"), ("9/8", "18"), ("1", "2"), ("", "2")):
                set_text(**payout, quantity=qty, cost=cost)
                self.assertIsNone(read_peak_quantity(reader, screen))
                self.assertIsNone(read_settlement(reader, screen, PEAK))
            set_text(**payout, quantity="8/8", cost="16")
            screen[522:528, 786:805] = 0
            self.assertIsNone(read_peak_quantity(reader, screen))

    def test_two_guests_do_not_mix_and_an_unreadable_extra_invalidates_the_ticket(self):
        # Synthetic fruit bag, two separate ticket rings and a second guest's extra.
        picture = np.full((1080, 1920, 3), 25, dtype=np.uint8)
        for y in (265, 434):
            picture[y + 43:y + 45, 195:206] = 180
            picture[y - 33:y + 33, 181:221] = (176, 111, 48)
            picture[y - 33:y - 19, 184:222] = (222, 177, 102)
            picture[y + 17:y + 33, 177:225] = (96, 67, 38)
            picture[y - 13:y + 15, 191:211] = (205, 130, 72)
        picture[408:454, 288:315] = 224
        self.assertEqual(read_order(picture), ("fruit",))
        picture[308:310, 296:308] = 180
        self.assertEqual(read_order(picture), ())
        picture[242:289, 290:319] = (210, 0, 220)
        self.assertEqual(read_order(picture), ())

    def test_unrelated_picture_or_bare_gauge_never_authorizes_actions(self):
        for shape in ((720, 1280, 3), (1080, 1920, 3), (1200, 1920, 3)):
            picture = np.zeros(shape, dtype=np.uint8)
            self.assertEqual(read_coffee_frame(picture).stage, "unknown")
            picture[442:457, 1261:1295] = 46
            self.assertEqual(read_coffee_frame(picture).stage, "unknown")

    def test_heat_target_and_fill_measured_independently(self):
        picture = np.full((1080, 1920, 3), 12, dtype=np.uint8)
        picture[442:457, 1261:1295] = 46
        picture[602:792, 1261:1295] = (231, 200, 144)
        y, target = read_gauge(picture, "heat")
        self.assertAlmostEqual(y, 602, delta=2)
        self.assertAlmostEqual(target, 449, delta=2)
        self.assertIsNone(read_gauge(picture, "froth"))
        picture[602:792, 1261:1295] = 12
        picture[748:751, 1280:1294] = 246
        self.assertEqual(read_gauge(picture, "heat"), (795, 449))

    def test_froth_detects_a_forked_pointer_instead_of_a_brighter_reflection(self):
        picture = np.full((1080, 1920, 3), 12, dtype=np.uint8)
        picture[409:514, 1261:1295] = (162, 138, 92)
        picture[435:488, 1261:1295] = (235, 208, 146)
        gold = (255, 247, 204)
        picture[690:703, 1214:1261] = gold
        self.assertIsNone(read_gauge(picture, "froth"))
        for i in range(-22, 23):
            x = 1260 - abs(i)
            picture[450+i, x-3:x+3] = gold
            if abs(i) <= 5:
                picture[450+i, 1215+abs(i)*4:1248-abs(i)] = gold
        self.assertEqual(read_gauge(picture, "froth"), (450, 461))


class TestCoffeeSafety(unittest.TestCase):
    def test_focus_that_settles_after_window_minimizes_is_not_reported_as_a_failure(self):
        first = {"found": True, "focused": False, "hwnd": 200, "width": 1920, "height": 1080}
        def factory(*args):
            class Runner:
                def run(self):
                    pass
            return Runner()

        with tempfile.TemporaryDirectory() as root, patch(
            "scarlet_gambit.gui.controller.detect_game_window",
            side_effect=[first, {**first, "focused": True}],
        ):
            gui = GuiController(enable_hotkeys=False, enable_env_monitor=False, runner_factory=factory,
                                focus_window_fn=lambda _: False, settings_path=Path(root) / "settings.json")
            try:
                gui.update_config({"activity": "coffee", "dry_run": False, "auto_focus_game": True})
                self.assertTrue(gui.start_runner(coffee_level="theory")["ok"])
                logs = gui.get_state_snapshot()["logs"]
                self.assertFalse(any("未能自动置顶" in row["message"] for row in logs))
            finally:
                gui.shutdown()

    def test_start_is_once_only_and_a_changed_second_reading_cancels_it(self):
        screen = menu_picture()

        for enabled, dry, second, count in (
            (True, False, "开始制作", 1), (True, False, "领取奖励", 0),
            (True, True, "开始制作", 0), (False, False, "开始制作", 0),
        ):
            stop, driver = threading.Event(), FakeInputSink()
            labels = iter(("开始制作", second))

            class Source:
                captures = 0

                def capture_rgb(self):
                    self.captures += 1
                    if self.captures >= 3:
                        stop.set()
                    return screen

                def recognize_lines_batch(self, rgb, rois, min_score):
                    return menu_text(DAILY_LEVELS[-1], start=next(labels))

                def close(self):
                    pass

            source = Source()
            source.ocr = source.rapid = source
            CoffeeAssistant(source, driver, dry_run=dry, session=CoffeeSession(DAILY_LEVELS[-1]) if enabled else None, stop_event=stop).run()
            self.assertEqual(driver.physical_clicks, [(1667, 932)] * count)

    def test_ticket_selection_needs_two_matching_detail_frames_no_repeat(self):
        for level in DAILY_LEVELS:
            for switched in (True, False):
                driver, source = FakeInputSink(), Mock()
                source.capture_rgb.return_value = menu_picture()
                choice = menu_text(level, stage="另一关")
                target = menu_text(level)
                source.ocr.rapid.recognize_lines_batch.side_effect = [choice, choice, choice, target] + (
                    [target] if switched else [choice] * 6
                )
                assistant = CoffeeAssistant(source, driver, dry_run=False)
                with patch.object(assistant.stop, "wait", return_value=False):
                    self.assertEqual(assistant._enter_level(level), switched)
                self.assertEqual(driver.physical_clicks, [level_center(level)] + ([(1667, 932)] if switched else []))

    def test_tab_switch_and_peak_require_menu_price_and_enabled_button(self):
        daily = menu_picture()
        peak = np.zeros_like(daily)
        peak[103:141, 336:506] = 234
        peak[925:952, 1470:1575] = 246
        for level, before, after, tab, button in (
                (PEAK, daily, peak, (419, 123), (1644, 941)),
                (DAILY_LEVELS[0], peak, daily, (175, 123), (1667, 932))):
            driver, source = FakeInputSink(), Mock()
            source.capture_rgb.side_effect = [before, before, before, after, after]
            source.ocr.rapid.recognize_lines_batch.return_value = menu_text(level)
            assistant = CoffeeAssistant(source, driver, dry_run=False)
            with patch.object(assistant.stop, "wait", return_value=False):
                self.assertTrue(assistant._enter_level(level))
            self.assertEqual(driver.physical_clicks, [tab, button])
        reader = Mock()
        reader.recognize_lines_batch.return_value = menu_text(PEAK, cost="20")
        self.assertFalse(menu_action(reader, peak, PEAK))
        reader.recognize_lines_batch.return_value = menu_text(PEAK)
        self.assertFalse(menu_action(reader, peak + daily, PEAK))
        peak[925:952, 1470:1575] = 0
        self.assertFalse(menu_action(reader, peak, PEAK))

    def test_session_claim_once_only_after_brewing_and_verify_debit(self):
        done = CoffeeFrame("complete")
        making = [panel("wine", "large")]*2 + [panel("caramel", "cream", stage="extras")]*2
        making += [heat(), heat(), heat(448)]
        eligible, received = ("claim", 40), ("received", 36)
        for session, frames, readings, clicks, stage in (
            (None, making, [], 0, "complete"),
            (CoffeeSession(LEVELS[1]), making, [], 0, "complete"),
            (CoffeeSession(LEVELS[1], True), [], [], 0, "unclaimed"),
            (CoffeeSession(LEVELS[1], True), making, [eligible, None]*5, 0, "unclaimed"),
            (CoffeeSession(LEVELS[1], True), making, [None, eligible, eligible, received], 1, "claimed"),
            (CoffeeSession(LEVELS[1], True), making, [eligible]*14, 1, "uncertain"),
            (CoffeeSession(LEVELS[1], True), making, [eligible]*2 + [("received", 40)]*12, 1, "uncertain"),
        ):
            driver, source, statuses = FakeInputSink(), Mock(), []
            assistant = CoffeeAssistant(source, driver, session=session, dry_run=False,
                                        on_telemetry=lambda data: statuses.append(data["coffee"]["stage"]))
            with patch.object(assistant, "_enter_level", return_value=True), \
                    patch.object(assistant.stop, "wait", return_value=False), \
                    patch("scarlet_gambit.runner.coffee.read_coffee_frame", side_effect=frames + [done]), \
                    patch("scarlet_gambit.runner.coffee.read_settlement", side_effect=readings):
                assistant.run()
            self.assertEqual(driver.physical_clicks.count((1299, 989)), clicks)
            self.assertEqual(statuses[-1], stage)
            self.assertIsNone(assistant.session)

    def test_interrupted_menu_read_never_starts_or_claims(self):
        stop, source, driver = threading.Event(), Mock(), FakeInputSink()
        source.capture_rgb.return_value = menu_picture()
        def read(*args, **kwargs):
            stop.set()
            return menu_text(DAILY_LEVELS[-1])
        source.ocr.rapid.recognize_lines_batch.side_effect = read
        CoffeeAssistant(source, driver, session=CoffeeSession(DAILY_LEVELS[-1], True),
                        dry_run=False, stop_event=stop).run()
        self.assertFalse(driver.actions)

    def test_stop_during_second_reward_check_prevents_claim(self):
        stop, source, driver = threading.Event(), Mock(), FakeInputSink()
        assistant = CoffeeAssistant(source, driver, dry_run=False, stop_event=stop)
        def final_read(*_args):
            stop.set()
            return "claim", 25

        reads = iter((lambda: ("claim", 25), final_read))
        with patch.object(stop, "wait", return_value=False), patch(
                "scarlet_gambit.runner.coffee.read_settlement", side_effect=lambda *_: next(reads)()):
            with self.assertRaises(InterruptedError):
                assistant._claim_once(CoffeeSession(DAILY_LEVELS[-1], True))
        self.assertFalse(driver.actions)

    def test_peak_off_never_advances_score_and_quantities_must_decrease_by_one(self):
        score = (4170, 20, "1:24")
        skip_summary, minus, claim = (960, 825), (795, 525), (1299, 989)
        for allowed, dry, counts, expected in (
            (False, False, [], []),
            (True, True, [], []),
            (True, False, [(3, 8), (3, 8)], [skip_summary, minus]),
            (True, False, [(3, 8), (1, 8)], [skip_summary, minus]),
            (True, False, [(2, 8), (1, 9)], [skip_summary, minus]),
            (True, False, [(3, 8), (2, 8), (1, 8)], [skip_summary, minus, minus, claim]),
        ):
            driver = FakeInputSink()
            assistant = CoffeeAssistant(Mock(), driver, dry_run=dry)
            with patch.object(assistant.stop, "wait", return_value=False), \
                    patch("scarlet_gambit.runner.coffee.read_peak_summary", return_value=score), \
                    patch("scarlet_gambit.runner.coffee.read_peak_quantity",
                          side_effect=[n for n in counts for _ in range(2)]), \
                    patch("scarlet_gambit.runner.coffee.read_settlement",
                          side_effect=[("claim", 80), ("claim", 80), ("received", 78)]):
                assistant._claim_once(CoffeeSession(PEAK, allowed))
            self.assertEqual(driver.physical_clicks, expected)

    def test_workshop_starts_in_live_mode_and_preserves_the_card_mode(self):
        with tempfile.TemporaryDirectory() as root:
            gui = GuiController(enable_hotkeys=False, enable_env_monitor=False,
                                settings_path=Path(root) / "settings.json")
            try:
                for hints in (True, False, True):
                    gui.update_config({"dry_run": hints})
                    coffee = gui.update_config({"activity": "coffee"})
                    self.assertFalse(coffee["dry_run"])
                    self.assertFalse(gui.is_runner_active())
                    self.assertEqual(coffee["claim_rewards_mode"], "off")
                    gui.update_config({"activity": "coffee"})
                    self.assertEqual(gui.update_config({"activity": "cards"})["dry_run"], hints)
            finally:
                gui.shutdown()

    def test_session_permission_does_not_follow_a_hotkey_or_card_setting(self):
        seen = []
        def factory(*_args):
            class Runner:
                def run(self):
                    seen.append(gui.get_state_snapshot()["telemetry"].get("coffee_session"))
            return Runner()

        with tempfile.TemporaryDirectory() as root:
            gui = GuiController(enable_hotkeys=False, enable_env_monitor=False, runner_factory=factory,
                                settings_path=Path(root) / "settings.json")
            try:
                gui.update_config({"dry_run": True, "auto_focus_game": False, "claim_rewards_mode": "drain"})
                gui.update_config({"activity": "coffee"})
                with patch("scarlet_gambit.gui.controller.detect_game_window", return_value={"found": False}):
                    for start in (lambda: gui.start_runner(coffee_level="milk", coffee_claim=True),
                                  gui.toggle_runner, lambda: gui.start_runner(coffee_level="peak")):
                        self.assertTrue(start()["ok"])
                        thread = gui._runner_thread
                        if thread:
                            thread.join(2)
                        self.assertFalse(gui.is_runner_active())
                self.assertEqual(seen, [{"level": "milk", "claim": True}, None, {"level": "peak", "claim": False}])
            finally:
                gui.shutdown()

    def test_only_explicit_session_start_clears_the_control_window(self):
        events = []

        def factory(*args):
            class Runner:
                def run(self):
                    events.append("run")
            return Runner()

        with tempfile.TemporaryDirectory() as root:
            gui = GuiController(enable_hotkeys=False, enable_env_monitor=False, runner_factory=factory,
                                minimize_window_fn=lambda: events.append("minimize"),
                                settings_path=Path(root) / "settings.json")
            try:
                gui.update_config({"activity": "coffee", "dry_run": False, "auto_focus_game": False})
                self.assertTrue(gui.start_runner(coffee_level="theory")["ok"])
            finally:
                gui.shutdown()
        self.assertEqual(events, ["minimize", "run"])

    def test_manual_stage_start_is_rejected_for_cards_or_dry_run(self):
        with tempfile.TemporaryDirectory() as root:
            gui = GuiController(enable_hotkeys=False, enable_env_monitor=False,
                                settings_path=Path(root) / "settings.json")
            try:
                gui.update_config({"activity": "cards", "dry_run": False})
                self.assertEqual(gui.start_runner(coffee_level="theory")["error"], "coffee_live_required")
                gui.update_config({"activity": "coffee", "dry_run": True})
                self.assertEqual(gui.start_runner(coffee_level="theory")["error"], "coffee_live_required")
                for bad in ({"coffee_level": "unknown"}, {"coffee_claim": True},
                            {"coffee_level": "theory", "coffee_claim": "true"},
                            {"coffee_level": "theory", "coffee_claim": 1}):
                    self.assertEqual(gui.start_runner(**bad)["error"], "invalid_coffee_session")
                self.assertEqual([item["id"] for item in gui.get_meta()["coffee"]["levels"]],
                                 [level.id for level in LEVELS])
                self.assertFalse(gui.is_runner_active())
            finally:
                gui.shutdown()

    def test_focus_switch_during_loading_discards_capture_then_waits_for_game(self):
        stop = threading.Event()
        states = []

        class LoadingDriver(FakeInputSink):
            checks = 0

            def is_game_focused(self):
                self.checks += 1
                return self.checks not in (2, 3)

        class Source:
            captures = 0

            def capture_rgb(self):
                self.captures += 1
                if self.captures == 2:
                    stop.set()
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def close(self):
                pass

        source, driver = Source(), LoadingDriver()
        CoffeeAssistant(source, driver, dry_run=False, stop_event=stop,
                        on_telemetry=lambda d: states.append(d["screen_state"])).run()
        self.assertEqual(source.captures, 2)
        self.assertIn("paused_unfocused", states)
        self.assertFalse(driver.actions)

    def test_click_coordinates_and_shutdown_release_across_observations(self):
        driver = FakeInputSink()
        assistant = CoffeeAssistant(None, driver, dry_run=False)
        for i, frame in enumerate([panel(), panel("wine"), panel("wine", "large"),
                                   panel(stage="extras"), panel("caramel", stage="extras"),
                                   panel("caramel", "cream", stage="extras"), heat()]):
            assistant.step_once(frame, i)
            assistant.step_once(frame, i + 0.05)
        self.assertEqual(driver.physical_clicks, [
            (1651, 271), (1796, 497), (1650, 989), (1796, 497), (1506, 723), (1650, 989),
        ])
        self.assertEqual(driver.actions[-1].kind, "down")
        assistant.close()
        self.assertEqual(driver.actions[-1].kind, "up")

    def test_dry_run_never_sends_input(self):
        driver = FakeInputSink()
        assistant = CoffeeAssistant(None, driver, dry_run=True)
        frames = [panel(), panel("wine"), panel("wine", "large"),
                  panel("cream", "caramel", stage="extras"), heat(), heat(446)]
        for i, frame in enumerate(frames):
            assistant.step_once(frame, i)
            assistant.step_once(frame, i + 0.1)
        assistant.close()
        self.assertFalse(driver.actions)

    def test_stop_and_focus_loss_inside_mouse_hold_always_release(self):
        env = _FakeWin32Env()
        stop = threading.Event()
        with patch.dict(sys.modules, {"win32gui": env.win32gui, "win32process": env.win32process}), \
                patch("ctypes.WinDLL", return_value=env.user32, create=True):
            driver = Win32InputDriver(env.hwnd, stop_event=stop)
            with self.assertRaises(InterruptedError):
                with driver.hold(1726, 895, "heat"):
                    env.fg_hwnd = 0
                    stop.set()
                    driver.check_failsafe()
        self.assertEqual(env.send_flags, [MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP])

    @patch("scarlet_gambit.gui.controller.detect_game_window", return_value={"found": False})
    def test_gui_defaults_to_cards_and_locks_activity_during_run(self, _detect):
        with tempfile.TemporaryDirectory() as root:
            ready = threading.Event()
            def factory(cfg, hwnd, logger, on_telemetry, stop_event):
                class Runner:
                    def run(self):
                        if cfg.activity == "coffee":
                            ready.set()
                        stop_event.wait(2)
                return Runner()
            gui = GuiController(enable_hotkeys=False, enable_env_monitor=False,
                                settings_path=Path(root) / "settings.json", runner_factory=factory)
            try:
                self.assertEqual(gui.update_config({"activity": "other"})["activity"], "cards")
                self.assertEqual(gui.update_config({"activity": "coffee"})["activity"], "coffee")
                self.assertTrue(gui.start_runner()["ok"])
                self.assertTrue(ready.wait(1))
                self.assertEqual(gui.update_config({"activity": "cards"})["activity"], "coffee")
            finally:
                gui.shutdown()


class TestCoffeeLoop(unittest.TestCase):
    def test_session_rounds_validation(self):
        for kwargs in ({"rounds": 0}, {"rounds": -1}, {"rounds": 151}, {"rounds": "2"},
                       {"rounds": True}, {"rounds": 2, "claim": False}):
            with self.assertRaises(ValueError):
                CoffeeSession(DAILY_LEVELS[-1], **kwargs)
        self.assertEqual(CoffeeSession(DAILY_LEVELS[-1]).rounds, 1)
        self.assertEqual(CoffeeSession(DAILY_LEVELS[-1], True, 15).rounds, 15)

    def _frames(self, rounds):
        making = ([panel("wine", "large")] * 2
                  + [panel("caramel", "cream", stage="extras")] * 2
                  + [heat(), heat(), heat(448)])
        return (making + [CoffeeFrame("complete")]) * rounds

    def test_continuous_loop_claims_until_stamina_is_insufficient(self):
        readings = [
            ("claim", 60), ("claim", 60), ("received", 40),
            ("received", 40),
            ("claim", 40), ("claim", 40), ("received", 20),
            ("received", 20),
            ("claim", 20), ("claim", 20), ("received", 0),
        ]
        driver, source, statuses = FakeInputSink(), Mock(), []
        assistant = CoffeeAssistant(
            source, driver, dry_run=False, session=CoffeeSession(DAILY_LEVELS[-1], True, 5),
            on_telemetry=lambda data: statuses.append(data["coffee"]["stage"]),
        )
        with patch.object(assistant, "_enter_level", return_value=True) as enter, \
                patch.object(assistant.stop, "wait", return_value=False), \
                patch("scarlet_gambit.runner.coffee.read_coffee_frame", side_effect=self._frames(3)), \
                patch("scarlet_gambit.runner.coffee.read_settlement", side_effect=readings), \
                patch("scarlet_gambit.runner.coffee.menu_action", return_value="start"):
            assistant.run()
        self.assertEqual(enter.call_count, 3)
        self.assertEqual(driver.physical_clicks.count((1299, 989)), 3)
        self.assertEqual(driver.physical_clicks.count((706, 990)), 2)
        self.assertEqual(statuses.count("claimed"), 3)
        self.assertEqual(statuses[-1], "stamina_empty")

    def test_loop_stops_after_configured_rounds(self):
        readings = [
            ("claim", 100), ("claim", 100), ("received", 80),
            ("received", 80),
            ("claim", 80), ("claim", 80), ("received", 60),
        ]
        driver, source, statuses = FakeInputSink(), Mock(), []
        assistant = CoffeeAssistant(
            source, driver, dry_run=False, session=CoffeeSession(DAILY_LEVELS[-1], True, 2),
            on_telemetry=lambda data: statuses.append(data["coffee"]["stage"]),
        )
        with patch.object(assistant, "_enter_level", return_value=True) as enter, \
                patch.object(assistant.stop, "wait", return_value=False), \
                patch("scarlet_gambit.runner.coffee.read_coffee_frame", side_effect=self._frames(2)), \
                patch("scarlet_gambit.runner.coffee.read_settlement", side_effect=readings), \
                patch("scarlet_gambit.runner.coffee.menu_action", return_value="start"):
            assistant.run()
        self.assertEqual(enter.call_count, 2)
        self.assertEqual(driver.physical_clicks.count((1299, 989)), 2)
        self.assertEqual(driver.physical_clicks.count((706, 990)), 1)
        self.assertEqual(statuses[-1], "loop_done")

    def test_uncertain_claim_stops_loop_without_another_round(self):
        readings = [("claim", 60), ("claim", 60)] + [("claim", 60)] * 12
        driver, source, statuses = FakeInputSink(), Mock(), []
        assistant = CoffeeAssistant(
            source, driver, dry_run=False, session=CoffeeSession(DAILY_LEVELS[-1], True, 5),
            on_telemetry=lambda data: statuses.append(data["coffee"]["stage"]),
        )
        with patch.object(assistant, "_enter_level", return_value=True) as enter, \
                patch.object(assistant.stop, "wait", return_value=False), \
                patch("scarlet_gambit.runner.coffee.read_coffee_frame", side_effect=self._frames(1)), \
                patch("scarlet_gambit.runner.coffee.read_settlement", side_effect=readings):
            assistant.run()
        self.assertEqual(enter.call_count, 1)
        self.assertEqual(driver.physical_clicks.count((1299, 989)), 1)
        self.assertEqual(driver.physical_clicks.count((706, 990)), 0)
        self.assertEqual(statuses[-1], "uncertain")

    def test_leave_settlement_requires_confirmed_result_and_menu(self):
        driver, source = FakeInputSink(), Mock()
        assistant = CoffeeAssistant(source, driver, dry_run=False,
                                    session=CoffeeSession(DAILY_LEVELS[-1], True, 2))
        assistant._last_balance = 80
        with patch.object(assistant.stop, "wait", return_value=False), \
                patch("scarlet_gambit.runner.coffee.read_settlement", return_value=("received", 80)), \
                patch("scarlet_gambit.runner.coffee.menu_action", return_value="start"):
            self.assertTrue(assistant._leave_settlement(CoffeeSession(DAILY_LEVELS[-1], True, 2)))
        self.assertEqual(driver.physical_clicks, [(706, 990)])

        driver2 = FakeInputSink()
        assistant2 = CoffeeAssistant(Mock(), driver2, dry_run=False,
                                     session=CoffeeSession(DAILY_LEVELS[-1], True, 2))
        assistant2._last_balance = 80
        with patch("scarlet_gambit.runner.coffee.read_settlement", return_value=("claim", 80)):
            self.assertFalse(assistant2._leave_settlement(CoffeeSession(DAILY_LEVELS[-1], True, 2)))
        self.assertEqual(driver2.physical_clicks, [])

    def test_leave_settlement_stops_when_menu_is_not_confirmed(self):
        driver, source, statuses = FakeInputSink(), Mock(), []
        session = CoffeeSession(DAILY_LEVELS[-1], True, 2)
        assistant = CoffeeAssistant(source, driver, dry_run=False, session=session,
                                    on_telemetry=lambda data: statuses.append(data["coffee"]["stage"]))
        assistant._last_balance = 80
        clock = iter([0.0, 0.0, 9.0, 9.0, 9.0])
        with patch.object(assistant.stop, "wait", return_value=False), \
                patch("scarlet_gambit.runner.coffee.time.monotonic", side_effect=lambda: next(clock)), \
                patch("scarlet_gambit.runner.coffee.read_settlement", return_value=("received", 80)), \
                patch("scarlet_gambit.runner.coffee.menu_action", return_value=""):
            self.assertFalse(assistant._leave_settlement(session))
        self.assertEqual(driver.physical_clicks, [(706, 990)])
        self.assertEqual(statuses[-1], "menu_error")

    @patch("scarlet_gambit.gui.controller.detect_game_window", return_value={"found": False})
    def test_gui_validates_and_passes_coffee_rounds(self, _detect):
        seen = []

        def factory(*_args):
            class Runner:
                def run(self):
                    seen.append(gui.get_state_snapshot()["telemetry"].get("coffee_session"))
            return Runner()

        with tempfile.TemporaryDirectory() as root:
            gui = GuiController(enable_hotkeys=False, enable_env_monitor=False, runner_factory=factory,
                                settings_path=Path(root) / "settings.json")
            try:
                gui.update_config({"dry_run": True, "auto_focus_game": False})
                gui.update_config({"activity": "coffee"})
                for bad in ({"coffee_level": "theory", "coffee_claim": True, "coffee_rounds": 0},
                            {"coffee_level": "theory", "coffee_claim": True, "coffee_rounds": 2.0},
                            {"coffee_level": "theory", "coffee_claim": True, "coffee_rounds": "2"},
                            {"coffee_level": "theory", "coffee_claim": False, "coffee_rounds": 2},
                            {"coffee_level": "theory", "coffee_rounds": 2}):
                    self.assertEqual(gui.start_runner(**bad)["error"], "invalid_coffee_session")
                self.assertTrue(gui.start_runner(coffee_level="theory", coffee_claim=True, coffee_rounds=3)["ok"])
                thread = gui._runner_thread
                if thread:
                    thread.join(2)
                self.assertFalse(gui.is_runner_active())
            finally:
                gui.shutdown()
        self.assertEqual(seen, [{"level": "theory", "claim": True, "rounds": 3}])
