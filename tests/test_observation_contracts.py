"""Screen observations, decisions and confirmed actions must refer to the same slots."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image

from scarlet_gambit.data_loader import CardDatabase, load_all_locales
from scarlet_gambit.engine.models import OwnedInformant, ShopOffer
from scarlet_gambit.feedback.collector import AnomalyCollector
from scarlet_gambit.runner.assistant import FrameObservation, LiveWindowFrameSource, RunnerConfig, ScarletGambitAssistant
from scarlet_gambit.runner.input_driver import FakeInputSink
from scarlet_gambit.vision.cards_vision import HandVisionReader, load_rgb_image
from scarlet_gambit.vision.coordinates import SHOP_SLOT_BOXES, ViewportTransform, get_informant_slot_center
from scarlet_gambit.vision.shop_vision import CardIconBank, parse_shop_offers

try:
    from tests.test_runner_vision_seam import make_readable_hand_frame
except ImportError:
    from test_runner_vision_seam import make_readable_hand_frame


HAND = [("A", "snowflake"), ("K", "snowflake"), ("Q", "rose"), ("9", "feather"),
        ("8", "snowflake"), ("7", "moon"), ("4", "feather"), ("3", "rose")]


def table(cards=HAND, *, silver=(), unidentified=(), raised=(), width=110):
    frame = make_readable_hand_frame(cards, raised_slots=set(raised))
    left = 960 - 55 * len(cards)
    y, x = np.indices((174, 106))
    # Achromatic face with curved bright ridges and a darker base, no rank or suit.
    field = 0.5 + 0.5 * np.sin(x / 7 + 1.6 * np.sin(y / 14) + np.cos(x / 15 + y / 10))
    texture = (65 + 52 * field + 119 * field ** 12).astype(np.uint8)
    for i in [*silver, *unidentified]:
        start = left + 110 * i + 2
        top = 804 - (70 if i in raised else 0)
        face = frame[top:top + 174, start:start + 106]
        if i in silver:
            face[:] = texture[:, :, None]
        else:
            face[:50] = (235, 231, 230)
    if width != 110:
        row = frame[:, left:left + 110 * len(cards)].copy()
        frame[:] = (38, 22, 24)
        size = width * len(cards)
        frame[:, 960 - size // 2:960 + size // 2] = cv2.resize(row, (size, 1080))
    return frame


def line(text, x, y):
    return {"text": text, "words": [{"text": text, "x": x, "y": y, "w": 60, "h": 20}]}


def combat(rgb, count=8, *, plays=4, score=0):
    return FrameObservation(rgb, [
        line("回合 4/12", 1610, 60), line(f"我方：{score}", 1520, 145), line("对方：100", 1770, 145),
        line(f"出牌({plays})", 1190, 680), line("弃牌(0)", 660, 680), line("重置", 320, 805),
        line(f"{count}/{count}", 935, 995), line("46/54", 1560, 1000),
    ])


class Frames:
    def __init__(self, observation):
        self.frame = observation

    def capture(self, lang):
        return self.frame

    def close(self):
        pass


def runner(src, **kw):
    return ScarletGambitAssistant(RunnerConfig(save_unknown_cards=False, mc_samples=1, mc_seed=7,
                                               click_delay_ms=0, **kw), src, FakeInputSink(), logger=lambda _: None)


class ScreenGeometry(unittest.TestCase):
    def test_dark_card_table_is_distinct_from_black_bars_and_a_uniform_fade_is_not(self):
        vp = ViewportTransform(0, 0, 1600, 1000)
        client = np.zeros((1000, 1600, 3), np.uint8)
        client[50:950] = (8, 10, 14)
        client[100:900] = (30, 45, 65)
        self.assertIsNotNone(vp.verified_crop(client))
        client[:] = 9
        self.assertIsNone(vp.verified_crop(client))

    def test_capture_and_input_share_the_same_rectangle(self):
        for size in [(1920, 1200), (2560, 1080), (1920, 1080), (1280, 1024), (1366, 768), (2560, 1600)]:
            with self.subTest(size=size):
                w, h = size
                viewport = ViewportTransform(-1200, 31, w, h)
                client = Image.new("RGB", size)
                aw, ah = (w, h) if size == (1366, 768) else (min(w, round(h * 16/9)), min(h, round(w * 9/16)))
                x, y = (w-aw)//2, (h-ah)//2
                client.paste((175, 65, 91), (x, y, x+aw, y+ah))
                win = SimpleNamespace(GetClientRect=lambda _: (0, 0, w, h),
                                      ClientToScreen=lambda *_: (-1200, 31))
                source = LiveWindowFrameSource(hwnd=28)
                try:
                    with patch.dict(sys.modules, {"win32gui": win}), patch(
                        "PIL.ImageGrab.grab", return_value=client
                    ) as grab:
                        rgb = source.capture_rgb()
                    self.assertEqual(rgb.shape, (1080, 1920, 3))
                    self.assertGreater(int(rgb[:, :, 0].min()), 170)
                    self.assertEqual(grab.call_args.kwargs["bbox"], (-1200, 31, w-1200, 31+h))
                    self.assertEqual(viewport.to_physical(1204, 968),
                                     (-1200+x+round(1204*aw/1920), 31+y+round(968*ah/1080)))
                    self.assertTrue(grab.call_args.kwargs["all_screens"])
                finally:
                    source.close()

    def test_full_bleed_or_false_borders_pause_before_recognition_and_input(self):
        source = LiveWindowFrameSource(hwnd=28)
        self.addCleanup(source.close)
        bot = runner(source)
        events = []
        bot.on_telemetry = events.append
        for w, h, box in [(2560, 1600, (0, 0, 2560, 1600)), (2560, 1080, (0, 0, 2560, 1080)),
                          (1600, 1000, (0, 0, 1600, 900)), (1600, 1000, (0, 100, 1600, 900)),
                          (1600, 1000, None)]:
            client = Image.new("RGB", (w, h))
            if box:
                client.paste((45, 45, 49), box)
            win = SimpleNamespace(GetClientRect=lambda _: (0, 0, w, h), ClientToScreen=lambda *_: (0, 0))
            with self.subTest(size=(w,h), box=box), patch.dict(sys.modules, {"win32gui": win}), patch(
                "PIL.ImageGrab.grab", return_value=client
            ):
                self.assertEqual(bot.step_once(), "paused_aspect")
                self.assertEqual(events[-1]["screen_state"], "paused_aspect")
                self.assertFalse(bot.input_sink.actions)


class EnglishNavigation(unittest.TestCase):
    def test_english_success_skips_paid_rewards_and_exits_instead_of_retrying(self):
        src = Frames(FrameObservation(None, [line("Success", 900, 190), line("Highest Chip Value", 500, 260),
                                              line("Most Played Hand", 420, 540)]))
        bot = runner(src, auto_progress=True, claim_rewards_mode="off")
        self.assertEqual(bot.step_once(), "clear_summary_continue")
        src.frame = FrameObservation(None, [line("Items obtained", 870, 400), line("165/300", 1650, 45),
                                            line("Cost: 100", 1070, 920), line("Skip", 675, 979),
                                            line("Claim Rewards", 1184, 979)])
        self.assertEqual(bot.step_once(), "clear_rewards_skip")
        src.frame = FrameObservation(None, [line("Exit", 675, 979), line("Try Again", 1184, 979)])
        self.assertEqual(bot.step_once(), "first_clear_exit")
        self.assertEqual(bot.input_sink.physical_clicks[-2:], [(705, 989), (705, 989)])

    def test_english_score_and_inventory_during_scoring(self):
        from scarlet_gambit.runner.state_machine import classify_screen_state, parse_hud_snapshot

        lines = [line("Round 12/14", 1610, 65), line("You: 12,284", 1530, 146),
                 line("Opponent:16000", 1730, 146), line("Informants: 1/4", 290, 125),
                 line("Wax Seals:0/2", 1570, 420)]
        self.assertEqual(classify_screen_state(lines, list(load_all_locales().values())), "in_game")
        hud = parse_hud_snapshot(lines, screen_state="in_game")
        self.assertEqual((hud.score_current, hud.score_target), (12284, 16000))
        self.assertEqual((hud.informants_owned, hud.informants_max, hud.seals_owned, hud.seals_max), (1, 4, 0, 2))
        self.assertEqual(parse_hud_snapshot(["You164"]).score_current, 164)
        self.assertEqual(parse_hud_snapshot([line("Yo1235", 1530, 146)]).score_current, 1235)
        self.assertEqual(parse_hud_snapshot([line("YouO", 1530, 146)]).score_current, 0)
        self.assertIsNone(parse_hud_snapshot([line("Yo1235", 470, 459)]).score_current)
        self.assertIsNone(parse_hud_snapshot(["Gives you 20 Insider Info"]).score_current)

    def test_tally_confirms_clear_when_result_heading_is_unreadable(self):
        src = Frames(FrameObservation(None, [line("Tally", 665, 960), line("Scarlet Finale", 1195, 960)]))
        bot = runner(src, auto_progress=True, enter_finale=False)
        self.assertEqual(bot.step_once(), "finale_tally")
        src.frame = FrameObservation(None, [line("Most Played Hand", 240, 430)])
        self.assertEqual(bot.step_once(), "clear_summary_continue")
        buttons = [line("Exit", 595, 979), line("Try Again", 930, 979), line("Claim Rewards", 1275, 979)]
        src.frame = FrameObservation(None, buttons)
        self.assertEqual(bot.step_once(), "clear_rewards_skip")
        self.assertEqual(bot.input_sink.physical_clicks[-1], (625, 989))
        src.frame = FrameObservation(None, [line("Defeat", 890, 210), *buttons])
        self.assertEqual(bot.step_once(), "failure_retry")

    def test_level_selection_effects_do_not_signal_a_loss(self):
        from scarlet_gambit.vision.coordinates import RED_ROSE_DIFFICULTY_ROWS

        rgb = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        for stage, (_, y) in RED_ROSE_DIFFICULTY_ROWS.items():
            if stage == "VI":
                rgb[y-41:y+41, 75:245] = (165, 160, 145)
            elif stage in ("VII", "VIII"):
                rgb[y-8:y+8, 96:102] = 150
            else:
                rgb[y-12:y+12, 92:116] = (130, 210, 60)
        for effect in ("The Intel required to defeat Contenders", "Insider Info gained from defeating"):
            with self.subTest(effect=effect):
                page = [line("Level Selection", 115, 78), line("01 Red Rose", 460, 865),
                        line("Difficulty VI", 1456, 155), line("Regular Rounds", 1456, 185),
                        line("Table Service may provide Informants", 1455, 315), line(effect, 1455, 380),
                        line("1st Clear Rewards", 1460, 645), line("Contention Rewards", 1460, 788),
                        line("Begin", 1638, 978)]
                src = Frames(FrameObservation(cv2.resize(rgb, (2560, 1440)), page))
                bot = runner(src, auto_progress=True, claim_rewards_mode="off")
                self.assertEqual(bot.step_once(), "level_start")
                self.assertEqual(bot.cfg.difficulty, "VI")
                self.assertEqual(bot.input_sink.physical_clicks, [(1668, 988)])

    def test_english_difficulty_missing_a_stroke_requires_matching_pane_and_selection(self):
        from scarlet_gambit.vision.coordinates import HIGH_OPPONENT_DIFFICULTY_ROWS

        for target, title in (("II", "Candlelit Dais"), ("III", "Scarlet Depths")):
            for bars, lounge, highlight, expected in (
                (len(target), title, True, "level_start"),
                (len(target) - 1, title, True, "select_stage"),
                (len(target), "Velvet Chamber", True, "select_stage"),
                (len(target), title, False, "select_stage"),
            ):
                with self.subTest(target=target, bars=bars, lounge=lounge, highlight=highlight):
                    rgb = np.full((1080, 1920, 3), 24, dtype=np.uint8)
                    y = HIGH_OPPONENT_DIFFICULTY_ROWS[target][1]
                    if highlight:
                        rgb[y-41:y+41, 75:245] = 155
                    for i in range(bars):
                        rgb[149:163, 1550+i*5:1552+i*5] = 220
                    page = [line("Level Selection", 115, 78), line(lounge, 1457, 109),
                            line("Difficulty" + target[:-1], 1457, 142), line("Begin", 1638, 978)]
                    bot = runner(Frames(FrameObservation(rgb, page)), opponent_id="argos",
                                 difficulty=target, locale="en_US", auto_progress=False)
                    self.assertEqual(bot.step_once(), expected)

    def test_wrapped_english_ability_confirms_argos_when_name_is_misread(self):
        src = Frames(FrameObservation(None, [line("Argoss", 286, 379),
                                             line("Increasesmaximumhandsize", 242, 430),
                                             line("+2.Reducesthemaxnumber", 247, 456),
                                             line("Challenge", 1640, 936), line("Cleared:3/3", 1632, 984)]))
        bot = runner(src, auto_progress=True, opponent_id="argos")
        self.assertEqual(bot.step_once(), "all_stages_cleared")
        self.assertFalse(bot.input_sink.physical_clicks)

    def test_red_rose_vi_needs_a_visible_stroke_after_the_v_if_ocr_only_reads_v(self):
        from scarlet_gambit.vision.coordinates import RED_ROSE_DIFFICULTY_ROWS

        rgb = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        for stage, (_, y) in RED_ROSE_DIFFICULTY_ROWS.items():
            if stage == "VI":
                rgb[y-41:y+41, 75:245] = 155
                break
            rgb[y-12:y+12, 92:116] = (130, 210, 60)
        cv2.polylines(rgb, [np.array([(1549, 149), (1554, 162), (1559, 149)])], False, (230, 230, 230), 1)
        page = [line("Level Selection", 115, 78), line("Velvet Chamber", 1457, 109),
                line("Difficulty V", 1457, 142), line("Regular Rounds", 1457, 178),
                line("Begin", 1638, 978)]
        for visible, expected in ((False, "select_stage"), (True, "level_start")):
            with self.subTest(visible=visible):
                if visible:
                    rgb[149:163, 1562:1564] = 220
                src = Frames(FrameObservation(cv2.resize(rgb, (2560, 1440)), page))
                bot = runner(src, auto_progress=True, opponent_id="red_rose", locale="auto")
                self.assertEqual(bot.step_once(), expected)
                self.assertEqual(bot.cfg.difficulty, "VI")

    def test_cleared_counter_with_colon_stops_when_complete(self):
        from scarlet_gambit.runner.state_machine import parse_opponent_clear_progress

        self.assertEqual(parse_opponent_clear_progress(["Cleared: 1/3"]), (1, 3))
        src = Frames(FrameObservation(None, [line("Scarlet Sojourn", 110, 860), line("Argos", 280, 373),
                                             line("Challenge", 1640, 936), line("Cleared: 3/3", 1632, 984)]))
        bot = runner(src, auto_progress=True, opponent_id="argos")
        self.assertEqual(bot.step_once(), "all_stages_cleared")
        self.assertFalse(bot.input_sink.physical_clicks)

    def test_try_again_does_not_override_success_or_defeat(self):
        for mode in ("off", "count", "drain"):
            with self.subTest(mode=mode):
                src = Frames(FrameObservation(None, [line("Victory", 845, 185), line("Most Played Hand", 430, 500)]))
                bot = runner(src, auto_progress=True, auto_continue=False, claim_rewards_mode=mode)
                self.assertEqual(bot.step_once(), "clear_summary_continue")
                src.frame = FrameObservation(None, [
                    line("114/300", 1650, 45), line("Cost: 60", 940, 605), line("Exit", 595, 979),
                    line("Try Again", 930, 979), line("Claim Rewards", 1275, 979)])
                if mode == "off":
                    self.assertEqual(bot.step_once(), "clear_rewards_skip")
                    self.assertEqual(bot.input_sink.physical_clicks[-1], (625, 989))
                else:
                    self.assertEqual(bot.step_once(), "clear_rewards_claim")
                    src.frame = FrameObservation(None, [line("54/300", 1650, 45), line("Exit", 675, 979),
                                                        line("Try Again", 1184, 979)])
                    self.assertEqual(bot.step_once(), "first_clear_exit")
                    self.assertEqual(bot.input_sink.physical_clicks[-1], (705, 989))
        for title in ("Defeat", "Contention Failed", "First-Clear Rewards", "Obtained Items"):
            with self.subTest(title=title):
                src = Frames(FrameObservation(None, [line(title, 865, 190), line("Exit", 675, 979),
                                                     line("Try Again", 1184, 979)]))
                bot = runner(src, auto_progress=True)
                lost = title in ("Defeat", "Contention Failed")
                self.assertEqual(bot.step_once(), "failure_retry" if lost else "first_clear_exit")
                self.assertEqual(bot.input_sink.physical_clicks, [(1214 if lost else 705, 989)])


class HandEvidence(unittest.TestCase):
    def test_last_round_banner_is_not_a_new_round_or_a_defeat(self):
        src = Frames(FrameObservation(None, [line("回 合 6 / 6", 1610, 65), line("六 2000", 1755, 135)]))
        bot = runner(src, auto_continue=False, auto_progress=False, claim_rewards_mode="off")
        bot._in_active_run = True
        bot.current_round = bot.total_rounds = 6
        bot._round_target_cache = 2000
        bot._round_score_max = 3971
        self.assertEqual(bot.step_once(), "banner_continue")
        src.frame = FrameObservation(None, [line("最高传闻价值", 450, 500), line("知情者组合", 850, 680),
                                            line("门外人大厅 6/6", 820, 365), line("竞 彘 功", 800, 200)])
        self.assertEqual(bot.step_once(), "clear_summary_continue")
        src.frame = FrameObservation(None, [line("竞 彘 功", 800, 200), line("重 新 挑 战", 930, 974),
                                            line("领 取 奖 励", 1270, 974), line("跳 过 并 退 出", 595, 974)])
        self.assertEqual(bot.step_once(), "clear_rewards_skip")
        self.assertEqual(bot._stage_failures, 0)

    def test_final_score_survives_three_button_rewards_with_an_unreadable_title(self):
        from scarlet_gambit.runner.state_machine import classify_screen_state

        summary = [line("最 高 传 闻 价 值", 450, 500), line("知 情 者 组 合", 850, 680),
                   line("丝绒耳室 22/22", 820, 365)]
        buttons = [line("重 新 挑 战", 930, 974), line("领 取 奖 励", 1270, 974),
                   line("跳 过 并 退 出", 595, 974)]
        src = Frames(FrameObservation(None, summary))
        bot = runner(src, auto_continue=False, auto_progress=False, claim_rewards_mode="off")
        bot._in_active_run = True
        bot.current_round = bot.total_rounds = 22
        bot._round_target_cache = 210000
        bot._round_score_max = 604486
        self.assertEqual(bot.step_once(), "clear_summary_continue")
        self.assertEqual(bot._stage_failures, 0)
        src.frame = FrameObservation(None, buttons)
        self.assertEqual(bot.step_once(), "clear_rewards_skip")
        self.assertEqual([a.reason for a in bot.input_sink.actions if a.kind == "click"],
                         ["clear_summary_continue", "clear_rewards_skip"])
        self.assertEqual(bot.input_sink.actions[-1].coords[0], 625)
        self.assertEqual(classify_screen_state(buttons, bot.locale_list), "failure")
        self.assertEqual(classify_screen_state(buttons + [line("竞秘失败", 920, 184)], bot.locale_list,
                                               confirmed_clear=True), "failure")
        self.assertEqual(classify_screen_state(buttons + [line("竞 秘 成 功", 920, 184)], bot.locale_list),
                         "clear_rewards")

    def test_finale_extension_resets_round_state_and_preserves_inventory(self):
        from scarlet_gambit.runner.state_machine import parse_round

        self.assertEqual(parse_round(["回 合 13 ／ 22"]), (13, 22))
        self.assertEqual(parse_round(["Round 22/22"]), (22, 22))
        self.assertIsNone(parse_round(["下一回合", "52/52"]))
        self.assertIsNone(parse_round(["回合52/52"]))
        self.assertIsNone(parse_round(["回合13/220"]))
        src = Frames(FrameObservation(None, [
            line("回合开始", 760, 285), line("回合13/22", 860, 350), line("对手得分 20000", 900, 520),
        ]))
        bot = runner(src, opponent_id="alf", difficulty="I")
        bot.current_round = 12
        bot._round_plays_used = 2
        bot._round_score_max = 23352
        bot.informants = [OwnedInformant("inf_canvassing", scaled_chips=50)]
        self.assertEqual(bot.step_once(), "banner_continue")
        self.assertEqual((bot.current_round, bot.total_rounds), (13, 22))
        self.assertEqual((bot._round_score_max, bot._round_plays_used), (0, 0))
        self.assertEqual(bot.informants[0].scaled_chips, 50)

    def test_scoring_without_buttons_does_not_click_a_round_banner(self):
        src = Frames(FrameObservation(np.zeros_like(table()), [
            line("回合1/12", 1610, 60), line("我方：430", 1520, 145), line("对方：150", 1770, 145),
            line("知情者0/6", 270, 226), line("36/52", 1560, 1000),
        ]))
        bot = runner(src)
        self.assertEqual(bot.step_once(), "waiting_clean_hand")
        self.assertEqual(bot._round_score_max, 430)
        self.assertFalse(bot.input_sink.actions)

    def test_overlapping_hand_uses_seams_not_total_width_divided_by_count(self):
        cards = [("K", "moon"), ("K", "feather"), ("Q", "moon"), ("10", "moon"), ("9", "feather"),
                 ("7", "feather"), ("4", "feather"), ("3", "feather"), ("2", "rose"), ("2", "feather")]
        frame = np.zeros((1080, 1920, 3), np.uint8)
        for slot, card in enumerate(cards):
            x = 515 + round(slot * 88.4)
            tile = table([card])[804:978, 905:1015]
            frame[804:978, x:x + 114] = cv2.resize(tile, (114, 174))
        reader = HandVisionReader()
        hand, meta = reader.read_hand(frame, expected_count=10)
        self.assertIsNotNone(hand, meta)
        self.assertEqual([(c.rank, c.suit) for c in hand], cards)
        for i, c in enumerate(hand):
            self.assertLess(abs(c.center_x - (515 + 88.4 * i + 44)), 6)
        lifted = frame.copy()
        for i in (1, 4, 5, 6, 7):
            x = 515 + round(i * 88.4)
            lifted[734:908, x:x + 88] = frame[804:978, x:x + 88]
        chosen, _ = reader.detect_selected_slots(lifted, meta["geom"], 10, baseline_rgb=frame)
        self.assertEqual(chosen, {1, 4, 5, 6, 7})

    def test_silver_slots_are_real_cards_including_edges_and_adjacent_slots(self):
        reader = HandVisionReader()
        for slots in [(5,), (0, 7), (3, 4, 5)]:
            with self.subTest(slots=slots):
                cards, meta = reader.read_hand(table(silver=slots), expected_count=8)
                self.assertIsNotNone(cards, meta)
                self.assertEqual(len(cards), 8)
                self.assertEqual([c.slot for c in cards if c.insignia == "chaos"], list(slots))
                self.assertEqual([c.rank for c in cards if not c.insignia],
                                 [v[0] for i, v in enumerate(HAND) if i not in slots])
                self.assertTrue(all(c.suit == "unknown" for c in cards if c.insignia))

    def test_selected_silver_slot_must_rise_like_any_other_card(self):
        reader = HandVisionReader()
        base = table(silver=(5,))
        after = table(silver=(5,), raised=(2, 5))
        geom = reader.detect_hand_geometry(base)
        self.assertEqual(reader.detect_selected_slots(after, geom, 8, baseline_rgb=base)[0], {2, 5})
        self.assertEqual(reader.detect_selected_slots(base, geom, 8, baseline_rgb=base)[0], set())
        self.assertEqual(reader.detect_hand_geometry(table(silver=(5,), raised=(5,)))["layout"], "selected")

    def test_counter_guides_ten_compressed_cards_but_never_invents_missing_ones(self):
        cards = HAND + [("2", "moon"), ("2", "feather")]
        bot = runner(Frames(combat(table(cards, width=81), 10)))
        self.assertEqual(bot.step_once(), "in_game_play")
        self.assertEqual([c["rank"] for c in bot._last_telemetry["hand"]], [r for r, _ in cards])
        for kind in ("mid-deal", "empty slot", "flat gray panel"):
            frame = table()
            if kind == "mid-deal":
                frame = table(HAND[:6])
            else:
                frame[804:978, 740:850] = 95 if kind == "flat gray panel" else 0
            bot = runner(Frames(combat(frame)))
            self.assertNotEqual(bot.step_once(), "in_game_play")
            self.assertEqual(bot.input_sink.physical_clicks, [])

    def test_unreadable_rank_preserves_slot_numbers_without_playing_the_unknown(self):
        src = Frames(combat(table(unidentified=(0,))))
        bot = runner(src)
        self.assertEqual(bot.step_once(), "in_game_play")
        hand = bot._last_telemetry["hand"]
        self.assertEqual(len(hand), 8)
        self.assertFalse(hand[0]["selected"])
        self.assertEqual(hand[0]["rank"], "?")
        clicked = [a.coords[0] for a in bot.input_sink.actions if a.reason.startswith("select_card_")]
        self.assertEqual(len(clicked), sum(c["selected"] for c in hand))
        self.assertTrue(all(x > 630 for x in clicked))

    def test_incorrect_hud_count_cannot_reslice_ten_cards_into_nine(self):
        ten = HAND + [("A", "feather"), ("7", "rose")]
        bot = runner(Frames(combat(table(ten, width=81), 9)))
        self.assertIn(bot.step_once(), ("waiting_hand_deal", "waiting_clean_hand"))
        self.assertFalse(bot.input_sink.physical_clicks)

    def test_manual_selection_is_never_reset_and_release_resumes_play(self):
        src = Frames(combat(table(raised=(1,))))
        bot = runner(src)
        for _ in range(5):
            bot.step_once()
        self.assertEqual(bot.input_sink.actions, [])
        src.frame = combat(table())
        self.assertEqual(bot.step_once(), "in_game_play")

    def test_alf_outfit_above_an_intact_row_does_not_block_play(self):
        cards = [("A", "moon"), ("K", "moon"), ("9", "moon"), ("8", "moon"),
                 ("8", "snowflake"), ("6", "moon"), ("6", "snowflake"), ("3", "snowflake")]

        def deal(raised=()):
            rgb = table(cards, raised=raised)
            fabric = np.array([(910, 741), (930, 744), (1018, 764), (1031, 803), (900, 803)])
            mask = np.zeros(rgb.shape[:2], np.uint8)
            cv2.fillConvexPoly(mask, fabric, 1)
            rgb[(mask == 1) & (rgb[:, :, 0] == 38)] = (234, 216, 200)
            return cv2.resize(rgb, (1280, 720), interpolation=cv2.INTER_AREA)

        src = Frames(combat(deal((3,))))
        bot = runner(src, opponent_id="alf", difficulty="II")
        self.assertEqual(bot.step_once(), "waiting_manual_selection")
        self.assertFalse(bot.input_sink.physical_clicks)
        src.frame = combat(deal())
        self.assertEqual(bot.step_once(), "in_game_play")
        hand = bot._last_telemetry["hand"]
        self.assertEqual([(c["rank"], c["suit"]) for c in hand], cards)
        self.assertTrue(bot.input_sink.physical_clicks)

    def test_gap_under_a_lifted_card_preserves_manual_control_against_a_light_background(self):
        rgb = table(raised=(3,))
        rgb[725:734, 864:934] = (234, 216, 200)
        bot = runner(Frames(combat(rgb)), opponent_id="alf")
        self.assertEqual(bot.step_once(), "waiting_manual_selection")
        self.assertFalse(bot.input_sink.physical_clicks)

    def test_split_diagonal_of_a_scaled_king_is_distinct_from_a_jack(self):
        cards = [("K", "moon"), ("J", "rose")] + HAND[2:]
        rgb = table(cards)
        glyph = rgb[814:844, 530:562].copy()
        glyph[8:10, 10:] = (238, 236, 232)
        rgb[814:844, 530:562] = (238, 236, 232)
        rgb[814:839, 530:555] = cv2.resize(glyph, (25, 25), interpolation=cv2.INTER_AREA)
        hand, meta = HandVisionReader().read_hand(rgb, expected_count=8)
        self.assertIsNotNone(hand, meta)
        self.assertEqual([(c.rank, c.suit) for c in hand], cards)

    def test_menu_flash_during_scoring_cannot_stop_or_restart_a_run(self):
        cards = [("A", "rose"), ("A", "moon"), ("K", "feather"), ("K", "moon")] + HAND[4:]
        for auto_progress in (False, True):
            with self.subTest(auto_progress=auto_progress):
                src = Frames(combat(table(cards)))
                bot = runner(src, auto_progress=auto_progress, auto_continue=False)
                self.assertEqual(bot.step_once(), "in_game_play")
                before = list(bot.input_sink.physical_clicks)
                for label in ("Opponent", "Opponent", "Start", "Start", "Start", "Opponent"):
                    src.frame = FrameObservation(None, [line(label, 1710, 144)])
                    self.assertEqual(bot.step_once(), "waiting_scoring_animation")
                    self.assertEqual(bot.input_sink.physical_clicks, before)
                src.frame = FrameObservation(None, [line("Round 4/12", 390, 570),
                                                     line("Victory Rewards", 1260, 500)])
                self.assertEqual(bot.step_once(), "victory_continue")
                self.assertEqual(len(bot.input_sink.physical_clicks), len(before) + 1)

    def test_confirmed_menu_after_play_still_stops_a_single_run(self):
        src = Frames(combat(table()))
        bot = runner(src, auto_progress=False, auto_continue=False)
        self.assertEqual(bot.step_once(), "in_game_play")
        before = list(bot.input_sink.physical_clicks)
        src.frame = FrameObservation(None, [line("Level Selection", 120, 55), line("Begin", 1660, 933)])
        self.assertEqual(bot.step_once(), "waiting_scoring_animation")
        self.assertEqual(bot.step_once(), "stopped_single_run_done")
        self.assertEqual(bot.input_sink.physical_clicks, before)

    def test_post_play_menu_needs_two_actionable_frames_and_a_missing_hand(self):
        src = Frames(combat(table()))
        bot = runner(src, auto_progress=False, auto_continue=False)
        self.assertEqual(bot.step_once(), "in_game_play")
        before = list(bot.input_sink.physical_clicks)
        weak = FrameObservation(None, [line("Opponent", 1710, 144)])
        menu = FrameObservation(None, [line("Opponent", 140, 40), line("Challenge", 1650, 925)])
        for frame in (weak, menu, FrameObservation(table(), menu.ocr_lines), menu, weak, menu):
            src.frame = frame
            self.assertEqual(bot.step_once(), "waiting_scoring_animation")
            self.assertEqual(bot.input_sink.physical_clicks, before)
        self.assertEqual(bot.step_once(), "stopped_single_run_done")
        self.assertEqual(bot.input_sink.physical_clicks, before)

    def test_missing_post_play_controls_time_out_without_declaring_a_clear(self):
        src = Frames(combat(table()))
        bot = runner(src, auto_progress=False, auto_continue=False)
        self.assertEqual(bot.step_once(), "in_game_play")
        before = list(bot.input_sink.physical_clicks)
        src.frame = FrameObservation(None, [line("Opponent", 1710, 144)])
        self.assertEqual(bot.step_once(), "waiting_scoring_animation")
        bot._hand_wait_since -= bot.cfg.post_play_timeout_s + 1
        self.assertEqual(bot.step_once(), "stopped_unconfirmed")
        self.assertEqual(bot.input_sink.physical_clicks, before)

    def test_round_number_alone_during_scoring_does_not_press_continue(self):
        src = Frames(combat(table()))
        bot = runner(src)
        self.assertEqual(bot.step_once(), "in_game_play")
        before = list(bot.input_sink.physical_clicks)
        src.frame = FrameObservation(None, [line("Round 4/12", 1650, 70)])
        self.assertEqual(bot.step_once(), "waiting_scoring_animation")
        self.assertEqual(bot.input_sink.physical_clicks, before)
        src.frame = FrameObservation(None, [line("Round 5/12", 1650, 70), line("Round Start", 305, 530)])
        self.assertEqual(bot.step_once(), "banner_continue")
        self.assertEqual(bot.current_round, 5)
        self.assertEqual(len(bot.input_sink.physical_clicks), len(before) + 1)

    def test_stale_hand_cannot_be_played_or_scored_twice(self):
        cards = [("A", "rose"), ("A", "moon"), ("K", "feather"), ("K", "moon")] + HAND[4:]
        src = Frames(combat(table(cards)))
        bot = runner(src, post_play_timeout_s=5)
        bot.informants = [OwnedInformant("inf_bijection_crown")]
        with patch("time.monotonic", return_value=20.0) as clock:
            self.assertEqual(bot.step_once(), "in_game_play")
            self.assertEqual(bot.informants[0].scaled_mult, 0)
            before = list(bot.input_sink.physical_clicks)
            clock.return_value = 22.0
            self.assertNotEqual(bot.step_once(), "in_game_play")
            self.assertEqual(bot.input_sink.physical_clicks, before)
            clock.return_value = 26.0
            self.assertEqual(bot.step_once(), "stopped_unconfirmed")
            self.assertEqual(bot.informants[0].scaled_mult, 0)

    def test_unreadable_hand_is_bounded_without_blind_reset(self):
        src = Frames(combat(np.zeros((1080, 1920, 3), dtype=np.uint8)))
        bot = runner(src, post_play_timeout_s=5)
        with patch("time.monotonic", return_value=10.0) as clock:
            bot.step_once()
            clock.return_value = 16.0
            self.assertEqual(bot.step_once(), "stopped_unconfirmed")
        self.assertFalse(bot.input_sink.physical_clicks)

    def test_preflight_rechecks_identity_even_when_count_and_width_are_unchanged(self):
        src = Frames(combat(table()))
        src.capture_rgb = lambda: table(list(reversed(HAND)))
        bot = runner(src)
        self.assertEqual(bot.step_once(), "waiting_hand_stable")
        self.assertFalse(bot.input_sink.physical_clicks)


    def test_novel_nonwhite_face_has_a_slot_but_no_invented_value(self):
        for i in (0, 3, 7):
            frame = table()
            left = 520 + 110 * i
            y, x = np.indices((174, 106))
            frame[804:978, left + 2:left + 108] = np.stack(
                [100 + (x + y) % 120, 21 + x // 3, 210 - y // 3], axis=2)
            bot = runner(Frames(combat(frame)))
            self.assertEqual(bot.step_once(), "in_game_play")
            hand = bot._last_telemetry["hand"]
            self.assertEqual(len(hand), 8)
            self.assertEqual(hand[i]["rank"], "?")
            self.assertFalse(hand[i]["selected"])
            self.assertEqual([c["rank"] for j, c in enumerate(hand) if j != i],
                             [r for j, (r, _) in enumerate(HAND) if j != i])

    def test_acknowledgement_applies_growth_once_and_old_hand_cannot_play_again(self):
        cards = [("A", "rose"), ("A", "moon"), ("K", "feather"), ("K", "moon")] + HAND[4:]
        src = Frames(combat(table(cards)))
        bot = runner(src)
        bot.informants = [OwnedInformant("inf_bijection_crown")]
        self.assertEqual(bot.step_once(), "in_game_play")
        src.frame = combat(table(cards), plays=3)
        before = list(bot.input_sink.physical_clicks)
        for _ in range(2):
            self.assertNotEqual(bot.step_once(), "in_game_play")
        self.assertEqual(bot.informants[0].scaled_mult, 8)
        self.assertEqual(bot.input_sink.physical_clicks, before)
        src.frame = combat(table(), plays=3)
        self.assertEqual(bot.step_once(), "in_game_play")
        self.assertEqual(bot.informants[0].scaled_mult, 8)

    def test_score_drift_identifies_dynamic_rules_and_levels_before_play(self):
        src = Frames(combat(table()))
        bot = runner(src)
        x, y = SHOP_SLOT_BOXES[0][:2]
        text = "手牌上限+2，每回合出牌次数-1"
        offer = parse_shop_offers([line("守财奴", x+150, y+15), line(text, x+150, y+70),
                                   line("6购买", x+355, y+175)], bot.card_db, bot.locale_list)[0]
        bot.informants = [offer.as_informant(), OwnedInformant("inf_public_trust_crown")]
        bot.hand_levels["one_pair"] = 3
        with tempfile.TemporaryDirectory() as tmpdir, patch("time.monotonic", return_value=1.0) as clock:
            collector = AnomalyCollector(queue_dir=Path(tmpdir), enabled=True)
            bot.anomaly_collector = collector
            self.assertEqual(bot.step_once(), "in_game_play")
            src.frame = combat(table(), plays=3, score=20000)
            for now in (2.0, 4.0):
                clock.return_value = now
                bot.step_once()
            self.assertEqual(collector.count(), 1)
            report = collector.build_github_issue_draft().full_body
            for part in ("守财奴", "每回合出牌次数-1", "one_pair=3", "inf_public_trust_crown"):
                self.assertIn(part, report)

    def test_stall_generates_a_single_report_with_card_count_and_no_real_input(self):
        src = Frames(combat(np.zeros((1080, 1920, 3), dtype=np.uint8)))
        bot = runner(src, post_play_timeout_s=4)
        with tempfile.TemporaryDirectory() as tmpdir, patch("time.monotonic", return_value=1.0) as clock:
            collector = AnomalyCollector(queue_dir=Path(tmpdir), enabled=True)
            bot.anomaly_collector = collector
            bot.step_once()
            clock.return_value = 7.0
            self.assertEqual(bot.step_once(), "stopped_unconfirmed")
            self.assertEqual(collector.count(), 1)
            row = collector.list_items()[0]
            self.assertEqual(row["kind"], "hand_stalled")
            self.assertEqual(row["details"]["hand_count"], 8)
            self.assertFalse(bot.input_sink.actions)

    def test_winning_score_checked_even_when_next_hand_never_appears(self):
        winning_hand = [(rank, "snowflake") for rank in ("A", "K", "Q", "J", "10")] + HAND[5:]
        src = Frames(combat(table(winning_hand)))
        bot = runner(src)
        with tempfile.TemporaryDirectory() as td:
            bot.anomaly_collector = AnomalyCollector(queue_dir=Path(td), enabled=True)
            self.assertEqual(bot.step_once(), "in_game_play")
            src.frame = combat(np.zeros_like(table()), plays=3, score=5000)
            bot.step_once()
            src.frame = FrameObservation(None, [line("竞秘成功", 850, 350), line("秘密线索", 950, 500)])
            self.assertEqual(bot.step_once(), "victory_continue")
            self.assertTrue(bot.sync_tracker.needs_shop_resync)
            self.assertEqual(bot.anomaly_collector.count(), 1)

    def test_visible_chaos_counts_once_even_when_reobserved(self):
        from scarlet_gambit.engine.deck_tracker import DeckTracker
        from scarlet_gambit.engine.models import PlayingCard

        tracker = DeckTracker([PlayingCard("2", "rose")])
        for _ in range(3):
            tracker.mark_observed_hand([PlayingCard("∅", "unknown", insignia="chaos")])
            self.assertEqual(tracker.chaos_count, 1)
            self.assertEqual(tracker.insignia_type_count, 1)
        self.assertEqual(len(tracker.remaining), 1)

    def test_three_failed_selections_stop_without_burning_a_play(self):
        src = Frames(combat(table()))
        src.capture_rgb = lambda: src.frame.frame_rgb
        bot = runner(src, max_selection_retries=0)
        self.assertEqual([bot.step_once() for _ in range(3)],
                         ["in_game_selection_missed", "in_game_selection_missed", "stopped_unconfirmed"])
        self.assertFalse([a for a in bot.input_sink.actions if a.reason in ("confirm_play", "reset_failed_selection")])

    def test_silver_card_is_verified_in_the_real_slot_during_play(self):
        src = Frames(combat(table(silver=(5,))))
        bot = runner(src)

        def fresh():
            raised = {int(a.reason.split("_")[2]) for a in bot.input_sink.actions
                      if a.reason.startswith("select_card_")}
            return table(silver=(5,), raised=raised)

        src.capture_rgb = fresh
        self.assertEqual(bot.step_once(), "in_game_play")
        clicks = [a.reason for a in bot.input_sink.actions if a.kind == "click"]
        self.assertTrue(any(r.startswith("select_card_5_") for r in clicks))
        self.assertEqual(clicks[-1], "confirm_play")
        self.assertFalse([a for a in clicks if a.startswith("repair_")])

    def test_resampling_does_not_turn_a_partially_faded_nine_into_a_jack(self):
        frame = table()
        left_strokes = frame[814:844, 860:869]
        left_strokes[left_strokes.max(axis=2) < 50] = 132
        cards, _ = HandVisionReader().read_hand(frame, expected_count=8)
        self.assertEqual([c.rank for c in cards], [rank for rank, _ in HAND])

    def test_dim_ordinary_hand_is_not_chaos(self):
        frame = (table().astype(np.float32) * 0.66).astype(np.uint8)
        cards, meta = HandVisionReader().read_hand(frame, expected_count=8)
        self.assertIsNotNone(cards, meta)
        self.assertEqual([c.rank for c in cards], [r for r, _ in HAND])


class ShopEvidence(unittest.TestCase):
    def setUp(self):
        self.db = CardDatabase.load()
        self.locales = list(load_all_locales().values())
        self.bank = CardIconBank.load()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.collector = AnomalyCollector(queue_dir=Path(temp.name), enabled=True)

    def test_popup_total_includes_initial_chips_and_only_growth_is_added(self):
        from scarlet_gambit.engine.models import PlayingCard
        from scarlet_gambit.engine.scoring import ScoringEngine
        from scarlet_gambit.vision.shop_vision import parse_informant_popup

        def owned(name, total):
            lines = [line(name, 470, 285), line(f"当前传闻+{total}", 450, 389)]
            return parse_informant_popup(lines, self.db, self.locales)

        self.assertEqual(owned("笼络", 50).scaled_chips, 0)
        self.assertEqual(owned("强盗", 100).scaled_chips, 100)
        inst = owned("笼络", 100)
        self.assertEqual(inst.scaled_chips, 50)
        engine = ScoringEngine(self.db)
        infs = [OwnedInformant("inf_high_society"), inst, OwnedInformant("inf_wonder_crown"),
                OwnedInformant("inf_privilege", edition="cunning"), OwnedInformant("inf_acquaintances"),
                OwnedInformant("inf_gale_crown")]
        hands = [
            (["3", "3", "2", "2", "2"], ["rose", "feather", "moon", "snowflake", "feather"], 9360),
            (["J", "J", "7", "7", "7"], ["moon", "snowflake", "moon", "rose", "snowflake"], 12036),
            (["Q", "Q"], ["rose", "snowflake"], 7200),
        ]
        for ranks, suits, expected in hands:
            cards = [PlayingCard(r, s) for r, s in zip(ranks, suits)]
            result = engine.score_play(cards, informants=infs, hand_levels={"one_pair": 2})
            self.assertEqual(result.total_score, expected)

    def test_colored_gain_or_cost_is_never_used_as_the_shop_balance(self):
        for color in ((171, 62, 67), (219, 188, 113)):
            with self.subTest(color=color):
                frame = np.zeros((1080, 1920, 3), np.uint8)
                cv2.putText(frame, "4", (358, 72), cv2.FONT_HERSHEY_SIMPLEX, .72, color, 2)
                src = Frames(FrameObservation(frame, [
                    line("桌边服务", 430, 220), line("知情者0/4", 260, 220), line("4", 355, 55),
                    line("下一回合", 1120, 960), line("暂无道具", 620, 360),
                ]))
                bot = runner(src)
                before = bot.clue_ledger.current
                self.assertEqual(bot.step_once(), "shop_waiting_clues")
                self.assertFalse(bot.input_sink.actions)
                self.assertEqual(bot.clue_ledger.current, before)

    def test_failed_purchase_at_capacity_does_not_retry_the_same_offer(self):
        from scarlet_gambit.engine.models import ShopDecision

        src = Frames(FrameObservation(None, [
            line("桌边服务", 430, 220), line("知情者4/4", 260, 220), line("38", 355, 55),
            line("下一回合", 1120, 960), line("长风之冠", 610, 300), line("10购买", 820, 470),
        ]))
        bot = runner(src)
        bot.informants = [OwnedInformant(cid) for cid in
                          ("inf_debut", "inf_cornered_crown", "inf_double_dealer", "inf_coronation")]
        offers = [ShopOffer(0, "inf_gale_crown", "informant", 10, edition="ecstatic", fated=True)]

        def choose(state, **kwargs):
            if state.offers[0].sold_out:
                return ShopDecision("next_round", reason="full")
            return ShopDecision("buy", slot_index=0, reason="available")

        with patch("scarlet_gambit.runner.assistant.parse_shop_offers", return_value=offers), patch.object(
            bot.shop_planner, "choose_action", side_effect=choose
        ):
            self.assertEqual(bot.step_once(), "shop_buy")
            self.assertEqual(bot.step_once(), "shop_next_round")
        self.assertEqual(len(bot.informants), 4)
        self.assertFalse(offers[0].sold_out)

    def test_partial_drag_tracks_the_actual_landing_slot_before_replanning(self):
        from scarlet_gambit.engine.models import ShopDecision

        def board(order):
            frame = np.zeros((1080, 1920, 3), np.uint8)
            for index, name in enumerate(order):
                x, y = get_informant_slot_center(index, len(order))
                tile = frame[y-24:y+24, x-48:x+48]
                cv2.putText(tile, name, (27, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (205,)*3, 3)
            return frame

        for after, expected, uncertain in [("ADBC", "ADBC", False), ("ABXY", "ABCD", True)]:
            with self.subTest(after=after):
                src = Frames(FrameObservation(board("ABCD"), [
                    line("桌边服务", 430, 220), line("知情者4/4", 260, 220), line("15", 355, 55),
                    line("下一回合", 1120, 960), line("暂无道具", 620, 360),
                ]))
                src.capture_rgb = lambda: board(after)
                bot = runner(src)
                ids = dict(zip("ABCD", ("inf_debut", "inf_privilege", "inf_canvassing", "inf_double_dealer")))
                bot.informants = [OwnedInformant(cid) for cid in ids.values()]
                plan = ShopDecision("reorder", new_order=(3, 0, 1, 2), reason="sort")
                with patch.object(bot.shop_planner, "choose_action", return_value=plan):
                    self.assertEqual(bot.step_once(), "shop_reorder")
                self.assertEqual([o.card_id for o in bot.informants], [ids[k] for k in expected])
                self.assertEqual(bot.sync_tracker.needs_shop_resync, uncertain)
                self.assertEqual(bot._shop_reorder_disabled, uncertain)

    def test_drag_requires_the_expected_cards_to_trade_places(self):
        def board(order, shade=0):
            im = np.zeros((1080, 1920, 3), np.uint8)
            for i, name in enumerate(order):
                _, y = get_informant_slot_center(i, 2)
                tile = im[y-24:y+24, 288:392]
                tile[:] = 30 + shade
                cv2.putText(tile, name, (35, 37), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (180+shade,)*3, 4)
            return im

        for post, expected in [("AB", "inf_double_dealer"), ("BA", "inf_shared_joy_crown")]:
            with self.subTest(post=post):
                src = Frames(FrameObservation(board("AB"), [
                    line("桌边服务", 430, 220), line("知情者2/4", 260, 220), line("15", 355, 55),
                    line("下一回合", 1120, 960), line("暂无道具", 620, 360),
                ]))
                src.capture_rgb = lambda: board(post, shade=44)
                bot = runner(src)
                bot.informants = [OwnedInformant("inf_double_dealer", scaled_mul_mult=1.5),
                                  OwnedInformant("inf_shared_joy_crown")]
                self.assertEqual(bot.step_once(), "shop_reorder")
                self.assertEqual(bot.informants[0].card_id, expected)
                drag = next(a for a in bot.input_sink.actions if a.kind == "drag")
                self.assertTrue(250 < drag.coords[3] < 278)

    def test_missing_icon_is_not_a_contradiction_and_wrong_title_cannot_borrow_art(self):
        keep = [i for i, cid in enumerate(self.bank.card_ids) if cid not in ("inf_flowing_crown", "inf_solitary_crown")]
        self.bank = CardIconBank(self.bank.features[keep], [self.bank.card_ids[i] for i in keep],
                                 [self.bank.categories[i] for i in keep])
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        lines = []
        examples = [("流淌之冠", "inf_multitude_crown", 4), ("孤行之冠", "inf_unicorn_crown", 8),
                    ("陌生线人", "inf_bandit", 8), ("振翅", "seal_spout_wings", 12)]
        for i, (title, art, price) in enumerate(examples):
            x, y = SHOP_SLOT_BOXES[i][:2]
            portrait = load_rgb_image(Path(__file__).resolve().parents[1] / "data" / "card_icons" / f"{art}.png")
            frame[y + 4:y + 195, x + 5:x + 136] = cv2.resize(portrait, (131, 191))
            lines += [line(title, x + 160, y + 22), line(f"{price}购买", x + 355, y + 174)]
        offers = parse_shop_offers(lines, self.db, self.locales, frame, self.bank)
        self.assertEqual(offers[0].card_id, "inf_flowing_crown")
        self.assertEqual(offers[1].card_id, "inf_solitary_crown")
        self.assertNotEqual(offers[2].card_id, "inf_bandit")
        signals = self.collector.inspect_shop_frame(offers, lines, frame, self.db, self.locales, self.bank)
        self.assertNotIn("icon_ocr_conflict", [s["kind"] for s in signals])
        self.assertNotIn("edition_price_mismatch", [s["kind"] for s in signals])
        self.assertIn("unknown_shop_card", [s["kind"] for s in signals])
        self.assertIn("shop_price_mismatch", [s["kind"] for s in signals])
        self.assertEqual(offers[3].price, 12)

    def test_similar_portraits_match_their_own_card(self):
        for cid in ("inf_solitary_crown", "inf_unicorn_crown", "inf_coronation", "inf_spy", "inf_bandit",
                    "inf_professional_quaffer", "inf_privilege"):
            self.assertIn(cid, self.bank.card_ids)
            icon = load_rgb_image(Path(__file__).resolve().parents[1] / "data" / "card_icons" / f"{cid}.png")
            result = self.bank.match(cv2.resize(icon, (131, 191)), category_hint="informant")
            self.assertTrue(result["ok"])
            self.assertEqual(result["card_id"], cid)

    def test_button_digits_resolve_spurious_prefix_but_keep_real_two_digit_prices(self):
        from scarlet_gambit.vision.shop_vision import HudDigitBank

        bank = HudDigitBank.load()
        x, y = SHOP_SLOT_BOXES[3][:2]
        for digits, cost, conflict in (("2", 2, False), ("12", 12, True)):
            with self.subTest(digits=digits):
                frame = np.zeros((1080, 1920, 3), np.uint8)
                frame[y+186:y+201, x+371:x+375] = (255, 255, 255)
                for i, digit in enumerate(digits):
                    start = x + 381 + 11 * i
                    mask = bank.features[bank.labels.index(digit)] > .45
                    frame[y+187:y+205, start:start+14][mask] = (157, 70, 47)
                self.assertEqual(bank.read_shop_price(frame, x, y), int(digits))
                lines = [line("振翅", x+160, y+22), line("12购买", x+355, y+174)]
                parsed = parse_shop_offers(lines, self.db, self.locales, frame, digit_bank=bank)[3]
                self.assertEqual((parsed.price, parsed.price_conflict), (cost, conflict))

    def test_suspect_consumable_price_is_not_used_for_automatic_spending(self):
        from scarlet_gambit.engine.models import automated_offers

        x, y = SHOP_SLOT_BOXES[0][:2]
        title = self.db.get("lager_solo").display_name("zh")
        lines = [line(title, x + 155, y + 20), line("13购买", x + 355, y + 174)]
        offers = parse_shop_offers(lines, self.db, self.locales)
        self.assertFalse(offers[0].sold_out)
        self.assertTrue(automated_offers(offers)[0].sold_out)
        self.assertFalse(automated_offers(offers)[0].sold_out_confirmed)

    def test_only_real_informant_markups_imply_a_missed_edition(self):
        for category, delta in [("seal", 2), ("lager", 3), ("informant", 10), ("informant", 4)]:
            offer = ShopOffer(0, "inf_bandit", category, 6 + delta)
            self.assertIsNone(self.collector.record_edition_price_mismatch(offer, 6))
        for delta in (2, 3, 5):
            offer = ShopOffer(0, "inf_bandit", "informant", 6 + delta)
            self.assertIsNotNone(self.collector.record_edition_price_mismatch(offer, 6))

    def test_feedback_carries_scoring_inputs_even_without_an_attachment(self):
        self.collector.record_score_prediction_drift(
            expected_score=891, actual_delta=231, cards_summary=["A:m", "K:r"],
            informant_ids=["inf_unicorn_crown", "inf_bandit"], hand_type="high_card", round_num=5)
        url = self.collector.build_github_issue_url(window_size=(1920, 1200))
        body = parse_qs(urlparse(url).query)["body"][0]
        self.assertIn("1920×1200", body)
        for value in ("A:m", "K:r", "inf_unicorn_crown", "inf_bandit"):
            self.assertIn(value, body)
        self.assertLess(body.index("inf_unicorn_crown"), body.index("inf_bandit"))
        self.assertLessEqual(len(url), 6000)

    def test_dense_slots_are_individually_accessible_and_use_visible_centers(self):
        from scarlet_gambit.vision.shop_vision import informant_centers

        for n in (8, 9, 10, 12):
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            ys = [289 + 27 * i for i in range(n)]
            for cy in ys:
                frame[cy - 11:cy + 12, 283:395] = 160
            centers = informant_centers(frame, n)
            self.assertEqual(len(centers), n)
            for i, y in enumerate(ys):
                self.assertLessEqual(abs(y - centers[i][1]), 1)
                self.assertIsNotNone(get_informant_slot_center(i, n))
            self.assertIsNone(get_informant_slot_center(n, n))

    def test_failed_popup_read_cannot_shift_later_cards_or_clear_resync(self):
        from scarlet_gambit.runner.state_sync import inspect_owned_informants_in_shop

        later = get_informant_slot_center(1, 2)[1]
        result = inspect_owned_informants_in_shop(
            hud_owned=2, existing_informants=[], input_sink=FakeInputSink(),
            capture_rgb=lambda: np.zeros((1080, 1920, 3), dtype=np.uint8),
            recognize_popup=lambda _, y: [line("强盗", 425, 364)] if y == later else [],
            card_db=self.db, locales=self.locales,
            park_cursor=lambda: None)
        self.assertIsNone(result)

    def test_fading_owned_popup_recovers_only_after_matching_reads_at_the_same_slot(self):
        from scarlet_gambit.runner.state_sync import inspect_owned_informants_in_shop

        crown = [line("Bloodrose Crown", 430, 345)]
        other = [line("Heir Crown", 430, 421)]
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        first, second = [get_informant_slot_center(i, 2)[1] for i in range(2)]
        for last in (crown, other, []):
            with self.subTest(last=last):
                sink = FakeInputSink()
                first_reads = iter([[], crown, last])
                positions = []

                def read(_, y):
                    positions.append(y)
                    return next(first_reads) if y == first else other

                result = inspect_owned_informants_in_shop(
                    hud_owned=2, existing_informants=[], input_sink=sink,
                    capture_rgb=lambda: frame, recognize_popup=read, card_db=self.db,
                    locales=self.locales, park_cursor=lambda: None)
                if last == crown:
                    self.assertIsNotNone(result)
                    self.assertEqual([card.card_id for card in result], ["inf_bloodrose_crown", "inf_heir_crown"])
                else:
                    self.assertIsNone(result)
                self.assertEqual(positions, [first, first, first, second])
                self.assertEqual([a.reason for a in sink.actions if a.kind == "click"],
                                 ["sync_inspect_informant_0", "sync_inspect_informant_1", "dismiss_informant_popup"])

    def test_incomplete_resync_does_not_authorize_another_action_on_the_same_frame(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        src = Frames(FrameObservation(frame, [
            line("桌边服务", 430, 220), line("知情者2/5", 260, 220), line("28", 355, 55),
            line("下一回合", 1120, 960), line("苦修", 1144, 298), line("8购买", 1370, 469),
        ]))
        src.capture_rgb = lambda: frame
        src.recognize_informant_popup = lambda *_: []
        bot = runner(src)
        self.assertEqual(bot.step_once(), "shop_resync_unconfirmed")
        clicks = [a.reason for a in bot.input_sink.actions if a.kind == "click"]
        self.assertEqual(clicks[-1], "dismiss_informant_popup")
        self.assertTrue(bot.sync_tracker.needs_shop_resync)
