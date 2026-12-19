"""Offline regression cases for v1.0.2 absorption and Windows hardening."""

from __future__ import annotations

import ctypes
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scarlet_gambit.data_loader import CardDatabase, UnknownQueueDeduper, load_all_locales
from scarlet_gambit.gui.card_storage import PortableCards
from scarlet_gambit.gui.controller import GuiController, detect_game_window
from scarlet_gambit.runner.assistant import (
    FrameObservation,
    RunnerConfig,
    ScarletGambitAssistant,
    _find_game_window,
)
from scarlet_gambit.runner.input_driver import FakeInputSink, FocusLost, focus_game_window
from scarlet_gambit.runner.replay_recorder import ReplayConfig, ReplayRecorder
from scarlet_gambit.runner.state_machine import classify_screen_state, find_button_center, is_stage_locked

try:
    from tests.test_runner_vision_seam import ScriptedFrameSource, make_readable_hand_frame
except ImportError:
    from test_runner_vision_seam import ScriptedFrameSource, make_readable_hand_frame


ROOT = Path(__file__).resolve().parents[1]
LOCALES = list(load_all_locales().values())


def line(text: str, x: int = 960, y: int = 500, w: int = 80) -> dict:
    return dict(text=text, words=[dict(text=text, x=x - w // 2, y=y - 12, w=w, h=24)])


def bot_for(*frames, **options):
    source = ScriptedFrameSource([FrameObservation(frame_rgb=None, ocr_lines=f) for f in frames])
    sink = FakeInputSink()
    cfg = RunnerConfig(save_unknown_cards=False, mc_seed=2026, **options)
    return ScarletGambitAssistant(cfg, source, sink, logger=lambda _: None), sink


def shop(clues, seals=None, offer=False, popup=None):
    rows = [
        line("桌边服务", 520, 230),
        line("知情者 0/5", 340, 220),
        line("暂无道具", 680, 390),
        line("暂无道具", 1220, 390),
        line("暂无道具", 680, 610),
        line("下一回合", 1204, 968),
        line(str(clues), 385, 55, 36),
    ]
    if seals is not None:
        rows.append(line(f"火漆印章 {seals}/2", 1609, 436, 120))
    if offer:
        rows.extend([
            line("溢流", 1200, 530),
            line("秘密线索数量加倍，最高20", 1260, 590, 220),
            line("4 购买", 1410, 694),
        ])
    else:
        rows.append(line("暂无道具", 1220, 610))
    return rows + (popup or [])


def _make_fake_kernel32(pid_to_path: dict[int, str], *, fail_query_pids: set[int] | None = None):
    """Fake kernel32 DLL implementing OpenProcess / QueryFullProcessImageNameW / CloseHandle."""
    handles: dict[int, tuple[int, str]] = {}
    fail_pids = set(fail_query_pids or ())
    next_handle = 100

    class _FakeKernel32:
        def __init__(self) -> None:
            self.opened: list[int] = []
            self.closed: list[int] = []

        def OpenProcess(self, access: int, inherit: bool, pid: int):
            nonlocal next_handle
            pid_int = int(pid)
            path = pid_to_path.get(pid_int)
            if not path and pid_int not in fail_pids:
                return 0
            h = next_handle
            next_handle += 1
            handles[h] = (pid_int, path or "")
            self.opened.append(h)
            return h

        def QueryFullProcessImageNameW(self, handle, flags, buf, size_ptr):
            entry = handles.get(handle)
            if not entry:
                return 0
            pid_int, path = entry
            if pid_int in fail_pids or not path:
                return 0
            buf.value = path
            size_ptr._obj.value = len(path)
            return 1

        def CloseHandle(self, handle):
            self.closed.append(handle)
            handles.pop(handle, None)
            return 1

    return _FakeKernel32()


class TestReviewV102(unittest.TestCase):
    def _controller(self, base: Path) -> GuiController:
        ctrl = GuiController(
            user_cards_dir=base,
            settings_path=base / "settings.json",
            pending_dir=base / "pending",
            feedback_queue_dir=base / "feedback",
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
        )
        self.addCleanup(ctrl.shutdown)
        return ctrl

    def _tempdir(self) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def test_window_selection_classification_iconic_and_messages(self) -> None:
        titles: dict[int, str] = {1: "白银之城客户端", 2: "OtherUnrealApp"}
        iconic_set: set[int] = set()
        fg = [1]

        def rect(hwnd: int):
            if hwnd in iconic_set:
                return (0, 0, 0, 0)
            return (0, 0, 1280 * hwnd, 720 * hwnd)

        windows = SimpleNamespace(
            EnumWindows=lambda cb, p: [cb(h, p) for h in list(titles)],
            GetClassName=lambda h: "UnrealWindow",
            IsWindowVisible=lambda h: True,
            IsIconic=lambda h: h in iconic_set,
            ShowWindow=lambda h, cmd: iconic_set.discard(h) or True,
            BringWindowToTop=lambda h: True,
            SetForegroundWindow=lambda h: fg.__setitem__(0, h) or True,
            GetWindowText=lambda h: titles.get(h, ""),
            GetWindowRect=rect,
            GetClientRect=rect,
            GetForegroundWindow=lambda: fg[0],
        )
        # No win32process exe info -> title-based classification
        no_proc = SimpleNamespace(GetWindowThreadProcessId=lambda h: (0, 0))
        with (
            patch.dict(sys.modules, {"win32gui": windows, "win32process": no_proc}),
            patch.object(sys, "platform", "win32"),
        ):
            for title in ("白银之城客户端", "白銀之城", "Silver Palace", "SilverPalace", "Silver Palace - DX12"):
                titles[1] = title
                det = detect_game_window()
                self.assertTrue(det["found"], title)
                self.assertEqual((det["hwnd"], _find_game_window()), (1, 1))

            # Companion / unrelated UE titles are rejected in both detect and focus
            for bad_title in ("Silver Palace Helper", "白银之城启动器", "Unreal Editor", "鸣潮", "Wuthering Waves"):
                titles[1] = bad_title
                det = detect_game_window()
                self.assertFalse(det["found"], bad_title)
                self.assertFalse(det.get("ambiguous"), bad_title)
                self.assertFalse(focus_game_window(1), bad_title)
                with self.assertRaises(RuntimeError):
                    _find_game_window()

            # Minimized (IsIconic) Silver Palace window is STILL detected and restorable!
            titles.clear()
            titles[1] = "白银之城"
            iconic_set.add(1)
            fg[0] = 99
            det_min = detect_game_window()
            self.assertTrue(det_min["found"])
            self.assertEqual(det_min["hwnd"], 1)
            self.assertEqual((det_min["width"], det_min["height"], det_min["focused"]), (0, 0, False))
            self.assertEqual(_find_game_window(), 1)
            self.assertTrue(focus_game_window(1))
            self.assertNotIn(1, iconic_set)

            # Fallback localized (JP/KR) and empty titles accepted ONLY when no rejected UE window exists
            for fb_title in ("シルバーパレス", "실버 팰리스", ""):
                titles.clear()
                titles[1] = fb_title
                fg[0] = 99
                det_fb = detect_game_window()
                self.assertTrue(det_fb["found"], repr(fb_title))
                self.assertEqual(det_fb["hwnd"], 1)
                self.assertTrue(focus_game_window(1))
                # Adding a rejected UE app blocks blind fallback
                titles[2] = "Unreal Editor"
                det_blocked = detect_game_window()
                self.assertFalse(det_blocked["found"], repr(fb_title))
                self.assertFalse(det_blocked["ambiguous"], repr(fb_title))

            # Rejected UE window + 2 fallback windows must NEVER match or report ambiguous=True
            titles.clear()
            titles.update({1: "シルバーパレス", 2: "실버 팰리스", 3: "Unreal Editor"})
            fg[0] = 1
            det_rej_multi = detect_game_window()
            self.assertFalse(det_rej_multi["found"])
            self.assertFalse(det_rej_multi["ambiguous"])
            fg[0] = 99
            det_rej_multi_unfocused = detect_game_window()
            self.assertFalse(det_rej_multi_unfocused["found"])
            self.assertFalse(det_rej_multi_unfocused["ambiguous"])

            # Two strong matches: focused wins; unfocused is ambiguous
            titles.clear()
            titles.update({1: "白银之城", 2: "Silver Palace"})
            fg[0] = 1
            self.assertEqual(_find_game_window(), 1)
            fg[0] = 3
            det_amb = detect_game_window()
            self.assertFalse(det_amb["found"])
            self.assertTrue(det_amb["ambiguous"])

        # Exe-name strong match overrides empty/localized title, and non-SilverPalace exe rejects spoofed title
        titles.clear()
        titles.update({1: "", 2: "Silver Palace"})
        fg[0] = 99
        fake_proc = SimpleNamespace(GetWindowThreadProcessId=lambda h: (1, 1000 + h))
        fake_k32 = _make_fake_kernel32({
            1001: r"\Device\HarddiskVolume1\Games\SilverPalace\SilverPalace-Win64-Shipping.exe",
            1002: r"\Device\HarddiskVolume1\Tools\SilverPalaceHelper.exe",
        })
        with (
            patch.dict(sys.modules, {"win32gui": windows, "win32process": fake_proc}),
            patch("scarlet_gambit.runner.input_driver.ctypes.WinDLL", create=True, return_value=fake_k32),
            patch.object(sys, "platform", "win32"),
        ):
            det_exe = detect_game_window()
            self.assertTrue(det_exe["found"])
            self.assertEqual(det_exe["hwnd"], 1)
            self.assertFalse(focus_game_window(2))
            self.assertTrue(focus_game_window(1))
            self.assertTrue(fake_k32.closed)

        # QueryFullProcessImageNameW failure (returns 0) MUST still CloseHandle and fall back to title match
        titles.clear()
        titles[1] = "白银之城"
        fg[0] = 1
        fake_k32_qfail = _make_fake_kernel32({}, fail_query_pids={1001})
        with (
            patch.dict(sys.modules, {"win32gui": windows, "win32process": fake_proc}),
            patch("scarlet_gambit.runner.input_driver.ctypes.WinDLL", create=True, return_value=fake_k32_qfail),
            patch.object(sys, "platform", "win32"),
        ):
            det_qfail = detect_game_window()
            self.assertTrue(det_qfail["found"])
            self.assertEqual(det_qfail["hwnd"], 1)
            self.assertEqual(fake_k32_qfail.opened, fake_k32_qfail.closed)
            self.assertTrue(fake_k32_qfail.closed)

        # GuiController.start_runner returns distinct messages for ambiguous vs not-found
        ctrl = self._controller(self._tempdir())
        with patch(
            "scarlet_gambit.gui.controller.detect_game_window",
            return_value={"found": False, "title": "", "hwnd": None, "width": 0, "height": 0, "focused": False, "ambiguous": False},
        ):
            res_missing = ctrl.start_runner()
        with patch(
            "scarlet_gambit.gui.controller.detect_game_window",
            return_value={"found": False, "title": "", "hwnd": None, "width": 0, "height": 0, "focused": False, "ambiguous": True},
        ):
            res_ambiguous = ctrl.start_runner()
        self.assertEqual(res_missing["error"], "no_game_window")
        self.assertEqual(res_ambiguous["error"], "no_game_window")
        self.assertNotEqual(res_missing["message"], res_ambiguous["message"])
        self.assertIn("前台", res_ambiguous["message"])

    def test_replay_prune_real_disk_junction_and_onedrive_reparse(self) -> None:
        from scarlet_gambit.runner.replay_recorder import _REPLAY_FORMAT, _is_reparse_link

        class _ClosedWriter:
            def isOpened(self) -> bool:
                return False

            def write(self, img) -> None:
                pass

            def release(self) -> None:
                pass

        root = self._tempdir()
        outside = self._tempdir()

        # Unrelated timestamped directories that must NEVER be pruned
        unrelated_dirs: list[Path] = []
        for idx, (summary_text, create_timeline) in enumerate([
            ('{"kind":"benchmark"}', True),
            ('{"schema_version":1}', True),
            ("{", True),
            (json.dumps({"format": _REPLAY_FORMAT, "schema_version": 1}), False),
        ]):
            d = root / f"20240101_12000{idx}_report"
            d.mkdir()
            (d / "summary.json").write_text(summary_text, encoding="utf-8")
            if create_timeline:
                (d / "timeline.jsonl").touch()
            unrelated_dirs.append(d)

        # Real older managed dump that SHOULD be pruned when max_dumps=1
        old_managed = root / "20240101_120004_old_managed"
        old_managed.mkdir()
        (old_managed / "summary.json").write_text(
            json.dumps({"format": _REPLAY_FORMAT, "schema_version": 1}),
            encoding="utf-8",
        )
        (old_managed / "timeline.jsonl").write_text("", encoding="utf-8")

        # Real NTFS junction on Windows pointing to an outside dir mimicking a managed dump
        junction_path: Path | None = None
        sentinel = outside / "precious.txt"
        if sys.platform == "win32":
            (outside / "summary.json").write_text(
                json.dumps({"format": _REPLAY_FORMAT, "schema_version": 1}),
                encoding="utf-8",
            )
            (outside / "timeline.jsonl").write_text("", encoding="utf-8")
            sentinel.write_text("keep-me", encoding="utf-8")
            junction_path = root / "20240101_120005_junction"
            proc = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(junction_path), str(outside)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            self.addCleanup(lambda jp=junction_path: os.rmdir(jp) if jp.exists() else None)

        rec = ReplayRecorder(
            ReplayConfig(enabled=True, max_dumps=1, output_dir=root),
            video_writer_factory=lambda p, fps, sz: _ClosedWriter(),
        )
        rec.record_tick(screen_state="shop")
        dumped = rec.dump("run_complete")
        self.assertIsNotNone(dumped)
        assert dumped is not None
        summary = json.loads((dumped / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["format"], _REPLAY_FORMAT)
        self.assertEqual(summary["schema_version"], 1)

        # Older managed dump was actually removed from disk; unrelated & junction preserved!
        self.assertFalse(old_managed.exists())
        for d in unrelated_dirs:
            self.assertTrue(d.is_dir(), f"Unrelated dir {d.name} should be preserved")
        if junction_path is not None:
            self.assertTrue(junction_path.exists())
            self.assertTrue(sentinel.is_file())
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep-me")

        # Reparse-point tag classification: OneDrive cloud placeholder != link, mount/symlink/unknown == link
        reparse_attr = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        tag_symlink = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)
        tag_mount = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
        self.assertFalse(_is_reparse_link(SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0, st_reparse_tag=0)))
        self.assertTrue(_is_reparse_link(SimpleNamespace(st_mode=stat.S_IFLNK, st_file_attributes=0, st_reparse_tag=0)))
        self.assertFalse(
            _is_reparse_link(SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=reparse_attr, st_reparse_tag=0x9000001A))
        )
        self.assertTrue(
            _is_reparse_link(SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=reparse_attr, st_reparse_tag=tag_mount))
        )
        self.assertTrue(
            _is_reparse_link(SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=reparse_attr, st_reparse_tag=tag_symlink))
        )
        self.assertTrue(
            _is_reparse_link(SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=reparse_attr))
        )

    def test_do_not_overwrite_corrupt_db(self) -> None:
        base = self._tempdir()
        path = base / "user_cards.json"
        old = '{"existing":{"name":{"zh":"旧卡"}}'.encode("utf-8")  # Missing final brace.
        path.write_bytes(old)
        ctrl = self._controller(base)
        payload = {"id": "local_card", "name_zh": "新卡"}
        result = ctrl.ingest_pending_card(payload)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "card_storage_read_failed")
        self.assertIn("message", result)
        self.assertEqual(path.read_bytes(), old)
        self.assertIsNone(ctrl.card_db.get("local_card"))
        # Once repaired, ingest succeeds and preserves existing edits
        path.write_bytes(old + b"}")
        self.assertTrue(ctrl.ingest_pending_card(payload)["ok"])
        self.assertIn("existing", json.loads(path.read_bytes()))

    def test_malformed_category_in_official_patch(self) -> None:
        store = PortableCards(ROOT / "data/cards.json", self._tempdir())
        store.edits.write_text(json.dumps({"inf_canvassing": {"category": [], "base_price": 7}}), encoding="utf-8")
        card = store.load().get("inf_canvassing")
        assert card is not None
        self.assertEqual((card.category, card.base_price), ("informant", 7))
        self.assertTrue(any("inf_canvassing" in message for message in store.last_warnings))

    def test_missing_purchase_evidence_and_unreadable_seals(self) -> None:
        # 1. Unreadable seal counter blocks buying Data Leak blindly
        bot_no_seals, sink_no_seals = bot_for(shop(16, seals=None, offer=True))
        self.assertEqual(bot_no_seals.step_once(), "shop_next_round")
        self.assertFalse(any("seal_data_leak" in a.reason for a in sink_no_seals.actions if a.kind == "click"))

        # 2. Blank slot without sold_out_confirmed or HUD delta waits instead of prematurely opening Data Leak
        blank_slot = shop(16, 1)[:-1]
        bot, sink = bot_for(shop(16, 1, offer=True), blank_slot, shop(12, 2))
        self.assertEqual(bot.step_once(), "shop_buy")
        self.assertEqual(bot.step_once(), "shop_waiting_purchase")
        self.assertFalse(any(a.reason.startswith("open_data_leak") for a in sink.actions))
        self.assertEqual(bot.step_once(), "shop_open_data_leak")

    def test_data_leak_tooltip_header_body_retry_and_wrong_slot(self) -> None:
        # Immediate abort cases: wrong slot (x=1570), conflicting headers, header+body contradiction
        immediate_cases = [
            (1570, [line("2 | 出售", 1570, 439), line("使用", 1570, 494, 60)]),
            (1570, [line("2 | 出售", 1570, 439), line("使用", 1570, 494, 60), line("溢流", 1320, 455)]),
            (1647, [line("2 | 出售", 1647, 439), line("使用", 1647, 494, 60), line("溢流", 1320, 455), line("衰变", 1320, 470)]),
            (1647, [line("2 | 出售", 1647, 439), line("使用", 1647, 494, 60), line("溢流", 1320, 455), line("摧毁最多2张选定传闻", 1380, 515, 200)]),
        ]
        for x, popup in immediate_cases:
            with self.subTest(case="immediate", x=x, texts=[p["text"] for p in popup]):
                bot, sink = bot_for(shop(16, 1, offer=True), shop(12, 2), shop(12, popup=popup))
                self.assertEqual(bot.step_once(), "shop_buy")
                self.assertEqual(bot.step_once(), "shop_open_data_leak")
                self.assertEqual(bot.step_once(), "shop_data_leak_abort_mismatch")
                self.assertNotIn((x, 494), [a.coords for a in sink.actions if a.kind == "click"])

        # Unidentified tooltip (empty or truncated header, no body) retries 1 tick then aborts on 2nd miss
        for extra in ([], [line("Data Lea", 1320, 455)]):
            with self.subTest(case="retry_miss", extra=[p["text"] for p in extra]):
                popup = [line("2 | 出售", 1647, 439), line("使用", 1647, 494, 60)] + extra
                bot, sink = bot_for(shop(16, 1, offer=True), shop(12, 2), shop(12, popup=popup), shop(12, popup=popup))
                self.assertEqual(bot.step_once(), "shop_buy")
                self.assertEqual(bot.step_once(), "shop_open_data_leak")
                self.assertEqual(bot.step_once(), "shop_waiting_data_leak")
                self.assertEqual(bot.step_once(), "shop_data_leak_abort_mismatch")
                self.assertNotIn((1647, 494), [a.coords for a in sink.actions if a.kind == "click"])

        # Dropped title + clear Data Leak effect text in body band confirms and clicks Use
        body_only_popup = [
            line("2 | 出售", 1647, 439),
            line("使用", 1647, 494, 60),
            line("秘密线索数量加倍，最高20", 1380, 515, 220),
        ]
        bot_body, sink_body = bot_for(shop(16, 1, offer=True), shop(12, 2), shop(12, popup=body_only_popup))
        self.assertEqual(bot_body.step_once(), "shop_buy")
        self.assertEqual(bot_body.step_once(), "shop_open_data_leak")
        self.assertEqual(bot_body.step_once(), "shop_use_data_leak")
        self.assertIn((1647, 494), [a.coords for a in sink_body.actions if a.kind == "click"])

    def test_duplicate_seal_use(self) -> None:
        popup = [line("溢流", 1320, 455), line("使用", 1647, 494, 60)]
        bot, sink = bot_for(shop(16, 1, offer=True), shop(12, 2), shop(12, popup=popup))
        outcomes = [bot.step_once() for _ in range(6)]
        self.assertEqual(outcomes[:3], ["shop_buy", "shop_open_data_leak", "shop_use_data_leak"])
        self.assertEqual(outcomes[3:5], ["shop_waiting_data_leak", "shop_waiting_data_leak"])
        self.assertEqual(outcomes[-1], "shop_data_leak_timeout")
        self.assertEqual(sum(a.reason == "use_data_leak" for a in sink.actions), 1)
        self.assertEqual(bot.seals_used, 0)

    def test_en_round_start_and_score_banner(self) -> None:
        rows = [line("Round Start"), line("Round 1/8"), line("Opponent Score 300"), line("Victory Rewards")]
        bot, sink = bot_for(rows)
        self.assertEqual(bot.step_once(), "banner_continue", sink.actions)
        self.assertIsNone(find_button_center(rows, ["Start"]))
        self.assertEqual(find_button_center(rows + [line("Start", 1450, 910)], ["Start"]), (1450, 910))
        for labels in (["Opponent Score 300"], ["Opponent", "Score 300"], ["Round", "Start"]):
            self.assertEqual(classify_screen_state(["Round 1/8", *labels], LOCALES), "round_banner")
        self.assertEqual(classify_screen_state(["Select Opponent", "Challenge"], LOCALES), "opponent_select")
        # ZH round banner & level select stay intact
        self.assertEqual(classify_screen_state(["回合开始", "回合 1/8", "对手得分 300", "胜利奖励"], LOCALES), "round_banner")
        self.assertEqual(classify_screen_state(["关卡选择", "桌边服务说明", "开始竞秘"], LOCALES), "level_select")

    def test_en_shop_all_card_descriptions_and_unlocked_guard(self) -> None:
        self.assertEqual(classify_screen_state(["Table Service", "Purchase", "Next Round", "Start"], LOCALES), "shop")
        for card in CardDatabase.load().cards:
            rows = ["Table Service", "Reroll", "Next Round", "Purchase", card.name["en"], card.effect_text["en"]]
            with self.subTest(card=card.id, lang="en"):
                self.assertEqual(classify_screen_state(rows, LOCALES), "shop")
            zh_rows = ["桌边服务", "刷新", "下一回合", "购买", card.name["zh"], card.effect_text["zh"]]
            with self.subTest(card=card.id, lang="zh"):
                self.assertEqual(classify_screen_state(zh_rows, LOCALES), "shop")

        self.assertFalse(is_stage_locked(["Difficulty II", "Unlocked", "Begin"], LOCALES))
        for marker in ("Not Unlocked", "Stage Locked", "未解锁"):
            self.assertTrue(is_stage_locked(["Difficulty II", marker], LOCALES))

    def test_ambiguous_opponent_and_manual_level_select_polish(self) -> None:
        menu = [line("红藤漫游", 240, 150), line("已通关 1/3", 1510, 834), line("挑战", 1490, 922)]
        wrong_detail = [line("关卡选择"), line("阿芙"), line("难度I", 1450, 530), line("开始竞秘", 1460, 912)]
        right_detail = [line("关卡选择"), line("格拉蒂娅"), line("难度I", 1450, 530), line("开始竞秘", 1460, 912)]
        unnamed_detail = [line("关卡选择"), line("难度I", 1450, 530), line("开始竞秘", 1460, 912)]

        # 1. Wrong opponent on level_select aborts after both unconfirmed switch and confirmed challenge
        for rows, expected in ((menu, "opponent_select_switch"), (menu + [line("格拉蒂娅", 250)], "opponent_challenge")):
            bot, sink = bot_for(rows, wrong_detail, opponent_id="gratia", difficulty="I")
            self.assertEqual(bot.step_once(), expected)
            self.assertEqual(bot.step_once(), "opponent_select_mismatch")
            self.assertEqual((bot.opponent.id, bot.cfg.opponent_id), ("gratia", "gratia"))
            clicks = [a.reason for a in sink.actions if a.kind == "click"]
            self.assertEqual(clicks, ["opponent_page_next" if rows is menu else "opponent_challenge"])

        # 2. Unconfirmed menu followed by unnamed level_select aborts; confirmed challenge + unnamed proceeds
        bot_u, _ = bot_for(menu, unnamed_detail, opponent_id="gratia", difficulty="I")
        self.assertEqual(bot_u.step_once(), "opponent_select_switch")
        self.assertEqual(bot_u.step_once(), "opponent_select_mismatch")
        bot_c, _ = bot_for(menu + [line("格拉蒂娅", 250)], unnamed_detail, opponent_id="gratia", difficulty="I")
        self.assertEqual(bot_c.step_once(), "opponent_challenge")
        self.assertEqual(bot_c.step_once(), "level_start")

        # 3. P2 polish: user manually navigates to the CORRECT opponent's level_select after unconfirmed menu -> proceeds!
        bot_m, _ = bot_for(menu, right_detail, opponent_id="gratia", difficulty="I")
        self.assertEqual(bot_m.step_once(), "opponent_select_switch")
        self.assertEqual(bot_m.step_once(), "level_start")
        self.assertEqual((bot_m.opponent.id, bot_m.cfg.opponent_id), ("gratia", "gratia"))

        # 4. Page-1 opponent unreadable 5 times -> waits then mismatch with zero clicks
        bot_w, sink_w = bot_for(menu, opponent_id="alf", difficulty="I")
        self.assertEqual([bot_w.step_once() for _ in range(6)], ["waiting_opponent"] * 5 + ["opponent_select_mismatch"])
        self.assertFalse(any(a.kind == "click" for a in sink_w.actions))

    def test_no_plays_left_timeout_dry_run_replay_and_focus_pause_reset(self) -> None:
        class _ClosedWriter:
            def isOpened(self) -> bool:
                return False

            def write(self, img) -> None:
                pass

            def release(self) -> None:
                pass

        cards = [
            ("A", "moon"), ("K", "moon"), ("Q", "moon"), ("J", "moon"), ("10", "moon"),
            ("2", "rose"), ("4", "feather"), ("6", "snowflake"),
        ]
        rgb = make_readable_hand_frame(cards)
        rows = [
            line("回合 1/8"),
            line("出牌(0)", 1228, 692),
            line("弃牌(0)", 690, 683),
            line("对手得分 300"),
            line("8/8", 960, 1000),
        ]

        # 1. Live mode waits cleanly, never clicks, then times out with replay dump
        replay_dir = self._tempdir()
        rec = ReplayRecorder(
            ReplayConfig(enabled=True, max_dumps=5, output_dir=replay_dir),
            video_writer_factory=lambda p, fps, sz: _ClosedWriter(),
        )
        source = ScriptedFrameSource([FrameObservation(frame_rgb=rgb, ocr_lines=rows)])
        sink = FakeInputSink()
        bot = ScarletGambitAssistant(
            RunnerConfig(save_unknown_cards=False, dry_run=False),
            source,
            sink,
            replay_recorder=rec,
            logger=lambda _: None,
        )
        with patch("scarlet_gambit.runner.assistant.time.monotonic", return_value=100.0) as clock:
            self.assertEqual(bot.step_once(), "waiting_round_end")
            clock.return_value += bot.cfg.post_play_timeout_s
            self.assertEqual(bot.step_once(), "stopped_unconfirmed")
        self.assertFalse([a.reason for a in sink.actions if a.kind == "click"])
        self.assertEqual(bot._round_plays_used, 0)
        dumped_dirs = [p for p in replay_dir.iterdir() if p.is_dir() and "stopped_unconfirmed" in p.name]
        self.assertEqual(len(dumped_dirs), 1)

        # 2. Dry-run never times out into stopped_unconfirmed
        bot_dry = ScarletGambitAssistant(
            RunnerConfig(save_unknown_cards=False, dry_run=True),
            ScriptedFrameSource([FrameObservation(frame_rgb=rgb, ocr_lines=rows)]),
            FakeInputSink(),
            logger=lambda _: None,
        )
        with patch("scarlet_gambit.runner.assistant.time.monotonic", return_value=100.0) as clock:
            self.assertEqual(bot_dry.step_once(), "waiting_round_end")
            clock.return_value += bot_dry.cfg.post_play_timeout_s + 10.0
            self.assertEqual(bot_dry.step_once(), "waiting_round_end")

        # 3. Focus pause (both unfocused check and FocusLost exception) resets the timeout clock
        sink_fp = FakeInputSink()
        src_fp = ScriptedFrameSource([FrameObservation(frame_rgb=rgb, ocr_lines=rows)])
        bot_fp = ScarletGambitAssistant(
            RunnerConfig(save_unknown_cards=False, dry_run=False),
            src_fp,
            sink_fp,
            logger=lambda _: None,
        )
        with patch("scarlet_gambit.runner.assistant.time.monotonic", return_value=100.0) as clock:
            self.assertEqual(bot_fp.step_once(), "waiting_round_end")
            clock.return_value = 130.0
            sink_fp.focused = False
            self.assertEqual(bot_fp.step_once(), "paused_unfocused")
            sink_fp.focused = True
            clock.return_value = 160.0  # > 45s after 100.0, but timer was reset on pause!
            self.assertEqual(bot_fp.step_once(), "waiting_round_end")
            # Now raise FocusLost during capture -> also resets timer
            orig_capture = src_fp.capture
            src_fp.capture = lambda lang="zh-Hans-CN": (_ for _ in ()).throw(FocusLost("lost"))
            clock.return_value = 190.0
            self.assertEqual(bot_fp.step_once(), "paused_unfocused")
            src_fp.capture = orig_capture
            clock.return_value = 220.0
            self.assertEqual(bot_fp.step_once(), "waiting_round_end")

    def test_pending_queue_windows_hardening_and_multithreaded_concurrency(self) -> None:
        from scarlet_gambit.pending_queue import append_record, read_queue, update_queue_status

        base = self._tempdir()
        ctrl = self._controller(base)
        self.assertFalse(hasattr(ctrl, "_write_queue_records"))
        qpath = base / "pending" / "queue.jsonl"
        qpath.parent.mkdir(parents=True, exist_ok=True)

        # 1. UTF-8 BOM + missing trailing newline -> append_record separates cleanly, read_queue decodes BOM
        qpath.write_bytes(b"\xef\xbb\xbf" + json.dumps({"id": "bom-1", "name_guess": "零", "status": "pending"}, ensure_ascii=False).encode("utf-8"))
        append_record(qpath, {"id": "bom-2", "name_guess": "壹", "status": "pending"})
        loaded = read_queue(qpath)
        self.assertEqual([r["id"] for r in loaded], ["bom-1", "bom-2"])

        # 2. Real OS lock failure (directory occupying .lock path) falls back cleanly across read_queue & GUI APIs
        lock_path = qpath.with_name(qpath.name + ".lock")
        lock_path.unlink(missing_ok=True)
        lock_path.mkdir()
        try:
            self.assertEqual([r["id"] for r in read_queue(qpath)], ["bom-1", "bom-2"])
            pending_resp = ctrl.get_pending_cards()
            self.assertEqual(pending_resp["pending_count"], 2)
            snap = ctrl.get_state_snapshot()
            self.assertEqual(snap["counts"]["pending_total"], 2)
        finally:
            lock_path.rmdir()

        # 3. Real multi-threaded concurrency via public seams (append + dismiss + ingest)
        qpath.unlink()
        seed_writer = UnknownQueueDeduper(qpath)
        seed_ids: list[str] = []
        for i in range(10):
            rec = seed_writer.enqueue(
                name_guess=f"种子卡{i}",
                category_hint="informant",
                price=3 + (i % 4),
                effect_ocr=f"独特效果描述编号_{i:02d}_alpha_{i * 17}",
            )
            assert rec is not None
            seed_ids.append(rec["id"])

        errors: list[BaseException] = []
        barrier = threading.Barrier(3)

        def _appender() -> None:
            try:
                w = UnknownQueueDeduper(qpath)
                barrier.wait(timeout=5.0)
                for j in range(15):
                    rec = w.enqueue(
                        name_guess=f"新增并发卡{j}",
                        category_hint="informant",
                        price=5,
                        effect_ocr=f"并发新增独特效果_{j:02d}_beta_{j * 31}",
                    )
                    assert rec is not None
            except BaseException as exc:
                errors.append(exc)

        def _dismisser() -> None:
            try:
                barrier.wait(timeout=5.0)
                for qid in seed_ids[:5]:
                    res = ctrl.dismiss_pending_card(qid)
                    assert res["ok"], res
            except BaseException as exc:
                errors.append(exc)

        def _ingester() -> None:
            try:
                barrier.wait(timeout=5.0)
                for idx, qid in enumerate(seed_ids[5:]):
                    res = ctrl.ingest_pending_card({"id": f"local_conc_{idx}", "name_zh": f"并发入库{idx}", "queue_id": qid})
                    assert res["ok"], res
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=_appender),
            threading.Thread(target=_dismisser),
            threading.Thread(target=_ingester),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(errors, [])

        final_records = read_queue(qpath)
        self.assertEqual(len(final_records), 25)
        by_id = {r["id"]: r["status"] for r in final_records}
        for qid in seed_ids[:5]:
            self.assertEqual(by_id[qid], "dismissed")
        for qid in seed_ids[5:]:
            self.assertEqual(by_id[qid], "ingested")
            # Dismissing an already-ingested item must fail and preserve "ingested"
            self.assertFalse(ctrl.dismiss_pending_card(qid)["ok"])
            self.assertEqual({r["id"]: r["status"] for r in read_queue(qpath)}[qid], "ingested")

        # 4. Transient PermissionError retry on Windows + permanent OSError preserves original bytes & leaves no temp files
        target_pending = next(r["id"] for r in final_records if r["status"] == "pending")
        if os.name == "nt":
            real_replace = os.replace
            calls = {"n": 0}

            def _flaky_replace(src, dst):
                calls["n"] += 1
                if calls["n"] <= 2:
                    raise PermissionError("AV scanner lock")
                return real_replace(src, dst)

            with patch("scarlet_gambit.pending_queue.os.replace", side_effect=_flaky_replace):
                self.assertTrue(update_queue_status(qpath, {target_pending}, "dismissed"))
            self.assertEqual(calls["n"], 3)

        another_pending = next(r["id"] for r in read_queue(qpath) if r["status"] == "pending")
        original_bytes = qpath.read_bytes()
        with patch("scarlet_gambit.pending_queue.os.replace", side_effect=OSError("busy")):
            res_fail = ctrl.dismiss_pending_card(another_pending)
            self.assertFalse(res_fail["ok"])
            self.assertEqual(res_fail["error"], "queue_write_failed")
        self.assertEqual(qpath.read_bytes(), original_bytes)
        leftover_tmps = [p for p in qpath.parent.iterdir() if p.name.startswith("queue.jsonl.") and p.name != "queue.jsonl.lock"]
        self.assertEqual(leftover_tmps, [])


if __name__ == "__main__":
    unittest.main()
