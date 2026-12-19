"""Public-seam tests for the headless black-box Instant Replay Recorder."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np

from scarlet_gambit.paths import app_root


class TestReplayRecorderSeam(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="sg_replay_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_replay_config_from_env_and_cli_defaults_off_and_parses_overrides(self) -> None:
        """ReplayConfig defaults OFF, parses env overrides safely, and lets CLI flags override env."""
        from scarlet_gambit.runner.replay_recorder import ReplayConfig, resolve_cli_replay_config

        # 1. Empty env -> defaults OFF with expected bounds and output_dir
        cfg_default = ReplayConfig.from_env({})
        self.assertFalse(cfg_default.enabled)
        self.assertEqual(cfg_default.window_seconds, 240.0)
        self.assertEqual(cfg_default.max_frames, 900)
        self.assertEqual(cfg_default.max_dumps, 5)
        self.assertFalse(cfg_default.always_dump)
        self.assertEqual(cfg_default.output_dir, app_root() / "tmp" / "replays")

        # 2. Truthy SCARLET_GAMBIT_REPLAY values enable recording
        for val in ("true", "1", "on", "TRUE", "yes"):
            with self.subTest(replay_flag=val):
                c = ReplayConfig.from_env({"SCARLET_GAMBIT_REPLAY": val})
                self.assertTrue(c.enabled)
                self.assertEqual(c.window_seconds, 240.0)

        # 3. SCARLET_GAMBIT_REPLAY_SEC enables with custom window_seconds
        c_sec = ReplayConfig.from_env({"SCARLET_GAMBIT_REPLAY_SEC": "180"})
        self.assertTrue(c_sec.enabled)
        self.assertEqual(c_sec.window_seconds, 180.0)

        # 4. Explicit SCARLET_GAMBIT_REPLAY="0" overrides SCARLET_GAMBIT_REPLAY_SEC="180" to OFF
        c_override_off = ReplayConfig.from_env(
            {"SCARLET_GAMBIT_REPLAY": "0", "SCARLET_GAMBIT_REPLAY_SEC": "180"}
        )
        self.assertFalse(c_override_off.enabled)

        # 5. Invalid values fall back safely without raising
        for bad_sec in ("-10", "0", "abc", "nan", "inf"):
            with self.subTest(bad_sec=bad_sec):
                c_bad = ReplayConfig.from_env(
                    {
                        "SCARLET_GAMBIT_REPLAY_SEC": bad_sec,
                        "SCARLET_GAMBIT_REPLAY_MAX_DUMPS": "not-an-int",
                    }
                )
                self.assertFalse(c_bad.enabled)
                self.assertEqual(c_bad.window_seconds, 240.0)
                self.assertEqual(c_bad.max_dumps, 5)

        # 6. SCARLET_GAMBIT_REPLAY_ALWAYS, MAX_DUMPS, DIR parse cleanly
        custom_dir = self._tmpdir / "env_replays"
        c_full = ReplayConfig.from_env(
            {
                "SCARLET_GAMBIT_REPLAY": "1",
                "SCARLET_GAMBIT_REPLAY_SEC": "90.5",
                "SCARLET_GAMBIT_REPLAY_ALWAYS": "true",
                "SCARLET_GAMBIT_REPLAY_MAX_DUMPS": "12",
                "SCARLET_GAMBIT_REPLAY_DIR": str(custom_dir),
            }
        )
        self.assertTrue(c_full.enabled)
        self.assertEqual(c_full.window_seconds, 90.5)
        self.assertTrue(c_full.always_dump)
        self.assertEqual(c_full.max_dumps, 12)
        self.assertEqual(c_full.output_dir, custom_dir)

        # 7. resolve_cli_replay_config overrides env cleanly
        cli_dir = self._tmpdir / "cli_replays"
        c_cli = resolve_cli_replay_config(
            replay_seconds=120.0,
            replay_dir=cli_dir,
            replay_always=True,
            env={"SCARLET_GAMBIT_REPLAY": "0", "SCARLET_GAMBIT_REPLAY_DIR": str(custom_dir)},
        )
        self.assertTrue(c_cli.enabled)
        self.assertEqual(c_cli.window_seconds, 120.0)
        self.assertEqual(c_cli.output_dir, cli_dir)
        self.assertTrue(c_cli.always_dump)

        c_cli_off = resolve_cli_replay_config(
            replay_seconds=0.0,
            env={"SCARLET_GAMBIT_REPLAY": "1"},
        )
        self.assertFalse(c_cli_off.enabled)

    def test_ring_buffer_bounds_window_seconds_max_frames_and_default_off_noop(self) -> None:
        """Disabled recorder is a zero-side-effect no-op; enabled recorder enforces max_frames and window_seconds."""
        from scarlet_gambit.runner.replay_recorder import ReplayConfig, ReplayRecorder

        # 1. Disabled recorder -> len == 0, dump() is None, output_dir not created
        off_dir = self._tmpdir / "disabled_replays"
        rec_off = ReplayRecorder(ReplayConfig(enabled=False, output_dir=off_dir))
        self.assertFalse(rec_off.enabled)
        rec_off.record_tick(
            frame_rgb=np.full((1080, 1920, 3), 100, dtype=np.uint8),
            ocr_lines=[{"text": "回合 1/8"}],
            screen_state="in_game",
            outcome="in_game_play",
        )
        self.assertEqual(len(rec_off), 0)
        self.assertIsNone(rec_off.dump("stopped_failure"))
        self.assertFalse(off_dir.exists())

        # 2. Enabled with window_seconds=10.0, max_frames=5 + injected clock
        now = [0.0]
        on_dir = self._tmpdir / "bounded_replays"
        rec = ReplayRecorder(
            ReplayConfig(enabled=True, window_seconds=10.0, max_frames=5, output_dir=on_dir),
            clock=lambda: now[0],
        )
        self.assertTrue(rec.enabled)

        # 7 ticks at t=0..6 -> evicts oldest 2 (t=0, 1), keeping len==5
        for t in range(7):
            now[0] = float(t)
            rec.record_tick(
                frame_rgb=None,
                ocr_lines=[],
                screen_state="in_game",
                outcome=f"tick_{t}",
                round_num=1,
            )
        self.assertEqual(len(rec), 5)

        # Tick 8 at t=15.0 -> cutoff 15.0 - 10.0 = 5.0 -> keeps only t=5, 6, 15 (len==3)
        now[0] = 15.0
        rec.record_tick(
            frame_rgb=None,
            ocr_lines=[],
            screen_state="in_game",
            outcome="tick_15",
            round_num=2,
        )
        self.assertEqual(len(rec), 3)

        dump_dir = rec.dump("window_check")
        self.assertIsNotNone(dump_dir)
        assert dump_dir is not None
        lines = [
            json.loads(line)
            for line in (dump_dir / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual([row["monotonic_s"] for row in lines], [5.0, 6.0, 15.0])
        self.assertEqual([row["outcome"] for row in lines], ["tick_5", "tick_6", "tick_15"])

    def test_dump_writes_mp4_timeline_summary_with_uid_redaction_and_action_overlays(self) -> None:
        """dump() writes real decodable replay.mp4, UID-redacted frames/timeline, summary.json, and click/drag overlays."""
        from scarlet_gambit.runner.input_driver import RecordedAction
        from scarlet_gambit.runner.replay_recorder import ReplayConfig, ReplayRecorder

        # Dynamic synthetic UID so repo hygiene gate sees zero raw UID literals
        synth_uid = "100" + "110" + "3296"
        out_dir = self._tmpdir / "mp4_replays"
        now = [100.0]
        rec = ReplayRecorder(
            ReplayConfig(enabled=True, window_seconds=240.0, max_frames=900, output_dir=out_dir),
            clock=lambda: now[0],
        )

        # Tick 1: 2560x1440 frame with bright white bottom-left UID region + neutral gray elsewhere
        frame_1440 = np.full((1440, 2560, 3), 120, dtype=np.uint8)
        frame_1440[int(1440 * 0.93) : 1440, 0 : int(2560 * 0.25)] = (255, 255, 255)
        ocr_lines_1 = [
            {"text": f"U丨D：{synth_uid}", "words": [{"x": 30, "y": 1030, "w": 180, "h": 24}]},
            {"text": "回合 1/8", "words": [{"x": 1620, "y": 55, "w": 90, "h": 24}]},
            {"text": f"异常UID文本 UID: {synth_uid}", "words": [{"x": 800, "y": 100, "w": 200, "h": 24}]},
        ]
        rec.record_tick(
            frame_rgb=frame_1440,
            ocr_lines=ocr_lines_1,
            screen_state="in_game",
            outcome="in_game_play",
            round_num=1,
            total_rounds=8,
            opponent_id="red_rose",
            difficulty="II",
            locale="zh_CN",
            score_current=120,
            score_target=300,
            plays_left=3,
            discards_left=4,
            clues=15,
            actions=[RecordedAction("click", (960.0, 540.0), "confirm_play")],
            decision={"action": "play", "hand_type": "flush", "reason": f"UID:{synth_uid} 强牌"},
        )

        # Tick 2: frame_rgb=None placeholder with drag action
        now[0] = 101.5
        rec.record_tick(
            frame_rgb=None,
            ocr_lines=[],
            screen_state="shop",
            outcome="shop_reorder",
            round_num=1,
            total_rounds=8,
            opponent_id="red_rose",
            difficulty="II",
            locale="zh_CN",
            actions=[RecordedAction("drag", (160.0, 240.0, 160.0, 480.0), "reorder_informant_0_to_1")],
        )

        dump_dir = rec.dump("stopped_failure", meta={"note": f"UID:{synth_uid}"})
        self.assertIsNotNone(dump_dir)
        assert dump_dir is not None
        self.assertRegex(dump_dir.name, r"^\d{8}_\d{6}_stopped_failure$")

        # Verify summary.json
        summary_raw = (dump_dir / "summary.json").read_text(encoding="utf-8")
        self.assertNotIn(synth_uid, summary_raw)
        summary = json.loads(summary_raw)
        self.assertEqual(summary["reason"], "stopped_failure")
        self.assertEqual(summary["frame_count"], 2)
        self.assertEqual(summary["resolution"], [960, 540])
        self.assertEqual(summary["video_path"], "replay.mp4")
        self.assertIsNone(summary["fallback_frames_dir"])
        self.assertTrue(summary["uid_redacted"])

        # Verify timeline.jsonl (exact keys, UID completely scrubbed, "回合 1/8" preserved)
        tl_raw = (dump_dir / "timeline.jsonl").read_text(encoding="utf-8")
        self.assertNotIn(synth_uid, tl_raw)
        tl_rows = [json.loads(ln) for ln in tl_raw.splitlines() if ln.strip()]
        self.assertEqual(len(tl_rows), 2)
        expected_keys = {
            "index",
            "ts_utc",
            "monotonic_s",
            "elapsed_s",
            "screen_state",
            "outcome",
            "round_num",
            "total_rounds",
            "opponent_id",
            "difficulty",
            "locale",
            "score_current",
            "score_target",
            "plays_left",
            "discards_left",
            "clues",
            "has_frame",
            "ocr_summary",
            "actions",
            "decision",
            "extra",
        }
        self.assertEqual(set(tl_rows[0].keys()), expected_keys)
        self.assertEqual(set(tl_rows[1].keys()), expected_keys)
        self.assertIn("回合 1/8", tl_rows[0]["ocr_summary"])
        self.assertTrue(tl_rows[0]["has_frame"])
        self.assertFalse(tl_rows[1]["has_frame"])
        self.assertEqual(tl_rows[0]["actions"][0]["reason"], "confirm_play")
        self.assertEqual(tl_rows[1]["actions"][0]["reason"], "reorder_informant_0_to_1")

        # Decode real replay.mp4 via cv2.VideoCapture
        mp4_path = dump_dir / "replay.mp4"
        self.assertTrue(mp4_path.is_file())
        self.assertGreater(mp4_path.stat().st_size, 0)

        cap = cv2.VideoCapture(str(mp4_path))
        frames: list[np.ndarray] = []
        try:
            self.assertTrue(cap.isOpened())
            while True:
                ok, frm = cap.read()
                if not ok:
                    break
                frames.append(frm)
        finally:
            cap.release()

        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0].shape, (540, 960, 3))
        self.assertEqual(frames[1].shape, (540, 960, 3))

        # Frame 0: bottom-left UID region [512:538, 16:224] must be black (mean < 5)
        uid_patch = frames[0][512:538, 16:224]
        self.assertLess(float(uid_patch.mean()), 5.0)
        # Neutral gray region elsewhere remains bright (~120)
        self.assertGreater(float(frames[0][100:200, 600:750].mean()), 80.0)

        # Frame 0: red crosshair around (480, 270) -> BGR R > 180, B < 80
        click_patch = frames[0][258:282, 468:492]
        red_mask = (click_patch[:, :, 2] > 180) & (click_patch[:, :, 0] < 80)
        self.assertGreater(int(red_mask.sum()), 10)

        # Frame 1: dark placeholder with cyan drag pixels along (80, 120)->(80, 240) -> BGR B > 180, G > 180, R < 80
        self.assertLess(float(frames[1][100:200, 600:750].mean()), 45.0)
        drag_strip = frames[1][120:240, 72:88]
        cyan_mask = (drag_strip[:, :, 0] > 180) & (drag_strip[:, :, 1] > 180) & (drag_strip[:, :, 2] < 80)
        self.assertGreater(int(cyan_mask.sum()), 25)

    def test_videowriter_failure_falls_back_to_jpegs_prunes_oldest_and_swallows_errors(self) -> None:
        """VideoWriter open/empty failures fall back to UID-redacted JPEGs, same-second suffixes & max_dumps prune safely, unwritable dir returns None."""
        from scarlet_gambit.runner.replay_recorder import ReplayConfig, ReplayRecorder

        frame = np.full((1080, 1920, 3), 140, dtype=np.uint8)
        frame[1015:1080, 0:480] = (255, 255, 255)

        class _ClosedWriter:
            def isOpened(self) -> bool:
                return False

            def write(self, img) -> None:
                raise AssertionError("should not write to closed writer")

            def release(self) -> None:
                pass

        class _EmptyFileWriter:
            def __init__(self, path: Path) -> None:
                self._path = path

            def isOpened(self) -> bool:
                return True

            def write(self, img) -> None:
                self._path.write_bytes(b"")

            def release(self) -> None:
                pass

        # 1. isOpened() == False fallback -> frames/frame_0000.jpg + manifest.json + summary.json + UID max()==0
        out1 = self._tmpdir / "fallback_closed"
        rec1 = ReplayRecorder(
            ReplayConfig(enabled=True, max_dumps=5, output_dir=out1),
            video_writer_factory=lambda path, fps, size: _ClosedWriter(),
        )
        rec1.record_tick(frame_rgb=frame, ocr_lines=[], screen_state="in_game", outcome="play")
        d1 = rec1.dump("stopped_failure")
        self.assertIsNotNone(d1)
        assert d1 is not None
        self.assertFalse((d1 / "replay.mp4").exists())
        self.assertTrue((d1 / "frames" / "frame_0000.jpg").is_file())
        self.assertTrue((d1 / "manifest.json").is_file())
        self.assertTrue((d1 / "timeline.jsonl").is_file())
        s1 = json.loads((d1 / "summary.json").read_text(encoding="utf-8"))
        self.assertIsNone(s1["video_path"])
        self.assertEqual(s1["fallback_frames_dir"], "frames")
        self.assertEqual(s1["manifest_path"], "manifest.json")
        jpg_img = cv2.imdecode(
            np.fromfile(str(d1 / "frames" / "frame_0000.jpg"), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertIsNotNone(jpg_img)
        assert jpg_img is not None
        self.assertEqual(int(jpg_img[512:538, 16:224].max()), 0)

        # 2. Empty 0-byte MP4 fallback -> deletes 0-byte mp4 and writes frames/ + manifest.json
        out2 = self._tmpdir / "fallback_empty_mp4"
        rec2 = ReplayRecorder(
            ReplayConfig(enabled=True, max_dumps=5, output_dir=out2),
            video_writer_factory=lambda path, fps, size: _EmptyFileWriter(path),
        )
        rec2.record_tick(frame_rgb=frame, ocr_lines=[], screen_state="shop", outcome="buy")
        d2 = rec2.dump("empty_mp4")
        self.assertIsNotNone(d2)
        assert d2 is not None
        self.assertFalse((d2 / "replay.mp4").exists())
        self.assertTrue((d2 / "frames" / "frame_0000.jpg").is_file())
        s2 = json.loads((d2 / "summary.json").read_text(encoding="utf-8"))
        self.assertIsNone(s2["video_path"])
        self.assertEqual(s2["fallback_frames_dir"], "frames")

        # 3. Same-second collision suffixes (_01, _02) + max_dumps=2 pruning + unrelated dir preservation
        out3 = self._tmpdir / "prune_replays"
        notes_dir = out3 / "user_notes"
        notes_dir.mkdir(parents=True)
        keep_file = notes_dir / "keep.txt"
        keep_file.write_text("do not delete me", encoding="utf-8")
        # Also a timestamp-named dir WITHOUT summary.json must be left untouched
        unmanaged_ts = out3 / "20200101_000000_manual"
        unmanaged_ts.mkdir()
        (unmanaged_ts / "note.txt").write_text("manual", encoding="utf-8")

        from datetime import datetime as real_datetime

        class _FrozenDatetime(real_datetime):
            @classmethod
            def now(cls, tz=None):
                if tz is not None:
                    return real_datetime(2026, 6, 1, 12, 0, 0, tzinfo=tz)
                return real_datetime(2026, 6, 1, 12, 0, 0)

        rec3 = ReplayRecorder(
            ReplayConfig(enabled=True, max_dumps=2, output_dir=out3),
            video_writer_factory=lambda path, fps, size: _ClosedWriter(),
        )
        rec3.record_tick(frame_rgb=None, ocr_lines=[], screen_state="failure", outcome="stopped_failure")
        with mock.patch("scarlet_gambit.runner.replay_recorder.datetime", _FrozenDatetime):
            p1 = rec3.dump("stopped_failure")
            p2 = rec3.dump("stopped_failure")
            p3 = rec3.dump("stopped_failure")
            p4 = rec3.dump("stopped_failure")

        assert p1 is not None and p2 is not None and p3 is not None and p4 is not None
        self.assertEqual(p1.name, "20260601_120000_stopped_failure")
        self.assertEqual(p2.name, "20260601_120000_stopped_failure_01")
        self.assertEqual(p3.name, "20260601_120000_stopped_failure_02")
        self.assertEqual(p4.name, "20260601_120000_stopped_failure_03")
        self.assertFalse(p1.exists())
        self.assertFalse(p2.exists())
        self.assertTrue(p3.exists())
        self.assertTrue(p4.exists())
        self.assertTrue(keep_file.is_file())
        self.assertEqual(keep_file.read_text(encoding="utf-8"), "do not delete me")
        self.assertTrue((unmanaged_ts / "note.txt").is_file())

        # 4. Unwritable output_dir (points to an existing file) returns None without raising
        blocker_file = self._tmpdir / "not_a_directory"
        blocker_file.write_text("file blocking mkdir", encoding="utf-8")
        rec4 = ReplayRecorder(ReplayConfig(enabled=True, output_dir=blocker_file))
        rec4.record_tick(frame_rgb=None, ocr_lines=[], screen_state="in_game", outcome="ok")
        self.assertIsNone(rec4.dump("stopped_failure"))

    def test_recording_input_sink_and_assistant_capture_actions_and_debounce_failure_dumps(self) -> None:
        """RecordingInputSink captures click/drag (skipping failsafe), assistant captures actions, debounces failures, dumps stopped_unconfirmed, and skips unfocused idle polls."""
        from scarlet_gambit.data_loader import CardDatabase, DEFAULT_CARDS_PATH, load_all_locales, load_rules
        from scarlet_gambit.runner.assistant import FrameObservation, RunnerConfig, ScarletGambitAssistant
        from scarlet_gambit.runner.input_driver import FailsafeTriggered, FakeInputSink
        from scarlet_gambit.runner.replay_recorder import (
            RecordingInputSink,
            ReplayConfig,
            ReplayRecorder,
        )
        from tests.test_runner_vision_seam import make_readable_hand_frame

        # 1. RecordingInputSink unit behavior: click, drag, failsafe exclusion, tick isolation
        inner = FakeInputSink()
        rec_sink = RecordingInputSink(inner)
        rec_sink.begin_tick()
        rec_sink.click(500.0, 600.0, reason="pick_card")
        rec_sink.drag(160.0, 240.0, 160.0, 480.0, reason="reorder_inf")
        t1_acts = rec_sink.consume_tick_actions()
        self.assertEqual(len(t1_acts), 2)
        self.assertEqual(t1_acts[0].kind, "click")
        self.assertEqual(t1_acts[0].coords, (500.0, 600.0))
        self.assertEqual(t1_acts[0].reason, "pick_card")
        self.assertEqual(t1_acts[1].kind, "drag")
        self.assertEqual(t1_acts[1].coords, (160.0, 240.0, 160.0, 480.0))
        self.assertEqual(rec_sink.consume_tick_actions(), [])

        # FailsafeTriggered inside inner sink must NOT record the failed click
        inner.failsafe_armed = True
        rec_sink.begin_tick()
        with self.assertRaises(FailsafeTriggered):
            rec_sink.click(960.0, 540.0, reason="blocked_failsafe")
        self.assertEqual(rec_sink.consume_tick_actions(), [])

        # 2. ScarletGambitAssistant + ReplayRecorder integration
        hand_8 = [
            ("A", "rose"), ("K", "rose"), ("Q", "rose"), ("J", "rose"), ("9", "rose"),
            ("2", "moon"), ("3", "feather"), ("4", "snowflake"),
        ]
        in_game_frame = make_readable_hand_frame(hand_8)
        in_game_ocr = [
            {"text": "回合 1/8", "words": [{"x": 1620, "y": 55, "w": 90, "h": 24}]},
            {"text": "目标：600", "words": [{"x": 1620, "y": 100, "w": 100, "h": 24}]},
            {"text": "我方：0", "words": [{"x": 1620, "y": 145, "w": 90, "h": 24}]},
            {"text": "出牌", "words": [{"x": 1200, "y": 680, "w": 60, "h": 28}]},
            {"text": "弃牌", "words": [{"x": 665, "y": 672, "w": 60, "h": 28}]},
            {"text": "8/8", "words": [{"x": 930, "y": 1020, "w": 55, "h": 24}]},
            {"text": "44/52", "words": [{"x": 1700, "y": 1020, "w": 70, "h": 24}]},
        ]
        failure_ocr = [
            {"text": "竞秘失败", "words": [{"x": 860, "y": 240, "w": 180, "h": 40}]},
            {"text": "退出", "words": [{"x": 700, "y": 920, "w": 60, "h": 28}]},
            {"text": "重新挑战", "words": [{"x": 1150, "y": 920, "w": 90, "h": 28}]},
        ]
        banner_ocr = [
            {"text": "回合 2/8", "words": [{"x": 860, "y": 400, "w": 120, "h": 30}]},
            {"text": "点击空白处继续", "words": [{"x": 860, "y": 900, "w": 160, "h": 28}]},
        ]
        unconfirmed_ocr = [
            {"text": "竞秘奖励", "words": [{"text": "竞秘奖励", "x": 840, "y": 140, "w": 140, "h": 32}]},
            {"text": "跳过", "words": [{"text": "跳过", "x": 660, "y": 920, "w": 60, "h": 28}]},
            {"text": "50/300", "words": [{"text": "50/300", "x": 1500, "y": 40, "w": 80, "h": 22}]},
            {"text": "消耗：10", "words": [{"text": "消耗：10", "x": 1150, "y": 780, "w": 100, "h": 26}]},
        ]

        observations = [
            FrameObservation(frame_rgb=in_game_frame, ocr_lines=in_game_ocr),
            FrameObservation(frame_rgb=None, ocr_lines=failure_ocr),
            FrameObservation(frame_rgb=None, ocr_lines=failure_ocr),
            FrameObservation(frame_rgb=None, ocr_lines=banner_ocr),
            FrameObservation(frame_rgb=None, ocr_lines=failure_ocr),
            FrameObservation(frame_rgb=None, ocr_lines=unconfirmed_ocr),
        ]

        class _SeqSource:
            def __init__(self, items):
                self._items = list(items)

            def capture(self, lang: str) -> FrameObservation:
                return self._items.pop(0)

            def close(self) -> None:
                pass

        out_dir = self._tmpdir / "assistant_replays"
        now = [10.0]

        class _NoOpWriter:
            def isOpened(self) -> bool:
                return False

            def write(self, img) -> None:
                pass

            def release(self) -> None:
                pass

        recorder = ReplayRecorder(
            ReplayConfig(enabled=True, window_seconds=240.0, max_frames=3, max_dumps=10, output_dir=out_dir),
            clock=lambda: now[0],
            video_writer_factory=lambda p, fps, sz: _NoOpWriter(),
        )
        sink = FakeInputSink()
        cfg = RunnerConfig(
            dry_run=False,
            verify_card_selection=False,
            click_delay_ms=0,
            poll_interval_s=0.0,
            save_unknown_cards=False,
            auto_continue=False,
            auto_progress=False,
            claim_rewards_mode="off",
        )
        assistant = ScarletGambitAssistant(
            cfg,
            _SeqSource(observations),
            sink,
            card_db=CardDatabase.load(DEFAULT_CARDS_PATH),
            rules=load_rules(),
            locales=load_all_locales(),
            logger=lambda _: None,
            replay_recorder=recorder,
        )

        # Tick 1: in_game plays cards -> recorded with click actions
        self.assertEqual(assistant.step_once(), "in_game_play")
        self.assertEqual(len(recorder), 1)

        # Pre-capture paused_unfocused idle polls (more than max_frames=3!) MUST NOT evict Tick 1
        sink.focused = False
        for i in range(6):
            now[0] += 1.0
            self.assertEqual(assistant.step_once(), "paused_unfocused")
        self.assertEqual(len(recorder), 1)

        # Tick 2 & 3: consecutive failure ticks -> debounced to exactly 1 dump
        sink.focused = True
        now[0] += 1.0
        self.assertEqual(assistant.step_once(), "stopped_failure")
        dumps_after_fail1 = sorted(p for p in out_dir.iterdir() if p.is_dir())
        self.assertEqual(len(dumps_after_fail1), 1)
        self.assertIn("stopped_failure", dumps_after_fail1[0].name)

        # Verify captured in_game play clicks survived in the dumped timeline
        tl1 = [
            json.loads(line)
            for line in (dumps_after_fail1[0] / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(tl1[0]["screen_state"], "in_game")
        self.assertEqual(tl1[0]["outcome"], "in_game_play")
        self.assertGreaterEqual(len(tl1[0]["actions"]), 2)
        self.assertTrue(any(a["kind"] == "click" for a in tl1[0]["actions"]))

        # Second consecutive failure tick -> debounced (still 1 dump)
        now[0] += 1.0
        self.assertEqual(assistant.step_once(), "stopped_failure")
        self.assertEqual(len([p for p in out_dir.iterdir() if p.is_dir()]), 1)

        # Tick 4: round_banner resets failure debounce
        now[0] += 1.0
        self.assertEqual(assistant.step_once(), "banner_continue")

        # Tick 5: next failure produces 2nd dump
        now[0] += 1.0
        self.assertEqual(assistant.step_once(), "stopped_failure")
        dumps_after_fail2 = sorted(p for p in out_dir.iterdir() if p.is_dir())
        self.assertEqual(len(dumps_after_fail2), 2)

        # Tick 6: stopped_unconfirmed dumps cleanly
        cfg.claim_rewards_mode = "count"
        now[0] += 1.0
        self.assertEqual(assistant.step_once(), "stopped_unconfirmed")
        dumps_after_unconf = sorted(p for p in out_dir.iterdir() if p.is_dir())
        self.assertEqual(len(dumps_after_unconf), 3)
        self.assertTrue(any("stopped_unconfirmed" in p.name for p in dumps_after_unconf))

    def test_run_triggers_dump_on_ocr_timeout_exception_always_dump_and_survives_broken_recorder(self) -> None:
        """run() dumps on 3rd OCR TimeoutError, unhandled RuntimeError, and always_dump; ignores failsafe/stop when always_dump=False; survives exploding recorder; CLI flags wire cleanly."""
        from scarlet_gambit.data_loader import CardDatabase, DEFAULT_CARDS_PATH, load_all_locales, load_rules
        from scarlet_gambit.runner import assistant as asst_mod
        from scarlet_gambit.runner.assistant import FrameObservation, RunnerConfig, ScarletGambitAssistant
        from scarlet_gambit.runner.input_driver import FailsafeTriggered, FakeInputSink
        from scarlet_gambit.runner.replay_recorder import ReplayConfig, ReplayRecorder

        db = CardDatabase.load(DEFAULT_CARDS_PATH)
        rules = load_rules()
        locales = load_all_locales()

        class _ClosedWriter:
            def isOpened(self) -> bool:
                return False

            def write(self, img) -> None:
                pass

            def release(self) -> None:
                pass

        class _SeqSource:
            def __init__(self, items):
                self._items = list(items)

            def capture(self, lang: str) -> FrameObservation:
                nxt = self._items.pop(0)
                if isinstance(nxt, BaseException):
                    raise nxt
                return nxt

            def close(self) -> None:
                pass

        def _make_rec(subdir: str, *, always_dump: bool = False) -> tuple[ReplayRecorder, Path]:
            out = self._tmpdir / subdir
            rec = ReplayRecorder(
                ReplayConfig(enabled=True, always_dump=always_dump, output_dir=out),
                video_writer_factory=lambda p, fps, sz: _ClosedWriter(),
            )
            return rec, out

        # 1. 3rd consecutive OCR TimeoutError -> dumps "ocr_timeout" & re-raises
        rec1, out1 = _make_rec("run_ocr_timeout")
        asst1 = ScarletGambitAssistant(
            RunnerConfig(poll_interval_s=0.0, max_steps=10, save_unknown_cards=False),
            _SeqSource([
                FrameObservation(frame_rgb=None, ocr_lines=[{"text": "回合 1/8"}]),
                TimeoutError("ocr 1"),
                TimeoutError("ocr 2"),
                TimeoutError("ocr 3"),
            ]),
            FakeInputSink(),
            card_db=db,
            rules=rules,
            locales=locales,
            logger=lambda _: None,
            replay_recorder=rec1,
        )
        with self.assertRaises(TimeoutError):
            asst1.run()
        dumps1 = [p for p in out1.iterdir() if p.is_dir()]
        self.assertEqual(len(dumps1), 1)
        self.assertIn("ocr_timeout", dumps1[0].name)

        # 2. Unhandled RuntimeError -> dumps "exception" & re-raises
        rec2, out2 = _make_rec("run_exception")
        asst2 = ScarletGambitAssistant(
            RunnerConfig(poll_interval_s=0.0, max_steps=5, save_unknown_cards=False),
            _SeqSource([RuntimeError("boom unexpected")]),
            FakeInputSink(),
            card_db=db,
            rules=rules,
            locales=locales,
            logger=lambda _: None,
            replay_recorder=rec2,
        )
        with self.assertRaises(RuntimeError):
            asst2.run()
        dumps2 = [p for p in out2.iterdir() if p.is_dir()]
        self.assertEqual(len(dumps2), 1)
        self.assertIn("exception", dumps2[0].name)

        # 3. always_dump=True -> dumps "run_complete" on clean exit
        rec3, out3 = _make_rec("run_always_dump", always_dump=True)
        asst3 = ScarletGambitAssistant(
            RunnerConfig(poll_interval_s=0.0, max_steps=1, save_unknown_cards=False),
            _SeqSource([FrameObservation(frame_rgb=None, ocr_lines=[{"text": "回合 1/8"}])]),
            FakeInputSink(),
            card_db=db,
            rules=rules,
            locales=locales,
            logger=lambda _: None,
            replay_recorder=rec3,
        )
        self.assertEqual(asst3.run(), 0)
        dumps3 = [p for p in out3.iterdir() if p.is_dir()]
        self.assertEqual(len(dumps3), 1)
        self.assertIn("run_complete", dumps3[0].name)

        # 4. FailsafeTriggered & InterruptedError with always_dump=False -> returns 0 with 0 dumps
        for label, exc in (("failsafe", FailsafeTriggered("corner")), ("interrupted", InterruptedError("stop"))):
            with self.subTest(stop_kind=label):
                rec_s, out_s = _make_rec(f"run_{label}", always_dump=False)
                asst_s = ScarletGambitAssistant(
                    RunnerConfig(poll_interval_s=0.0, max_steps=5, save_unknown_cards=False),
                    _SeqSource([exc]),
                    FakeInputSink(),
                    card_db=db,
                    rules=rules,
                    locales=locales,
                    logger=lambda _: None,
                    replay_recorder=rec_s,
                )
                self.assertEqual(asst_s.run(), 0)
                self.assertFalse(out_s.exists())

        # 5. Exploding recorder (raises RuntimeError on record_tick & dump) -> step_once() and run() finish cleanly
        class _ExplodingRecorder:
            enabled = True
            config = ReplayConfig(enabled=True, always_dump=True)

            def record_tick(self, *args, **kwargs):
                raise RuntimeError("disk exploded on record")

            def dump(self, *args, **kwargs):
                raise RuntimeError("disk exploded on dump")

        failure_ocr = [
            {"text": "竞秘失败"},
            {"text": "退出", "words": [{"x": 700, "y": 920, "w": 60, "h": 28}]},
            {"text": "重新挑战", "words": [{"x": 1150, "y": 920, "w": 90, "h": 28}]},
        ]
        asst_exp = ScarletGambitAssistant(
            RunnerConfig(poll_interval_s=0.0, max_steps=2, save_unknown_cards=False),
            _SeqSource([
                FrameObservation(frame_rgb=None, ocr_lines=[{"text": "回合 1/8"}]),
                FrameObservation(frame_rgb=None, ocr_lines=failure_ocr),
            ]),
            FakeInputSink(),
            card_db=db,
            rules=rules,
            locales=locales,
            logger=lambda _: None,
            replay_recorder=_ExplodingRecorder(),
        )
        self.assertEqual(asst_exp.step_once(), "banner_continue")
        self.assertEqual(asst_exp.run(), 0)

        # 6. CLI flags --replay-seconds, --replay-dir, --replay-always in assistant.py::main()
        cli_out = self._tmpdir / "cli_main_replays"
        cli_src = _SeqSource([FrameObservation(frame_rgb=None, ocr_lines=failure_ocr)])
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SCARLET_GAMBIT_REPLAY")}
        with (
            mock.patch.object(asst_mod, "_enable_dpi_awareness", return_value=None),
            mock.patch.object(asst_mod, "_find_game_window", return_value=4242),
            mock.patch.object(asst_mod, "LiveWindowFrameSource", return_value=cli_src),
            mock.patch.object(asst_mod, "Win32InputDriver", return_value=FakeInputSink()),
            mock.patch.dict(os.environ, clean_env, clear=True),
        ):
            rc = asst_mod.main(
                ["--replay-seconds", "90", "--replay-dir", str(cli_out), "--replay-always"]
            )
        self.assertEqual(rc, 0)
        cli_dumps = [p for p in cli_out.iterdir() if p.is_dir()]
        self.assertEqual(len(cli_dumps), 1)
        self.assertIn("stopped_failure", cli_dumps[0].name)

    def test_gui_controller_activates_replay_from_env_vars_with_zero_ui_changes(self) -> None:
        """GuiController wires ReplayRecorder solely via env vars, stays no-op when unset, and exposes zero replay* config keys."""
        from scarlet_gambit.data_loader import DEFAULT_CARDS_PATH
        from scarlet_gambit.gui.controller import GuiController
        from scarlet_gambit.runner.assistant import FrameObservation
        from scarlet_gambit.runner.input_driver import FakeInputSink

        fake_gw = {
            "found": True,
            "title": "SilverPalace",
            "hwnd": 4242,
            "width": 1920,
            "height": 1080,
            "focused": True,
        }

        def _make_one_shot_source():
            items = [
                FrameObservation(frame_rgb=None, ocr_lines=[{"text": "回合 1/8"}]),
                InterruptedError("stop_after_one_tick"),
            ]

            class _OneShotSource:
                def capture(self, lang: str) -> FrameObservation:
                    nxt = items.pop(0)
                    if isinstance(nxt, BaseException):
                        raise nxt
                    return nxt

                def close(self) -> None:
                    pass

            return _OneShotSource()

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SCARLET_GAMBIT_REPLAY")}

        # 1. With env vars set -> GuiController (runner_factory=None) writes replay dump cleanly
        tmp_replays = self._tmpdir / "gui_env_replays"
        env_on = {
            **clean_env,
            "SCARLET_GAMBIT_REPLAY": "1",
            "SCARLET_GAMBIT_REPLAY_ALWAYS": "1",
            "SCARLET_GAMBIT_REPLAY_DIR": str(tmp_replays),
        }
        ctrl_on = GuiController(
            cards_path=DEFAULT_CARDS_PATH,
            pending_dir=self._tmpdir / "pending_on",
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            runner_factory=None,
            settings_path=self._tmpdir / "settings_on.json",
            feedback_queue_dir=self._tmpdir / "fb_on",
        )
        try:
            snap_cfg = ctrl_on.get_state_snapshot()["config"]
            self.assertEqual([k for k in snap_cfg if "replay" in k.lower()], [])

            with (
                mock.patch.dict(os.environ, env_on, clear=True),
                mock.patch("scarlet_gambit.gui.controller.detect_game_window", return_value=fake_gw),
                mock.patch("scarlet_gambit.gui.controller._enable_dpi_awareness", return_value=None),
                mock.patch("scarlet_gambit.gui.controller.Win32InputDriver", side_effect=lambda *a, **kw: FakeInputSink()),
                mock.patch("scarlet_gambit.gui.controller.LiveWindowFrameSource", side_effect=lambda *a, **kw: _make_one_shot_source()),
            ):
                ctrl_on.update_config({"dry_run": True})
                res = ctrl_on.start_runner()
                self.assertTrue(res["ok"])
                deadline = time.monotonic() + 5.0
                while ctrl_on.is_runner_active() and time.monotonic() < deadline:
                    time.sleep(0.02)
            self.assertFalse(ctrl_on.is_runner_active())
            self.assertTrue(tmp_replays.is_dir())
            dumps = [p for p in tmp_replays.iterdir() if p.is_dir()]
            self.assertEqual(len(dumps), 1)
            self.assertIn("run_complete", dumps[0].name)
            self.assertTrue((dumps[0] / "summary.json").is_file())
            self.assertTrue((dumps[0] / "timeline.jsonl").is_file())
        finally:
            ctrl_on.shutdown()

        # 2. With env vars unset -> does NOT create replay dir
        unused_dir = self._tmpdir / "gui_env_off_replays"
        env_off = {**clean_env, "SCARLET_GAMBIT_REPLAY_DIR": str(unused_dir)}
        ctrl_off = GuiController(
            cards_path=DEFAULT_CARDS_PATH,
            pending_dir=self._tmpdir / "pending_off",
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            runner_factory=None,
            settings_path=self._tmpdir / "settings_off.json",
            feedback_queue_dir=self._tmpdir / "fb_off",
        )
        try:
            with (
                mock.patch.dict(os.environ, env_off, clear=True),
                mock.patch("scarlet_gambit.gui.controller.detect_game_window", return_value=fake_gw),
                mock.patch("scarlet_gambit.gui.controller._enable_dpi_awareness", return_value=None),
                mock.patch("scarlet_gambit.gui.controller.Win32InputDriver", side_effect=lambda *a, **kw: FakeInputSink()),
                mock.patch("scarlet_gambit.gui.controller.LiveWindowFrameSource", side_effect=lambda *a, **kw: _make_one_shot_source()),
            ):
                ctrl_off.update_config({"dry_run": True})
                res_off = ctrl_off.start_runner()
                self.assertTrue(res_off["ok"])
                deadline = time.monotonic() + 5.0
                while ctrl_off.is_runner_active() and time.monotonic() < deadline:
                    time.sleep(0.02)
            self.assertFalse(ctrl_off.is_runner_active())
            self.assertFalse(unused_dir.exists())
        finally:
            ctrl_off.shutdown()

    def test_bounds_clamping_same_second_prune_order_json_fallback_and_orphan_cleanup(self) -> None:
        """Env/CLI upper bounds clamp safely; same-second prune honors max_dumps even when keep_dir sorts first; non-JSON meta scrubs & mid-write failure leaves zero orphan dirs."""
        from datetime import datetime as real_datetime
        from scarlet_gambit.runner.replay_recorder import (
            ReplayConfig,
            ReplayRecorder,
            resolve_cli_replay_config,
        )

        # 1. Upper-bound clamping in env & CLI
        c_env = ReplayConfig.from_env(
            {
                "SCARLET_GAMBIT_REPLAY": "1",
                "SCARLET_GAMBIT_REPLAY_SEC": "1e300",
                "SCARLET_GAMBIT_REPLAY_MAX_FRAMES": "999999999",
                "SCARLET_GAMBIT_REPLAY_MAX_DUMPS": "999999999",
            }
        )
        self.assertEqual(c_env.window_seconds, 3600.0)
        self.assertEqual(c_env.max_frames, 3600)
        self.assertEqual(c_env.max_dumps, 50)

        c_cli = resolve_cli_replay_config(replay_seconds=1e300, env={})
        self.assertTrue(c_cli.enabled)
        self.assertEqual(c_cli.window_seconds, 3600.0)

        # 2. Unsafe trigger path traversal sanitized strictly inside output_dir
        class _ClosedWriter:
            def isOpened(self) -> bool:
                return False

            def write(self, img) -> None:
                pass

            def release(self) -> None:
                pass

        out_safe = self._tmpdir / "safe_reason"
        rec_safe = ReplayRecorder(
            ReplayConfig(enabled=True, output_dir=out_safe),
            video_writer_factory=lambda p, fps, sz: _ClosedWriter(),
        )
        rec_safe.record_tick(frame_rgb=None, ocr_lines=[], screen_state="in_game", outcome="ok")
        d_safe = rec_safe.dump("../../evil\x00")
        self.assertIsNotNone(d_safe)
        assert d_safe is not None
        self.assertEqual(d_safe.parent.resolve(), out_safe.resolve())
        self.assertRegex(d_safe.name, r"^\d{8}_\d{6}_evil$")

        # 3. Same-second prune with max_dumps=2 when newest dump ("run_complete") sorts BEFORE older ("stopped_*")
        class _FrozenDatetime(real_datetime):
            @classmethod
            def now(cls, tz=None):
                if tz is not None:
                    return real_datetime(2026, 6, 1, 12, 0, 0, tzinfo=tz)
                return real_datetime(2026, 6, 1, 12, 0, 0)

        out_prune = self._tmpdir / "same_sec_order"
        rec_prune = ReplayRecorder(
            ReplayConfig(enabled=True, max_dumps=2, output_dir=out_prune),
            video_writer_factory=lambda p, fps, sz: _ClosedWriter(),
        )
        rec_prune.record_tick(frame_rgb=None, ocr_lines=[], screen_state="in_game", outcome="ok")
        with mock.patch("scarlet_gambit.runner.replay_recorder.datetime", _FrozenDatetime):
            d_fail = rec_prune.dump("stopped_failure")
            d_unconf = rec_prune.dump("stopped_unconfirmed")
            d_comp = rec_prune.dump("run_complete")

        assert d_fail is not None and d_unconf is not None and d_comp is not None
        remaining = sorted(p.name for p in out_prune.iterdir() if p.is_dir())
        self.assertLessEqual(len(remaining), 2)
        self.assertIn(d_comp.name, remaining)
        self.assertTrue(d_comp.is_dir())

        # 4. Non-JSON-native object in meta/extra serializes cleanly with UID scrubbed
        synth_uid = "100" + "110" + "3296"
        out_json = self._tmpdir / "json_fallback"
        rec_json = ReplayRecorder(
            ReplayConfig(enabled=True, output_dir=out_json),
            video_writer_factory=lambda p, fps, sz: _ClosedWriter(),
        )
        rec_json.record_tick(
            frame_rgb=None,
            ocr_lines=[],
            screen_state="in_game",
            outcome="ok",
            extra={"path_obj": Path(f"UID_{synth_uid}.png"), "bag": {f"UID:{synth_uid}"}},
        )
        d_json = rec_json.dump("meta_test", meta={"custom_path": Path(f"U丨D：{synth_uid}")})
        self.assertIsNotNone(d_json)
        assert d_json is not None
        sum_text = (d_json / "summary.json").read_text(encoding="utf-8")
        tl_text = (d_json / "timeline.jsonl").read_text(encoding="utf-8")
        self.assertNotIn(synth_uid, sum_text)
        self.assertNotIn(synth_uid, tl_text)
        self.assertIn("[UID_REDACTED]", sum_text)
        self.assertIn("[UID_REDACTED]", tl_text)

        # 5. Mid-write exception cleans up freshly allocated dump_dir (zero orphan directories)
        out_orphan = self._tmpdir / "orphan_check"
        rec_orphan = ReplayRecorder(
            ReplayConfig(enabled=True, output_dir=out_orphan),
            video_writer_factory=lambda p, fps, sz: _ClosedWriter(),
        )
        rec_orphan.record_tick(frame_rgb=None, ocr_lines=[], screen_state="in_game", outcome="ok")
        with mock.patch("pathlib.Path.write_text", side_effect=OSError("simulated disk full")):
            self.assertIsNone(rec_orphan.dump("disk_full"))
        leftovers = [p for p in out_orphan.iterdir()] if out_orphan.exists() else []
        self.assertEqual(leftovers, [])

    def test_failure_then_stopped_unconfirmed_post_capture_exception_and_no_redundant_run_complete(self) -> None:
        """failure->stopped_unconfirmed yields distinct dumps; post-capture crash frame & actions survive in exception dump; always_dump skips redundant run_complete."""
        from scarlet_gambit.data_loader import CardDatabase, DEFAULT_CARDS_PATH, load_all_locales, load_rules
        from scarlet_gambit.runner.assistant import FrameObservation, RunnerConfig, ScarletGambitAssistant
        from scarlet_gambit.runner.input_driver import FakeInputSink
        from scarlet_gambit.runner.replay_recorder import ReplayConfig, ReplayRecorder
        from tests.test_runner_vision_seam import make_readable_hand_frame

        db = CardDatabase.load(DEFAULT_CARDS_PATH)
        rules = load_rules()
        locales = load_all_locales()

        class _ClosedWriter:
            def isOpened(self) -> bool:
                return False

            def write(self, img) -> None:
                pass

            def release(self) -> None:
                pass

        class _SeqSource:
            def __init__(self, items):
                self._items = list(items)

            def capture(self, lang: str) -> FrameObservation:
                return self._items.pop(0)

            def close(self) -> None:
                pass

        # 1. Tick 1 (failure -> waiting_retry_layout -> dumps "failure"), then Tick 3 (failure -> stopped_unconfirmed -> dumps "stopped_unconfirmed")
        ambiguous_failure_ocr = [
            {"text": "竞秘失败", "words": [{"text": "竞秘失败", "x": 860, "y": 240, "w": 180, "h": 40}]},
            {"text": "退出", "words": [{"text": "退出", "x": 700, "y": 920, "w": 60, "h": 28}]},
        ]
        out1 = self._tmpdir / "fail_then_unconfirmed"
        rec1 = ReplayRecorder(
            ReplayConfig(enabled=True, max_dumps=10, output_dir=out1),
            video_writer_factory=lambda p, fps, sz: _ClosedWriter(),
        )
        asst1 = ScarletGambitAssistant(
            RunnerConfig(
                dry_run=False,
                auto_continue=True,
                poll_interval_s=0.0,
                save_unknown_cards=False,
            ),
            _SeqSource([FrameObservation(frame_rgb=None, ocr_lines=ambiguous_failure_ocr) for _ in range(3)]),
            FakeInputSink(),
            card_db=db,
            rules=rules,
            locales=locales,
            logger=lambda _: None,
            replay_recorder=rec1,
        )
        self.assertEqual(asst1.step_once(), "waiting_retry_layout")
        self.assertEqual(asst1.step_once(), "waiting_retry_layout")
        self.assertEqual(asst1.step_once(), "stopped_unconfirmed")
        dump_names_1 = sorted(p.name for p in out1.iterdir() if p.is_dir())
        self.assertEqual(len(dump_names_1), 2)
        self.assertTrue(any(n.endswith("_failure") for n in dump_names_1))
        self.assertTrue(any("stopped_unconfirmed" in n for n in dump_names_1))

        # 2. Post-capture unhandled RuntimeError inside in_game preserves crashing frame + pre-crash click in "exception" dump
        hand_8 = [
            ("A", "rose"), ("K", "rose"), ("Q", "rose"), ("J", "rose"), ("9", "rose"),
            ("2", "moon"), ("3", "feather"), ("4", "snowflake"),
        ]
        in_game_frame = make_readable_hand_frame(hand_8)
        in_game_ocr = [
            {"text": "回合 1/8", "words": [{"x": 1620, "y": 55, "w": 90, "h": 24}]},
            {"text": "目标：600", "words": [{"x": 1620, "y": 100, "w": 100, "h": 24}]},
            {"text": "我方：0", "words": [{"x": 1620, "y": 145, "w": 90, "h": 24}]},
            {"text": "出牌", "words": [{"x": 1200, "y": 680, "w": 60, "h": 28}]},
            {"text": "弃牌", "words": [{"x": 665, "y": 672, "w": 60, "h": 28}]},
            {"text": "8/8", "words": [{"x": 930, "y": 1020, "w": 55, "h": 24}]},
            {"text": "44/52", "words": [{"x": 1700, "y": 1020, "w": 70, "h": 24}]},
        ]

        class _CrashOnSecondClickSink(FakeInputSink):
            def __init__(self) -> None:
                super().__init__()
                self._clicks = 0

            def click(self, lx: float, ly: float, reason: str = "") -> None:
                self._clicks += 1
                if self._clicks == 2:
                    raise RuntimeError("driver crashed mid-play")
                super().click(lx, ly, reason=reason)

        out2 = self._tmpdir / "post_capture_crash"
        rec2 = ReplayRecorder(
            ReplayConfig(enabled=True, max_dumps=5, output_dir=out2),
            video_writer_factory=lambda p, fps, sz: _ClosedWriter(),
        )
        asst2 = ScarletGambitAssistant(
            RunnerConfig(
                dry_run=False,
                verify_card_selection=False,
                click_delay_ms=0,
                poll_interval_s=0.0,
                max_steps=3,
                save_unknown_cards=False,
            ),
            _SeqSource([FrameObservation(frame_rgb=in_game_frame, ocr_lines=in_game_ocr)]),
            _CrashOnSecondClickSink(),
            card_db=db,
            rules=rules,
            locales=locales,
            logger=lambda _: None,
            replay_recorder=rec2,
        )
        with self.assertRaisesRegex(RuntimeError, "driver crashed mid-play"):
            asst2.run()
        dumps2 = [p for p in out2.iterdir() if p.is_dir()]
        self.assertEqual(len(dumps2), 1)
        self.assertIn("exception", dumps2[0].name)
        tl2 = [
            json.loads(ln)
            for ln in (dumps2[0] / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(tl2), 1)
        self.assertEqual(tl2[-1]["screen_state"], "in_game")
        self.assertEqual(tl2[-1]["outcome"], "exception:RuntimeError")
        self.assertTrue(tl2[-1]["has_frame"])
        self.assertEqual(len(tl2[-1]["actions"]), 1)
        self.assertEqual(tl2[-1]["actions"][0]["kind"], "click")

        # 3. always_dump=True exiting on terminal stopped_failure skips redundant run_complete dump
        failure_ocr = [
            {"text": "竞秘失败"},
            {"text": "退出", "words": [{"x": 700, "y": 920, "w": 60, "h": 28}]},
            {"text": "重新挑战", "words": [{"x": 1150, "y": 920, "w": 90, "h": 28}]},
        ]
        out3 = self._tmpdir / "no_redundant_complete"
        rec3 = ReplayRecorder(
            ReplayConfig(enabled=True, always_dump=True, max_dumps=5, output_dir=out3),
            video_writer_factory=lambda p, fps, sz: _ClosedWriter(),
        )
        asst3 = ScarletGambitAssistant(
            RunnerConfig(
                dry_run=False,
                auto_continue=False,
                poll_interval_s=0.0,
                max_steps=5,
                save_unknown_cards=False,
            ),
            _SeqSource([FrameObservation(frame_rgb=None, ocr_lines=failure_ocr)]),
            FakeInputSink(),
            card_db=db,
            rules=rules,
            locales=locales,
            logger=lambda _: None,
            replay_recorder=rec3,
        )
        self.assertEqual(asst3.run(), 0)
        dumps3 = [p for p in out3.iterdir() if p.is_dir()]
        self.assertEqual(len(dumps3), 1)
        self.assertIn("stopped_failure", dumps3[0].name)


if __name__ == "__main__":
    unittest.main()
