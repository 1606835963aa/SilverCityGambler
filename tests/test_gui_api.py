"""Automated headless tests for the Scarlet Gambit Apple-style GUI controller & local HTTP server."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from scarlet_gambit.data_loader import DEFAULT_CARDS_PATH
from scarlet_gambit.gui.controller import GuiController
from scarlet_gambit.gui.server import LocalGuiServer


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if payload is not None:
        req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}


class TestGuiServerAndController(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="sg_gui_test_"))
        self.cards_copy = self._tmpdir / "cards.json"
        shutil.copy2(DEFAULT_CARDS_PATH, self.cards_copy)
        self.pending_dir = self._tmpdir / "pending"
        self.pending_dir.mkdir(parents=True, exist_ok=True)

        self._fake_runner_started = threading.Event()

        def _fake_factory(cfg, hwnd, logger, on_telemetry, stop_event):
            class _FakeAssistant:
                def run(self_inner) -> int:
                    self._fake_runner_started.set()
                    logger("[play R1] play idx=[0, 1] (test move)")
                    on_telemetry(
                        {
                            "screen_state": "in_game",
                            "round_num": 1,
                            "total_rounds": 8,
                            "score_current": 120,
                            "score_target": 300,
                            "clues": 15,
                            "plays_left": 3,
                            "discards_left": 4,
                            "hand": [{"slot": 0, "rank": "A", "suit": "rose", "selected": True}],
                            "last_decision": {"action": "play", "reason": "test", "hand_type": "one_pair", "expected_score": 180.0},
                        }
                    )
                    stop_event.wait(timeout=3.0)
                    return 0

            return _FakeAssistant()

        self.controller = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self.pending_dir,
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            runner_factory=_fake_factory,
            settings_path=self._tmpdir / "settings.json",
            feedback_queue_dir=self._tmpdir / "feedback_queue",
        )
        self.server = LocalGuiServer(self.controller, host="127.0.0.1", port=0)
        self.base_url = self.server.start().rstrip("/")
        self.auth_headers = {"X-SG-Token": self.server.token}

    def tearDown(self) -> None:
        self.controller.shutdown()
        self.server.stop()
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_static_assets_and_session_token_injection(self) -> None:
        with urllib.request.urlopen(f"{self.base_url}/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn(self.server.token, html)
            self.assertNotIn("__SG_SESSION_TOKEN__", html)
            self.assertIn("<title>阿芙小助手 · 白银之城</title>", html)
            self.assertIn('data-i18n="brand_title">阿芙小助手</div>', html)
            self.assertIn('data-i18n="mode_dry">辅助提示</button>', html)
            self.assertIn('id="btn-guide"', html)
            self.assertIn('id="guide-status"', html)
            self.assertIn("红藤秘弈", html)
            self.assertIn("1920×1080", html)
            self.assertIn('src="/opponent-select.webp"', html)
            for view in ("catalog", "simulator"):
                self.assertRegex(html, rf'<button\b(?=[^>]*data-view="{view}")(?=[^>]*\bhidden\b)[^>]*>')
                self.assertRegex(html, rf'<section\b(?=[^>]*id="view-{view}")(?=[^>]*\bhidden\b)[^>]*>')
        with urllib.request.urlopen(f"{self.base_url}/opponent-select.webp", timeout=5) as resp:
            self.assertEqual(resp.headers.get_content_type(), "image/webp")
            self.assertEqual(resp.read(12)[8:], b"WEBP")
        for asset in ("/tokens.css", "/styles.css", "/app.js", "/logo.png", "/logo.ico"):
            with urllib.request.urlopen(f"{self.base_url}{asset}", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertGreater(len(resp.read()), 100)

    def test_desktop_title_follows_language_and_accepts_only_supported_locales(self):
        from unittest.mock import Mock
        from scarlet_gambit.gui.app import WindowBridge

        bridge = WindowBridge()
        native = Mock()
        bridge._attach(native)
        bridge.set_title_language("en")
        native.set_title.assert_called_once_with("Alf Assistant · Silver Palace")
        bridge.set_title_language("zh")
        native.set_title.assert_called_with("阿芙小助手 · 白银之城")
        bridge.set_title_language("arbitrary title")
        self.assertEqual(native.set_title.call_count, 2)

    def test_game_picture_status_tracks_the_verified_window_and_waits_for_support(self):
        from unittest.mock import patch

        callbacks = []
        ready = threading.Event()
        def factory(cfg, hwnd, logger, on_telemetry, stop_event):
            callbacks.append(on_telemetry)
            ready.set()
            class Runner:
                def run(self):
                    stop_event.wait(5)
            return Runner()

        ctrl = GuiController(enable_hotkeys=False, enable_env_monitor=False, enable_auto_update_check=False,
                             settings_path=self._tmpdir / "guide.json", pending_dir=self.pending_dir,
                             feedback_queue_dir=self._tmpdir / "guide-feedback", runner_factory=factory)
        self.addCleanup(ctrl.shutdown)
        def status():
            snap = ctrl.get_state_snapshot()
            return snap["env"]["game_window"]["aspect"], snap["runner"]["status"]

        window = dict(found=True, hwnd=1, width=2560, height=1600, focused=True)
        with patch("scarlet_gambit.gui.controller.detect_game_window", side_effect=window.copy):
            ctrl.refresh_environment()
            self.assertEqual(status(), ("check", "idle"))
            self.assertTrue(ctrl.start_runner()["ok"])
            self.assertTrue(ready.wait(2))
            emit = callbacks[0]
            emit({"screen_state": "paused_aspect", "blocked_size": (2560, 1600)})
            self.assertEqual(status(), ("blocked", "standby"))
            emit({"screen_state": "paused_unfocused"})
            self.assertEqual(status(), ("blocked", "standby"))
            emit({"screen_state": "shop", "blocked_size": None, "verified_size": (2560, 1600)})
            self.assertEqual(status(), ("verified", "running"))
            window.update(width=1600, height=1000)
            ctrl.refresh_environment()
            self.assertEqual(status(), ("check", "running"))
            window.update(width=1366, height=768)
            ctrl.refresh_environment()
            self.assertEqual(status(), ("native", "running"))
            window.update(width=0, height=0)
            ctrl.refresh_environment()
            self.assertEqual(status(), ("unavailable", "running"))

    def test_csrf_token_required_for_post(self) -> None:
        code, body = _http_json(f"{self.base_url}/api/runner/config", method="POST", payload={"difficulty": "IV"})
        self.assertEqual(code, 403)
        self.assertEqual(body.get("error"), "invalid_session_token")

        code_v, body_v = _http_json(
            f"{self.base_url}/api/runner/config",
            method="POST",
            payload={"difficulty": "V"},
            headers=self.auth_headers,
        )
        self.assertEqual(code_v, 200)
        self.assertEqual(body_v["config"]["difficulty"], "V")

        code2, body2 = _http_json(
            f"{self.base_url}/api/runner/config",
            method="POST",
            payload={"opponent_id": "lorin"},
            headers=self.auth_headers,
        )
        self.assertEqual(code2, 200)
        # Lorin only supports I..III (tiers VI..VIII), so previous V auto-reconciles cleanly to I
        self.assertEqual(body2["config"]["opponent_id"], "lorin")
        self.assertEqual(body2["config"]["difficulty"], "I")

        # Legacy tier inputs VI/VII/VIII map gracefully to opponent-local I/II/III
        for legacy_tier, expected_local in (("VI", "I"), ("VII", "II"), ("VIII", "III")):
            with self.subTest(legacy=legacy_tier):
                code_l, body_l = _http_json(
                    f"{self.base_url}/api/runner/config",
                    method="POST",
                    payload={"opponent_id": "alf", "difficulty": legacy_tier},
                    headers=self.auth_headers,
                )
                self.assertEqual(code_l, 200)
                self.assertEqual(body_l["config"]["opponent_id"], "alf")
                self.assertEqual(body_l["config"]["difficulty"], expected_local)

    def test_state_meta_cards_and_icons(self) -> None:
        code, state = _http_json(f"{self.base_url}/api/state")
        self.assertEqual(code, 200)
        official_count = len(json.loads(self.cards_copy.read_bytes())["cards"])
        self.assertEqual(state["counts"]["cards_total"], official_count)

        code, meta = _http_json(f"{self.base_url}/api/meta")
        self.assertEqual(code, 200)
        self.assertEqual(len(meta["opponents"]), 6)
        self.assertEqual(len(meta["difficulties"]), 8)
        alf_meta = next(o for o in meta["opponents"] if o["id"] == "alf")
        self.assertEqual(alf_meta["name"]["zh"], "阿芙")
        self.assertEqual(alf_meta["available_difficulties"], ["I", "II", "III"])
        self.assertEqual(alf_meta["difficulty_tier_map"], {"I": "VI", "II": "VII", "III": "VIII"})

        code, catalog = _http_json(f"{self.base_url}/api/cards")
        self.assertEqual(code, 200)
        self.assertEqual(catalog["total"], official_count)
        self.assertGreaterEqual(catalog["with_icons"], 40)

        with urllib.request.urlopen(f"{self.base_url}/api/card-icon/lager_solo.png", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            png_bytes = resp.read()
            self.assertTrue(png_bytes.startswith(b"\x89PNG"))

        # Path traversal must be rejected
        try:
            urllib.request.urlopen(f"{self.base_url}/api/card-icon/..%2Fcards.json", timeout=5)
            self.fail("Expected HTTP 400 on path traversal attempt")
        except urllib.error.HTTPError as exc:
            self.assertIn(exc.code, (400, 403))

    def test_runner_lifecycle_telemetry_and_stop(self) -> None:
        code, res = _http_json(f"{self.base_url}/api/runner/start", method="POST", payload={}, headers=self.auth_headers)
        self.assertEqual(code, 200)
        self.assertTrue(res["ok"])
        self.assertTrue(self._fake_runner_started.wait(timeout=2.0))
        time.sleep(0.05)

        _, snap = _http_json(f"{self.base_url}/api/state")
        self.assertEqual(snap["telemetry"]["score_current"], 120)
        self.assertEqual(snap["telemetry"]["hand"][0]["rank"], "A")
        self.assertEqual(snap["telemetry"]["last_decision"]["action"], "play")

        code2, stop_res = _http_json(f"{self.base_url}/api/runner/stop", method="POST", payload={}, headers=self.auth_headers)
        self.assertEqual(code2, 200)
        self.assertTrue(stop_res["ok"])
        time.sleep(0.1)
        _, snap2 = _http_json(f"{self.base_url}/api/state")
        self.assertEqual(snap2["runner"]["status"], "idle")

    def test_pending_capture_metadata_preserves_old_and_current_records(self) -> None:
        qpath = self.pending_dir / "queue.jsonl"
        records = [
            {"id": "new", "status": "pending", "timestamp": "2026-01-02T09:10:11+08:00", "slot_index": 0, "round": 2},
            {"id": "old", "status": "pending", "seen_at": "2025-12-01T07:08:09", "slot": 2, "round": 8},
            {"id": "ignored", "status": "dismissed", "slot_index": 1},
        ]
        original = b"".join(json.dumps(row).encode() + b"\n" for row in records)
        qpath.write_bytes(original)
        code, pending = _http_json(f"{self.base_url}/api/pending")
        self.assertEqual(code, 200)
        self.assertEqual(pending["pending_count"], 2)
        self.assertEqual(
            [(item["seen_at"], item["round"], item["slot"]) for item in pending["items"]],
            [(records[0]["timestamp"], 2, 0), (records[1]["seen_at"], 8, 2)],
        )
        _, state = _http_json(f"{self.base_url}/api/state")
        self.assertEqual(state["counts"]["pending_total"], 2)
        self.assertEqual(qpath.read_bytes(), original)

    def test_review_filters_old_catalogued_titles_without_touching_records(self) -> None:
        rows = [
            {"id": "known", "status": "pending", "name_guess": "笼 络", "category_hint": "informant"},
            {"id": "new", "status": "pending", "name_guess": "笼络者", "category_hint": "informant"},
            {"id": "conflict", "status": "pending", "name_guess": "笼络", "category_hint": "seal"},
            {"id": "blank", "status": "pending", "name_guess": "", "category_hint": "unknown"},
        ]
        path = self.pending_dir / "queue.jsonl"
        original = b"".join(json.dumps(item).encode() + b"\n" for item in rows)
        path.write_bytes(original)
        _, pending = _http_json(f"{self.base_url}/api/pending")
        self.assertEqual([item["queue_id"] for item in pending["items"]], ["new", "conflict", "blank"])
        _, state = _http_json(f"{self.base_url}/api/state")
        self.assertEqual(state["counts"]["pending_total"], 3)
        self.assertEqual(path.read_bytes(), original)

    def test_pending_queue_ingest_and_dismiss(self) -> None:
        qpath = self.pending_dir / "queue.jsonl"
        qpath.write_text(
            "\n".join(
                [
                    json.dumps({"id": "q1", "status": "pending", "name_guess": "测试线人", "category_hint": "informant", "price": 5, "effect_ocr": "+20 传闻"}, ensure_ascii=False),
                    json.dumps({"id": "q2", "status": "pending", "name_guess": "杂项误报", "category_hint": "seal", "price": 3, "effect_ocr": "..."}, ensure_ascii=False),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        _, p0 = _http_json(f"{self.base_url}/api/pending")
        self.assertEqual(p0["pending_count"], 2)

        code, ing = _http_json(
            f"{self.base_url}/api/pending/ingest",
            method="POST",
            payload={
                "queue_id": "q1",
                "id": "inf_gui_test_card",
                "category": "informant",
                "rarity": "common",
                "base_price": 5,
                "name_zh": "测试线人",
                "name_en": "Test Informant",
                "effect_zh": "+20 传闻",
                "effect_en": "+20 Chips",
            },
            headers=self.auth_headers,
        )
        self.assertEqual(code, 200)
        self.assertTrue(ing["ok"])

        code2, dis = _http_json(
            f"{self.base_url}/api/pending/dismiss",
            method="POST",
            payload={"queue_id": "q2"},
            headers=self.auth_headers,
        )
        self.assertEqual(code2, 200)
        self.assertTrue(dis["ok"])

        _, p1 = _http_json(f"{self.base_url}/api/pending")
        self.assertEqual(p1["pending_count"], 0)
        self.assertEqual(p1["ingested_count"], 1)

        _, catalog = _http_json(f"{self.base_url}/api/cards")
        self.assertTrue(any(c["id"] == "inf_gui_test_card" for c in catalog["cards"]))

    def test_offline_simulation_endpoint(self) -> None:
        code, res = _http_json(
            f"{self.base_url}/api/sim/start",
            method="POST",
            payload={"opponent_id": "red_rose", "difficulty": "II", "games": 2, "seed": 42, "mc_samples": 20},
            headers=self.auth_headers,
        )
        self.assertEqual(code, 200)
        self.assertTrue(res["ok"])

        deadline = time.monotonic() + 10.0
        sim = {}
        while time.monotonic() < deadline:
            _, sim = _http_json(f"{self.base_url}/api/sim/status")
            if sim.get("status") == "done":
                break
            time.sleep(0.1)

        self.assertEqual(sim.get("status"), "done")
        self.assertEqual(sim.get("games_done"), 2)
        self.assertEqual(len(sim.get("runs", [])), 2)

    def test_ingest_existing_card_preserves_effects_and_window_bridge_has_no_public_window(self) -> None:
        from scarlet_gambit.gui.app import WindowBridge

        # Regression guard: WindowBridge must NOT expose a public `window` attribute
        # (otherwise pywebview inject_pywebview recurses into Window properties and deadlocks)
        bridge = WindowBridge()
        public_attrs = [n for n in dir(bridge) if not n.startswith("_")]
        self.assertNotIn("window", public_attrs)
        self.assertIn("set_mini_mode", public_attrs)

        # Updating an existing card with zh-only patch must preserve existing effects and en name
        before = self.controller.card_db.get("inf_bandit")
        self.assertIsNotNone(before)
        assert before is not None
        orig_effects = list(before.effects)
        orig_en = before.name.get("en", "")
        self.assertGreater(len(orig_effects), 0)
        self.assertTrue(bool(orig_en))

        code, res = _http_json(
            f"{self.base_url}/api/pending/ingest",
            method="POST",
            payload={
                "id": "inf_bandit",
                "category": "informant",
                "rarity": "uncommon",
                "base_price": 9,
                "name_zh": "强盗",
                "name_en": "",
                "effect_zh": "",
                "effect_en": "",
                "aliases_zh": "强盜",
            },
            headers=self.auth_headers,
        )
        self.assertEqual(code, 200)
        self.assertTrue(res["ok"])

        after = self.controller.card_db.get("inf_bandit")
        self.assertIsNotNone(after)
        assert after is not None
        self.assertEqual(after.effects, orig_effects)
        self.assertEqual(after.name.get("en"), orig_en)
        self.assertIn("强盜", after.ocr_aliases.get("zh", []))

        # Verify auto_progress toggle persists via /api/runner/config
        code_p, cfg_p = _http_json(
            f"{self.base_url}/api/runner/config",
            method="POST",
            payload={"auto_progress": False},
            headers=self.auth_headers,
        )
        self.assertEqual(code_p, 200)
        self.assertFalse(cfg_p["config"]["auto_progress"])
        code_p2, cfg_p2 = _http_json(
            f"{self.base_url}/api/runner/config",
            method="POST",
            payload={"auto_progress": True},
            headers=self.auth_headers,
        )
        self.assertEqual(code_p2, 200)
        self.assertTrue(cfg_p2["config"]["auto_progress"])

        # Verify frozen-EXE vs source UAC elevation parameters and resource resolution
        from scarlet_gambit.gui.controller import _build_elevation_params
        from scarlet_gambit.paths import resource_path

        src_params, _ = _build_elevation_params(["--web"], frozen=False)
        self.assertIn("-m scarlet_gambit.gui.app", src_params)
        self.assertIn("--web", src_params)

        exe_params, _ = _build_elevation_params([], frozen=True)
        self.assertEqual(exe_params, "")
        exe_web, _ = _build_elevation_params(["--web"], frozen=True)
        self.assertEqual(exe_web, "--web")

        self.assertTrue(resource_path("data", "cards.json").is_file())
        self.assertTrue(resource_path("assets", "app_icon.ico").is_file())
        self.assertTrue(resource_path("scarlet_gambit", "vision", "ocr_worker.ps1").is_file())

        # Verify Issue #1 config fields: defaults, validation, and clamping
        _, st_def = _http_json(f"{self.base_url}/api/state")
        self.assertEqual(st_def["config"]["claim_rewards_mode"], "off")
        self.assertEqual(st_def["config"]["click_delay_ms"], 120)
        self.assertTrue(st_def["config"]["verify_card_selection"])

        code_c, res_c = _http_json(
            f"{self.base_url}/api/runner/config",
            method="POST",
            payload={
                "click_delay_ms": 9999,
                "verify_card_selection": False,
                "claim_rewards_mode": "count",
                "claim_rewards_limit": 5,
            },
            headers=self.auth_headers,
        )
        self.assertEqual(code_c, 200)
        self.assertEqual(res_c["config"]["click_delay_ms"], 600)
        self.assertFalse(res_c["config"]["verify_card_selection"])
        self.assertEqual(res_c["config"]["claim_rewards_mode"], "count")
        self.assertEqual(res_c["config"]["claim_rewards_limit"], 5)

        # Invalid claim_rewards_mode ignored; drain accepted
        code_c2, res_c2 = _http_json(
            f"{self.base_url}/api/runner/config",
            method="POST",
            payload={"claim_rewards_mode": "invalid_mode", "claim_rewards_limit": 0},
            headers=self.auth_headers,
        )
        self.assertEqual(code_c2, 200)
        self.assertEqual(res_c2["config"]["claim_rewards_mode"], "count")
        self.assertEqual(res_c2["config"]["claim_rewards_limit"], 1)

        # C6 guard: hot-updating config while runner is active propagates immediately to _active_rcfg
        from scarlet_gambit.runner.assistant import RunnerConfig

        live_rcfg = RunnerConfig(claim_rewards_mode="drain", click_delay_ms=120)
        self.controller._active_rcfg = live_rcfg
        try:
            code_hot, _ = _http_json(
                f"{self.base_url}/api/runner/config",
                method="POST",
                payload={"claim_rewards_mode": "off", "click_delay_ms": 220, "verify_card_selection": True},
                headers=self.auth_headers,
            )
            self.assertEqual(code_hot, 200)
            self.assertEqual(live_rcfg.claim_rewards_mode, "off")
            self.assertEqual(live_rcfg.click_delay_ms, 220)
            self.assertTrue(live_rcfg.verify_card_selection)
        finally:
            self.controller._active_rcfg = None

    def test_p2_controller_hot_config_preserves_synced_difficulty_and_logs_opponent_stage_range(self) -> None:
        """P2-12: Unrelated hot config patch preserves runner's auto-synced difficulty; startup log uses opponent's I->III range."""
        captured_rcfgs: list = []
        started = threading.Event()

        def _syncing_factory(cfg, hwnd, logger, on_telemetry, stop_event):
            class _SyncAssistant:
                def run(self_inner) -> int:
                    captured_rcfgs.append(cfg)
                    # Simulate live auto-sync changing active runner difficulty to "II"
                    cfg.difficulty = "II"
                    started.set()
                    stop_event.wait(timeout=3.0)
                    return 0

            return _SyncAssistant()

        ctrl = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self.pending_dir,
            enable_hotkeys=False,
            enable_env_monitor=False,
            runner_factory=_syncing_factory,
        )
        srv = LocalGuiServer(ctrl, host="127.0.0.1", port=0)
        url = srv.start().rstrip("/")
        hdrs = {"X-SG-Token": srv.token}
        try:
            code_cfg, _ = _http_json(
                f"{url}/api/runner/config",
                method="POST",
                payload={"opponent_id": "alf", "difficulty": "I", "auto_progress": True},
                headers=hdrs,
            )
            self.assertEqual(code_cfg, 200)
            code_start, _ = _http_json(f"{url}/api/runner/start", method="POST", payload={}, headers=hdrs)
            self.assertEqual(code_start, 200)
            self.assertTrue(started.wait(timeout=2.0))

            # Startup log must reflect Alf's actual stage range I->III, NOT hardcoded I->VIII
            _, state = _http_json(f"{url}/api/state")
            runner_msgs = [entry["message"] for entry in state["logs"] if entry["tag"] == "runner"]
            self.assertTrue(any("阿芙" in m for m in runner_msgs), runner_msgs)
            self.assertTrue(any("I→III" in m for m in runner_msgs), f"Expected I→III in {runner_msgs}")
            self.assertFalse(any("I→VIII" in m for m in runner_msgs), f"Unexpected I→VIII in {runner_msgs}")

            # Disable auto_progress then send an UNRELATED hot patch (click_delay_ms) -> must NOT clobber synced difficulty 'II'!
            _http_json(
                f"{url}/api/runner/config",
                method="POST",
                payload={"auto_progress": False, "click_delay_ms": 180},
                headers=hdrs,
            )
            self.assertEqual(captured_rcfgs[0].click_delay_ms, 180)
            self.assertEqual(captured_rcfgs[0].difficulty, "II")

            # Explicit difficulty patch DOES update active runner
            _http_json(
                f"{url}/api/runner/config",
                method="POST",
                payload={"difficulty": "III"},
                headers=hdrs,
            )
            self.assertEqual(captured_rcfgs[0].difficulty, "III")
        finally:
            ctrl.shutdown()
            srv.stop()

    def test_gambit_menu_assets_accessible_controls_and_i18n_parity(self) -> None:
        """The desktop menu exposes each target and reward mode in both languages."""
        import re
        import subprocess

        with urllib.request.urlopen(f"{self.base_url}/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
        with urllib.request.urlopen(f"{self.base_url}/gambit.css", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            css = resp.read().decode("utf-8")
        with urllib.request.urlopen(f"{self.base_url}/app.js", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            js = resp.read().decode("utf-8")

        self.assertIn('href="/gambit.css"', html)
        self.assertIn('<fieldset id="cfg-opponent"', html)
        self.assertIn('<fieldset id="cfg-difficulty"', html)
        self.assertIn('id="cfg-auto-progress"', html)
        self.assertIn('id="gambit-stages"', html)
        self.assertIn('id="gambit-deck"', html)
        self.assertEqual(html.count('id="btn-start-stop"'), 1)
        self.assertEqual(html.count('id="cfg-claim-limit"'), 1)
        for mode in ("off", "count", "drain"):
            self.assertIn(f'data-claim="{mode}"', html)
        self.assertIn('id="cfg-opponent-hint"', html)
        self.assertIn('id="cfg-difficulty-hint"', html)
        self.assertIn('aria-describedby="cfg-opponent-hint"', html)
        self.assertIn('aria-describedby="cfg-difficulty-hint"', html)
        self.assertIn('data-i18n="cfg_opponent_hint"', html)
        self.assertIn('data-i18n="cfg_difficulty_hint_auto"', html)

        self.assertIn('[aria-pressed="true"]', css)
        self.assertIn(':focus-visible', css)
        _, meta = _http_json(f"{self.base_url}/api/meta")
        self.assertEqual([o["name"]["zh"] for o in meta["opponents"]],
                         ["红蔷薇", "阿芙", "劳伦", "边沁", "尔阁", "库拉蒂"])
        with urllib.request.urlopen(f"{self.base_url}/gambit.svg", timeout=5) as resp:
            symbols = resp.read().decode("utf-8")
        for symbol in ("coin", "cards"):
            self.assertIn(f'id="{symbol}"', symbols)
        portraits = set()
        for opponent in meta["opponents"]:
            with urllib.request.urlopen(f'{self.base_url}/portraits/{opponent["id"]}.webp', timeout=5) as resp:
                self.assertEqual(resp.headers.get_content_type(), "image/webp")
                data = resp.read()
                self.assertEqual(data[:4], b"RIFF")
                self.assertEqual(data[8:12], b"WEBP")
                self.assertLessEqual(len(data), 100 * 1024)
                portraits.add(data)
        self.assertEqual(len(portraits), len(meta["opponents"]))

        # All 4 contextual hint keys exist and are non-empty in BOTH I18N.zh and I18N.en
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required for JS verification")
        m_i18n = re.search(r"const I18N\s*=\s*(\{.*?\n\});", js, re.DOTALL)
        self.assertIsNotNone(m_i18n)
        assert m_i18n is not None
        proc = subprocess.run(
            [str(node_bin), "-e", f"const I18N = {m_i18n.group(1)}; console.log(JSON.stringify(I18N));"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        i18n = json.loads(proc.stdout)
        required_keys = (
            "cfg_opponent_hint",
            "cfg_opponent_hint_running",
            "cfg_difficulty_hint_auto",
            "cfg_difficulty_hint_manual",
        )
        for key in required_keys:
            self.assertIsInstance(i18n["zh"].get(key), str, f"Missing zh key {key}")
            self.assertIsInstance(i18n["en"].get(key), str, f"Missing en key {key}")
            self.assertTrue(i18n["zh"][key].strip(), f"Empty zh key {key}")
            self.assertTrue(i18n["en"][key].strip(), f"Empty en key {key}")
        self.assertEqual(set(i18n["zh"].keys()), set(i18n["en"].keys()))
        from scarlet_gambit.data_loader import load_locale
        zh = load_locale("zh_CN")
        for key, words in zh.hand_types.items():
            self.assertEqual(i18n["zh"]["hand_type_labels"][key], words[0])
        for key, name in zh.suits.items():
            self.assertEqual(i18n["zh"]["suit_labels"][key], name)
        for key in ("informant", "seal", "lager"):
            self.assertEqual(i18n["zh"]["cat_labels"][key], zh.categories[key])
        self.assertEqual(i18n["zh"]["gambit_start"], zh.ui["start_game"][0])
        self.assertIn(zh.ui["scarlet_finale"][0], i18n["zh"]["cfg_enter_finale"])
        for lang in ("zh", "en"):
            for opponent in meta["opponents"]:
                self.assertTrue(i18n[lang]["gambit_abilities"][opponent["ability"]])
                self.assertTrue(i18n[lang]["gambit_decks"][opponent["ability"]])
        self.assertEqual([i18n["zh"]["gambit_decks"][o["ability"]] for o in meta["opponents"]],
                         ["孤棘牌组", "求知牌组", "无冕牌组", "逢源牌组", "会饮牌组", "纯心牌组"])

    def test_config_hints_update_dynamically_for_auto_progress_runner_state_and_locale(self) -> None:
        """A stage can be picked directly in auto mode. Both selectors lock while running."""
        import subprocess

        with urllib.request.urlopen(f"{self.base_url}/app.js", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            js_src = resp.read().decode("utf-8")

        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required for JS behavior verification")

        driver = r"""
const vm = require("vm");
const fs = require("fs");
const jsSrc = fs.readFileSync(0, "utf8").replace(/\bbootstrap\(\);\s*$/, "");

function makeEl() {
  const classes = new Set();
  return {
    disabled: false,
    textContent: "",
    classList: {
      toggle(cls, force) {
        if (force === undefined) {
          if (classes.has(cls)) { classes.delete(cls); return false; }
          classes.add(cls); return true;
        }
        if (force) classes.add(cls); else classes.delete(cls);
        return Boolean(force);
      },
      contains(cls) { return classes.has(cls); },
    },
  };
}

const elements = {
  "#cfg-opponent": makeEl(),
  "#cfg-difficulty": makeEl(),
  "#cfg-opponent-hint": makeEl(),
  "#cfg-difficulty-hint": makeEl(),
};

const sandbox = {
  document: {
    querySelector(sel) { return elements[sel] || null; },
    querySelectorAll() { return []; },
    documentElement: { setAttribute() {}, lang: "zh-CN" },
  },
  localStorage: { getItem() { return null; }, setItem() {} },
  window: {},
  console,
  setTimeout,
  clearTimeout,
};

vm.runInNewContext(jsSrc + "\nthis.__exports = { I18N, state, t, updateConfigFieldHints };", sandbox);
const { I18N, state, updateConfigFieldHints } = sandbox.__exports;
if (typeof updateConfigFieldHints !== "function") {
  throw new Error("updateConfigFieldHints is not exported as a function");
}

const results = [];
for (const lang of ["zh", "en"]) {
  state.lang = lang;
  for (const auto_progress of [false, true]) {
    for (const active of [false, true]) {
      updateConfigFieldHints({ auto_progress }, active);
      results.push({
        lang,
        auto_progress,
        active,
        oppDisabled: elements["#cfg-opponent"].disabled,
        diffDisabled: elements["#cfg-difficulty"].disabled,
        oppHint: elements["#cfg-opponent-hint"].textContent,
        oppLocked: elements["#cfg-opponent-hint"].classList.contains("is-locked"),
        diffHint: elements["#cfg-difficulty-hint"].textContent,
        diffLocked: elements["#cfg-difficulty-hint"].classList.contains("is-locked"),
        expOppHint: I18N[lang][active ? "cfg_opponent_hint_running" : "cfg_opponent_hint"],
        expDiffHint: I18N[lang][auto_progress ? "cfg_difficulty_hint_auto" : "cfg_difficulty_hint_manual"],
      });
    }
  }
}
console.log(JSON.stringify(results));
"""
        proc = subprocess.run(
            [str(node_bin), "-e", driver],
            input=js_src,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        rows = json.loads(proc.stdout)
        self.assertEqual(len(rows), 8)
        for row in rows:
            with self.subTest(lang=row["lang"], auto_progress=row["auto_progress"], active=row["active"]):
                self.assertEqual(row["oppDisabled"], row["active"])
                self.assertEqual(row["diffDisabled"], row["active"])
                self.assertEqual(row["oppHint"], row["expOppHint"])
                self.assertEqual(row["oppLocked"], row["active"])
                self.assertEqual(row["diffHint"], row["expDiffHint"])
                self.assertEqual(row["diffLocked"], row["active"])
                if row["lang"] == "zh":
                    self.assertIn("锁定" if row["active"] else "自动识别", row["oppHint"])
                    self.assertIn("未通关" if row["auto_progress"] else "指定", row["diffHint"])
                else:
                    self.assertIn("Locked" if row["active"] else "Targets", row["oppHint"])
                    self.assertIn("uncleared" if row["auto_progress"] else "selected stage", row["diffHint"])

    def test_single_run_done_i18n_screen_label_and_nav_safe_stop_success_log(self) -> None:
        """Seam 8: single_run_done exists in both ZH/EN screen_labels and [nav] 安全停机 logs with level='success'."""
        import re
        import subprocess

        with urllib.request.urlopen(f"{self.base_url}/app.js", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            js_src = resp.read().decode("utf-8")

        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required for I18N check")
        m_i18n = re.search(r"const I18N\s*=\s*(\{.*?\n\});", js_src, re.DOTALL)
        self.assertIsNotNone(m_i18n)
        assert m_i18n is not None
        proc = subprocess.run(
            [str(node_bin), "-e", f"const I18N = {m_i18n.group(1)}; console.log(JSON.stringify(I18N));"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        i18n = json.loads(proc.stdout)
        self.assertEqual(i18n["zh"]["screen_labels"].get("single_run_done"), "本局完成")
        self.assertEqual(i18n["en"]["screen_labels"].get("single_run_done"), "Run Done")
        self.assertEqual(set(i18n["zh"]["screen_labels"].keys()), set(i18n["en"]["screen_labels"].keys()))

        # Real GuiController runner logger seam -> /api/state logs
        logged = threading.Event()

        def _nav_stop_factory(cfg, hwnd, logger, on_telemetry, stop_event):
            class _NavStopAssistant:
                def run(self_inner) -> int:
                    logger("[nav] 本局对局已完成（未开启「自动续局与重开」），安全停机")
                    logged.set()
                    return 0

            return _NavStopAssistant()

        ctrl = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self.pending_dir,
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            runner_factory=_nav_stop_factory,
            settings_path=self._tmpdir / "settings_p1.json",
            feedback_queue_dir=self._tmpdir / "feedback_p1",
        )
        srv = LocalGuiServer(ctrl, host="127.0.0.1", port=0)
        url = srv.start().rstrip("/")
        hdrs = {"X-SG-Token": srv.token}
        try:
            code, res = _http_json(f"{url}/api/runner/start", method="POST", payload={}, headers=hdrs)
            self.assertEqual(code, 200)
            self.assertTrue(res["ok"])
            self.assertTrue(logged.wait(timeout=2.0))
            time.sleep(0.05)
            _, st = _http_json(f"{url}/api/state")
            nav_stop = [
                entry for entry in st["logs"]
                if entry["tag"] == "nav" and "安全停机" in entry["message"]
            ]
            self.assertEqual(len(nav_stop), 1)
            self.assertEqual(nav_stop[0]["level"], "success")
        finally:
            ctrl.shutdown()
            srv.stop()

    def test_detect_game_window_checks_title_filters_zero_area_and_survives_win32_errors(self) -> None:
        """Recognize localized game titles, ignore empty windows and survive Win32 errors."""
        import sys
        from unittest import mock
        from scarlet_gambit.gui.controller import detect_game_window

        class _FakeWin32Gui:
            def __init__(self, windows, fg_hwnd=0, bad_client_hwnds=None):
                self._windows = windows
                self._fg_hwnd = fg_hwnd
                self._bad_client = set(bad_client_hwnds or ())

            def EnumWindows(self, cb, param):
                for w in self._windows:
                    if cb(w["hwnd"], param) is False:
                        break

            def _get(self, hwnd):
                for w in self._windows:
                    if w["hwnd"] == hwnd:
                        return w
                raise OSError("invalid hwnd")

            def IsWindowVisible(self, hwnd):
                w = self._get(hwnd)
                if w.get("raise_visible"):
                    raise OSError("window destroyed")
                return bool(w.get("visible", True))

            def GetClassName(self, hwnd):
                w = self._get(hwnd)
                if w.get("raise_class"):
                    raise OSError("access denied")
                return w["cls"]

            def GetWindowText(self, hwnd):
                return self._get(hwnd)["title"]

            def GetWindowRect(self, hwnd):
                w = self._get(hwnd)
                if w.get("raise_rect"):
                    raise OSError("rect failed")
                return w["rect"]

            def GetClientRect(self, hwnd):
                if hwnd in self._bad_client:
                    raise OSError("client rect failed")
                l, t, r, b = self._get(hwnd)["rect"]
                return (0, 0, r - l, b - t)

            def GetForegroundWindow(self):
                return self._fg_hwnd

        # 1. Zero-area window filtered; transient Win32 error in enum callback does not abort discovery;
        #    the localized game title is still matched.
        fake1 = _FakeWin32Gui(
            [
                {"hwnd": 10, "cls": "UnrealWindow", "title": "Broken", "rect": (0, 0, 1920, 1080), "raise_class": True},
                {"hwnd": 11, "cls": "UnrealWindow", "title": "SilverPalace", "rect": (100, 100, 100, 100)},  # 0-area!
                {"hwnd": 12, "cls": "UnrealWindow", "title": "白银之城客户端", "rect": (0, 0, 1920, 1080)},
            ],
            fg_hwnd=12,
        )
        with mock.patch.dict(sys.modules, {"win32gui": fake1}), mock.patch("scarlet_gambit.gui.controller.sys.platform", "win32"):
            res1 = detect_game_window()
        self.assertTrue(res1["found"])
        self.assertEqual(res1["hwnd"], 12)
        self.assertEqual(res1["width"], 1920)
        self.assertTrue(res1["focused"])

        # 2. SilverPalace title is prioritized over another larger UnrealWindow
        fake2 = _FakeWin32Gui(
            [
                {"hwnd": 20, "cls": "UnrealWindow", "title": "OtherUnrealApp", "rect": (0, 0, 2560, 1440)},
                {"hwnd": 21, "cls": "UnrealWindow", "title": "SilverPalace  ", "rect": (0, 0, 1920, 1080)},
            ],
            fg_hwnd=0,
        )
        with mock.patch.dict(sys.modules, {"win32gui": fake2}), mock.patch("scarlet_gambit.gui.controller.sys.platform", "win32"):
            res2 = detect_game_window()
        self.assertTrue(res2["found"])
        self.assertEqual(res2["hwnd"], 21)

        # 3. GetClientRect OSError / pywintypes.error on matched window survives cleanly without raising
        fake3 = _FakeWin32Gui(
            [{"hwnd": 30, "cls": "UnrealWindow", "title": "SilverPalace", "rect": (0, 0, 1920, 1080)}],
            bad_client_hwnds={30},
        )
        with mock.patch.dict(sys.modules, {"win32gui": fake3}), mock.patch("scarlet_gambit.gui.controller.sys.platform", "win32"):
            res3 = detect_game_window()
        self.assertFalse(res3["found"])

        try:
            import pywintypes
        except ImportError:
            pywintypes = None
        if pywintypes is not None:
            class _PyWinErrGui(_FakeWin32Gui):
                def GetClassName(self, hwnd):
                    if hwnd == 40:
                        raise pywintypes.error(5, "GetClassName", "Access is denied")
                    return super().GetClassName(hwnd)

                def GetClientRect(self, hwnd):
                    if hwnd == 41:
                        raise pywintypes.error(1400, "GetClientRect", "Invalid window handle")
                    return super().GetClientRect(hwnd)

            fake4 = _PyWinErrGui(
                [
                    {"hwnd": 40, "cls": "UnrealWindow", "title": "Denied", "rect": (0, 0, 1920, 1080)},
                    {"hwnd": 41, "cls": "UnrealWindow", "title": "SilverPalace", "rect": (0, 0, 1920, 1080)},
                    {"hwnd": 42, "cls": "UnrealWindow", "title": "白银之城", "rect": (0, 0, 1280, 720)},
                ],
                fg_hwnd=42,
            )
            with mock.patch.dict(sys.modules, {"win32gui": fake4}), mock.patch("scarlet_gambit.gui.controller.sys.platform", "win32"):
                res4 = detect_game_window()
            self.assertTrue(res4["found"])
            self.assertEqual(res4["hwnd"], 42)

    def test_start_runner_blocks_overlapping_start_and_honors_stop_during_window_detection(self) -> None:
        """Concurrent start_runner returns standby without double-spawning; stop_runner during detection aborts launch cleanly."""
        from unittest import mock

        in_detect = threading.Event()
        release_detect = threading.Event()
        factory_calls: list = []

        def _counting_factory(cfg, hwnd, logger, on_telemetry, stop_event):
            factory_calls.append(cfg)

            class _A:
                def run(self_inner):
                    stop_event.wait(timeout=2.0)
                    return 0

            return _A()

        ctrl = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self.pending_dir,
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            runner_factory=_counting_factory,
            settings_path=self._tmpdir / "settings_conc.json",
            feedback_queue_dir=self._tmpdir / "fb_conc",
        )
        try:
            def _slow_detect():
                in_detect.set()
                release_detect.wait(timeout=3.0)
                return {"found": True, "title": "SilverPalace", "hwnd": 100, "width": 1920, "height": 1080, "focused": True}

            # Case 1: overlapping start_runner during window detection -> returns standby, spawns only ONCE
            with mock.patch("scarlet_gambit.gui.controller.detect_game_window", side_effect=_slow_detect):
                res1_holder: list[dict] = []
                t1 = threading.Thread(target=lambda: res1_holder.append(ctrl.start_runner()))
                t1.start()
                self.assertTrue(in_detect.wait(timeout=2.0))
                res2 = ctrl.start_runner()
                self.assertTrue(res2["ok"])
                self.assertEqual(res2["status"], "standby")
                release_detect.set()
                t1.join(timeout=3.0)
            self.assertEqual(len(factory_calls), 1)
            self.assertTrue(res1_holder and res1_holder[0]["ok"])
            ctrl.stop_runner()
            deadline = time.monotonic() + 2.0
            while ctrl.is_runner_active() and time.monotonic() < deadline:
                time.sleep(0.02)

            # Case 2: stop_runner called DURING window detection -> aborts launch with 0 factory calls
            factory_calls.clear()
            in_detect.clear()
            release_detect.clear()
            with mock.patch("scarlet_gambit.gui.controller.detect_game_window", side_effect=_slow_detect):
                res_abort_holder: list[dict] = []
                t2 = threading.Thread(target=lambda: res_abort_holder.append(ctrl.start_runner()))
                t2.start()
                self.assertTrue(in_detect.wait(timeout=2.0))
                ctrl.stop_runner()
                release_detect.set()
                t2.join(timeout=3.0)
            self.assertEqual(len(factory_calls), 0)
            self.assertFalse(res_abort_holder[0]["ok"])
            self.assertEqual(res_abort_holder[0].get("error"), "cancelled")
            self.assertFalse(ctrl.is_runner_active())
        finally:
            ctrl.shutdown()

    def test_start_runner_uses_fresh_config_after_detection_and_locks_session_fields_while_active(self) -> None:
        """Edits during detection apply to fresh RunnerConfig (unknown keys ignored); session fields lock while active."""
        from unittest import mock

        in_detect = threading.Event()
        release_detect = threading.Event()
        started = threading.Event()
        captured_rcfgs: list = []

        def _cap_factory(cfg, hwnd, logger, on_telemetry, stop_event):
            captured_rcfgs.append(cfg)

            class _A:
                def run(self_inner):
                    started.set()
                    stop_event.wait(timeout=3.0)
                    return 0

            return _A()

        ctrl = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self.pending_dir,
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            runner_factory=_cap_factory,
            settings_path=self._tmpdir / "settings_fresh.json",
            feedback_queue_dir=self._tmpdir / "fb_fresh",
        )
        try:
            # Send an unknown extra key via public update_config to ensure explicit allowlist construction never crashes
            ctrl.update_config(
                {
                    "unexpected_future_key": "ignored",
                    "opponent_id": "red_rose",
                    "mc_samples": 60,
                    "dry_run": True,
                    "click_delay_ms": 120,
                }
            )

            def _slow_detect():
                in_detect.set()
                release_detect.wait(timeout=3.0)
                return {"found": True, "title": "SilverPalace", "hwnd": 100, "width": 1920, "height": 1080, "focused": True}

            with mock.patch("scarlet_gambit.gui.controller.detect_game_window", side_effect=_slow_detect):
                res_holder: list[dict] = []
                t = threading.Thread(target=lambda: res_holder.append(ctrl.start_runner()))
                t.start()
                self.assertTrue(in_detect.wait(timeout=2.0))
                # Edit session config while detection is still running
                ctrl.update_config({"opponent_id": "alf", "mc_samples": 140, "dry_run": False, "click_delay_ms": 200})
                release_detect.set()
                t.join(timeout=3.0)

            self.assertTrue(res_holder and res_holder[0]["ok"])
            self.assertTrue(started.wait(timeout=2.0))
            rcfg = captured_rcfgs[0]
            self.assertEqual(rcfg.opponent_id, "alf")
            self.assertEqual(rcfg.mc_samples, 140)
            self.assertFalse(rcfg.dry_run)
            self.assertEqual(rcfg.click_delay_ms, 200)

            # While active, dry_run / opponent_id / mc_samples must remain locked, while click_delay_ms hot-updates
            after = ctrl.update_config(
                {"dry_run": True, "opponent_id": "lorin", "mc_samples": 30, "click_delay_ms": 260}
            )
            self.assertFalse(after["dry_run"])
            self.assertEqual(after["opponent_id"], "alf")
            self.assertEqual(after["mc_samples"], 140)
            self.assertEqual(after["click_delay_ms"], 260)
            self.assertEqual(rcfg.click_delay_ms, 260)
            self.assertEqual(rcfg.opponent_id, "alf")
            self.assertEqual(rcfg.mc_samples, 140)
        finally:
            ctrl.shutdown()

    def test_hotkey_loop_triggers_emergency_stop_on_vk_pause(self) -> None:
        """Pressing VK_PAUSE (0x13) triggers emergency stop and logs Pause with danger/hotkey."""
        from unittest import mock
        from scarlet_gambit.gui.controller import VK_PAUSE

        self.assertEqual(VK_PAUSE, 0x13)
        started = threading.Event()
        stopped = threading.Event()

        def _wait_factory(cfg, hwnd, logger, on_telemetry, stop_event):
            class _A:
                def run(self_inner):
                    started.set()
                    stop_event.wait(timeout=3.0)
                    stopped.set()
                    return 0

            return _A()

        polls = {"n": 0}
        armed = threading.Event()

        class _FakeUser32:
            def GetAsyncKeyState(self_u, vk):
                if vk == VK_PAUSE and armed.is_set():
                    polls["n"] += 1
                    if polls["n"] == 1:
                        return 0x8000
                return 0

        with (
            mock.patch("scarlet_gambit.gui.controller.ctypes.WinDLL", create=True, return_value=_FakeUser32()),
            mock.patch("scarlet_gambit.gui.controller.sys.platform", "win32"),
        ):
            ctrl = GuiController(
                cards_path=self.cards_copy,
                pending_dir=self.pending_dir,
                enable_hotkeys=True,
                enable_env_monitor=False,
                enable_auto_update_check=False,
                runner_factory=_wait_factory,
                settings_path=self._tmpdir / "settings_hk.json",
                feedback_queue_dir=self._tmpdir / "fb_hk",
            )
            try:
                ctrl.start_runner()
                self.assertTrue(started.wait(timeout=2.0))
                armed.set()
                self.assertTrue(stopped.wait(timeout=2.0))
                snap = ctrl.get_state_snapshot()
                hk_logs = [
                    e for e in snap["logs"]
                    if e["level"] == "danger" and e["tag"] == "hotkey" and "Pause" in e["message"]
                ]
                self.assertTrue(hk_logs, f"Expected Pause emergency stop log, got: {snap['logs']}")
            finally:
                ctrl.shutdown()

    def test_ingest_existing_card_preserves_category_and_rarity_when_omitted(self) -> None:
        """Updating an existing card with omitted or blank category/rarity preserves its original category & rarity."""
        before = self.controller.card_db.get("lager_solo")
        self.assertIsNotNone(before)
        assert before is not None
        self.assertEqual(before.category, "lager")

        code1, res1 = _http_json(
            f"{self.base_url}/api/pending/ingest",
            method="POST",
            payload={"id": "lager_solo", "name_zh": "独酌", "aliases_zh": "独酌别名"},
            headers=self.auth_headers,
        )
        self.assertEqual(code1, 200)
        self.assertTrue(res1["ok"])
        after1 = self.controller.card_db.get("lager_solo")
        self.assertIsNotNone(after1)
        assert after1 is not None
        self.assertEqual(after1.category, "lager")
        self.assertEqual(after1.rarity, before.rarity)

        # Also test existing rare informant with blank whitespace category & rarity
        rare_before = self.controller.card_db.get("inf_asceticism")
        self.assertIsNotNone(rare_before)
        assert rare_before is not None
        orig_rarity = rare_before.rarity
        self.assertNotEqual(orig_rarity, "common")

        code2, res2 = _http_json(
            f"{self.base_url}/api/pending/ingest",
            method="POST",
            payload={"id": "inf_asceticism", "category": "   ", "rarity": "", "name_zh": "苦修"},
            headers=self.auth_headers,
        )
        self.assertEqual(code2, 200)
        self.assertTrue(res2["ok"])
        rare_after = self.controller.card_db.get("inf_asceticism")
        self.assertIsNotNone(rare_after)
        assert rare_after is not None
        self.assertEqual(rare_after.category, rare_before.category)
        self.assertEqual(rare_after.rarity, orig_rarity)

    def test_app_js_update_config_field_hints_locks_mc_samples_while_active(self) -> None:
        """app.js updateConfigFieldHints disables #cfg-mc when runner is active and re-enables when idle."""
        import subprocess

        with urllib.request.urlopen(f"{self.base_url}/app.js", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            js_src = resp.read().decode("utf-8")

        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required for JS verification")
        driver = r"""
const vm = require("vm");
const fs = require("fs");
const jsSrc = fs.readFileSync(0, "utf8").replace(/\bbootstrap\(\);\s*$/, "");
function makeEl() {
  return { disabled: false, textContent: "", classList: { toggle() {} } };
}
const elements = {
  "#cfg-opponent": makeEl(),
  "#cfg-mc": makeEl(),
  "#cfg-difficulty": makeEl(),
  "#cfg-opponent-hint": makeEl(),
  "#cfg-difficulty-hint": makeEl(),
};
const sandbox = {
  document: {
    querySelector(sel) { return elements[sel] || null; },
    querySelectorAll() { return []; },
    documentElement: { setAttribute() {}, lang: "zh-CN" },
  },
  localStorage: { getItem() { return null; }, setItem() {} },
  window: {},
  console,
  setTimeout,
  clearTimeout,
};
vm.runInNewContext(jsSrc + "\nthis.__exports = { updateConfigFieldHints };", sandbox);
const { updateConfigFieldHints } = sandbox.__exports;
updateConfigFieldHints({ auto_progress: false }, true);
const whenActive = elements["#cfg-mc"].disabled;
updateConfigFieldHints({ auto_progress: false }, false);
const whenIdle = elements["#cfg-mc"].disabled;
console.log(JSON.stringify({ whenActive, whenIdle }));
"""
        proc = subprocess.run(
            [str(node_bin), "-e", driver],
            input=js_src,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        out = json.loads(proc.stdout)
        self.assertTrue(out["whenActive"])
        self.assertFalse(out["whenIdle"])

    def test_stopped_unconfirmed_i18n_parity_and_warning_log_styling(self) -> None:
        """stopped_unconfirmed exists in both ZH/EN screen_labels and unconfirmed stop logs style as warning."""
        import re
        import subprocess

        with urllib.request.urlopen(f"{self.base_url}/app.js", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            js_src = resp.read().decode("utf-8")

        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required for I18N check")
        m_i18n = re.search(r"const I18N\s*=\s*(\{.*?\n\});", js_src, re.DOTALL)
        self.assertIsNotNone(m_i18n)
        assert m_i18n is not None
        proc = subprocess.run(
            [str(node_bin), "-e", f"const I18N = {m_i18n.group(1)}; console.log(JSON.stringify(I18N));"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        i18n = json.loads(proc.stdout)
        self.assertTrue(str(i18n["zh"]["screen_labels"].get("stopped_unconfirmed") or "").strip())
        self.assertTrue(str(i18n["en"]["screen_labels"].get("stopped_unconfirmed") or "").strip())
        self.assertEqual(set(i18n["zh"]["screen_labels"].keys()), set(i18n["en"]["screen_labels"].keys()))
        self.assertEqual(set(i18n["zh"]["log_tags"].keys()), set(i18n["en"]["log_tags"].keys()))
        self.assertIn("ocr", i18n["zh"]["log_tags"])

        # Verify GuiController styles unconfirmed stop messages with level='warning' via public runner_factory logger seam
        samples = (
            "[stamina] 无法确认领奖结果，停止操作，请核对余额",
            "[stamina] 未识别到领取按钮，停止操作",
            "[stamina] 失败结算按钮布局不明，安全停止",
            "[progress] 未确认进入新局，停止重复挑战",
            "[nav] 难度切换未确认，停止开局",
        )
        logged_done = threading.Event()

        def _warn_factory(cfg, hwnd, logger, on_telemetry, stop_event):
            class _A:
                def run(self_inner):
                    for s in samples:
                        logger(s)
                    logged_done.set()
                    return 0

            return _A()

        ctrl_w = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self.pending_dir,
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            runner_factory=_warn_factory,
            settings_path=self._tmpdir / "settings_warn.json",
            feedback_queue_dir=self._tmpdir / "fb_warn",
        )
        try:
            ctrl_w.clear_logs()
            ctrl_w.start_runner()
            self.assertTrue(logged_done.wait(timeout=2.0))
            deadline = time.monotonic() + 2.0
            while ctrl_w.is_runner_active() and time.monotonic() < deadline:
                time.sleep(0.01)
            logs = ctrl_w.get_state_snapshot()["logs"]
            matched = [e for e in logs if e["message"] in samples]
            self.assertEqual(len(matched), len(samples))
            for entry in matched:
                self.assertEqual(entry["level"], "warning", f"Expected warning level for {entry}")
        finally:
            ctrl_w.shutdown()

    def test_portable_cards_preserves_edits_and_migrates_legacy_without_touching_base(self) -> None:
        """PortableCards stores sparse edits in user_cards.json, migrates cards-v1.0.1.json once, and never modifies base cards.json."""
        from scarlet_gambit.data_loader import CardDatabase, CardDef
        from scarlet_gambit.gui.card_storage import PortableCards

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_path = root / "base_cards.json"
            shutil.copy2(DEFAULT_CARDS_PATH, base_path)
            base_bytes_before = base_path.read_bytes()
            user_dir = root / "user"
            user_dir.mkdir()

            pc = PortableCards(base_path, user_dir)
            base_db = CardDatabase.load(base_path)
            bandit = base_db.get("inf_bandit")
            assert bandit is not None
            edited_bandit = CardDef(
                id=bandit.id,
                category=bandit.category,
                rarity=bandit.rarity,
                base_price=bandit.base_price,
                name=dict(bandit.name),
                ocr_aliases={"zh": [*bandit.ocr_aliases.get("zh", []), "强盜别名"], "en": list(bandit.ocr_aliases.get("en", []))},
                effect_text=dict(bandit.effect_text),
                upgrade_hand_type=bandit.upgrade_hand_type,
                effects=list(bandit.effects),
                confirmed=dict(bandit.confirmed),
                notes=bandit.notes,
            )
            custom = CardDef(
                id="inf_portable_custom",
                category="informant",
                rarity="rare",
                base_price=6,
                name={"en": "Portable Custom", "zh": "便携自定义"},
                ocr_aliases={"zh": ["便携自定义"], "en": ["Portable Custom"]},
                effect_text={"en": "+10 Mult", "zh": "+10 完整度"},
                upgrade_hand_type=None,
                effects=[],
                confirmed={"en": True, "zh": True},
                notes="custom",
            )
            pc.save_card(edited_bandit)
            pc.save_card(custom)

            # Base file must remain byte-for-byte identical
            self.assertEqual(base_path.read_bytes(), base_bytes_before)
            self.assertTrue((user_dir / "user_cards.json").is_file())

            reloaded = PortableCards(base_path, user_dir).load()
            b2 = reloaded.get("inf_bandit")
            c2 = reloaded.get("inf_portable_custom")
            assert b2 is not None and c2 is not None
            self.assertIn("强盜别名", b2.ocr_aliases.get("zh", []))
            self.assertEqual(c2.name["zh"], "便携自定义")

            # Legacy migration from cards-v1.0.1.json
            legacy_dir = root / "legacy_user"
            legacy_dir.mkdir()
            legacy_file = legacy_dir / "cards-v1.0.1.json"
            legacy_db = CardDatabase.load(base_path)
            legacy_db.upsert(custom)
            legacy_db.save(legacy_file)

            migrated_db = PortableCards(base_path, legacy_dir).load()
            self.assertIsNotNone(migrated_db.get("inf_portable_custom"))
            self.assertTrue((legacy_dir / "user_cards.json").is_file())
            self.assertTrue(legacy_file.is_file(), "Legacy backup must be retained")
            self.assertEqual(base_path.read_bytes(), base_bytes_before)

    def test_portable_cards_official_promotion_never_erases_official_metadata(self) -> None:
        """Promoting a user-added card (e.g. inf_double_dealer) into official cards.json never wipes official EN/ZH/effects/confirmed/rarity/price while unioning aliases and filling missing official locales."""
        from dataclasses import replace as dc_replace
        from scarlet_gambit.data_loader import CardDatabase, CardDef
        from scarlet_gambit.gui.card_storage import PortableCards

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            official_db = CardDatabase.load(DEFAULT_CARDS_PATH)
            official_dd = official_db.get("inf_double_dealer")
            assert official_dd is not None
            self.assertTrue(official_dd.name.get("en"))
            self.assertTrue(official_dd.name.get("zh"))
            self.assertTrue(official_dd.effects)

            # Base v1 WITHOUT inf_double_dealer
            base_v1 = root / "cards_v1.json"
            CardDatabase([c for c in official_db.cards if c.id != "inf_double_dealer"]).save(base_v1)
            user_dir = root / "user"
            user_dir.mkdir()

            # User adds inf_double_dealer with empty EN fields, stale rarity/price, empty effects, and custom aliases
            user_dd = CardDef(
                id="inf_double_dealer",
                category="informant",
                rarity="common",
                base_price=4,
                name={"en": "", "zh": "两面派"},
                ocr_aliases={"zh": ["两面派用户别名"], "en": ["UserDD"]},
                effect_text={"en": "", "zh": "旧用户描述"},
                upgrade_hand_type=None,
                effects=[],
                confirmed={"en": False, "zh": True},
                notes="Added via GUI",
            )
            PortableCards(base_v1, user_dir).save_card(user_dd)

            # Upgrade to full official Base v2 -> official metadata MUST win completely; user aliases unioned
            upgraded = PortableCards(DEFAULT_CARDS_PATH, user_dir).load()
            dd = upgraded.get("inf_double_dealer")
            assert dd is not None
            self.assertEqual(dd.name["en"], official_dd.name["en"])
            self.assertEqual(dd.name["zh"], official_dd.name["zh"])
            self.assertEqual(dd.effect_text["en"], official_dd.effect_text["en"])
            self.assertEqual(dd.effect_text["zh"], official_dd.effect_text["zh"])
            self.assertEqual(dd.confirmed["en"], official_dd.confirmed["en"])
            self.assertEqual(dd.confirmed["zh"], official_dd.confirmed["zh"])
            self.assertEqual(dd.rarity, official_dd.rarity)
            self.assertEqual(dd.base_price, official_dd.base_price)
            self.assertEqual(dd.effects, official_dd.effects)
            self.assertIn("两面派用户别名", dd.ocr_aliases.get("zh", []))
            self.assertIn("UserDD", dd.ocr_aliases.get("en", []))
            for a in official_dd.ocr_aliases.get("zh", []):
                self.assertIn(a, dd.ocr_aliases.get("zh", []))

            # Partial official promotion (official has EN filled, ZH missing) -> fills ONLY missing ZH locale!
            partial_dd = dc_replace(
                official_dd,
                name={"en": official_dd.name["en"], "zh": ""},
                effect_text={"en": official_dd.effect_text["en"], "zh": ""},
                confirmed={"en": True, "zh": False},
            )
            base_v2_partial = root / "cards_v2_partial.json"
            partial_cards = [partial_dd if c.id == "inf_double_dealer" else c for c in official_db.cards]
            CardDatabase(partial_cards).save(base_v2_partial)

            merged_partial = PortableCards(base_v2_partial, user_dir).load()
            dd_p = merged_partial.get("inf_double_dealer")
            assert dd_p is not None
            self.assertEqual(dd_p.name["en"], official_dd.name["en"])
            self.assertEqual(dd_p.name["zh"], "两面派")
            self.assertEqual(dd_p.effect_text["en"], official_dd.effect_text["en"])
            self.assertEqual(dd_p.effect_text["zh"], "旧用户描述")
            self.assertTrue(dd_p.confirmed["en"])
            self.assertTrue(dd_p.confirmed["zh"])

    def test_portable_cards_corrupt_json_and_malformed_entries_degrade_gracefully_in_gui_controller(self) -> None:
        """Corrupt user_cards.json, non-dict root, and malformed entries degrade gracefully in GuiController; /api/pending/ingest writes user_cards.json without modifying base."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_copy = root / "base_cards.json"
            shutil.copy2(DEFAULT_CARDS_PATH, base_copy)
            base_bytes = base_copy.read_bytes()

            # 1. Corrupt JSON -> boots cleanly with full official DB + warning log
            u1 = root / "u1"
            u1.mkdir()
            (u1 / "user_cards.json").write_text("{corrupt", encoding="utf-8")
            ctrl1 = GuiController(
                cards_path=base_copy,
                user_cards_dir=u1,
                pending_dir=root / "p1",
                enable_hotkeys=False,
                enable_env_monitor=False,
                enable_auto_update_check=False,
                settings_path=root / "s1.json",
                feedback_queue_dir=root / "f1",
            )
            try:
                self.assertEqual(len(ctrl1.card_db.cards), len(json.loads(base_bytes)["cards"]))
                self.assertTrue(any(e["level"] == "warning" for e in ctrl1.get_state_snapshot()["logs"]))
            finally:
                ctrl1.shutdown()

            # 2. Non-dict root -> boots cleanly with full official DB + warning log
            u2 = root / "u2"
            u2.mkdir()
            (u2 / "user_cards.json").write_text("[]", encoding="utf-8")
            ctrl2 = GuiController(
                cards_path=base_copy,
                user_cards_dir=u2,
                pending_dir=root / "p2",
                enable_hotkeys=False,
                enable_env_monitor=False,
                enable_auto_update_check=False,
                settings_path=root / "s2.json",
                feedback_queue_dir=root / "f2",
            )
            try:
                self.assertEqual(len(ctrl2.card_db.cards), len(json.loads(base_bytes)["cards"]))
                self.assertTrue(any(e["level"] == "warning" for e in ctrl2.get_state_snapshot()["logs"]))
            finally:
                ctrl2.shutdown()

            # 3. Malformed entries alongside valid custom entry -> loads valid custom + ignores malformed
            #    and POST /api/pending/ingest writes user_cards.json without touching base_cards.json!
            u3 = root / "u3"
            u3.mkdir()
            (u3 / "user_cards.json").write_text(
                json.dumps(
                    {
                        "bad_str": "not-a-dict",
                        "bad_cat": {"id": "bad_cat", "category": "bogus_cat", "unknown_field": 123},
                        "inf_valid_custom": {
                            "id": "inf_valid_custom",
                            "category": "informant",
                            "rarity": "common",
                            "base_price": 5,
                            "name": {"en": "Valid Custom", "zh": "合法自定义"},
                            "ocr_aliases": {"zh": ["合法自定义"], "en": ["Valid Custom"]},
                            "effect_text": {"en": "+10 Chips", "zh": "+10 传闻"},
                            "confirmed": {"en": True, "zh": True},
                            "unknown_future_key": "ignored_safely",
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            ctrl3 = GuiController(
                cards_path=base_copy,
                user_cards_dir=u3,
                pending_dir=root / "p3",
                enable_hotkeys=False,
                enable_env_monitor=False,
                enable_auto_update_check=False,
                settings_path=root / "s3.json",
                feedback_queue_dir=root / "f3",
            )
            srv3 = LocalGuiServer(ctrl3, host="127.0.0.1", port=0)
            url3 = srv3.start().rstrip("/")
            hdrs3 = {"X-SG-Token": srv3.token}
            try:
                self.assertIsNotNone(ctrl3.card_db.get("inf_valid_custom"))
                self.assertIsNone(ctrl3.card_db.get("bad_cat"))
                self.assertTrue(any(e["level"] == "warning" for e in ctrl3.get_state_snapshot()["logs"]))

                code, res = _http_json(
                    f"{url3}/api/pending/ingest",
                    method="POST",
                    payload={
                        "id": "inf_ingested_portable",
                        "category": "informant",
                        "rarity": "uncommon",
                        "base_price": 6,
                        "name_zh": "便携入库卡",
                        "name_en": "Portable Ingested",
                    },
                    headers=hdrs3,
                )
                self.assertEqual(code, 200)
                self.assertTrue(res["ok"])
                self.assertIsNotNone(ctrl3.card_db.get("inf_ingested_portable"))
                saved_json = json.loads((u3 / "user_cards.json").read_text("utf-8"))
                self.assertIn("inf_ingested_portable", saved_json)
                self.assertEqual(base_copy.read_bytes(), base_bytes)
            finally:
                ctrl3.shutdown()
                srv3.stop()

    def test_portable_cards_legacy_migration_never_reverts_upgraded_official_cards(self) -> None:
        """Migrating legacy cards-v1.0.1.json keeps all newer official non-empty fields while preserving custom cards, extra aliases, and missing-locale fills."""
        from dataclasses import replace as dc_replace
        from scarlet_gambit.data_loader import CardDatabase, CardDef
        from scarlet_gambit.gui.card_storage import PortableCards

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            official_db = CardDatabase.load(DEFAULT_CARDS_PATH)
            orig_bandit = official_db.get("inf_bandit")
            orig_dd = official_db.get("inf_double_dealer")
            assert orig_bandit is not None and orig_dd is not None

            # Newer official base: upgraded inf_bandit + partially localized inf_double_dealer (zh missing)
            upgraded_bandit = dc_replace(
                orig_bandit,
                rarity="rare",
                base_price=9,
                name={"en": "Upgraded Bandit", "zh": "强盗"},
                effect_text={"en": "New official EN", "zh": "新版官方中文"},
                confirmed={"en": True, "zh": True},
                notes="official v1.0.2",
            )
            partial_dd = dc_replace(
                orig_dd,
                name={"en": orig_dd.name["en"], "zh": ""},
                effect_text={"en": orig_dd.effect_text["en"], "zh": ""},
                confirmed={"en": True, "zh": False},
            )
            base_new = root / "cards_new.json"
            CardDatabase(
                [
                    upgraded_bandit if c.id == "inf_bandit" else (partial_dd if c.id == "inf_double_dealer" else c)
                    for c in official_db.cards
                ]
            ).save(base_new)

            # Legacy cards-v1.0.1.json: stale bandit + extra alias, filled zh for dd, and custom card
            user_dir = root / "user"
            user_dir.mkdir()
            legacy_bandit = dc_replace(
                orig_bandit,
                rarity="common",
                base_price=4,
                name={"en": "Old Bandit", "zh": "旧强盗"},
                effect_text={"en": "Old EN", "zh": "旧中文"},
                ocr_aliases={
                    "zh": [*(orig_bandit.ocr_aliases.get("zh") or []), "强盜自定义"],
                    "en": list(orig_bandit.ocr_aliases.get("en") or []),
                },
                notes="stale v1.0.1 note",
            )
            legacy_dd = dc_replace(
                orig_dd,
                name={"en": "Stale Old DD", "zh": "两面派"},
                effect_text={"en": "Stale Old DD EN", "zh": "两面派中文效果"},
                confirmed={"en": True, "zh": True},
            )
            legacy_custom = CardDef(
                id="inf_legacy_only_custom",
                category="informant",
                rarity="epic",
                base_price=8,
                name={"en": "Legacy Custom", "zh": "旧版自定义"},
                ocr_aliases={"zh": ["旧版自定义"], "en": ["Legacy Custom"]},
                effect_text={"en": "+2x Mult", "zh": "x2 完整度"},
                upgrade_hand_type=None,
                effects=[],
                confirmed={"en": True, "zh": True},
                notes="legacy custom",
            )
            legacy_cards = [
                legacy_bandit if c.id == "inf_bandit" else (legacy_dd if c.id == "inf_double_dealer" else c)
                for c in official_db.cards
            ]
            legacy_cards.append(legacy_custom)
            CardDatabase(legacy_cards).save(user_dir / "cards-v1.0.1.json")

            migrated = PortableCards(base_new, user_dir).load()
            b = migrated.get("inf_bandit")
            dd = migrated.get("inf_double_dealer")
            cu = migrated.get("inf_legacy_only_custom")
            assert b is not None and dd is not None and cu is not None

            # Newer official bandit fields MUST NOT be reverted by stale v1.0.1 values
            self.assertEqual(b.base_price, 9)
            self.assertEqual(b.rarity, "rare")
            self.assertEqual(b.name["en"], "Upgraded Bandit")
            self.assertEqual(b.name["zh"], "强盗")
            self.assertEqual(b.effect_text["en"], "New official EN")
            self.assertEqual(b.effect_text["zh"], "新版官方中文")
            self.assertEqual(b.notes, "official v1.0.2")
            self.assertIn("强盜自定义", b.ocr_aliases.get("zh", []))

            # Partial official dd keeps official EN while filling missing official ZH from legacy
            self.assertEqual(dd.name["en"], orig_dd.name["en"])
            self.assertEqual(dd.name["zh"], "两面派")
            self.assertEqual(dd.effect_text["en"], orig_dd.effect_text["en"])
            self.assertEqual(dd.effect_text["zh"], "两面派中文效果")
            self.assertTrue(dd.confirmed["zh"])

            # Custom card preserved; user_cards.json must not carry stale bandit overrides
            self.assertEqual(cu.name["zh"], "旧版自定义")
            saved_edits = json.loads((user_dir / "user_cards.json").read_text("utf-8"))
            self.assertEqual(set(saved_edits["inf_bandit"].keys()), {"ocr_aliases"})

    def test_frozen_portable_cards_activates_on_unnormalized_path_and_handles_write_oserror(self) -> None:
        """Frozen mode activates PortableCards even for unnormalized/relative default cards_path, and OSError on save returns clean error dict."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle_dir = tmp_path / "bundle_data"
            bundle_dir.mkdir()
            fake_default_cards = bundle_dir / "cards.json"
            shutil.copy2(DEFAULT_CARDS_PATH, fake_default_cards)
            base_bytes_before = fake_default_cards.read_bytes()

            user_dir = tmp_path / "frozen_app"
            user_dir.mkdir()
            # Truly unnormalized path (contains '..') so naive Path equality fails without .resolve()
            unnorm_default = bundle_dir / ".." / bundle_dir.name / "cards.json"
            self.assertNotEqual(unnorm_default, fake_default_cards)

            with (
                mock.patch("scarlet_gambit.gui.controller.DEFAULT_CARDS_PATH", fake_default_cards),
                mock.patch("scarlet_gambit.gui.controller.is_frozen", return_value=True),
                mock.patch("scarlet_gambit.gui.controller.app_root", return_value=user_dir),
            ):
                ctrl = GuiController(
                    cards_path=unnorm_default,
                    pending_dir=tmp_path / "pending",
                    enable_hotkeys=False,
                    enable_env_monitor=False,
                    enable_auto_update_check=False,
                    settings_path=tmp_path / "settings.json",
                    feedback_queue_dir=tmp_path / "fb",
                )
            srv = LocalGuiServer(ctrl, host="127.0.0.1", port=0)
            url = srv.start().rstrip("/")
            hdrs = {"X-SG-Token": srv.token}
            try:
                code, res = _http_json(
                    f"{url}/api/pending/ingest",
                    method="POST",
                    payload={
                        "id": "inf_frozen_unnorm_test",
                        "category": "informant",
                        "rarity": "common",
                        "base_price": 5,
                        "name_zh": "冻结核验卡",
                        "name_en": "Frozen Test Card",
                    },
                    headers=hdrs,
                )
                self.assertEqual(code, 200)
                self.assertTrue(res["ok"])
                self.assertTrue((user_dir / "user_cards.json").is_file())
                self.assertEqual(fake_default_cards.read_bytes(), base_bytes_before)

                # Simulate unwritable/read-only user_cards.json.tmp (directory collides with tmp file -> OSError)
                (user_dir / "user_cards.json.tmp").mkdir()
                code_err, res_err = _http_json(
                    f"{url}/api/pending/ingest",
                    method="POST",
                    payload={
                        "id": "inf_frozen_readonly_fail",
                        "category": "informant",
                        "rarity": "common",
                        "base_price": 5,
                        "name_zh": "只读失败卡",
                    },
                    headers=hdrs,
                )
                self.assertEqual(code_err, 200)
                self.assertFalse(res_err["ok"])
                self.assertEqual(res_err.get("error"), "card_storage_write_failed")
            finally:
                ctrl.shutdown()
                srv.stop()

    def test_auto_focus_game_config_and_live_vs_dry_run_launch_gating(self) -> None:
        """auto_focus_game defaults True, updates via API, and auto-focuses only on Live start when enabled."""
        from unittest import mock
        from scarlet_gambit.runner.assistant import RunnerConfig

        # 1. RunnerConfig default & REST API get/post
        self.assertTrue(RunnerConfig().auto_focus_game)
        code, snap = _http_json(f"{self.base_url}/api/state")
        self.assertEqual(code, 200)
        self.assertIs(snap["config"]["auto_focus_game"], True)

        code_off, body_off = _http_json(
            f"{self.base_url}/api/runner/config",
            method="POST",
            payload={"auto_focus_game": False},
            headers=self.auth_headers,
        )
        self.assertEqual(code_off, 200)
        self.assertIs(body_off["config"]["auto_focus_game"], False)

        code_on, body_on = _http_json(
            f"{self.base_url}/api/runner/config",
            method="POST",
            payload={"auto_focus_game": True},
            headers=self.auth_headers,
        )
        self.assertEqual(code_on, 200)
        self.assertIs(body_on["config"]["auto_focus_game"], True)

        # 2. Launch gating matrix with patched detect_game_window + injected focus_window_fn
        fake_gw = {
            "found": True,
            "title": "SilverPalace",
            "hwnd": 4242,
            "width": 1920,
            "height": 1080,
            "focused": False,
        }

        def _make_ctrl(focus_fn):
            started = threading.Event()
            captured_rcfgs: list[RunnerConfig] = []

            def _factory(rcfg, hwnd, logger, on_telemetry, stop_event):
                captured_rcfgs.append(rcfg)

                class _A:
                    def run(self_inner):
                        started.set()
                        stop_event.wait(timeout=3.0)
                        return 0

                return _A()

            ctrl = GuiController(
                cards_path=self.cards_copy,
                pending_dir=self.pending_dir,
                enable_hotkeys=False,
                enable_env_monitor=False,
                enable_auto_update_check=False,
                runner_factory=_factory,
                settings_path=self._tmpdir / f"settings_af_{time.monotonic_ns()}.json",
                feedback_queue_dir=self._tmpdir / f"fb_af_{time.monotonic_ns()}",
                focus_window_fn=focus_fn,
            )
            return ctrl, started, captured_rcfgs

        # Case A: dry_run=True, auto_focus_game=True -> never focuses
        focus_calls_a: list[int] = []
        ctrl_a, started_a, _ = _make_ctrl(lambda h: focus_calls_a.append(h) or True)
        try:
            ctrl_a.update_config({"dry_run": True, "auto_focus_game": True})
            with mock.patch("scarlet_gambit.gui.controller.detect_game_window", return_value=fake_gw):
                res_a = ctrl_a.start_runner()
            self.assertTrue(res_a["ok"])
            self.assertTrue(started_a.wait(timeout=2.0))
            self.assertEqual(focus_calls_a, [])
        finally:
            ctrl_a.shutdown()

        # Case B: dry_run=False, auto_focus_game=False -> never focuses
        focus_calls_b: list[int] = []
        ctrl_b, started_b, _ = _make_ctrl(lambda h: focus_calls_b.append(h) or True)
        try:
            ctrl_b.update_config({"dry_run": False, "auto_focus_game": False})
            with mock.patch("scarlet_gambit.gui.controller.detect_game_window", return_value=fake_gw):
                res_b = ctrl_b.start_runner()
            self.assertTrue(res_b["ok"])
            self.assertTrue(started_b.wait(timeout=2.0))
            self.assertEqual(focus_calls_b, [])
        finally:
            ctrl_b.shutdown()

        # Case C: dry_run=False, auto_focus_game=True (focus succeeds) -> focuses [4242], logs focus info, status running
        focus_calls_c: list[int] = []
        ctrl_c, started_c, rcfgs_c = _make_ctrl(lambda h: focus_calls_c.append(h) or True)
        try:
            ctrl_c.update_config({"dry_run": False, "auto_focus_game": True})
            with mock.patch("scarlet_gambit.gui.controller.detect_game_window", return_value=fake_gw):
                res_c = ctrl_c.start_runner()
            self.assertTrue(res_c["ok"])
            self.assertEqual(res_c["status"], "running")
            self.assertTrue(started_c.wait(timeout=2.0))
            self.assertEqual(focus_calls_c, [4242])
            self.assertIs(rcfgs_c[0].auto_focus_game, True)
            snap_c = ctrl_c.get_state_snapshot()
            self.assertEqual(snap_c["runner"]["status"], "running")
            focus_logs = [
                e for e in snap_c["logs"]
                if e["tag"] == "focus" and "已自动切回游戏窗口，准备开始执行" in e["message"]
            ]
            self.assertEqual(len(focus_logs), 1)
        finally:
            ctrl_c.shutdown()

    def test_auto_focus_failure_falls_back_gracefully_and_stop_during_settle_aborts(self) -> None:
        """Failed auto-focus falls back to standby + warning log; stop_runner during settle wait aborts launch cleanly."""
        from unittest import mock

        fake_gw = {
            "found": True,
            "title": "SilverPalace",
            "hwnd": 4242,
            "width": 1920,
            "height": 1080,
            "focused": False,
        }

        # Case 1: focus_window_fn returns False -> still starts in standby, logs focus warning, launches factory once
        factory_calls_1: list = []
        started_1 = threading.Event()

        def _factory_1(rcfg, hwnd, logger, on_telemetry, stop_event):
            factory_calls_1.append(rcfg)

            class _A:
                def run(self_inner):
                    started_1.set()
                    stop_event.wait(timeout=3.0)
                    return 0

            return _A()

        ctrl1 = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self.pending_dir,
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            runner_factory=_factory_1,
            settings_path=self._tmpdir / "settings_af_fail.json",
            feedback_queue_dir=self._tmpdir / "fb_af_fail",
            focus_window_fn=lambda _hwnd: False,
        )
        try:
            ctrl1.update_config({"dry_run": False, "auto_focus_game": True})
            with mock.patch("scarlet_gambit.gui.controller.detect_game_window", return_value=fake_gw):
                res1 = ctrl1.start_runner()
            self.assertEqual(res1, {"ok": True, "status": "standby"})
            self.assertTrue(started_1.wait(timeout=2.0))
            self.assertEqual(len(factory_calls_1), 1)
            snap1 = ctrl1.get_state_snapshot()
            warn_logs = [
                e for e in snap1["logs"]
                if e["level"] == "warning"
                and e["tag"] == "focus"
                and "未能自动置顶游戏窗口（可能被系统拦截），请手动切回游戏窗口" in e["message"]
            ]
            self.assertEqual(len(warn_logs), 1)
        finally:
            ctrl1.shutdown()

        # Case 2: stop_runner called during 0.25s post-focus settle wait -> aborts with 0 factory calls & idle state
        factory_calls_2: list = []
        focus_done = threading.Event()

        def _factory_2(rcfg, hwnd, logger, on_telemetry, stop_event):
            factory_calls_2.append(rcfg)

            class _A:
                def run(self_inner):
                    return 0

            return _A()

        def _focus_then_signal(_hwnd: int) -> bool:
            focus_done.set()
            return True

        ctrl2 = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self.pending_dir,
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            runner_factory=_factory_2,
            settings_path=self._tmpdir / "settings_af_cancel.json",
            feedback_queue_dir=self._tmpdir / "fb_af_cancel",
            focus_window_fn=_focus_then_signal,
        )
        try:
            ctrl2.update_config({"dry_run": False, "auto_focus_game": True})
            res2_holder: list[dict] = []
            with mock.patch("scarlet_gambit.gui.controller.detect_game_window", return_value=fake_gw):
                t = threading.Thread(target=lambda: res2_holder.append(ctrl2.start_runner()))
                t.start()
                self.assertTrue(focus_done.wait(timeout=2.0))
                # Wait until _launch_runner transitions to running right before stop_ev.wait(0.25)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if ctrl2.get_state_snapshot()["runner"]["status"] == "running":
                        break
                    time.sleep(0.005)
                ctrl2.stop_runner()
                t.join(timeout=3.0)
            self.assertFalse(t.is_alive())
            self.assertEqual(res2_holder, [{"ok": False, "error": "cancelled"}])
            self.assertEqual(len(factory_calls_2), 0)
            self.assertFalse(ctrl2.is_runner_active())
            self.assertEqual(ctrl2.get_state_snapshot()["runner"]["status"], "idle")
        finally:
            ctrl2.shutdown()

    def test_console_controls_sync_focus_opponent_stage_and_rewards(self) -> None:
        """Exercise the console's event handlers and the configuration they send to the runner."""
        import subprocess

        with urllib.request.urlopen(f"{self.base_url}/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
        with urllib.request.urlopen(f"{self.base_url}/app.js", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            js_src = resp.read().decode("utf-8")

        # 1. HTML switch markup (checked by default) & data-i18n attributes
        self.assertRegex(
            html,
            r'<input[^>]*type="checkbox"[^>]*id="cfg-auto-focus-game"[^>]*checked\b',
        )
        self.assertIn('data-i18n="cfg_auto_focus_game"', html)
        self.assertIn('data-i18n="cfg_auto_focus_game_desc"', html)

        _, meta = _http_json(f"{self.base_url}/api/meta")
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required for JS verification")
        driver = r"""
const vm = require("vm");
const fs = require("fs");
const { source, meta } = JSON.parse(fs.readFileSync(0, "utf8"));
const jsSrc = source.replace(/\bbootstrap\(\);\s*$/, "");

const elements = new Map();
function makeEl(sel) {
  const listeners = {};
  const classes = new Set();
  return {
    id: sel.replace(/^#/, ""),
    value: "",
    checked: false,
    disabled: false,
    textContent: "",
    innerHTML: "",
    placeholder: "",
    style: {},
    dataset: {},
    children: [],
    setAttribute(key, value) { this[key] = value; },
    scrollTop: 0,
    scrollHeight: 0,
    classList: {
      add(c) { classes.add(c); },
      remove(c) { classes.delete(c); },
      toggle(c, force) {
        if (force === undefined) {
          if (classes.has(c)) { classes.delete(c); return false; }
          classes.add(c); return true;
        }
        if (force) classes.add(c); else classes.delete(c);
        return Boolean(force);
      },
      contains(c) { return classes.has(c); },
    },
    addEventListener(ev, fn) { (listeners[ev] ||= []).push(fn); },
    dispatch(ev, evtObj) { return (listeners[ev] || []).map((fn) => fn(evtObj)); },
    focus() {},
    reset() {},
  };
}
function getEl(sel) {
  if (!elements.has(sel)) elements.set(sel, makeEl(sel));
  return elements.get(sel);
}

const fetchCalls = [];
const claims = ["off", "count", "drain"].map((claim) => ({...makeEl(claim), dataset: {claim}}));
const modes = ["true", "false"].map((dry) => ({...makeEl(dry), dataset: {dry}}));
const config = {activity: "cards", opponent_id: "red_rose", difficulty: "VIII", auto_progress: true,
                claim_rewards_mode: "off", claim_rewards_limit: 1, dry_run: false};
const sandbox = {
  document: {
    querySelector(sel) {
      if (sel === 'meta[name="sg-token"]') return { content: "tok" };
      return getEl(sel);
    },
    querySelectorAll(sel) {
      if (sel === "#cfg-claim-mode button") return claims;
      if (sel === "#seg-run-mode button") return modes;
      return [];
    },
    addEventListener() {},
    activeElement: null,
    documentElement: { setAttribute() {}, lang: "zh-CN" },
    body: { classList: { toggle() {}, remove() {} } },
  },
  localStorage: { getItem() { return null; }, setItem() {} },
  fetch: async (path, opts) => {
    fetchCalls.push({ path, method: opts?.method || "GET", body: opts?.body ? JSON.parse(opts.body) : null });
    Object.assign(config, JSON.parse(opts.body));
    return { ok: true, json: async () => ({ ok: true, config: {...config} }) };
  },
  window: {},
  console,
  setTimeout,
  clearTimeout,
};

vm.runInNewContext(jsSrc + "\nthis.__exports = { I18N, renderSnapshot, bindEvents, populateMetaSelects, state };", sandbox);
const { I18N, renderSnapshot, bindEvents, populateMetaSelects, state } = sandbox.__exports;

bindEvents();
renderSnapshot({ config: {} });
const checkedWhenOmitted = getEl("#cfg-auto-focus-game").checked;
renderSnapshot({ config: { auto_focus_game: false } });
const checkedWhenFalse = getEl("#cfg-auto-focus-game").checked;
renderSnapshot({ config: { auto_focus_game: true } });
const checkedWhenTrue = getEl("#cfg-auto-focus-game").checked;

getEl("#cfg-auto-focus-game").checked = false;
getEl("#cfg-auto-focus-game").dispatch("change", { target: getEl("#cfg-auto-focus-game") });
getEl("#cfg-auto-focus-game").checked = true;
getEl("#cfg-auto-focus-game").dispatch("change", { target: getEl("#cfg-auto-focus-game") });

(async () => {
state.meta = meta;
populateMetaSelects();
const roster = getEl("#gambit-roster").innerHTML;
renderSnapshot({ config: {...config}, runner: {status: "idle"} });
const click = async (el, dataset = {}) => {
  el.dispatch("click", { target: {closest: () => ({dataset, matches: () => false})} });
  await new Promise(resolve => setImmediate(resolve));
};
const rose = getEl("#gambit-stages").innerHTML;
await click(getEl("#gambit-roster"), {opponent: "alf"});
const alf = getEl("#gambit-stages").innerHTML;
const deck = getEl("#gambit-deck").textContent;
await click(getEl("#gambit-stages"), {stageId: "II"});
const detail = getEl("#gambit-detail").textContent;
await click(claims[1]);
const showLimit = !getEl("#cfg-claim-limit-wrap").hidden;
await click(getEl("#cfg-auto-progress"));
await click(modes[0]);
console.log(JSON.stringify({
  roster, rose, alf, deck, detail, showLimit, lockedRewards: claims.every(c => c.disabled),
  zhTitle: I18N.zh.cfg_auto_focus_game || "",
  zhDesc: I18N.zh.cfg_auto_focus_game_desc || "",
  enTitle: I18N.en.cfg_auto_focus_game || "",
  enDesc: I18N.en.cfg_auto_focus_game_desc || "",
  checkedWhenOmitted,
  checkedWhenFalse,
  checkedWhenTrue,
  fetchCalls,
}));
})().catch(err => { console.error(err); process.exitCode = 1; });
"""
        proc = subprocess.run(
            [str(node_bin), "-e", driver],
            input=json.dumps({"source": js_src, "meta": meta}),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        out = json.loads(proc.stdout)
        self.assertTrue(out["zhTitle"].strip())
        self.assertTrue(out["zhDesc"].strip())
        self.assertTrue(out["enTitle"].strip())
        self.assertTrue(out["enDesc"].strip())
        self.assertTrue(out["checkedWhenOmitted"])
        self.assertFalse(out["checkedWhenFalse"])
        self.assertTrue(out["checkedWhenTrue"])
        for opponent in meta["opponents"]:
            card = out["roster"].split(f'data-opponent="{opponent["id"]}"', 1)[1].split("</button>", 1)[0]
            self.assertIn(f'src="/portraits/{opponent["id"]}.webp"', card)
            self.assertIn(opponent["name"]["zh"], card)
            self.assertIn('alt=""', card)
        self.assertEqual(out["rose"].count("data-stage-id="), 8)
        self.assertEqual(out["alf"].count("data-stage-id="), 3)
        self.assertEqual(out["deck"], "求知牌组")
        self.assertIn(">门外人大厅<", out["rose"])
        self.assertNotIn("门外人大厅", out["alf"])
        for name in ("丝绒耳室", "烛照之台", "红藤深处"):
            self.assertIn(f">{name}<", out["alf"])
        self.assertEqual(out["detail"], "II · 烛照之台 · 常规回合数 14")
        self.assertTrue(out["showLimit"])
        self.assertTrue(out["lockedRewards"])
        self.assertEqual(
            out["fetchCalls"],
            [
                {"path": "/api/runner/config", "method": "POST", "body": {"auto_focus_game": False}},
                {"path": "/api/runner/config", "method": "POST", "body": {"auto_focus_game": True}},
                {"path": "/api/runner/config", "method": "POST", "body": {"opponent_id": "alf", "difficulty": "I"}},
                {"path": "/api/runner/config", "method": "POST", "body": {"difficulty": "II", "auto_progress": False}},
                {"path": "/api/runner/config", "method": "POST", "body": {"claim_rewards_mode": "count"}},
                {"path": "/api/runner/config", "method": "POST", "body": {"auto_progress": True}},
                {"path": "/api/runner/config", "method": "POST", "body": {"dry_run": True, "claim_rewards_mode": "off"}},
            ],
        )

    def test_auto_focus_skips_when_already_focused_and_cancel_during_focus_emits_no_stale_logs(self) -> None:
        """Already-focused window skips auto-focus & settle wait; cancel during focus_fn aborts with zero stale logs."""
        from unittest import mock

        # Case 1: gw["focused"] == True -> skips focus_window_fn completely, zero focus logs, fast launch
        focus_calls: list[int] = []
        started = threading.Event()

        def _factory(rcfg, hwnd, logger, on_telemetry, stop_event):
            class _A:
                def run(self_inner):
                    started.set()
                    stop_event.wait(timeout=3.0)
                    return 0

            return _A()

        ctrl1 = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self.pending_dir,
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            runner_factory=_factory,
            settings_path=self._tmpdir / "settings_af_already_fg.json",
            feedback_queue_dir=self._tmpdir / "fb_af_already_fg",
            focus_window_fn=lambda h: focus_calls.append(h) or True,
        )
        try:
            ctrl1.clear_logs()
            ctrl1.update_config({"dry_run": False, "auto_focus_game": True})
            focused_gw = {
                "found": True,
                "title": "SilverPalace",
                "hwnd": 4242,
                "width": 1920,
                "height": 1080,
                "focused": True,
            }
            t0 = time.monotonic()
            with mock.patch("scarlet_gambit.gui.controller.detect_game_window", return_value=focused_gw):
                res1 = ctrl1.start_runner()
            elapsed = time.monotonic() - t0
            self.assertEqual(res1, {"ok": True, "status": "running"})
            self.assertTrue(started.wait(timeout=2.0))
            self.assertEqual(focus_calls, [])
            self.assertLess(elapsed, 0.20)
            snap1 = ctrl1.get_state_snapshot()
            self.assertEqual([e for e in snap1["logs"] if e["tag"] == "focus"], [])
        finally:
            ctrl1.shutdown()

        # Case 2: stop_runner called DURING focus_window_fn -> aborts with zero focus/UIPI/started logs
        in_focus = threading.Event()
        release_focus = threading.Event()
        factory_calls: list = []

        def _factory_never(rcfg, hwnd, logger, on_telemetry, stop_event):
            factory_calls.append(rcfg)

            class _A:
                def run(self_inner):
                    return 0

            return _A()

        def _blocking_focus(_hwnd: int) -> bool:
            in_focus.set()
            release_focus.wait(timeout=3.0)
            return False

        ctrl2 = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self.pending_dir,
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            runner_factory=_factory_never,
            settings_path=self._tmpdir / "settings_af_cancel_mid.json",
            feedback_queue_dir=self._tmpdir / "fb_af_cancel_mid",
            focus_window_fn=_blocking_focus,
        )
        try:
            ctrl2.clear_logs()
            ctrl2.update_config({"dry_run": False, "auto_focus_game": True})
            unfocused_gw = {
                "found": True,
                "title": "SilverPalace",
                "hwnd": 4242,
                "width": 1920,
                "height": 1080,
                "focused": False,
            }
            res_holder: list[dict] = []
            with mock.patch("scarlet_gambit.gui.controller.detect_game_window", return_value=unfocused_gw):
                th = threading.Thread(target=lambda: res_holder.append(ctrl2.start_runner()))
                th.start()
                self.assertTrue(in_focus.wait(timeout=2.0))
                ctrl2.stop_runner()
                release_focus.set()
                th.join(timeout=3.0)
            self.assertEqual(res_holder, [{"ok": False, "error": "cancelled"}])
            self.assertEqual(factory_calls, [])
            self.assertFalse(ctrl2.is_runner_active())
            msgs = [e["message"] for e in ctrl2.get_state_snapshot()["logs"]]
            self.assertFalse(any("未能自动置顶" in m or "已自动切回" in m or "已启动" in m for m in msgs))
        finally:
            ctrl2.shutdown()


if __name__ == "__main__":
    unittest.main()
