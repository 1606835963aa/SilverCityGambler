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
        for asset in ("/tokens.css", "/styles.css", "/app.js", "/logo.png", "/logo.ico"):
            with urllib.request.urlopen(f"{self.base_url}{asset}", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertGreater(len(resp.read()), 100)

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
        self.assertEqual(state["counts"]["cards_total"], 79)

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
        self.assertEqual(catalog["total"], 79)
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

    def test_config_panel_opponent_and_difficulty_hints_html_css_and_i18n_parity(self) -> None:
        """Seam 8: LocalGuiServer serves contextual hint markup, CSS rules, and bilingual I18N keys for Opponent & Difficulty."""
        import re
        import subprocess

        with urllib.request.urlopen(f"{self.base_url}/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
        with urllib.request.urlopen(f"{self.base_url}/styles.css", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            css = resp.read().decode("utf-8")
        with urllib.request.urlopen(f"{self.base_url}/app.js", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            js = resp.read().decode("utf-8")

        # Accessible HTML hint bindings on #cfg-opponent and #cfg-difficulty
        self.assertIn('id="cfg-opponent-hint"', html)
        self.assertIn('id="cfg-difficulty-hint"', html)
        self.assertIn('aria-describedby="cfg-opponent-hint"', html)
        self.assertIn('aria-describedby="cfg-difficulty-hint"', html)
        self.assertIn('data-i18n="cfg_opponent_hint"', html)
        self.assertIn('data-i18n="cfg_difficulty_hint_auto"', html)

        # Styling for hint copy and disabled select/input controls
        self.assertRegex(css, r"\.field-hint\s*\{")
        self.assertRegex(css, r"\.field-hint\.is-locked\s*\{")
        self.assertRegex(css, r"\.select:disabled\b")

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

    def test_config_hints_update_dynamically_for_auto_progress_runner_state_and_locale(self) -> None:
        """Seam 8: Real app.js updateConfigFieldHints() toggles disabled state, copy, and is-locked across all states & locales."""
        import subprocess

        with urllib.request.urlopen(f"{self.base_url}/app.js", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            js_src = resp.read().decode("utf-8")

        self.assertIn("updateConfigFieldHints(", js_src)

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
                self.assertEqual(row["diffDisabled"], row["auto_progress"])
                self.assertEqual(row["oppHint"], row["expOppHint"])
                self.assertEqual(row["oppLocked"], row["active"])
                self.assertEqual(row["diffHint"], row["expDiffHint"])
                self.assertEqual(row["diffLocked"], row["auto_progress"])
                if row["lang"] == "zh":
                    self.assertIn("锁定" if row["active"] else "自动识别", row["oppHint"])
                    self.assertIn("自动顺序推关" if row["auto_progress"] else "手动指定", row["diffHint"])
                else:
                    self.assertIn("Locked" if row["active"] else "Targets", row["oppHint"])
                    self.assertIn("Auto Progression" if row["auto_progress"] else "Fixed stage", row["diffHint"])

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


if __name__ == "__main__":
    unittest.main()
