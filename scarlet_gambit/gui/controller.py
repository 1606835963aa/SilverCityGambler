"""Thread-safe GUI backend controller: runner lifecycle, telemetry, hotkeys, catalog, pending review, and simulator."""

from __future__ import annotations

import collections
import ctypes
import posixpath
import sys
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from scarlet_gambit import __version__
from scarlet_gambit.data_loader import (
    CardDatabase,
    CardDef,
    DEFAULT_CARDS_PATH,
    load_rules,
    opponent_name_zh,
)
from scarlet_gambit.engine.simulator import HeadlessSimulator
from scarlet_gambit.feedback.collector import AnomalyCollector
from scarlet_gambit.repository import GITHUB_REPO, GITHUB_REPO_PATHS
from scarlet_gambit.gui.card_storage import CardStorageReadError, PortableCards
from scarlet_gambit.paths import app_root, is_frozen, resource_path
from scarlet_gambit.pending_queue import read_queue, update_queue_status
from scarlet_gambit.runner.assistant import (
    LiveWindowFrameSource,
    RunnerConfig,
    ScarletGambitAssistant,
    _enable_dpi_awareness,
)
from scarlet_gambit.runner.coffee import CoffeeAssistant, CoffeeSession
from scarlet_gambit.runner.input_driver import Win32InputDriver, detect_game_window, focus_game_window
from scarlet_gambit.runner.replay_recorder import ReplayConfig, ReplayRecorder
from scarlet_gambit.settings_store import SettingsStore
from scarlet_gambit.updater import AppUpdater, RELEASES_PAGE_URL
from scarlet_gambit.vision.coffee_menu import LEVELS
from scarlet_gambit.vision.coordinates import (
    is_16_9,
    normalize_opponent_difficulty,
    resolve_effective_difficulty_tier,
)

REPO_ROOT = app_root()
ICONS_DIR = resource_path("data", "card_icons")
DEFAULT_PENDING_DIR = app_root() / "pending_cards"
ALLOWED_GITHUB_URL_PREFIX = f"https://github.com/{GITHUB_REPO}"


def is_allowed_external_url(url: Any) -> bool:
    """Strict allowlist check: only official Alf Assistant GitHub URLs may be opened."""
    if not isinstance(url, str):
        return False
    cleaned = url.strip()
    if not cleaned:
        return False
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return False
    if "\\" in cleaned:
        return False
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() != "https" or parsed.netloc.lower() != "github.com":
        return False
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        return False

    # Iteratively unquote path (catches %2e%2e, double-encoded %252e%252e, %2f, %5c, etc.)
    raw_path = parsed.path
    if not raw_path:
        return False
    for seg in raw_path.split("/"):
        decoded_seg = seg
        for _ in range(5):
            nxt = urllib.parse.unquote(decoded_seg)
            if nxt == decoded_seg:
                break
            decoded_seg = nxt
        if decoded_seg in (".", "..") or "/" in decoded_seg or "\\" in decoded_seg:
            return False

    unquoted_path = raw_path
    for _ in range(5):
        nxt = urllib.parse.unquote(unquoted_path)
        if nxt == unquoted_path:
            break
        unquoted_path = nxt
    if "\\" in unquoted_path or any(ch.isspace() or ord(ch) < 32 for ch in unquoted_path):
        return False

    norm_path = posixpath.normpath(unquoted_path)
    return any(norm_path == f"/{repo}" or norm_path.startswith(f"/{repo}/") for repo in GITHUB_REPO_PATHS)

VK_F9 = 0x78
VK_F12 = 0x7B
VK_PAUSE = 0x13


def is_process_admin() -> bool:
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _build_elevation_params(args: list[str] | None = None, *, frozen: bool | None = None) -> tuple[str, str]:
    """Return (ShellExecuteW lpParameters, lpDirectory) for both source Python and frozen EXE runs."""
    is_exe = is_frozen() if frozen is None else frozen
    extra = list(args or [])
    if is_exe:
        return " ".join(extra), str(app_root())
    return " ".join(["-X", "utf8", "-m", "scarlet_gambit.gui.app", *extra]), str(REPO_ROOT)


def relaunch_elevated(args: list[str] | None = None) -> tuple[bool, str]:
    """Request UAC elevation to relaunch the GUI as Administrator on Windows."""
    if sys.platform != "win32":
        return False, "Elevation is only supported on Windows."
    params, workdir = _build_elevation_params(args)
    try:
        rc = ctypes.windll.shell32.ShellExecuteW(
            None,
            "runas",
            sys.executable,
            params,
            workdir,
            1,
        )
        if int(rc) > 32:
            return True, "Elevated instance launched."
        return False, f"UAC prompt cancelled or failed (code={rc})."
    except Exception as exc:
        return False, str(exc)


class GuiController:
    """Central state store and coordinator for the Scarlet Gambit desktop & web GUI."""

    def __init__(
        self,
        *,
        cards_path: Path = DEFAULT_CARDS_PATH,
        user_cards_dir: Path | None = None,
        pending_dir: Path = DEFAULT_PENDING_DIR,
        icons_dir: Path = ICONS_DIR,
        enable_hotkeys: bool = True,
        enable_env_monitor: bool = True,
        runner_factory: Callable[[RunnerConfig, int, Callable[[str], None], Callable[[dict[str, Any]], None], threading.Event], Any] | None = None,
        settings_path: Path | None = None,
        feedback_queue_dir: Path | None = None,
        updater: AppUpdater | None = None,
        enable_auto_update_check: bool | None = None,
        open_url_fn: Callable[[str], Any] | None = None,
        focus_window_fn: Callable[[int], bool] | None = None,
        minimize_window_fn: Callable[[], None] | None = None,
    ):
        self.cards_path = Path(cards_path)
        self.pending_dir = pending_dir
        self.icons_dir = icons_dir
        self._runner_factory = runner_factory
        self._open_url_fn = open_url_fn or webbrowser.open
        self._focus_window_fn = focus_window_fn
        self._minimize_window_fn = minimize_window_fn

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._revision: int = 1
        self._shutdown_event = threading.Event()

        self.settings_store = SettingsStore(path=settings_path)
        initial_settings = self.settings_store.get_all()
        self.anomaly_collector = AnomalyCollector(
            queue_dir=feedback_queue_dir,
            enabled=bool(initial_settings.get("feedback_collect_enabled", False)),
            app_version=__version__,
            upload_endpoint=str(initial_settings.get("feedback_upload_endpoint") or ""),
        )
        if updater is not None:
            self.updater = updater
            if self.updater._on_state_change is None:
                self.updater._on_state_change = lambda _st: self._bump_safe()
        else:
            self.updater = AppUpdater(
                current_version=__version__,
                on_state_change=lambda _st: self._bump_safe(),
            )

        if user_cards_dir is not None:
            self._portable_cards: PortableCards | None = PortableCards(self.cards_path, Path(user_cards_dir))
        elif is_frozen() and self.cards_path.resolve() == DEFAULT_CARDS_PATH.resolve():
            self._portable_cards = PortableCards(self.cards_path, app_root())
        else:
            self._portable_cards = None
        self.card_db = self._load_cards()
        self.rules = load_rules()

        self._is_admin = is_process_admin()
        self._game_window = detect_game_window() if enable_env_monitor else {
            "found": False,
            "title": "",
            "hwnd": None,
            "width": 0,
            "height": 0,
            "focused": False,
        }

        self._cards_dry_run = not self._is_admin
        self._config: dict[str, Any] = {
            "activity": "cards",
            "opponent_id": "red_rose",
            "difficulty": "II",
            "locale": "auto",
            "auto_shop": True,
            "auto_continue": False,
            "auto_progress": True,
            "enter_finale": False,
            "click_delay_ms": 120,
            "verify_card_selection": True,
            "claim_rewards_mode": "off",
            "claim_rewards_limit": 1,
            "dry_run": self._cards_dry_run,
            "mc_samples": 80,
            "post_play_timeout_s": 45.0,
            "save_unknown_cards": True,
            "auto_focus_game": True,
        }

        self._runner_status: str = "idle"  # idle | standby | running | stopping | error
        self._runner_error: str = ""
        self._runner_started_at: float | None = None
        self._runner_thread: threading.Thread | None = None
        self._runner_stop: threading.Event | None = None
        self._active_rcfg: RunnerConfig | None = None
        self._telemetry: dict[str, Any] = self._empty_telemetry()

        self._logs: collections.deque[dict[str, Any]] = collections.deque(maxlen=300)
        self._log_seq: int = 0
        self._last_focus_paused_logged: bool = False

        # Simulation state
        self._sim_thread: threading.Thread | None = None
        self._sim_cancel: threading.Event | None = None
        self._sim_state: dict[str, Any] = {
            "status": "idle",  # idle | running | done | cancelled | error
            "opponent_id": "red_rose",
            "difficulty": "VI",
            "games_total": 0,
            "games_done": 0,
            "wins": 0,
            "win_rate": 0.0,
            "avg_rounds_cleared": 0.0,
            "avg_highest_hand": 0.0,
            "avg_final_clues": 0.0,
            "max_highest_hand": 0,
            "elapsed_s": 0.0,
            "top_informants": [],
            "runs": [],
            "error": "",
        }

        self._append_log("info", "system", "控制中心已就绪 · F9 启停 / F12 急停")
        if self._portable_cards is not None:
            for warn_msg in self._portable_cards.last_warnings:
                self._append_log("warning", "system", warn_msg)

        self._hotkey_thread: threading.Thread | None = None
        if enable_hotkeys and sys.platform == "win32":
            self._hotkey_thread = threading.Thread(target=self._hotkey_loop, name="sg-hotkeys", daemon=True)
            self._hotkey_thread.start()

        self._env_thread: threading.Thread | None = None
        if enable_env_monitor:
            self._env_thread = threading.Thread(target=self._env_monitor_loop, name="sg-env-monitor", daemon=True)
            self._env_thread.start()

        should_auto_check = enable_env_monitor if enable_auto_update_check is None else bool(enable_auto_update_check)
        if should_auto_check and bool(initial_settings.get("auto_check_updates", True)):
            self.updater.check_for_update_async()

    @staticmethod
    def _empty_telemetry() -> dict[str, Any]:
        return {
            "screen_state": "idle",
            "last_outcome": "",
            "locale": "zh_CN",
            "difficulty": "II",
            "round_num": 0,
            "total_rounds": 8,
            "score_current": None,
            "score_target": None,
            "plays_left": None,
            "discards_left": None,
            "clues": None,
            "free_time": None,
            "rewards_claimed": 0,
            "claim_rewards_mode": "off",
            "claim_rewards_limit": 1,
            "hand": [],
            "informants": [],
            "shop_offers": [],
            "stage_progress": [],
            "last_decision": None,
        }

    def _bump(self) -> None:
        self._revision += 1
        self._cond.notify_all()

    def _bump_safe(self) -> None:
        with self._lock:
            self._bump()

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def wait_for_change(self, since_revision: int, timeout_s: float = 15.0) -> int:
        with self._cond:
            if self._revision > since_revision or self._shutdown_event.is_set():
                return self._revision
            self._cond.wait(timeout=timeout_s)
            return self._revision

    def _append_log(self, level: str, tag: str, message: str) -> None:
        with self._lock:
            self._log_seq += 1
            self._logs.append(
                {
                    "id": self._log_seq,
                    "ts": datetime.now().strftime("%H:%M:%S"),
                    "level": level,
                    "tag": tag,
                    "message": message,
                }
            )
            self._bump()

    def _runner_logger(self, raw_msg: str) -> None:
        msg = str(raw_msg).strip()
        if not msg:
            return
        if "[focus]" in msg:
            with self._lock:
                if self._last_focus_paused_logged:
                    return
                self._last_focus_paused_logged = True
            self._append_log("warning", "focus", "游戏窗口未置于前台，已安全待命（切回游戏窗口即自动继续）")
            return
        with self._lock:
            self._last_focus_paused_logged = False
        level = "info"
        tag = "runner"
        if "[FAILSAFE]" in msg:
            level = "danger"
            tag = "failsafe"
        elif "[viewport]" in msg:
            level = "warning"
            tag = "viewport"
        elif "[play" in msg:
            tag = "play"
        elif "[shop]" in msg:
            tag = "shop"
        elif "[unknown]" in msg:
            level = "warning"
            tag = "unknown"
        elif "[ocr]" in msg:
            level = "warning"
            tag = "ocr"
        elif "[nav]" in msg:
            tag = "nav"
            if "安全停机" in msg:
                level = "success"
            elif "未确认" in msg or "停止" in msg or "拒绝" in msg:
                level = "warning"
        elif "[verify]" in msg:
            tag = "verify"
            if "不一致" in msg or "未通过" in msg or "残留" in msg:
                level = "warning"
            elif "成功" in msg:
                level = "success"
        elif "[stamina]" in msg:
            tag = "stamina"
            if "打空目标达成" in msg or "已打空" in msg or "领满" in msg or "已完成" in msg:
                level = "success"
            elif (
                "不足" in msg
                or "弹窗" in msg
                or "无响应" in msg
                or "拒绝" in msg
                or "无法确认" in msg
                or "未识别" in msg
                or "不明" in msg
                or "停止" in msg
            ):
                level = "warning"
        elif "[progress]" in msg:
            tag = "progress"
            if "已通关" in msg or "已全部通关" in msg:
                level = "success"
            elif "未确认" in msg or "停止" in msg or "上限" in msg:
                level = "warning"
        self._append_log(level, tag, msg)

    def _on_telemetry(self, data: dict[str, Any]) -> None:
        with self._lock:
            self._telemetry.update(data)
            # Decorate informants & offers with icon availability
            for item in self._telemetry.get("informants") or []:
                cid = item.get("card_id")
                item["has_icon"] = bool(cid and (self.icons_dir / f"{cid}.png").is_file())
            for off in self._telemetry.get("shop_offers") or []:
                cid = off.get("card_id")
                off["has_icon"] = bool(cid and (self.icons_dir / f"{cid}.png").is_file())
            if self._runner_status in ("running", "standby"):
                if data.get("screen_state") in ("paused_unfocused", "paused_aspect"):
                    self._runner_status = "standby"
                elif data.get("screen_state") == "failsafe":
                    self._runner_status = "idle"
                else:
                    self._runner_status = "running"
            self._bump()

    # ------------------------------------------------------------------
    # Environment & Hotkeys
    # ------------------------------------------------------------------

    def refresh_environment(self) -> dict[str, Any]:
        env = {
            "is_admin": is_process_admin(),
            "game_window": detect_game_window(),
            "platform": sys.platform,
        }
        with self._lock:
            changed = (env["is_admin"] != self._is_admin) or (env["game_window"] != self._game_window)
            self._is_admin = env["is_admin"]
            self._game_window = env["game_window"]
            if changed:
                self._bump()
        return env

    def _env_monitor_loop(self) -> None:
        while not self._shutdown_event.wait(1.5):
            try:
                self.refresh_environment()
            except Exception:
                pass

    def _hotkey_loop(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        prev_f9 = False
        prev_f12 = False
        while not self._shutdown_event.wait(0.07):
            try:
                f9 = bool(user32.GetAsyncKeyState(VK_F9) & 0x8000)
                f12 = bool((user32.GetAsyncKeyState(VK_F12) | user32.GetAsyncKeyState(VK_PAUSE)) & 0x8000)
                if f9 and not prev_f9:
                    self.toggle_runner()
                if f12 and not prev_f12:
                    if self.is_runner_active():
                        self._append_log("danger", "hotkey", "检测到全局热键 F12 / Pause，立即安全急停")
                        self.stop_runner()
                prev_f9 = f9
                prev_f12 = f12
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Runner Lifecycle
    # ------------------------------------------------------------------

    def is_runner_active(self) -> bool:
        with self._lock:
            return self._runner_stop is not None

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        valid_opponents = set(self.rules.get("opponents", {}).keys())
        valid_diffs = set(self.rules.get("difficulties", {}).keys())
        with self._lock:
            if (self._runner_stop is None and self._active_rcfg is None
                    and patch.get("activity") in ("cards", "coffee")
                    and patch["activity"] != self._config["activity"]):
                if patch["activity"] == "coffee":
                    self._cards_dry_run = self._config["dry_run"]
                    self._config["dry_run"] = False
                else:
                    self._config["dry_run"] = self._cards_dry_run
                self._config["activity"] = patch["activity"]
                self._telemetry = self._empty_telemetry()
            if self._active_rcfg is not None:
                # Driver, opponent and planner are constructed once per session.
                patch = {k: v for k, v in patch.items() if k not in ("dry_run", "opponent_id", "mc_samples")}
            if "opponent_id" in patch and patch["opponent_id"] in valid_opponents:
                opp_id = str(patch["opponent_id"])
                self._config["opponent_id"] = opp_id
                avail = self.rules["opponents"][opp_id].get("available_difficulties", [])
                cur_norm = normalize_opponent_difficulty(opp_id, self._config["difficulty"])
                if avail and cur_norm not in avail:
                    self._config["difficulty"] = avail[0]
                elif cur_norm in avail:
                    self._config["difficulty"] = cur_norm
            if "difficulty" in patch and patch["difficulty"] in valid_diffs:
                opp_id = self._config["opponent_id"]
                diff = normalize_opponent_difficulty(opp_id, str(patch["difficulty"]))
                avail = self.rules["opponents"][opp_id].get("available_difficulties", [])
                if not avail or diff in avail:
                    self._config["difficulty"] = diff
            if "locale" in patch and patch["locale"] in ("auto", "zh_CN", "en_US"):
                self._config["locale"] = patch["locale"]
            for bkey in (
                "auto_shop",
                "auto_continue",
                "auto_progress",
                "enter_finale",
                "verify_card_selection",
                "dry_run",
                "save_unknown_cards",
                "auto_focus_game",
            ):
                if bkey in patch:
                    self._config[bkey] = bool(patch[bkey])
            if "click_delay_ms" in patch:
                try:
                    self._config["click_delay_ms"] = max(0, min(600, int(patch["click_delay_ms"])))
                except (TypeError, ValueError):
                    pass
            if "claim_rewards_mode" in patch and patch["claim_rewards_mode"] in ("off", "count", "drain"):
                self._config["claim_rewards_mode"] = str(patch["claim_rewards_mode"])
            if "claim_rewards_limit" in patch:
                try:
                    self._config["claim_rewards_limit"] = max(1, min(99, int(patch["claim_rewards_limit"])))
                except (TypeError, ValueError):
                    pass
            if "mc_samples" in patch:
                try:
                    self._config["mc_samples"] = max(20, min(200, int(patch["mc_samples"])))
                except (TypeError, ValueError):
                    pass
            if "post_play_timeout_s" in patch:
                try:
                    self._config["post_play_timeout_s"] = max(10.0, min(90.0, float(patch["post_play_timeout_s"])))
                except (TypeError, ValueError):
                    pass
            # Hot-propagate runtime-safe settings to an active runner immediately ("修改即时生效")
            if self._active_rcfg is not None:
                self._active_rcfg.locale = self._config["locale"]
                self._active_rcfg.auto_shop = self._config["auto_shop"]
                self._active_rcfg.auto_continue = self._config["auto_continue"]
                self._active_rcfg.auto_progress = self._config["auto_progress"]
                self._active_rcfg.enter_finale = self._config["enter_finale"]
                self._active_rcfg.click_delay_ms = self._config["click_delay_ms"]
                self._active_rcfg.verify_card_selection = self._config["verify_card_selection"]
                self._active_rcfg.claim_rewards_mode = self._config["claim_rewards_mode"]
                self._active_rcfg.claim_rewards_limit = self._config["claim_rewards_limit"]
                self._active_rcfg.post_play_timeout_s = self._config["post_play_timeout_s"]
                self._active_rcfg.save_unknown_cards = self._config["save_unknown_cards"]
                self._active_rcfg.auto_focus_game = self._config["auto_focus_game"]
                if (not self._config["auto_progress"]) and ("difficulty" in patch or "opponent_id" in patch):
                    self._active_rcfg.difficulty = self._config["difficulty"]
            self._bump()
            return dict(self._config)

    def start_runner(self, *, coffee_level: str = "", coffee_claim: bool = False,
                     coffee_rounds: int = 1) -> dict[str, Any]:
        session = None
        if coffee_level != "" or coffee_claim is not False or coffee_rounds != 1:
            level = next((item for item in LEVELS if item.id == coffee_level), None)
            if level is None or type(coffee_claim) is not bool or type(coffee_rounds) is not int:
                return {"ok": False, "error": "invalid_coffee_session"}
            try:
                session = CoffeeSession(level, coffee_claim, coffee_rounds)
            except ValueError:
                return {"ok": False, "error": "invalid_coffee_session"}
        with self._lock:
            if session and (self._config["activity"] != "coffee" or self._config["dry_run"]):
                return {"ok": False, "error": "coffee_live_required"}
            if self._runner_stop is not None:
                return {"ok": True, "status": self._runner_status}
            if self._shutdown_event.is_set():
                return {"ok": False, "error": "shutdown"}
            stop_ev = threading.Event()
            self._runner_stop = stop_ev
            self._runner_status = "standby"
            self._telemetry.pop("coffee_session", None)
            self._bump()
        try:
            return self._launch_runner(stop_ev, session=session)
        finally:
            with self._lock:
                if self._runner_stop is stop_ev and self._runner_thread is None:
                    self._runner_stop = None
                    self._active_rcfg = None
                    self._runner_status = "idle"
                    self._bump()

    def _launch_runner(self, stop_ev: threading.Event, *, session: CoffeeSession | None = None) -> dict[str, Any]:
        env = self.refresh_environment()
        gw = env["game_window"]
        if not gw["found"] and self._runner_factory is None:
            if gw.get("ambiguous"):
                msg = "无法确定目标《白银之城》游戏窗口，请将目标游戏切至前台后再开始"
            else:
                msg = "未检测到《白银之城》游戏窗口，请先启动游戏后再开始"
            self._append_log("warning", "system", msg)
            return {"ok": False, "error": "no_game_window", "message": msg}

        with self._lock:
            if stop_ev.is_set():
                return {"ok": False, "error": "cancelled"}
            # Snapshot and register under one lock so settings changed during
            # window detection are honored and subsequent updates reach rcfg.
            cfg_dict = self._config
            if session and (cfg_dict["activity"] != "coffee" or cfg_dict["dry_run"]):
                return {"ok": False, "error": "coffee_live_required"}
            rcfg = RunnerConfig(
                activity=cfg_dict["activity"],
                locale=cfg_dict["locale"],
                opponent_id=cfg_dict["opponent_id"],
                difficulty=cfg_dict["difficulty"],
                auto_shop=cfg_dict["auto_shop"],
                auto_continue=cfg_dict["auto_continue"],
                auto_progress=cfg_dict["auto_progress"],
                enter_finale=cfg_dict["enter_finale"],
                click_delay_ms=cfg_dict["click_delay_ms"],
                verify_card_selection=cfg_dict["verify_card_selection"],
                claim_rewards_mode=cfg_dict["claim_rewards_mode"],
                claim_rewards_limit=cfg_dict["claim_rewards_limit"],
                post_play_timeout_s=cfg_dict["post_play_timeout_s"],
                mc_samples=cfg_dict["mc_samples"],
                pending_dir=self.pending_dir,
                save_unknown_cards=cfg_dict["save_unknown_cards"],
                auto_focus_game=cfg_dict["auto_focus_game"],
                dry_run=cfg_dict["dry_run"],
            )
            self._active_rcfg = rcfg
            self._runner_error = ""
            self._runner_started_at = time.time()
            self._last_focus_paused_logged = False
            self._telemetry = self._empty_telemetry()
            if session:
                coffee_session = {"level": session.level.id, "claim": session.claim}
                if session.rounds > 1:
                    coffee_session["rounds"] = session.rounds
                self._telemetry["coffee_session"] = coffee_session
            eff_tier = resolve_effective_difficulty_tier(rcfg.opponent_id, rcfg.difficulty, self.rules)
            self._telemetry["total_rounds"] = int(
                self.rules["difficulties"].get(eff_tier, {}).get("regular_rounds", 8)
            )
            self._runner_status = "running" if gw.get("focused") else "standby"
            self._bump()

        hwnd = int(gw["hwnd"]) if gw.get("hwnd") else 0

        if session and self._minimize_window_fn:
            self._minimize_window_fn()
            if stop_ev.wait(0.3):
                return {"ok": False, "error": "cancelled"}

        if (gw.get("found") and hwnd > 0 and (session or not gw.get("focused"))
                and not rcfg.dry_run and rcfg.auto_focus_game):
            focus_fn = self._focus_window_fn or focus_game_window
            try:
                focused_ok = bool(focus_fn(hwnd))
            except Exception:
                focused_ok = False
            if session and not focused_ok:
                # Windows may still be switching from the minimized console.
                # Observe the original game window without requesting focus again.
                for _ in range(5):
                    if stop_ev.wait(0.1):
                        break
                    current = detect_game_window()
                    if current.get("hwnd") != hwnd:
                        break
                    if current.get("focused"):
                        focused_ok = True
                        break
            if stop_ev.is_set():
                return {"ok": False, "error": "cancelled"}
            if focused_ok:
                self._append_log("info", "focus", "已自动切回游戏窗口，准备开始执行")
                with self._lock:
                    if not stop_ev.is_set() and self._runner_status == "standby":
                        self._runner_status = "running"
                    if self._game_window.get("hwnd") == hwnd:
                        self._game_window = {**self._game_window, "focused": True}
                    self._bump()
                if stop_ev.wait(0.25):
                    return {"ok": False, "error": "cancelled"}
            else:
                self._append_log(
                    "warning",
                    "focus",
                    "未能自动置顶游戏窗口（可能被系统拦截），请手动切回游戏窗口",
                )

        if stop_ev.is_set():
            return {"ok": False, "error": "cancelled"}

        if not rcfg.dry_run and not env["is_admin"] and self._runner_factory is None:
            self._append_log(
                "warning",
                "uipi",
                "当前为普通权限：若游戏以管理员权限运行，模拟点击可能被系统拦截；可点击顶部「以管理员重启」",
            )

        mode_label = "辅助提示" if rcfg.dry_run else "自动实战"
        opponent_name = opponent_name_zh(self.rules, rcfg.opponent_id)
        avail_stages = self.rules.get("opponents", {}).get(rcfg.opponent_id, {}).get("available_difficulties") or ["I", "VIII"]
        stage_range = f"{avail_stages[0]}→{avail_stages[-1]}"
        diff_desc = f"自动顺序推关 ({stage_range})" if rcfg.auto_progress else f"难度={rcfg.difficulty}"
        if session:
            if session.rounds > 1:
                description = (f"咖啡工坊 · {session.level.zh} · 连续 {session.rounds} 局，"
                               f"每局领奖消耗 {session.level.cost} 空闲行程")
            else:
                reward = f"本局领奖一次，消耗 {session.level.cost} 空闲行程" if session.claim else "不领奖"
                description = f"咖啡工坊 · {session.level.zh} · {reward}"
        elif rcfg.activity == "coffee":
            description = "咖啡工坊 · 单局制作，营业完成后停止"
        elif rcfg.dry_run:
            description = f"{opponent_name}（可选难度 {stage_range}）· 显示出牌和商店建议，由你操作"
        else:
            description = f"{opponent_name} · {diff_desc}（切回游戏窗口即可自动执行）"
        self._append_log("success", "runner", f"已启动 [{mode_label}] · {description}")

        replay_cfg = ReplayConfig.from_env() if self._runner_factory is None else ReplayConfig(enabled=False)

        def _worker() -> None:
            try:
                if self._runner_factory is not None:
                    assistant = self._runner_factory(rcfg, hwnd, self._runner_logger, self._on_telemetry, stop_ev)
                else:
                    _enable_dpi_awareness()
                    source = LiveWindowFrameSource(hwnd, stop_event=stop_ev)
                    driver = Win32InputDriver(hwnd, dry_run=rcfg.dry_run, stop_event=stop_ev,
                                              viewport_at_capture=lambda: source.viewport)
                    if rcfg.activity == "coffee":
                        assistant = CoffeeAssistant(
                            source, driver, dry_run=rcfg.dry_run, stop_event=stop_ev,
                            session=session,
                            logger=self._runner_logger, on_telemetry=self._on_telemetry,
                        )
                    else:
                        replay_recorder = ReplayRecorder(replay_cfg) if replay_cfg.enabled else None
                        assistant = ScarletGambitAssistant(
                            rcfg,
                            source,
                            driver,
                            card_db=self.card_db,
                            rules=self.rules,
                            logger=self._runner_logger,
                            on_telemetry=self._on_telemetry,
                            stop_event=stop_ev,
                            anomaly_collector=self.anomaly_collector,
                            replay_recorder=replay_recorder,
                        )
                assistant.run()
            except Exception as exc:
                with self._lock:
                    self._runner_status = "error"
                    self._runner_error = str(exc)
                    self._bump()
                self._append_log("danger", "error", f"运行异常已安全停止: {exc}")
                return
            finally:
                with self._lock:
                    if self._runner_status != "error":
                        self._runner_status = "idle"
                    self._runner_thread = None
                    self._runner_stop = None
                    self._active_rcfg = None
                    self._bump()
            self._append_log("info", "runner", "挂机循环已停止")

        th = threading.Thread(target=_worker, name="sg-runner", daemon=True)
        with self._lock:
            if stop_ev.is_set():
                return {"ok": False, "error": "cancelled"}
            self._runner_thread = th
            try:
                th.start()
            except Exception:
                self._runner_thread = None
                raise
            status = self._runner_status
        return {"ok": True, "status": status}

    def stop_runner(self) -> dict[str, Any]:
        with self._lock:
            ev = self._runner_stop
            if ev is not None:
                ev.set()
            if self._runner_status in ("running", "standby"):
                self._runner_status = "stopping"
                self._bump()
            status = self._runner_status
        self._append_log("info", "runner", "正在安全停止挂机助手…")
        return {"ok": True, "status": status}

    def toggle_runner(self) -> dict[str, Any]:
        if self.is_runner_active():
            return self.stop_runner()
        return self.start_runner()

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()
            self._bump()

    # ------------------------------------------------------------------
    # Card Catalog & Rules Metadata
    # ------------------------------------------------------------------

    def get_meta(self) -> dict[str, Any]:
        opponents = []
        for opp_id, raw in self.rules.get("opponents", {}).items():
            opponents.append(
                {
                    "id": opp_id,
                    "index": raw.get("index", 0),
                    "name": raw.get("name", {"en": opp_id, "zh": opp_id}),
                    "ability": raw.get("ability", ""),
                    "starting_clues_bonus": raw.get("starting_clues_bonus", 0),
                    "hand_size": raw.get("hand_size", 8),
                    "informant_slots": raw.get("informant_slots", 5),
                    "plays_per_round": raw.get("plays_per_round", 4),
                    "discards_per_round": raw.get("discards_per_round", 4),
                    "available_difficulties": raw.get("available_difficulties", ["I", "II", "III", "IV"]),
                    "difficulty_tier_map": raw.get("difficulty_tier_map", {}),
                }
            )
        opponents.sort(key=lambda o: o["index"])

        difficulties = []
        for diff_id, raw in self.rules.get("difficulties", {}).items():
            difficulties.append(
                {
                    "id": diff_id,
                    "lounge": raw.get("lounge", {}),
                    "regular_rounds": raw.get("regular_rounds", 8),
                    "thresholds": raw.get("thresholds", []),
                    "fated_chance": raw.get("fated_chance", 0.0),
                    "thresholds_verified": raw.get("thresholds_verified", True),
                }
            )

        return {
            "opponents": opponents,
            "coffee": {"levels": [asdict(level) for level in LEVELS]},
            "difficulties": difficulties,
            "hand_types": self.rules.get("hand_types", {}),
            "editions": self.rules.get("editions", {}),
            "economy": self.rules.get("economy", {}),
        }

    def get_cards(self) -> dict[str, Any]:
        with self._lock:
            cards = list(self.card_db.cards)
        out = []
        cat_counts = {"informant": 0, "lager": 0, "seal": 0}
        icon_count = 0
        bilingual_count = 0
        for c in cards:
            has_icon = (self.icons_dir / f"{c.id}.png").is_file()
            if has_icon:
                icon_count += 1
            if c.name.get("zh") and c.name.get("en"):
                bilingual_count += 1
            if c.category in cat_counts:
                cat_counts[c.category] += 1
            out.append(
                {
                    "id": c.id,
                    "category": c.category,
                    "rarity": c.rarity,
                    "base_price": c.base_price,
                    "name": c.name,
                    "effect_text": c.effect_text,
                    "ocr_aliases": c.ocr_aliases,
                    "upgrade_hand_type": c.upgrade_hand_type,
                    "effects": c.effects,
                    "confirmed": c.confirmed,
                    "notes": c.notes,
                    "has_icon": has_icon,
                    "icon_url": f"/api/card-icon/{c.id}.png" if has_icon else None,
                }
            )
        return {
            "total": len(out),
            "counts": cat_counts,
            "with_icons": icon_count,
            "bilingual_complete": bilingual_count,
            "cards": out,
        }

    # ------------------------------------------------------------------
    # Pending Cards Queue & Ingest
    # ------------------------------------------------------------------

    def _queue_path(self) -> Path:
        return self.pending_dir / "queue.jsonl"

    def _read_queue_records(self) -> list[dict[str, Any]]:
        return read_queue(self._queue_path())

    def get_pending_cards(self) -> dict[str, Any]:
        records = self._read_queue_records()
        pending = []
        ingested_count = 0
        for r in records:
            st = r.get("status", r.get("状态", "pending"))
            if st in ("ingested", "已入库"):
                ingested_count += 1
                continue
            if st not in ("pending", "待识别"):
                continue
            name = r.get("name_guess") or r.get("名称猜测") or ""
            category = r.get("category_hint") or r.get("候选类别") or "unknown"
            if self.card_db.is_known_shop_capture(name, category):
                continue
            rel = str(r.get("card_image_rel") or "").replace("\\", "/")
            has_img = False
            img_url = None
            if rel:
                candidate = (self.pending_dir / rel).resolve()
                try:
                    candidate.relative_to(self.pending_dir.resolve())
                    if candidate.is_file():
                        has_img = True
                        img_url = f"/api/pending-crop/{rel}"
                except ValueError:
                    pass
            pending.append(
                {
                    "queue_id": r.get("id", ""),
                    "name_guess": name,
                    "category_hint": category,
                    "price": r.get("price", r.get("价格")),
                    "effect_ocr": r.get("effect_ocr") or r.get("OCR原文") or "",
                    "round": r.get("round"),
                    "slot": r.get("slot_index", r.get("slot")),
                    "locale": r.get("locale", "zh_CN"),
                    "seen_at": r.get("timestamp") or r.get("seen_at", ""),
                    "has_image": has_img,
                    "image_url": img_url,
                }
            )
        return {
            "pending_count": len(pending),
            "ingested_count": ingested_count,
            "items": pending,
        }

    def _load_cards(self) -> CardDatabase:
        return self._portable_cards.load() if self._portable_cards is not None else CardDatabase.load(self.cards_path)

    def ingest_pending_card(self, payload: dict[str, Any]) -> dict[str, Any]:
        cid = str(payload.get("id") or "").strip()
        if not cid:
            return {"ok": False, "error": "card_id 不能为空"}
        raw_category = str(payload.get("category") or "").strip()
        category = raw_category or "informant"
        if category not in ("informant", "lager", "seal"):
            return {"ok": False, "error": "无效的卡牌分类"}
        raw_rarity = str(payload.get("rarity") or "").strip()
        rarity = raw_rarity or ("none" if category != "informant" else "common")
        raw_price = payload.get("base_price")
        base_price = None
        if raw_price not in (None, ""):
            try:
                base_price = int(raw_price)
            except (TypeError, ValueError):
                return {"ok": False, "error": "基础价格必须是整数"}

        name_zh = str(payload.get("name_zh") or "").strip()
        name_en = str(payload.get("name_en") or "").strip()
        if not name_zh and not name_en:
            return {"ok": False, "error": "请至少填写中文名或英文名"}

        effect_zh = str(payload.get("effect_zh") or "").strip()
        effect_en = str(payload.get("effect_en") or "").strip()
        aliases_zh = [a.strip() for a in str(payload.get("aliases_zh") or "").split(",") if a.strip()]
        aliases_en = [a.strip() for a in str(payload.get("aliases_en") or "").split(",") if a.strip()]
        queue_id = str(payload.get("queue_id") or "").strip()

        with self._lock:
            db = self._load_cards()
            existing = db.get(cid)
            if existing is not None:
                merged_aliases_zh = list(dict.fromkeys([*(existing.ocr_aliases.get("zh") or []), *aliases_zh]))
                merged_aliases_en = list(dict.fromkeys([*(existing.ocr_aliases.get("en") or []), *aliases_en]))
                card = CardDef(
                    id=cid,
                    category=category if raw_category else existing.category,
                    rarity=rarity if raw_rarity else existing.rarity,
                    base_price=base_price if base_price is not None else existing.base_price,
                    name={
                        "en": name_en or existing.name.get("en", ""),
                        "zh": name_zh or existing.name.get("zh", ""),
                    },
                    ocr_aliases={"zh": merged_aliases_zh, "en": merged_aliases_en},
                    effect_text={
                        "en": effect_en or existing.effect_text.get("en", ""),
                        "zh": effect_zh or existing.effect_text.get("zh", ""),
                    },
                    upgrade_hand_type=payload.get("upgrade_hand_type") or existing.upgrade_hand_type,
                    effects=list(existing.effects),
                    confirmed={
                        "en": bool(name_en) or bool(existing.confirmed.get("en")),
                        "zh": bool(name_zh) or bool(existing.confirmed.get("zh")),
                    },
                    notes=existing.notes or (f"Ingested via GUI from {queue_id}" if queue_id else "Updated via GUI"),
                )
            else:
                card = CardDef(
                    id=cid,
                    category=category,
                    rarity=rarity,
                    base_price=base_price,
                    name={"en": name_en, "zh": name_zh},
                    ocr_aliases={"zh": aliases_zh, "en": aliases_en},
                    effect_text={"en": effect_en, "zh": effect_zh},
                    upgrade_hand_type=payload.get("upgrade_hand_type") or None,
                    effects=[],
                    confirmed={"en": bool(name_en), "zh": bool(name_zh)},
                    notes=f"Ingested via GUI from {queue_id}" if queue_id else "Added via GUI",
                )
            action = db.upsert(card)
            try:
                if self._portable_cards is not None:
                    self._portable_cards.save_card(card)
                    db = self._load_cards()
                else:
                    db.save(self.cards_path)
            except CardStorageReadError as exc:
                return {"ok": False, "error": "card_storage_read_failed", "message": str(exc)}
            except OSError as exc:
                return {
                    "ok": False,
                    "error": "card_storage_write_failed",
                    "message": f"保存卡库失败（请检查目录写入权限）: {exc}",
                }
            self.card_db = db
            self._bump()
            if queue_id:
                try:
                    update_queue_status(self._queue_path(), {queue_id}, "ingested")
                except OSError as exc:
                    return {
                        "ok": False,
                        "error": "queue_write_failed",
                        "message": f"卡牌 {cid} 已写入卡库，审核状态保存失败，请重试（{exc}）",
                    }

        self._append_log("success", "ingest", f"卡牌 {cid} ({name_zh or name_en}) 已{action}到双语卡库")
        return {"ok": True, "action": action, "id": cid}

    def dismiss_pending_card(self, queue_id: str) -> dict[str, Any]:
        qid = str(queue_id or "").strip()
        if not qid:
            return {"ok": False, "error": "缺少 queue_id"}
        with self._lock:
            try:
                found = update_queue_status(self._queue_path(), {qid}, "dismissed")
            except OSError as exc:
                return {"ok": False, "error": "queue_write_failed", "message": f"无法更新审核队列（{exc}）"}
            if found:
                self._bump()
        return {"ok": found}

    # ------------------------------------------------------------------
    # Headless Strategy Sandbox Simulator
    # ------------------------------------------------------------------

    def get_simulation_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._sim_state)

    def start_simulation(
        self,
        *,
        opponent_id: str = "red_rose",
        difficulty: str = "VI",
        games: int = 12,
        seed: int = 1000,
        mc_samples: int = 50,
    ) -> dict[str, Any]:
        if opponent_id not in self.rules.get("opponents", {}):
            return {"ok": False, "error": f"Unknown opponent: {opponent_id}"}
        if difficulty not in self.rules.get("difficulties", {}):
            return {"ok": False, "error": f"Unknown difficulty: {difficulty}"}
        games = max(1, min(60, int(games)))
        mc_samples = max(15, min(150, int(mc_samples)))
        seed = int(seed)

        with self._lock:
            if self._sim_thread is not None and self._sim_thread.is_alive():
                return {"ok": False, "error": "模拟压测已在运行中"}
            cancel_ev = threading.Event()
            self._sim_cancel = cancel_ev
            self._sim_state = {
                "status": "running",
                "opponent_id": opponent_id,
                "difficulty": difficulty,
                "games_total": games,
                "games_done": 0,
                "wins": 0,
                "win_rate": 0.0,
                "avg_rounds_cleared": 0.0,
                "avg_highest_hand": 0.0,
                "avg_final_clues": 0.0,
                "max_highest_hand": 0,
                "elapsed_s": 0.0,
                "top_informants": [],
                "runs": [],
                "error": "",
            }
            self._bump()

        def _sim_worker() -> None:
            t0 = time.perf_counter()
            try:
                sim = HeadlessSimulator(card_db=self.card_db, rules=self.rules, mc_samples=mc_samples)
                runs_data: list[dict[str, Any]] = []
                inf_counter: collections.Counter[str] = collections.Counter()
                wins = 0
                sum_rounds = 0
                sum_peak = 0
                sum_clues = 0
                max_peak = 0

                for i in range(games):
                    if cancel_ev.is_set() or self._shutdown_event.is_set():
                        with self._lock:
                            self._sim_state["status"] = "cancelled"
                            self._sim_state["elapsed_s"] = round(time.perf_counter() - t0, 2)
                            self._bump()
                        return
                    res = sim.simulate_run(difficulty=difficulty, opponent_id=opponent_id, seed=seed + i)
                    if res.won:
                        wins += 1
                    sum_rounds += res.rounds_cleared
                    sum_peak += res.highest_hand_score
                    sum_clues += res.final_clues
                    max_peak = max(max_peak, res.highest_hand_score)
                    for cid in res.final_informants:
                        inf_counter[cid] += 1

                    done = i + 1
                    runs_data.append(
                        {
                            "index": done,
                            "seed": seed + i,
                            "won": res.won,
                            "rounds_cleared": res.rounds_cleared,
                            "total_rounds": res.total_rounds,
                            "highest_hand_score": res.highest_hand_score,
                            "final_clues": res.final_clues,
                            "informants": [
                                {
                                    "id": cid,
                                    "name_zh": self.card_db.get(cid).display_name("zh") if self.card_db.get(cid) else cid,
                                    "name_en": self.card_db.get(cid).display_name("en") if self.card_db.get(cid) else cid,
                                }
                                for cid in res.final_informants
                            ],
                        }
                    )

                    top_inf = [
                        {
                            "id": cid,
                            "count": cnt,
                            "rate": round(cnt / done, 3),
                            "name_zh": self.card_db.get(cid).display_name("zh") if self.card_db.get(cid) else cid,
                            "name_en": self.card_db.get(cid).display_name("en") if self.card_db.get(cid) else cid,
                            "has_icon": (self.icons_dir / f"{cid}.png").is_file(),
                        }
                        for cid, cnt in inf_counter.most_common(6)
                    ]

                    with self._lock:
                        self._sim_state.update(
                            {
                                "games_done": done,
                                "wins": wins,
                                "win_rate": round(wins / done, 4),
                                "avg_rounds_cleared": round(sum_rounds / done, 2),
                                "avg_highest_hand": round(sum_peak / done, 1),
                                "avg_final_clues": round(sum_clues / done, 1),
                                "max_highest_hand": max_peak,
                                "elapsed_s": round(time.perf_counter() - t0, 2),
                                "top_informants": top_inf,
                                "runs": list(runs_data),
                            }
                        )
                        self._bump()

                with self._lock:
                    self._sim_state["status"] = "done"
                    self._sim_state["elapsed_s"] = round(time.perf_counter() - t0, 2)
                    self._bump()
            except Exception as exc:
                with self._lock:
                    self._sim_state["status"] = "error"
                    self._sim_state["error"] = str(exc)
                    self._bump()

        th = threading.Thread(target=_sim_worker, name="sg-simulator", daemon=True)
        with self._lock:
            self._sim_thread = th
        th.start()
        return {"ok": True}

    def cancel_simulation(self) -> dict[str, Any]:
        with self._lock:
            if self._sim_cancel is not None:
                self._sim_cancel.set()
        return {"ok": True}

    # ------------------------------------------------------------------
    # App Settings, Welcome Modal, External Links, Updater & Feedback
    # ------------------------------------------------------------------

    def get_app_meta(self) -> dict[str, Any]:
        return {
            "version": __version__,
            "is_frozen": is_frozen(),
            "repo_url": ALLOWED_GITHUB_URL_PREFIX,
            "releases_url": RELEASES_PAGE_URL,
            "settings": self.settings_store.get_all(),
            "update": self.updater.get_status(),
            "feedback_count": self.anomaly_collector.count(),
        }

    def dismiss_welcome(self) -> dict[str, Any]:
        try:
            settings = self.settings_store.update({"welcome_star_shown": True})
        except OSError as exc:
            return {"ok": False, "error": "settings_write_failed", "message": str(exc)}
        self._bump_safe()
        return {"ok": True, "settings": settings}

    def open_external_url(self, url: str) -> dict[str, Any]:
        cleaned = str(url or "").strip()
        if not is_allowed_external_url(cleaned):
            return {
                "ok": False,
                "error": "url_not_allowed",
                "message": "仅允许打开官方 GitHub 仓库、版本发布页或问题反馈链接。",
            }
        try:
            self._open_url_fn(cleaned)
            return {"ok": True, "url": cleaned}
        except Exception as exc:
            return {"ok": False, "error": "open_failed", "message": str(exc)}

    def check_for_update(self) -> dict[str, Any]:
        res = self.updater.check_for_update()
        self._bump_safe()
        return {"ok": res.get("status") != "error", "update": res}

    def start_update_download(self, mirror_prefix: str | None = None) -> dict[str, Any]:
        eff_mirror = (
            str(mirror_prefix)
            if mirror_prefix is not None
            else str(self.settings_store.get("update_mirror_prefix", "") or "")
        )
        res = self.updater.start_download(mirror_prefix=eff_mirror)
        self._bump_safe()
        return res

    def cancel_update_download(self) -> dict[str, Any]:
        res = self.updater.cancel_download()
        self._bump_safe()
        return res

    def install_downloaded_update(self, on_request_exit: Callable[[], None] | None = None) -> dict[str, Any]:
        res = self.updater.apply_downloaded_update(
            is_runner_active=self.is_runner_active(),
            on_request_exit=on_request_exit,
        )
        self._bump_safe()
        return res

    def update_updater_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        filtered: dict[str, Any] = {}
        if "auto_check_updates" in patch:
            filtered["auto_check_updates"] = bool(patch["auto_check_updates"])
        if "update_mirror_prefix" in patch:
            filtered["update_mirror_prefix"] = patch["update_mirror_prefix"]
        try:
            settings = self.settings_store.update(filtered)
        except ValueError as exc:
            return {"ok": False, "error": "invalid_settings", "message": str(exc)}
        except OSError as exc:
            return {"ok": False, "error": "settings_write_failed", "message": str(exc)}
        self._bump_safe()
        return {"ok": True, "settings": settings}

    def get_feedback_list(self) -> dict[str, Any]:
        items = self.anomaly_collector.list_items()
        return {
            "ok": True,
            "enabled": self.anomaly_collector.enabled,
            "count": len(items),
            "max_items": self.anomaly_collector.max_items,
            "queue_dir": str(self.anomaly_collector.queue_dir),
            "items": items,
        }

    def get_feedback_image(self, item_id: str) -> bytes | None:
        return self.anomaly_collector.get_image_bytes(item_id)

    def toggle_feedback_collect(self, enabled: bool) -> dict[str, Any]:
        want = bool(enabled)
        try:
            settings = self.settings_store.update({"feedback_collect_enabled": want})
        except OSError as exc:
            return {"ok": False, "error": "settings_write_failed", "message": str(exc)}
        self.anomaly_collector.set_enabled(want)
        self._bump_safe()
        self._append_log(
            "info",
            "system",
            "已开启异常卡牌与识别自检收集（所有截图均已自动去 UID 且仅保存在本地）"
            if want
            else "已关闭异常卡牌收集",
        )
        return {"ok": True, "enabled": want, "settings": settings}

    def delete_feedback_item(self, item_id: str) -> dict[str, Any]:
        deleted = self.anomaly_collector.delete_item(str(item_id or ""))
        self._bump_safe()
        return {"ok": deleted, "count": self.anomaly_collector.count()}

    def clear_feedback_items(self) -> dict[str, Any]:
        cleared = self.anomaly_collector.clear_all()
        self._bump_safe()
        return {"ok": True, "cleared": cleared, "count": 0}

    def open_feedback_folder(self) -> dict[str, Any]:
        ok, msg = self.anomaly_collector.open_queue_folder()
        return {"ok": ok, "path": msg}

    def build_feedback_issue_url(
        self,
        *,
        item_ids: list[str] | None = None,
        locale: str | None = None,
        open_browser: bool = False,
    ) -> dict[str, Any]:
        eff_locale = str(locale or self._telemetry.get("locale") or "zh_CN")
        with self._lock:
            window_size = (self._game_window.get("width"), self._game_window.get("height"))
        draft = self.anomaly_collector.build_github_issue_draft(
            item_ids=item_ids,
            app_version=__version__,
            locale=eff_locale,
            window_size=window_size if all(window_size) else None,
        )
        url = draft.url
        opened = False
        if open_browser and is_allowed_external_url(url):
            try:
                self._open_url_fn(url)
                opened = True
            except Exception:
                opened = False
        return {
            "ok": True,
            "url": url,
            "count": draft.count,
            "omitted": draft.omitted,
            "full_body": draft.full_body if draft.omitted else "",
            "opened": opened,
            "queue_dir": str(self.anomaly_collector.queue_dir),
        }

    # ------------------------------------------------------------------
    # Full Live Snapshot & Clean Shutdown
    # ------------------------------------------------------------------

    def get_state_snapshot(self) -> dict[str, Any]:
        pending = self.get_pending_cards()
        app_meta = self.get_app_meta()
        with self._lock:
            window = dict(self._game_window)
            size = (window.get("width") or 0, window.get("height") or 0)
            if not window.get("found") or not all(size):
                aspect = "unavailable"
            elif is_16_9(*size):
                aspect = "native"
            elif self._telemetry.get("blocked_size") == size:
                aspect = "blocked"
            elif self._runner_status in ("standby", "running") and self._telemetry.get("verified_size") == size:
                aspect = "verified"
            else:
                aspect = "check"
            window["aspect"] = aspect
            return {
                "revision": self._revision,
                "env": {
                    "is_admin": self._is_admin,
                    "game_window": window,
                    "platform": sys.platform,
                },
                "runner": {
                    "status": self._runner_status,
                    "error": self._runner_error,
                    "started_at": self._runner_started_at,
                },
                "config": dict(self._config),
                "telemetry": dict(self._telemetry),
                "logs": list(self._logs),
                "counts": {
                    "cards_total": len(self.card_db.cards),
                    "pending_total": pending["pending_count"],
                    "feedback_total": app_meta["feedback_count"],
                },
                "simulation": dict(self._sim_state),
                "app": app_meta,
            }

    def shutdown(self) -> None:
        self._shutdown_event.set()
        self.stop_runner()
        self.cancel_simulation()
        self.updater.cancel_download()
        with self._cond:
            self._cond.notify_all()
