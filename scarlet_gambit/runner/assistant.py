"""Modular, bilingual, headless-testable Scarlet Gambit automation assistant."""

from __future__ import annotations

import argparse
import ctypes
import random
import re
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Protocol

import cv2
import numpy as np

from scarlet_gambit import DISPLAY_NAME_EN
from scarlet_gambit.data_loader import (
    CardDatabase,
    LocalePack,
    UnknownQueueDeduper,
    load_all_locales,
    load_rules,
    normalize_text,
    opponent_name_zh,
)
from scarlet_gambit.engine.deck_tracker import DeckTracker
from scarlet_gambit.engine.growth import candidate_for_offer, growth_rule
from scarlet_gambit.engine.models import (
    OpponentConfig,
    OwnedInformant,
    PlayingCard,
    RoundState,
    ShopOffer,
    ShopState,
    automated_offers,
)
from scarlet_gambit.engine.play_planner import PlayPlanner
from scarlet_gambit.engine.scoring import ScoringEngine, default_hand_levels
from scarlet_gambit.engine.shop_planner import ShopPlanner
from scarlet_gambit.paths import app_root
from scarlet_gambit.vision.cards_vision import HandVisionReader, normalize_to_logical_1080p
from scarlet_gambit.vision.coordinates import (
    BTN_CHALLENGE,
    BTN_CONTINUE,
    BTN_DISCARD,
    BTN_FAILURE_RETRY_3BTN,
    BTN_FINALE_CONTINUE,
    BTN_FINALE_TALLY,
    BTN_FIRST_CLEAR_EXIT,
    BTN_INFORMANT_SELL_OFFSET,
    BTN_MODAL_CANCEL,
    BTN_OPPONENT_PAGE_NEXT,
    BTN_OPPONENT_PAGE_PREV,
    BTN_PLAY,
    BTN_RESET_HAND,
    BTN_REWARD_MINUS,
    BTN_SHOP_NEXT_ROUND,
    BTN_SHOP_REROLL,
    BTN_SKIP_REWARD,
    BTN_START_STAGE,
    NEUTRAL_CURSOR_POS,
    OPPONENT_CARD_CENTERS,
    SHOP_BUY_CLICK_REL,
    SHOP_PORTRAIT_REL,
    SHOP_SLOT_BOXES,
    WAX_SEAL_USE_DY,
    ViewportTransform,
    get_difficulty_row_center,
    get_wax_seal_slot_center,
    normalize_opponent_difficulty,
    resolve_effective_difficulty_tier,
)
from scarlet_gambit.vision.generic_card_parser import normalize_rule, rule_metadata
from scarlet_gambit.vision.ocr_worker import OcrResult, PersistentWinRTOcr
from scarlet_gambit.vision.rapid_ocr import HybridOcrEngine
from scarlet_gambit.vision.shop_vision import (
    SOLD_OUT_MARKERS,
    CardIconBank,
    HudDigitBank,
    clue_delta_visible,
    compute_color_phash,
    has_shop_layout,
    informant_centers,
    locate_informant_after_drag,
    parse_shop_offers,
    read_clue_balance_visual,
    read_victory_clue_gain_visual,
)
from scarlet_gambit.vision.stage_vision import (
    english_difficulty_strokes_match,
    format_stage_progress_bar,
    inspect_level_select_stages,
    plain_round_panel,
    pick_next_uncleared_stage,
)
from .hand_control import SELECTION_FAILURES, WAIT_REASONS, PendingHandAction, hand_signature
from .input_driver import (
    FailsafeTriggered, FocusLost, InputSink, UnsupportedViewport, Win32InputDriver,
    capture_game_area, detect_game_window, game_viewport,
)
from .replay_recorder import (
    RecordingInputSink,
    ReplayConfig,
    ReplayRecorder,
    resolve_cli_replay_config,
)
from .state_machine import (
    SessionClueLedger,
    classify_screen_state,
    compute_shop_snapshot,
    detect_locale_from_ocr,
    detect_lounge_tier_from_ocr,
    detect_opponent_from_ocr,
    find_button_center,
    has_clear_heading,
    is_stage_locked,
    parse_free_time,
    parse_hud_snapshot,
    parse_opponent_clear_progress,
    parse_reward_claim_info,
    parse_victory_clue_gain,
)
from .level_sync import HandLevelRecovery, LevelProbe
from .state_sync import (
    refresh_growth_totals,
    InformantSyncTracker,
    apply_visual_fated_badges,
    inspect_owned_informants_in_shop,
)

REPO_ROOT = app_root()
SHOP_MAX_SETTLE_WAITS = 2


@dataclass
class FrameObservation:
    frame_rgb: np.ndarray | None
    ocr_lines: list[dict[str, Any]]
    viewport: ViewportTransform | None = None


class FrameSource(Protocol):
    def capture(self, lang: str) -> FrameObservation: ...
    def close(self) -> None: ...


@dataclass
class RunnerConfig:
    locale: str = "auto"  # "auto" | "zh_CN" | "en_US"
    opponent_id: str = "red_rose"
    difficulty: str = "II"
    auto_shop: bool = True
    auto_continue: bool = False
    auto_progress: bool = False  # Scan Level Select green checkmarks/locks & auto-clear I -> VIII sequentially
    max_stage_retries: int = 3
    enter_finale: bool = False  # False = click Tally (结算) at 12/12; True = enter Scarlet Finale
    click_delay_ms: int = 120  # Delay between card clicks and before confirm (0..600 ms)
    verify_card_selection: bool = True  # Visually verify raised cards and repair missed/extra clicks
    max_selection_retries: int = 3  # Max visual repair attempts before resetting selection
    claim_rewards_mode: str = "off"  # "off" (default, never spend Free Time) | "count" | "drain"
    claim_rewards_limit: int = 1  # Number of settlement reward claims when claim_rewards_mode == "count"
    post_play_timeout_s: float = 45.0  # Accommodates 20s+ late-round Informant chains
    poll_interval_s: float = 0.45
    mc_samples: int = 80
    mc_seed: int | None = None
    max_steps: int = 0  # 0 = unlimited
    pending_dir: Path = field(default_factory=lambda: REPO_ROOT / "pending_cards")
    save_unknown_cards: bool = True
    auto_focus_game: bool = True
    dry_run: bool = False
    activity: str = "cards"


class ScarletGambitAssistant:
    """Orchestrates Vision -> StateMachine -> Engine -> Safe Input with full testability."""

    def __init__(
        self,
        config: RunnerConfig,
        frame_source: FrameSource,
        input_sink: InputSink,
        *,
        card_db: CardDatabase | None = None,
        rules: dict[str, Any] | None = None,
        locales: dict[str, LocalePack] | None = None,
        hand_reader: HandVisionReader | None = None,
        icon_bank: CardIconBank | None = None,
        logger: Callable[[str], None] | None = None,
        on_telemetry: Callable[[dict[str, Any]], None] | None = None,
        stop_event: threading.Event | None = None,
        anomaly_collector: Any | None = None,
        replay_recorder: Any | None = None,
    ):
        self.cfg = config
        self.frame_source = frame_source
        self.replay_recorder = replay_recorder
        self._recording_sink: RecordingInputSink | None = None
        if isinstance(input_sink, RecordingInputSink):
            self._recording_sink = input_sink
            self.input_sink = input_sink
        elif replay_recorder is not None and bool(getattr(replay_recorder, "enabled", False)):
            self._recording_sink = RecordingInputSink(input_sink)
            self.input_sink = self._recording_sink
        else:
            self.input_sink = input_sink
        self.card_db = card_db or CardDatabase.load()
        self.rules = rules or load_rules()
        self.locales = locales or load_all_locales()
        self.locale_list = list(self.locales.values())
        self.hand_reader = hand_reader or HandVisionReader()
        self.icon_bank = icon_bank if icon_bank is not None else CardIconBank.load()
        self.digit_bank = HudDigitBank.load()
        self.log = logger or (lambda msg: print(msg, flush=True))
        self.on_telemetry = on_telemetry
        self.stop_event = stop_event
        self.anomaly_collector = anomaly_collector
        self._last_telemetry: dict[str, Any] = {}

        self.scoring = ScoringEngine(self.card_db, self.rules)
        self.play_planner = PlayPlanner(self.scoring, mc_samples=config.mc_samples)
        self.shop_planner = ShopPlanner(self.scoring, self.card_db, self.rules)

        self._configured_opponent_id: str = config.opponent_id
        self._configured_difficulty: str = config.difficulty
        self._configured_tier: str = resolve_effective_difficulty_tier(
            config.opponent_id, config.difficulty, self.rules
        )
        self.opponent = OpponentConfig.from_rules(self.rules, config.opponent_id)
        self.tracker = DeckTracker.for_opponent(self.opponent)
        self.hand_levels = default_hand_levels()
        self._level_recovery: HandLevelRecovery | None = None
        self.informants: list[OwnedInformant] = []
        self.clue_ledger = SessionClueLedger(
            initial_clues=int(self.rules["economy"]["base_starting_clues"]) + self.opponent.starting_clues_bonus
        )
        self.deduper = UnknownQueueDeduper(config.pending_dir / "queue.jsonl")

        self.active_locale_key: str = "zh_CN" if config.locale == "auto" else config.locale
        self.current_round: int = 1
        self.total_rounds: int = int(
            self.rules["difficulties"].get(self._effective_difficulty_tier(), {}).get("regular_rounds", 8)
        )
        self._round_target_cache: int | None = None
        self._round_score_max: int = 0
        self._round_plays_left: int = self._default_round_plays()
        self._no_plays_since: float | None = None
        self._round_plays_used: int = 0
        self._round_discards_left: int = self._default_round_discards()
        self.reroll_cost: int = int(self.rules["economy"]["reroll_base_cost"])
        self.rerolls_used: int = 0
        self.lagers_used: int = 0
        self.seals_used: int = 0
        self.consecutive_high_card: int = 0
        self._hud_informants_max: int | None = None
        self._round_end_mutated_round: int = 0
        self._in_shop: bool = False
        self._last_shop_snapshot: str = ""
        self._shop_no_change_retries: int = 0
        self._shop_clues_unreadable_ticks: int = 0
        self._shop_settle_sig: Any = None
        self._shop_settle_waits: int = 0
        self._shop_confirmed_unsettled_sig: Any = None
        self._shop_saw_settled_offers: bool = False
        self._shop_visit_actions: int = 0
        self._shop_sell_attempts: int = 0
        self._last_sell_idx: int | None = None
        self._last_sell_owned_before: int | None = None
        self._last_sell_clues_before: int | None = None
        self._prev_shop_offers: dict[int, ShopOffer] = {}
        self._prev_shop_clues: int | None = None
        self._prev_shop_owned: int | None = None
        self._recorded_shop_buys: set[int] = set()
        self._pending_buy_offer: ShopOffer | None = None
        self._pending_buy_clues_before: int | None = None
        self._pending_buy_owned_before: int | None = None
        self._pending_buy_seals_before: int | None = None
        self._pending_buy_waits: int = 0
        self._pending_data_leak_use: bool = False
        self._pending_data_leak_slot_idx: int = 0
        self._pending_data_leak_seals_total: int = 1
        self._pending_data_leak_clues_before: int | None = None
        self._pending_data_leak_expected_post_buy: int | None = None
        self._pending_data_leak_ticks: int = 0
        self._pending_data_leak_popup_misses: int = 0
        self._pending_data_leak_use_clicked: bool = False
        self._pending_data_leak_saw_seal_present: bool = False
        self._pending_reroll: bool = False
        self._pending_reroll_clues_before: int | None = None
        self._shop_reorder_failures: int = 0
        self._shop_reorder_disabled: bool = False
        self._last_play_ts: float = 0.0
        self._last_play_lethal: bool = False
        self._last_score_change_ts: float = 0.0
        self._last_dry_shop_log_key: str = ""
        self._last_dry_play_log_key: str = ""
        self._in_active_run: bool = False
        self._session_run_entered: bool = False
        self._post_play_navigation: str | None = None
        self._visual_round_panel: str | None = None
        self._in_defeat_settlement: bool = False
        self._saw_clear_victory: bool = False
        self._confirmed_clear_summary: bool = False
        self._stage_failures: int = 0
        self._last_selected_stage: str = ""
        self._selected_stage_clicks: int = 0
        self._stage_progress: list[dict[str, str]] = []
        self._pending_action: PendingHandAction | None = None
        self._confirmed_action: PendingHandAction | None = None
        self._hand_wait_since: float | None = None
        self._selection_failures = 0
        self._stable_small_hand_sig: tuple[int, int, int] | None = None
        self._stable_small_hand_ticks: int = 0
        self._opponent_switch_attempts: int = 0
        # None when attaching directly to an existing stage, False while navigating the menu.
        self._menu_opponent_confirmed: bool | None = None
        self._free_time_remaining: int | None = None
        self._rewards_claimed_runs: int = 0
        self._stamina_exhausted: bool = False
        self._claimed_this_settlement: bool = False
        self._reward_adjust_clicks: int = 0
        self._claim_confirm_ticks: int = 0
        self._retry_layout_ticks: int = 0
        self._retry_pending: bool = False
        self._retry_ticks: int = 0
        self._reward_unreadable_ticks: int = 0
        self._stamina_popup_retries: int = 0
        self._expected_post_claim_ft: int | None = None
        self._pending_score_check: dict[str, Any] | None = None
        self.sync_tracker = InformantSyncTracker()
        self._anomaly_error_logged: bool = False
        self._replay_error_logged: bool = False
        self._replay_failure_dumped: bool = False
        self._replay_dumped_on_last_tick: bool = False
        self._tick_obs: FrameObservation | None = None
        self._tick_state: str | None = None
        self._consecutive_ocr_timeouts: int = 0
        self._rng = random.Random(config.mc_seed) if config.mc_seed is not None else random.Random()

    def _effective_difficulty_tier(self) -> str:
        """Resolve canonical rules.difficulties tier (e.g. Alf 'I' -> 'VI', Red Rose 'V' -> 'V')."""
        return resolve_effective_difficulty_tier(self.opponent.id, self.cfg.difficulty, self.rules)

    def _effective_informant_slots(self) -> int:
        ecstatic_cnt = sum(1 for i in self.informants if i.edition == "ecstatic")
        return max(self.opponent.informant_slots + ecstatic_cnt, self._hud_informants_max or 0)

    def _default_round_discards(self) -> int:
        delta = int(self.rules["difficulties"].get(self._effective_difficulty_tier(), {}).get("discard_delta", 0))
        inf_delta = int(self.scoring.active_rules(self.informants).get("discards_delta", 0))
        return max(0, self.opponent.discards_per_round + delta + inf_delta)

    def _default_round_plays(self) -> int:
        return max(1, self.opponent.plays_per_round + self.scoring.active_rules(self.informants)["plays_delta"])

    def _reset_round_trackers(self) -> None:
        self.sync_tracker.growth_due = "all"
        self._round_target_cache = None
        self._round_score_max = 0
        self._round_plays_left = self._default_round_plays()
        self._no_plays_since = None
        self._round_plays_used = 0
        self._round_discards_left = self._default_round_discards()
        self._last_play_ts = 0.0
        self._last_play_lethal = False
        self._post_play_navigation = None
        self._last_score_change_ts = 0.0
        self._stable_small_hand_sig = None
        self._stable_small_hand_ticks = 0
        self._pending_score_check = None
        self._pending_action = None
        self._confirmed_action = None
        self._hand_wait_since = None
        self._selection_failures = 0
        self.scoring.reset_round_counters(self.informants)
        self.tracker.start_round()

    def reset_run_state(self) -> None:
        self.tracker = DeckTracker.for_opponent(self.opponent)
        self.hand_levels = default_hand_levels()
        self._level_recovery = None
        self.informants = []
        self.sync_tracker.reset_run()
        self.clue_ledger = SessionClueLedger(
            initial_clues=int(self.rules["economy"]["base_starting_clues"]) + self.opponent.starting_clues_bonus
        )
        self.current_round = 1
        self._reset_round_trackers()
        self._saw_clear_victory = False
        self._confirmed_clear_summary = False
        self._in_defeat_settlement = False
        self._claim_confirm_ticks = 0
        self._retry_layout_ticks = 0
        self._retry_pending = False
        self._retry_ticks = 0
        self._hud_informants_max = None
        self._round_end_mutated_round = 0
        self.reroll_cost = int(self.rules["economy"]["reroll_base_cost"])
        self.rerolls_used = 0
        self.lagers_used = 0
        self.seals_used = 0
        self.consecutive_high_card = 0
        self._in_shop = False
        self._shop_clues_unreadable_ticks = 0
        self._pending_buy_offer = None
        self._pending_buy_clues_before = None
        self._pending_buy_owned_before = None
        self._pending_buy_seals_before = None
        self._reset_shop_settle_state(leaving_shop=True)
        self._reset_pending_data_leak()
        self.deduper.reset_shop_session()

    def _reset_shop_settle_state(self, *, leaving_shop: bool = False) -> None:
        self._shop_settle_sig = None
        self._shop_settle_waits = 0
        self._pending_buy_waits = 0
        self._shop_confirmed_unsettled_sig = None
        if leaving_shop:
            self._shop_saw_settled_offers = False

    def _reset_pending_data_leak(self) -> None:
        self._pending_data_leak_use = False
        self._pending_data_leak_slot_idx = 0
        self._pending_data_leak_seals_total = 1
        self._pending_data_leak_clues_before = None
        self._pending_data_leak_expected_post_buy = None
        self._pending_data_leak_ticks = 0
        self._pending_data_leak_popup_misses = 0
        self._pending_data_leak_use_clicked = False
        self._pending_data_leak_saw_seal_present = False

    def _emit_telemetry(self, **patch: Any) -> None:
        self._last_telemetry.update(patch)
        self._last_telemetry["opponent_id"] = self.opponent.id
        self._last_telemetry["difficulty"] = self.cfg.difficulty
        self._last_telemetry["round_num"] = self.current_round
        self._last_telemetry["total_rounds"] = self.total_rounds
        self._last_telemetry["locale"] = self.active_locale_key
        self._last_telemetry["clues"] = self.clue_ledger.current
        self._last_telemetry["free_time"] = self._free_time_remaining
        self._last_telemetry["rewards_claimed"] = self._rewards_claimed_runs
        self._last_telemetry["claim_rewards_mode"] = self.cfg.claim_rewards_mode
        self._last_telemetry["claim_rewards_limit"] = self.cfg.claim_rewards_limit
        self._last_telemetry["stage_progress"] = list(self._stage_progress)
        self._last_telemetry["informants"] = [
            {
                "card_id": inf.card_id,
                "edition": inf.edition,
                "fated": inf.fated,
                "name_zh": self.card_db.get(inf.card_id).display_name("zh") if self.card_db.get(inf.card_id) else inf.card_id,
                "name_en": self.card_db.get(inf.card_id).display_name("en") if self.card_db.get(inf.card_id) else inf.card_id,
            }
            for inf in self.informants
        ]
        if self.on_telemetry is not None:
            try:
                self.on_telemetry(dict(self._last_telemetry))
            except Exception:
                pass

    def _active_locale(self) -> LocalePack:
        return self.locales.get(self.active_locale_key, self.locale_list[0])

    @staticmethod
    def _detail_difficulties(ocr_lines: list[dict[str, Any]]) -> set[str]:
        """Exclude left navigation rows (x < 960). Conflicting detail readings cannot authorize a start."""
        detail: set[str] = set()
        unlocated: set[str] = set()
        for ln in ocr_lines:
            compact = re.sub(r"\s+", "", ln.get("text") or "").lower()
            words = ln.get("words") or []
            xs = [w["x"] for w in words if "x" in w]
            if xs and min(xs) < 960:
                continue
            for token in re.findall(r"(?:难度|difficulty)([ivx1l|丨]+)", compact):
                roman = re.sub(r"[1l|丨]", "i", token).upper()
                (detail if xs else unlocated).add(roman)
        return detail or unlocated

    def _set_active_difficulty(self, difficulty: str) -> None:
        norm_diff = normalize_opponent_difficulty(self.opponent.id, difficulty)
        if norm_diff != self.cfg.difficulty:
            self.cfg.difficulty = norm_diff
            self._stage_failures = 0
        eff_tier = self._effective_difficulty_tier()
        self.total_rounds = int(self.rules["difficulties"].get(eff_tier, {}).get("regular_rounds", 8))
        self._round_discards_left = self._default_round_discards()

    def _sync_detected_opponent_and_lounge(
        self,
        ocr_lines: list[dict[str, Any]],
        state: str,
        det_opp: str | None,
        total_rounds_hint: int | None = None,
    ) -> None:
        """Sync the active run without overwriting the user's opponent selection."""
        opp_changed = False
        if det_opp is not None and det_opp in self.rules.get("opponents", {}) and det_opp != self.opponent.id:
            self.opponent = OpponentConfig.from_rules(self.rules, det_opp)
            opp_changed = True
            if state == "level_select" or self.current_round <= 1:
                self.tracker = DeckTracker.for_opponent(self.opponent)
                self._round_plays_left = self._default_round_plays()
                self._round_discards_left = self._default_round_discards()
            self.log(
                f"[nav] 自动识别到当前对手为 {opponent_name_zh(self.rules, det_opp)}（出牌={self.opponent.plays_per_round}, "
                f"槽位={self.opponent.informant_slots}, 手牌={self.opponent.hand_size}）"
            )

        det_tier = detect_lounge_tier_from_ocr(ocr_lines)
        if det_tier is not None:
            if self.opponent.id == "red_rose":
                det_stage: str | None = det_tier
            else:
                det_stage = {"VI": "I", "VII": "II", "VIII": "III"}.get(det_tier)
            should_sync_diff = (
                state == "round_banner"
                or opp_changed
                or self.cfg.dry_run
            )
            if det_stage is not None and should_sync_diff:
                self._set_active_difficulty(det_stage)
        elif opp_changed:
            avail = self.rules["opponents"][self.opponent.id].get("available_difficulties", [])
            if self.opponent.id == self._configured_opponent_id:
                desired_diff = normalize_opponent_difficulty(self.opponent.id, self._configured_difficulty)
            else:
                # Map immutable user-configured canonical tier onto the newly detected opponent
                # so glancing at Alf (I..III) never permanently downgrades Red Rose VIII -> III.
                tier_map = self.rules["opponents"][self.opponent.id].get("difficulty_tier_map") or {}
                inv_map = {str(v): str(k) for k, v in tier_map.items()}
                desired_diff = inv_map.get(self._configured_tier) or normalize_opponent_difficulty(
                    self.opponent.id, self._configured_tier
                )
            if self.opponent.id != "red_rose" and total_rounds_hint == 12:
                self._set_active_difficulty("I")
            elif self.opponent.id != "red_rose" and total_rounds_hint == 14 and self._effective_difficulty_tier() not in ("VII", "VIII"):
                self._set_active_difficulty("III" if self._configured_tier == "VIII" else "II")
            elif avail and desired_diff not in avail:
                self._set_active_difficulty(avail[0])
            else:
                self._set_active_difficulty(desired_diff)

    def _reconcile_difficulty_invariants(
        self,
        round_num: int | None,
        total_rounds: int | None,
        score_target: int | None,
    ) -> None:
        """Self-heal active difficulty tier when HUD invariants contradict the cached tier."""
        eff_tier = self._effective_difficulty_tier()
        desired_tier: str | None = None

        if total_rounds == 14 and eff_tier not in ("VII", "VIII"):
            desired_tier = "VIII" if self._configured_tier == "VIII" else "VII"

        if round_num is not None and score_target is not None and score_target >= 100:
            check_tier = desired_tier or eff_tier
            cur_th = self.rules["difficulties"].get(check_tier, {}).get("thresholds", [])
            cur_expected = cur_th[round_num - 1] if 1 <= round_num <= len(cur_th) else (cur_th[-1] if cur_th else 0)
            if score_target > cur_expected:
                # Find the lowest canonical tier matching total_rounds (if known) whose threshold >= score_target
                for cand_tier in ("I", "II", "III", "IV", "V", "VI", "VII", "VIII"):
                    dinfo = self.rules["difficulties"].get(cand_tier, {})
                    if total_rounds and int(dinfo.get("regular_rounds", 0)) != total_rounds:
                        continue
                    cth = dinfo.get("thresholds", [])
                    if 1 <= round_num <= len(cth) and cth[round_num - 1] == score_target:
                        desired_tier = cand_tier
                        break
                else:
                    if total_rounds == 14:
                        t7 = self.rules["difficulties"].get("VII", {}).get("thresholds", [])
                        if 1 <= round_num <= len(t7) and score_target > t7[round_num - 1]:
                            desired_tier = "VIII"

        if desired_tier is not None and desired_tier != eff_tier:
            if self.opponent.id == "red_rose":
                mapped = desired_tier
            else:
                mapped = {"VI": "I", "VII": "II", "VIII": "III"}.get(desired_tier)
            if mapped is not None:
                self._set_active_difficulty(mapped)
                self.log(
                    f"[nav] 不变量自校验修正难度阶梯：{eff_tier} -> {desired_tier}"
                    f"（回合={round_num}/{total_rounds}, 目标={score_target}）"
                )

    def _apply_round_end_informant_scaling(self) -> None:
        """Apply once-per-round end-of-round scaling triggers (Asceticism +0.3x, Double Dealer +0.1x on 1-play win)."""
        if self.cfg.dry_run:
            return
        if self._round_end_mutated_round == self.current_round:
            return
        self._round_end_mutated_round = self.current_round
        plays_used = max(self._round_plays_used, self._default_round_plays() - self._round_plays_left)
        # The live balance already includes income when the victory panel reports it.
        self.scoring.apply_round_end(
            self.informants, plays_used=plays_used, discards_left=self._round_discards_left, lagers_used=self.lagers_used,
        )

    def _park_cursor_neutral(self) -> None:
        """Move cursor to a neutral table area so hovered cards drop back to normal scale."""
        if self.cfg.dry_run:
            return
        if self._selection_interrupted():
            return
        move_fn = getattr(self.input_sink, "move_to", None)
        if callable(move_fn):
            move_fn(NEUTRAL_CURSOR_POS[0], NEUTRAL_CURSOR_POS[1], reason="park_cursor_clear_hover")

    def _ui_keywords(self, key: str) -> list[str]:
        kws: list[str] = []
        for loc in self.locale_list:
            kws.extend(loc.ui.get(key, []))
        return kws

    def _capture_fast_rgb(self) -> np.ndarray | None:
        fn = getattr(self.frame_source, "capture_rgb", None)
        if not callable(fn):
            return None
        try:
            rgb = fn()
            return normalize_to_logical_1080p(rgb) if rgb is not None else None
        except (UnsupportedViewport, FocusLost):
            raise
        except Exception:
            return None

    def _want_claim_rewards(self) -> bool:
        mode = str(self.cfg.claim_rewards_mode or "off").lower()
        if mode == "off" or self._stamina_exhausted:
            return False
        if self._free_time_remaining is not None and self._free_time_remaining < 5:
            return False
        if mode == "drain":
            return True
        if mode == "count":
            return self._rewards_claimed_runs < max(1, int(self.cfg.claim_rewards_limit))
        return False

    def _want_multi_run(self) -> bool:
        return bool(self.cfg.auto_continue or self.cfg.auto_progress or self._want_claim_rewards())

    def _selection_interrupted(self) -> bool:
        self.input_sink.check_failsafe()
        if self.stop_event is not None and self.stop_event.is_set():
            return True
        return not self.input_sink.is_game_focused()

    def _stamina_goal_finished(self) -> bool:
        mode = str(self.cfg.claim_rewards_mode or "off").lower()
        if mode == "drain":
            return self._stamina_exhausted or (
                self._free_time_remaining is not None and self._free_time_remaining < 5
            )
        if mode == "count":
            return (
                self._stamina_exhausted
                or (self._free_time_remaining is not None and self._free_time_remaining < 5)
                or (self._rewards_claimed_runs >= max(1, int(self.cfg.claim_rewards_limit)))
            )
        return False

    def _stamina_stop_outcome(self) -> tuple[str, str]:
        """Return (outcome, log_msg) for a completed stamina goal."""
        mode = str(self.cfg.claim_rewards_mode or "off").lower()
        ft_str = str(self._free_time_remaining) if self._free_time_remaining is not None else "<5"
        if mode == "count" and self._rewards_claimed_runs >= max(1, int(self.cfg.claim_rewards_limit)):
            return (
                "stopped_rewards_done",
                f"[stamina] 已领满设定次数（{self._rewards_claimed_runs}/{self.cfg.claim_rewards_limit} 次），安全停机",
            )
        return (
            "stopped_stamina_empty",
            f"[stamina] 空闲行程已打空（剩余 {ft_str}/300，不足 5 点），打空目标达成，安全停机",
        )

    def _request_claim(self, btn: tuple[int, int], ft: int, cost: int, reason: str) -> str:
        if not self._want_claim_rewards() or self._claimed_this_settlement:
            self._emit_telemetry(screen_state="stopped_unconfirmed", last_outcome="stopped_unconfirmed")
            return "stopped_unconfirmed"
        self.input_sink.click(btn[0], btn[1], reason=reason)
        self._expected_post_claim_ft = max(0, ft - cost)
        self._claim_confirm_ticks = 0
        self.log(f"[stamina] 已请求领奖，等待结算确认（体力 {ft}，消耗 {cost}）")
        self._emit_telemetry(screen_state="failure" if reason == "failure_rewards_claim" else "clear_rewards")
        return reason

    @staticmethod
    def _has_reward_cues(lines: list[dict[str, Any]]) -> bool:
        # A Free Time balance can remain visible after claiming.
        text = normalize_text(" ".join(ln.get("text") or "" for ln in lines))
        keywords = ("领取奖励", "claim", "消耗", "耗费", "cost", "竞秘奖励", "竟秘奖励", "contentionrewards")
        return parse_reward_claim_info(lines)["cost"] is not None or any(k in text for k in keywords)

    def _two_button_retry(self, lines: list[dict[str, Any]]) -> tuple[int, int] | None:
        """Require both buttons at their post-claim positions before clicking on the right."""
        left = find_button_center(lines, self._ui_keywords("exit"), y_min=880, x_min=660, x_max=800)
        right = find_button_center(
            lines,
            self._ui_keywords("retry") + self._ui_keywords("rechallenge"),
            y_min=880,
            x_min=1130,
            x_max=1370,
        )
        if not left or not right or abs(left[1] - right[1]) > 50:
            return None
        if self._has_reward_cues(lines):
            return None
        return right

    def _post_claim_screen_confirmed(self, state: str, lines: list[dict[str, Any]]) -> bool:
        if state == "failure":
            return self._two_button_retry(lines) is not None
        if state == "clear_first_reward":
            if self._has_reward_cues(lines):
                return False
            if self._two_button_retry(lines) is not None:
                return True
            exit_btn = find_button_center(lines, self._ui_keywords("exit"), y_min=880)
            claim_btn = find_button_center(lines, self._ui_keywords("claim_rewards"), y_min=860)
            return exit_btn is not None and claim_btn is None
        return False

    def _check_pending_claim(self, state: str, lines: list[dict[str, Any]], ft: int | None) -> str | None:
        expected = self._expected_post_claim_ft
        if expected is None or state == "stamina_popup":
            return None
        # Allow +1 natural Free Time regen while claim animation settles; never retry a debit on unchanged UI.
        ft_matches = ft is not None and expected <= ft <= expected + 1
        transitioned = self._post_claim_screen_confirmed(state, lines)
        if (transitioned and (ft is None or ft_matches)) or (
            state in ("level_select", "opponent_select") and ft_matches
        ):
            self._free_time_remaining = ft if ft is not None else expected
            self._expected_post_claim_ft = None
            self._claimed_this_settlement = True
            self._rewards_claimed_runs += 1
            self._claim_confirm_ticks = 0
            self.log(f"[stamina] 已确认领取 {self._rewards_claimed_runs} 次")
            return None
        self._claim_confirm_ticks += 1
        if self._claim_confirm_ticks >= 6:
            self.log("[stamina] 无法确认领奖结果，停止操作，请核对余额")
            self._emit_telemetry(screen_state="stopped_unconfirmed", last_outcome="stopped_unconfirmed")
            return "stopped_unconfirmed"
        return "waiting_claim_confirmation"

    def _request_retry(self, btn: tuple[int, int], reason: str = "failure_retry") -> str:
        self.input_sink.click(btn[0], btn[1], reason=reason)
        self._retry_pending = True
        self._retry_ticks = 0
        self._retry_layout_ticks = 0
        return reason

    def _reset_settlement_claim_state(self) -> None:
        self._claimed_this_settlement = False
        self._confirmed_clear_summary = False
        self._in_defeat_settlement = False
        self._reward_adjust_clicks = 0
        self._claim_confirm_ticks = 0
        self._retry_layout_ticks = 0
        self._reward_unreadable_ticks = 0

    def _enqueue_unknown_offers(
        self,
        offers: list[ShopOffer],
        ocr_lines: list[dict[str, Any]],
        frame_rgb: np.ndarray | None,
    ) -> None:
        if not self.cfg.save_unknown_cards:
            return
        rgb1080 = normalize_to_logical_1080p(frame_rgb) if frame_rgb is not None else None
        for offer in offers:
            if offer.sold_out or offer.card_id is not None:
                continue
            if self.card_db.is_known_shop_capture(offer.raw_name, offer.category):
                continue
            sx0, sy0, sx1, sy1 = SHOP_SLOT_BOXES[offer.slot_index]
            phash = ""
            card_rel = ""
            if rgb1080 is not None:
                px0, py0, px1, py1 = SHOP_PORTRAIT_REL
                por = rgb1080[sy0 + py0 : sy0 + py1, sx0 + px0 : sx0 + px1]
                phash = compute_color_phash(por)

            slot_texts = []
            for ln in ocr_lines:
                txt = (ln.get("text") or "").strip()
                words = ln.get("words") or []
                if txt and words:
                    cx = (min(w["x"] for w in words) + max(w["x"] + w["w"] for w in words)) / 2.0
                    cy = (min(w["y"] for w in words) + max(w["y"] + w["h"] for w in words)) / 2.0
                    if sx0 - 10 <= cx <= sx1 + 10 and sy0 - 10 <= cy <= sy1 + 15:
                        slot_texts.append(txt)
            effect_ocr = " ".join(slot_texts)

            if self.deduper.is_duplicate(offer.raw_name, effect_ocr, phash, self.current_round, offer.slot_index):
                continue

            # Re-read the original frame only for a new, unresolved capture. Leave the planner's offer untouched.
            reread = getattr(self.frame_source, "recognize_shop_review", None)
            if rgb1080 is not None and callable(reread):
                title, first_line = reread(rgb1080, offer.slot_index)
                if self.card_db.is_known_shop_capture(title, offer.category, first_line):
                    continue

            # Persist only the cropped card box and only for the writer that won the queue lock.
            if rgb1080 is not None:
                shot_dir = self.cfg.pending_dir / "crops"
                shot_dir.mkdir(parents=True, exist_ok=True)
                fname = f"r{self.current_round}_s{offer.slot_index}_{phash[:8] or 'unk'}.png"
                crop = rgb1080[sy0:sy1, sx0:sx1]
                bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".png", bgr)
                if ok:
                    card_rel = f"crops/{fname}"

            rec = self.deduper.enqueue(
                name_guess=offer.raw_name,
                category_hint=offer.category,
                price=offer.price,
                effect_ocr=effect_ocr,
                color_phash=phash,
                round_num=self.current_round,
                slot_index=offer.slot_index,
                card_image_rel=card_rel,
                locale=self.active_locale_key,
            )
            if rec:
                if card_rel:
                    (self.cfg.pending_dir / card_rel).write_bytes(buf.tobytes())
                self.log(f"[unknown] queued {rec['id']} slot={offer.slot_index} cat={offer.category} name={offer.raw_name!r}")

    def _estimate_next_threshold(self, next_round: int) -> int:
        diff = self.rules["difficulties"].get(self._effective_difficulty_tier(), {})
        th = diff.get("thresholds", [])
        if 1 <= next_round <= len(th):
            return int(th[next_round - 1])
        return int(th[-1] * 1.35) if th else 4500

    def _apply_confirmed_purchase(self, off: ShopOffer, clues_before: int | None = None) -> None:
        """Commit a verified shop purchase exactly once to local run state."""
        if off.category == "lager" and off.card_id:
            cdef = self.card_db.get(off.card_id)
            if cdef and cdef.upgrade_hand_type:
                ht = cdef.upgrade_hand_type
                self.hand_levels[ht] = self.hand_levels.get(ht, 1) + 1
                self.lagers_used += 1
        elif off.category == "informant" and off.card_id:
            slot_cap = self._effective_informant_slots() + (1 if off.edition == "ecstatic" else 0)
            if len(self.informants) < slot_cap:
                cdef = self.card_db.get(off.card_id)
                inst = candidate_for_offer(cdef, off) if cdef else None
                if inst is not None:
                    self.informants.append(inst)
                    if growth_rule(cdef):
                        self.sync_tracker.growth_due = "all"
                else:
                    self.sync_tracker.needs_shop_resync = True
                    self.sync_tracker.resync_reason = "unconfirmed_purchase_stats"
        elif off.category == "seal" and off.card_id == "seal_data_leak":
            # In live mode, buying Data Leak places it in the right Wax Seal tray;
            # activation (clue doubling, seals_used, inf_wax_collector) is committed only after Use confirms!
            if self.cfg.dry_run:
                self.seals_used += 1

    def _find_wax_seal_use_button(
        self,
        ocr_lines: list[dict[str, Any]],
        slot_center: tuple[int, int] | None,
    ) -> tuple[int, int] | None:
        """Locate the Wax Seal '使用' / 'Use' action pill strictly below the sell pill (y >= 465) via exact token match."""
        use_tokens = {normalize_text(kw) for kw in self._ui_keywords("use") if normalize_text(kw)}
        if not use_tokens:
            use_tokens = {"使用", "use"}
        sell_tokens = {normalize_text(kw) for kw in self._ui_keywords("sell") if normalize_text(kw)}
        min_y = 465.0
        max_y = 560.0
        if slot_center is not None:
            expected_y = float(slot_center[1] + WAX_SEAL_USE_DY)
            min_y = max(465.0, expected_y - 29.0)
            max_y = expected_y + 56.0
        for ln in ocr_lines:
            words = [w for w in (ln.get("words") or []) if "x" in w and "y" in w]
            if not words:
                continue
            x0 = min(w["x"] for w in words)
            y0 = min(w["y"] for w in words)
            x1 = max(w["x"] + w.get("w", 0) for w in words)
            y1 = max(w["y"] + w.get("h", 0) for w in words)
            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0
            if not (min_y <= cy <= max_y and 1480.0 <= cx <= 1780.0):
                continue
            txt_norm = normalize_text(ln.get("text") or "")
            if not txt_norm or any(st in txt_norm for st in sell_tokens):
                continue
            if txt_norm in use_tokens:
                return int(round(cx)), int(round(cy))
        return None

    def _detect_wax_seal_popup_card_id(self, ocr_lines: list[dict[str, Any]]) -> str | None:
        """Identify the Wax Seal shown in the right-side popup tooltip (x0>=1200, 1220<=cx<=1565, 420<=cy<=570)."""
        noise_tokens = {
            normalize_text(kw)
            for key in ("purchase", "seal_counter_prefix", "sell")
            for kw in self._ui_keywords(key)
            if len(normalize_text(kw)) >= 2
        } | {"购买", "purchase", "buy", "火漆印章", "waxseal", "waxseals"}
        header_lines: list[tuple[float, float, str]] = []
        body_lines: list[tuple[float, float, str]] = []
        for ln in ocr_lines:
            txt = (ln.get("text") or "").strip()
            if not txt:
                continue
            words = [w for w in (ln.get("words") or []) if "x" in w and "y" in w]
            if not words:
                continue
            x0 = min(w["x"] for w in words)
            y0 = min(w["y"] for w in words)
            x1 = max(w["x"] + w.get("w", 0) for w in words)
            y1 = max(w["y"] + w.get("h", 0) for w in words)
            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0
            if x0 >= 1200.0 and 1220.0 <= cx <= 1565.0 and 420.0 <= cy <= 570.0:
                norm_txt = normalize_text(txt)
                if not norm_txt or any(tok in norm_txt for tok in noise_tokens):
                    continue
                if re.fullmatch(r"\d+[|丨]?购", norm_txt):
                    continue
                if cy <= 485.0:
                    header_lines.append((y0, x0, txt))
                else:
                    body_lines.append((y0, x0, txt))
        header_lines.sort(key=lambda item: (item[0], item[1]))
        body_lines.sort(key=lambda item: (item[0], item[1]))

        header_names = {
            card.id
            for _, _, txt in header_lines
            if (card := self.card_db.lookup(txt, category_hint="seal", fuzzy_cutoff=1.0)) is not None
            and card.category == "seal"
        }
        body_texts = [txt for _, _, txt in body_lines]

        def _body_effect_ids() -> set[str]:
            ids: set[str] = set()
            for txt in body_texts:
                eff = self.card_db.lookup("", effect_text=txt, category_hint="seal")
                if eff is not None and eff.category == "seal":
                    ids.add(eff.id)
            if body_texts:
                eff = self.card_db.lookup("", effect_text=" ".join(body_texts), category_hint="seal")
                if eff is not None and eff.category == "seal":
                    ids.add(eff.id)
            return ids

        if len(header_names) > 1:
            return "__conflict__"
        if len(header_names) == 1:
            name = next(iter(header_names))
            for eid in _body_effect_ids():
                if eid != name:
                    return "__conflict__"
            return name

        body_ids = _body_effect_ids()
        if not body_ids:
            return None
        if len(body_ids) > 1:
            return "__conflict__"
        return next(iter(body_ids))

    def _step_pending_data_leak(
        self,
        obs: FrameObservation,
        hud: Any,
        clues: int | None,
    ) -> str | None:
        """Drive live activation of a freshly purchased Data Leak (溢流) Wax Seal."""
        if (
            hud.seals_owned is not None
            and hud.seals_owned >= self._pending_data_leak_seals_total
        ):
            self._pending_data_leak_saw_seal_present = True

        if (
            clues is not None
            and self._pending_data_leak_clues_before is not None
            and clues < self._pending_data_leak_clues_before
        ):
            self._pending_data_leak_clues_before = clues

        base_clues = self._pending_data_leak_clues_before
        # Never confirm activation on ticks==0 (the buy-confirmation tick itself), and only trust
        # seals_dropped after Use was clicked or the purchased seal was visibly observed in the tray.
        if self._pending_data_leak_ticks > 0:
            clues_jumped = clues is not None and base_clues is not None and clues > base_clues
            seals_dropped = (
                (self._pending_data_leak_use_clicked or self._pending_data_leak_saw_seal_present)
                and hud.seals_owned is not None
                and hud.seals_owned < self._pending_data_leak_seals_total
            )
            # Check activation confirmation BEFORE the 4-tick anti-stall cap!
            if clues_jumped or seals_dropped:
                if seals_dropped and not clues_jumped:
                    exp_post = self._pending_data_leak_expected_post_buy
                    if base_clues is not None and exp_post is not None:
                        credit_base = min(base_clues, exp_post)
                    else:
                        credit_base = base_clues if base_clues is not None else exp_post
                    if credit_base is not None:
                        gain = min(20, max(0, credit_base))
                        if clues is not None and exp_post is not None and clues > exp_post:
                            self.clue_ledger.observe_ocr(credit_base + gain)
                        else:
                            self.clue_ledger.on_gain(gain)
                self.seals_used += 1
                self.scoring.apply_seal_used(self.informants)
                self.log(
                    f"[shop] 已确认触发火漆印章「溢流」（seals_used={self.seals_used}, clues={self.clue_ledger.current}）"
                )
                self._reset_pending_data_leak()
                self._last_shop_snapshot = ""
                self._shop_no_change_retries = 0
                return None

        if self._pending_data_leak_clues_before is None and clues is not None:
            self._pending_data_leak_clues_before = clues

        if self._pending_data_leak_ticks >= 4:
            self.input_sink.click(
                NEUTRAL_CURSOR_POS[0],
                NEUTRAL_CURSOR_POS[1],
                reason="dismiss_data_leak_timeout",
            )
            self.log("[shop] 火漆印章「溢流」连续 4 次未能确认触发，关闭弹窗并恢复正常商店流程")
            self._reset_pending_data_leak()
            self._last_shop_snapshot = ""
            self._shop_no_change_retries = 0
            return "shop_data_leak_timeout"

        # A successful input is not an acknowledgement. Wait for the HUD or the timeout
        # without toggling the tray or clicking Use again on a stale popup.
        if self._pending_data_leak_use_clicked:
            self._pending_data_leak_ticks += 1
            return "shop_waiting_data_leak"

        slot_center = get_wax_seal_slot_center(
            self._pending_data_leak_slot_idx,
            self._pending_data_leak_seals_total,
        )
        if slot_center is None:
            self._reset_pending_data_leak()
            return None

        use_btn = self._find_wax_seal_use_button(obs.ocr_lines, slot_center)
        if use_btn is not None:
            popup_card_id = self._detect_wax_seal_popup_card_id(obs.ocr_lines)
            # Slot centres are 77 px apart. Never accept a neighbouring slot or an
            # explicit mismatch; retry once on an unidentified popup blur before aborting.
            wrong_slot = abs(use_btn[0] - slot_center[0]) > 30
            explicit_mismatch = popup_card_id is not None and popup_card_id != "seal_data_leak"
            if wrong_slot or explicit_mismatch:
                self.input_sink.click(
                    NEUTRAL_CURSOR_POS[0],
                    NEUTRAL_CURSOR_POS[1],
                    reason="abort_data_leak_wrong_seal",
                )
                self.log(
                    f"[shop] 无法确认目标槽位为「溢流」（识别为 {popup_card_id}），取消使用并关闭弹窗"
                )
                self._reset_pending_data_leak()
                self._last_shop_snapshot = ""
                self._shop_no_change_retries = 0
                return "shop_data_leak_abort_mismatch"
            if popup_card_id is None:
                if self._pending_data_leak_popup_misses == 0:
                    self._pending_data_leak_popup_misses += 1
                    self._pending_data_leak_ticks += 1
                    return "shop_waiting_data_leak"
                self.input_sink.click(
                    NEUTRAL_CURSOR_POS[0],
                    NEUTRAL_CURSOR_POS[1],
                    reason="abort_data_leak_wrong_seal",
                )
                self.log("[shop] 连续未能识别火漆弹窗内容，取消使用并关闭弹窗")
                self._reset_pending_data_leak()
                self._last_shop_snapshot = ""
                self._shop_no_change_retries = 0
                return "shop_data_leak_abort_mismatch"
            self._pending_data_leak_popup_misses = 0
            self._pending_data_leak_ticks += 1
            self._pending_data_leak_use_clicked = True
            self.input_sink.click(use_btn[0], use_btn[1], reason="use_data_leak")
            self.log(f"[shop] 点击使用火漆印章「溢流」({use_btn[0]}, {use_btn[1]})")
            return "shop_use_data_leak"

        self._pending_data_leak_ticks += 1
        self.input_sink.click(
            slot_center[0],
            slot_center[1],
            reason=f"open_data_leak_slot_{self._pending_data_leak_slot_idx}",
        )
        self.log(
            f"[shop] 打开右侧火漆印章「溢流」槽位 {self._pending_data_leak_slot_idx + 1}/"
            f"{self._pending_data_leak_seals_total} ({slot_center[0]}, {slot_center[1]})"
        )
        return "shop_open_data_leak"

    def _invalidate_ocr_shop_cache(self) -> None:
        fn = getattr(self.frame_source, "invalidate_shop_cache", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass

    def _refresh_growth(self, obs: FrameObservation, hud: Any, *, in_shop: bool) -> str | None:
        if self.cfg.dry_run or not self.sync_tracker.growth_due or not self.informants:
            return None
        basis = self.sync_tracker.growth_due
        if hud.informants_owned is not None:
            self.sync_tracker.growth_due = None
        result = refresh_growth_totals(
            informants=self.informants, hud_owned=hud.informants_owned, in_shop=in_shop, basis=basis,
            input_sink=self.input_sink, frame_source=self.frame_source, card_db=self.card_db,
            locales=self.locale_list, park_cursor=self._park_cursor_neutral, initial_frame_rgb=obs.frame_rgb,
            log=self.log,
        )
        if in_shop and result:
            self._invalidate_ocr_shop_cache()
        return result

    def _accept_shop_inventory(self, rebuilt: list[OwnedInformant]) -> None:
        # Mid-run attachment has no history of the lagers bought before this shop.
        if (rebuilt and not self.informants and self.current_round > 1 and not self.lagers_used
                and self._menu_opponent_confirmed is None and self._level_recovery is None):
            self._level_recovery = HandLevelRecovery()
        self.informants = rebuilt
        self.sync_tracker.growth_due = None
        self.sync_tracker.needs_shop_resync = False
        self.sync_tracker.resync_reason = ""
        self._invalidate_ocr_shop_cache()

    def _handle_shop(self, obs: FrameObservation, hud: Any) -> str:
        if not self._in_shop:
            self._in_shop = True
            self.sync_tracker.on_enter_shop()
            self._invalidate_ocr_shop_cache()
            self.reroll_cost = int(self.rules["economy"]["reroll_base_cost"])
            self.rerolls_used = 0
            self._last_shop_snapshot = ""
            self._shop_no_change_retries = 0
            self._shop_clues_unreadable_ticks = 0
            self._reset_shop_settle_state(leaving_shop=True)
            self._shop_visit_actions = 0
            self._shop_sell_attempts = 0
            self._last_sell_idx = None
            self._last_sell_owned_before = None
            self._last_sell_clues_before = None
            self._prev_shop_offers = {}
            self._prev_shop_clues = None
            self._prev_shop_owned = None
            self._recorded_shop_buys = set()
            self._pending_buy_offer = None
            self._pending_buy_clues_before = None
            self._pending_buy_owned_before = None
            self._pending_buy_seals_before = None
            self._reset_pending_data_leak()
            self._pending_reroll = False
            self._pending_reroll_clues_before = None
            self._shop_reorder_failures = 0
            self._shop_reorder_disabled = False
            self._last_dry_shop_log_key = ""
            self.deduper.reset_shop_session()

        if clue_delta_visible(obs.frame_rgb):
            raw_clues = None
        else:
            vis_clues = read_clue_balance_visual(obs.frame_rgb, self.digit_bank)
            raw_clues = vis_clues if vis_clues is not None else hud.clues
        # Wait up to 3 ticks when clues are temporarily unreadable (e.g. red '-4' / '-8' spend delta animation)
        # BEFORE clue_ledger silently reuses pre-spend balance or deferred buys/rerolls misfire!
        if not self.cfg.dry_run and self.cfg.auto_shop and raw_clues is None:
            self._shop_clues_unreadable_ticks += 1
            if self._shop_clues_unreadable_ticks <= 3:
                self.log(
                    f"[shop] 线索余额暂不可读（可能处于扣费动画），等待重读 ({self._shop_clues_unreadable_ticks}/3)"
                )
                return "shop_waiting_clues"
            clues = None
        else:
            self._shop_clues_unreadable_ticks = 0
            clues = self.clue_ledger.observe_ocr(raw_clues)

        # Drive pending Data Leak Wax Seal activation BEFORE offer parsing, settle waits, unknown/anomaly queues, and no-change retries
        if not self.cfg.dry_run and self._pending_data_leak_use:
            if not self.cfg.auto_shop:
                self._reset_pending_data_leak()
            else:
                dl_outcome = self._step_pending_data_leak(obs, hud, clues)
                if dl_outcome is not None:
                    return dl_outcome
                clues = self.clue_ledger.current

        # Verify previous sell action against live HUD informant count or real clue increase (never pop blindly!)
        if not self.cfg.dry_run and self._last_sell_idx is not None:
            idx_s = self._last_sell_idx
            owned_dropped = (
                hud.informants_owned is not None
                and self._last_sell_owned_before is not None
                and hud.informants_owned < self._last_sell_owned_before
            )
            clues_rose = (
                clues is not None
                and self._last_sell_clues_before is not None
                and clues > self._last_sell_clues_before
            )
            if (owned_dropped or clues_rose) and 0 <= idx_s < len(self.informants):
                sold = self.informants.pop(idx_s)
                if not clues_rose:
                    self.clue_ledger.on_gain(sold.sell_value)
            elif (
                0 <= idx_s < len(self.informants)
                and (
                    (
                        hud.informants_owned is not None
                        and self._last_sell_owned_before is not None
                        and hud.informants_owned >= self._last_sell_owned_before
                    )
                    or (
                        clues is not None
                        and self._last_sell_clues_before is not None
                        and clues <= self._last_sell_clues_before
                    )
                )
            ):
                # Sell did not reduce count or raise clues (e.g. Fated / unsellable card!) — mark fated immediately
                self.informants[idx_s].fated = True
                self.log(f"[shop] 槽位 {idx_s} 出售未生效，标记为宿命卡以避免重复尝试")
            else:
                self.log(f"[shop] 上次出售槽位 {idx_s} 未读到数量/线索变化，保守保留内存状态以防误删")
            self._last_sell_idx = None
            self._last_sell_owned_before = None
            self._last_sell_clues_before = None

        offers = parse_shop_offers(
            obs.ocr_lines,
            self.card_db,
            self.locale_list,
            frame_rgb=obs.frame_rgb,
            icon_bank=self.icon_bank,
            digit_bank=self.digit_bank,
        )
        uncertain_slots = tuple(
            (o.slot_index, o.category, o.price, o.card_id or normalize_text(o.raw_name),
             o.edition, o.fated, o.review_reason, o.price_conflict)
            for o in offers
            if not o.sold_out and (not o.purchasable or o.identified_by_art)
        )
        has_sold_out_marker = False
        for ln in obs.ocr_lines:
            norm_txt = normalize_text(ln.get("text") or "")
            if not norm_txt or not any(mk in norm_txt for mk in SOLD_OUT_MARKERS):
                continue
            words = ln.get("words") or []
            if not words:
                has_sold_out_marker = True
                break
            xs = [w["x"] for w in words if "x" in w]
            ys = [w["y"] for w in words if "y" in w]
            x2s = [w["x"] + w.get("w", 0) for w in words if "x" in w]
            y2s = [w["y"] + w.get("h", 0) for w in words if "y" in w]
            if not xs or not ys:
                has_sold_out_marker = True
                break
            cx = (min(xs) + max(x2s)) / 2.0
            cy = (min(ys) + max(y2s)) / 2.0
            if 436.0 <= cx <= 1508.0 and 272.0 <= cy <= 750.0:
                has_sold_out_marker = True
                break
        is_blank_transition = (
            all(o.sold_out for o in offers)
            and (not has_sold_out_marker)
            and self.cfg.auto_shop
            and ((not self._shop_saw_settled_offers) or self._pending_reroll)
        )
        should_track_unknown = bool(
            self.cfg.auto_shop
            or self.cfg.dry_run
            or self.cfg.save_unknown_cards
            or (self.anomaly_collector is not None and self.anomaly_collector.enabled)
        )
        unsettled_sig: Any = (
            ("verify", uncertain_slots)
            if (uncertain_slots and should_track_unknown)
            else (("blank",) if is_blank_transition else None)
        )
        if unsettled_sig is None:
            self._reset_shop_settle_state(leaving_shop=False)
            self._shop_saw_settled_offers = True
        elif unsettled_sig != self._shop_confirmed_unsettled_sig:
            repeated = unsettled_sig != ("blank",) and unsettled_sig == self._shop_settle_sig
            if not repeated and self._shop_settle_waits < SHOP_MAX_SETTLE_WAITS:
                self._shop_confirmed_unsettled_sig = None
                self._shop_settle_sig = unsettled_sig
                self._shop_settle_waits += 1
                self._invalidate_ocr_shop_cache()
                self.log(
                    f"[shop] 等待商店画面稳定，复核卡图与价格 "
                    f"({self._shop_settle_waits}/{SHOP_MAX_SETTLE_WAITS})"
                )
                return "shop_waiting_settle"
            if not repeated:
                # A timeout can unblock a visit, but cannot authorize spending on a changing portrait.
                offers = [replace(o, review_reason="unstable_art") if o.identified_by_art and o.purchasable else o
                          for o in offers]
            self._shop_confirmed_unsettled_sig = unsettled_sig
            self._shop_settle_sig = None
            self._shop_settle_waits = 0
            self._shop_saw_settled_offers = True

        self._enqueue_unknown_offers(offers, obs.ocr_lines, obs.frame_rgb)
        if self.anomaly_collector is not None and self.anomaly_collector.enabled:
            try:
                self.anomaly_collector.inspect_shop_frame(
                    offers,
                    obs.ocr_lines,
                    obs.frame_rgb,
                    self.card_db,
                    self.locale_list,
                    self.icon_bank,
                    round_num=self.current_round,
                    locale=self.active_locale_key,
                )
            except Exception as exc:
                if not self._anomaly_error_logged:
                    self._anomaly_error_logged = True
                    self.log(f"[feedback] anomaly collector hook skipped: {exc}")

        offers_by_slot = {o.slot_index: o for o in offers}
        rejected_slot = None

        # Reconcile real observed shop changes (rerolls & confirmed purchases) BEFORE planning
        is_reroll = False
        if self._prev_shop_offers:
            changed_unsold = 0
            unsold_curr_count = sum(1 for o in offers if not o.sold_out)
            for s_idx, prev_off in self._prev_shop_offers.items():
                if prev_off.sold_out:
                    continue
                cur_off = offers_by_slot.get(s_idx)
                if cur_off is not None and not cur_off.sold_out:
                    prev_key = prev_off.card_id or prev_off.raw_name
                    cur_key = cur_off.card_id or cur_off.raw_name
                    if prev_key and cur_key and prev_key != cur_key:
                        changed_unsold += 1
            clues_dropped_reroll = (
                self._prev_shop_clues is not None
                and clues is not None
                and clues < self._prev_shop_clues
            )
            is_reroll = (changed_unsold >= 2) or (changed_unsold >= 1 and unsold_curr_count <= 2 and clues_dropped_reroll)

        # Live mode: confirm deferred reroll only when cards actually changed or clues actually dropped
        if not self.cfg.dry_run and self._pending_reroll:
            reroll_clues_dropped = (
                self._pending_reroll_clues_before is not None
                and clues is not None
                and clues < self._pending_reroll_clues_before
            )
            if is_reroll or reroll_clues_dropped:
                self.scoring.apply_shop_reroll(self.informants)
                self.sync_tracker.on_shop_reroll()
                self.reroll_cost += int(self.rules["economy"]["reroll_increment"])
                self.rerolls_used += 1
                self._recorded_shop_buys.clear()
                self._prev_shop_offers = {}
            else:
                self.log("[shop] 上次刷新商店未生效（商品与线索未变化），不递增刷新费用")
            self._pending_reroll = False
            self._pending_reroll_clues_before = None

        if self._prev_shop_offers:
            if is_reroll:
                if self.cfg.dry_run:
                    self.rerolls_used += 1
                    self.scoring.apply_shop_reroll(self.informants)
                    self.reroll_cost += int(self.rules["economy"]["reroll_increment"])
                self._recorded_shop_buys.clear()
                self._pending_buy_offer = None
                self._pending_buy_clues_before = None
                self._pending_buy_owned_before = None
                self._pending_buy_seals_before = None
                self._prev_shop_offers = {}
            else:
                # Live mode: confirm deferred buy only if slot actually became sold-out or informant/seal count rose
                confirmed_data_leak_buy = False
                if not self.cfg.dry_run and self._pending_buy_offer is not None:
                    pend = self._pending_buy_offer
                    cur_off = offers_by_slot.get(pend.slot_index)
                    slot_gone = (cur_off is None) or cur_off.sold_out
                    owned_rose = (
                        pend.category == "informant"
                        and hud.informants_owned is not None
                        and self._pending_buy_owned_before is not None
                        and hud.informants_owned > self._pending_buy_owned_before
                    )
                    seals_rose = (
                        pend.category == "seal"
                        and hud.seals_owned is not None
                        and self._pending_buy_seals_before is not None
                        and hud.seals_owned > self._pending_buy_seals_before
                    )
                    # A missing OCR result for this slot is not a sold-out marker. Other
                    # slots may already be sold out and both HUD counters can lag.
                    paid = (
                        self._pending_buy_clues_before is not None
                        and clues is not None
                        and pend.price > 0
                        and self._pending_buy_clues_before - clues == pend.price
                    )
                    confirmed = owned_rose or seals_rose or (
                        slot_gone and (paid or (cur_off is not None and cur_off.sold_out_confirmed))
                    )
                    if not confirmed and slot_gone and self.cfg.auto_shop and self._pending_buy_waits < SHOP_MAX_SETTLE_WAITS:
                        self._pending_buy_waits += 1
                        return "shop_waiting_purchase"
                    if confirmed and pend.slot_index not in self._recorded_shop_buys:
                        self._apply_confirmed_purchase(pend, self._pending_buy_clues_before)
                        self._recorded_shop_buys.add(pend.slot_index)
                        if pend.category == "seal" and pend.card_id == "seal_data_leak" and self.cfg.auto_shop:
                            expected_seals = (
                                (self._pending_buy_seals_before + 1)
                                if self._pending_buy_seals_before is not None
                                else 1
                            )
                            seals_total = max(1, min(2, max(hud.seals_owned or 0, expected_seals)))
                            expected_post_buy = (
                                max(0, self._pending_buy_clues_before - pend.price)
                                if self._pending_buy_clues_before is not None
                                else None
                            )
                            self._pending_data_leak_use = True
                            self._pending_data_leak_seals_total = seals_total
                            self._pending_data_leak_slot_idx = seals_total - 1
                            self._pending_data_leak_expected_post_buy = expected_post_buy
                            self._pending_data_leak_clues_before = (
                                clues if clues is not None else expected_post_buy
                            )
                            self._pending_data_leak_ticks = 0
                            self._pending_data_leak_popup_misses = 0
                            self._pending_data_leak_use_clicked = False
                            self._pending_data_leak_saw_seal_present = bool(
                                hud.seals_owned is not None and hud.seals_owned >= seals_total
                            )
                            confirmed_data_leak_buy = True
                    elif not confirmed:
                        if (
                            pend.category == "informant" and not slot_gone
                            and hud.informants_max and hud.informants_owned == hud.informants_max
                            and clues == self._pending_buy_clues_before and cur_off.card_id == pend.card_id
                        ):
                            # Do not retry a refused full-tray purchase just because it offers extra capacity.
                            rejected_slot = pend.slot_index
                        self.log(
                            f"[shop] 上次购买槽位 {pend.slot_index}（{pend.card_id or pend.raw_name}）未生效，不计入倍率/线人"
                        )
                    self._pending_buy_offer = None
                    self._pending_buy_waits = 0
                    self._pending_buy_clues_before = None
                    self._pending_buy_owned_before = None
                    self._pending_buy_seals_before = None

                if confirmed_data_leak_buy:
                    for o in offers:
                        if not o.sold_out:
                            self._prev_shop_offers[o.slot_index] = o
                    if clues is not None:
                        self._prev_shop_clues = clues
                    if hud.informants_owned is not None:
                        self._prev_shop_owned = hud.informants_owned
                    dl_outcome = self._step_pending_data_leak(obs, hud, clues)
                    if dl_outcome is not None:
                        return dl_outcome
                    clues = self.clue_ledger.current

                # Dry-run (hint mode): passively detect ONLY real player purchases (slot flipped unsold -> sold_out + clue/owned delta)
                if self.cfg.dry_run:
                    clues_dropped = (
                        self._prev_shop_clues is not None
                        and clues is not None
                        and clues < self._prev_shop_clues
                    )
                    clues_changed = (
                        self._prev_shop_clues is not None
                        and clues is not None
                        and clues != self._prev_shop_clues
                    )
                    owned_rose = (
                        self._prev_shop_owned is not None
                        and hud.informants_owned is not None
                        and hud.informants_owned > self._prev_shop_owned
                    )
                    for s_idx, prev_off in self._prev_shop_offers.items():
                        if prev_off.sold_out or s_idx in self._recorded_shop_buys:
                            continue
                        cur_off = offers_by_slot.get(s_idx)
                        if cur_off is None or cur_off.sold_out:
                            confirmed = (
                                (prev_off.category == "seal" and clues_changed)
                                or clues_dropped
                                or (prev_off.category == "informant" and owned_rose)
                            )
                            if confirmed:
                                self._apply_confirmed_purchase(prev_off, self._prev_shop_clues)
                                self._recorded_shop_buys.add(s_idx)
                                self.log(f"[shop] [提示] 检测到已购买槽位 {s_idx}：{prev_off.card_id or prev_off.raw_name}")

        # Closed-loop Informant reconciliation (both live & dry-run):
        # 1. Sync purple hourglass Fated icons directly from screen pixels (<1ms)
        total_inf_vis = hud.informants_owned if (hud.informants_owned is not None and hud.informants_owned > 0) else len(self.informants)
        marked_fated = apply_visual_fated_badges(
            self.informants,
            obs.frame_rgb,
            total_owned=total_inf_vis,
            in_shop=True,
        )
        if marked_fated > 0:
            self.log(f"[sync] 商店视觉检测到 {marked_fated} 张宿命知情者，已同步宿命标记")

        # 2. If live mode sees count mismatch or combat score drift, inspect owned Informant popups to rebuild ground truth
        if (
            not self.cfg.dry_run
            and self.cfg.auto_shop
            and self._pending_buy_offer is None
            and not self._pending_reroll
            and self._last_sell_idx is None
        ):
            want_resync, resync_why = self.sync_tracker.should_resync_in_shop(self.informants, hud.informants_owned)
            rec_popup = getattr(self.frame_source, "recognize_informant_popup", None)
            cap_rgb = getattr(self.frame_source, "capture_rgb", None)
            if want_resync and callable(rec_popup) and callable(cap_rgb):
                self.sync_tracker.shop_resync_attempted = True
                self.log(f"[sync] 触发商店知情者闭环校准（原因：{resync_why}）")
                rebuilt = inspect_owned_informants_in_shop(
                    hud_owned=int(hud.informants_owned),
                    existing_informants=self.informants,
                    input_sink=self.input_sink,
                    capture_rgb=cap_rgb,
                    recognize_popup=rec_popup,
                    card_db=self.card_db,
                    locales=list(self.locales.values()),
                    park_cursor=self._park_cursor_neutral,
                    log=self.log,
                    initial_frame_rgb=obs.frame_rgb,
                )
                if rebuilt is not None:
                    self._accept_shop_inventory(rebuilt)
                    return "shop_resync_informants"
                self.sync_tracker.needs_shop_resync = True
                self.sync_tracker.resync_reason = "incomplete_inventory"
                self._shop_reorder_disabled = True
                self._invalidate_ocr_shop_cache()
                return "shop_resync_unconfirmed"
            if refreshed := self._refresh_growth(obs, hud, in_shop=True):
                return refreshed

        # 3. Always trim excess ghost tail if screen unambiguously shows fewer owned Informants than memory
        if hud.informants_owned is not None and 0 <= hud.informants_owned < len(self.informants):
            self.log(
                f"[sync] 屏幕知情者数量({hud.informants_owned})少于内存记录({len(self.informants)})，自动清理多余幽灵槽位"
            )
            del self.informants[hud.informants_owned :]

        # Record latest unsold slots & HUD baseline for next frame diff
        for o in offers:
            if not o.sold_out:
                self._prev_shop_offers[o.slot_index] = o
        if clues is not None:
            self._prev_shop_clues = clues
        if hud.informants_owned is not None:
            self._prev_shop_owned = hud.informants_owned

        snap = compute_shop_snapshot(offers, clues, hud.informants_owned)
        if not self.cfg.dry_run:
            if snap == self._last_shop_snapshot:
                self._shop_no_change_retries += 1
            else:
                self._last_shop_snapshot = snap
                self._shop_no_change_retries = 0
            self._shop_visit_actions += 1
        else:
            self._last_shop_snapshot = snap

        # Hard anti-loop guard (live mode only; in dry-run hint mode, wait peacefully for the player!)
        if not self.cfg.dry_run and (
            (not self.cfg.auto_shop)
            or clues is None
            or self._shop_no_change_retries >= 2
            or self._shop_visit_actions > 14
        ):
            if clues is None:
                self.log("[shop] clue balance unreadable; exiting shop safely instead of reusing stale clues")
            elif self._shop_visit_actions > 14:
                self.log("[shop] reached per-visit action cap; advancing to next round safely")
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("next_round"), y_min=860) or BTN_SHOP_NEXT_ROUND
            self.input_sink.click(btn[0], btn[1], reason="shop_next_round")
            self._in_shop = False
            self._shop_clues_unreadable_ticks = 0
            self._reset_shop_settle_state(leaving_shop=True)
            self._reset_pending_data_leak()
            self.clue_ledger.on_leave_shop()
            return "shop_next_round"

        if self.cfg.dry_run and clues is None:
            self._emit_telemetry(
                screen_state="shop",
                last_decision={"action": "shop_next_round", "reason": "等待读取当前线索余额", "hand_type": None, "expected_score": None},
            )
            return "shop_waiting_clues"

        next_target = self._estimate_next_threshold(self.current_round + 1)
        fated_chance = float(
            self.rules["difficulties"].get(self._effective_difficulty_tier(), {}).get("fated_chance", 0.0)
        )
        # Live Phase 1 Wax Seal support: auto-buy & auto-use Data Leak (溢流) when tray has space,
        # while still excluding target-requiring Wax Seals (e.g. Decay).
        seals_max = hud.seals_max if (hud.seals_max is not None and hud.seals_max > 0) else self.opponent.seal_slots
        seals_full = hud.seals_owned is not None and hud.seals_owned >= seals_max
        sstate = ShopState(
            offers=automated_offers(
                offers, allow_data_leak=hud.seals_owned is not None, seals_full=seals_full,
                rejected_slot=rejected_slot,
            ),
            clues=clues,
            informants=self.informants,
            hand_levels=self.hand_levels,
            round_completed=self.current_round,
            total_rounds=self.total_rounds,
            next_round_target=next_target,
            reroll_cost=self.reroll_cost,
            rerolls_used=self.rerolls_used,
            opponent=self.opponent,
            difficulty=self._effective_difficulty_tier(),
            deck_cards=self.tracker.full_deck,
            seals_held=hud.seals_owned or 0,
            lagers_used=self.lagers_used,
            seals_used=self.seals_used,
            fated_chance=fated_chance,
            max_informant_slots=self._effective_informant_slots(),
        )
        dec = self.shop_planner.choose_action(sstate, allow_reorder=not self._shop_reorder_disabled)
        if self.cfg.dry_run:
            dry_key = f"{snap}|{dec.action}|{dec.slot_index}|{dec.informant_index}|{dec.reason}"
            if dry_key != self._last_dry_shop_log_key:
                self._last_dry_shop_log_key = dry_key
                self.log(f"[shop] [提示] clues={clues} 推荐={dec.action} ({dec.reason})")
        else:
            self.log(f"[shop] clues={clues} decision={dec.action} ({dec.reason})")
        self._emit_telemetry(
            screen_state="shop",
            shop_offers=[
                {
                    "slot_index": o.slot_index,
                    "card_id": o.card_id,
                    "category": o.category,
                    "price": o.price,
                    "sold_out": o.sold_out,
                    "identified_by_art": o.identified_by_art,
                    "review_reason": o.review_reason,
                    "price_conflict": o.price_conflict,
                    "edition": o.edition,
                    "fated": o.fated,
                    "raw_name": o.raw_name,
                    "observed_multiplier": o.observed_multiplier,
                    "observed_chips": o.observed_chips,
                    "observed_mult": o.observed_mult,
                    "name_zh": self.card_db.get(o.card_id).display_name("zh") if o.card_id and self.card_db.get(o.card_id) else o.raw_name,
                    "name_en": self.card_db.get(o.card_id).display_name("en") if o.card_id and self.card_db.get(o.card_id) else o.raw_name,
                }
                for o in offers
            ],
            last_decision={
                "action": f"shop_{dec.action}",
                "reason": dec.reason,
                "hand_type": None,
                "expected_score": None,
            },
        )

        # In dry-run (hint mode), NEVER speculatively mutate hand_levels, informants, clues, rerolls, or _in_shop!
        if self.cfg.dry_run:
            return f"shop_{dec.action}"

        if dec.action == "reorder" and dec.new_order:
            # Perform one vertical drag per step and verify slot tiles actually shifted before mutating self.informants!
            cur = list(range(len(self.informants)))
            target = list(dec.new_order)
            n_owned = max(len(self.informants), hud.informants_owned or 0)
            centers = informant_centers(obs.frame_rgb, n_owned)
            if not centers or obs.frame_rgb is None or not callable(getattr(self.frame_source, "capture_rgb", None)):
                self._shop_reorder_disabled = True
                return "shop_reorder_unconfirmed"
            for dst_idx, src_orig in enumerate(target):
                cur_pos = cur.index(src_orig)
                p0, p1 = centers[cur_pos], centers[dst_idx]
                if cur_pos != dst_idx:
                    # Release inside the far half of the destination to cross the game's reorder boundary.
                    pitch = (p1[1] - p0[1]) / abs(dst_idx - cur_pos)
                    release_y = p1[1] + round(0.30 * pitch)
                    self.input_sink.drag(p0[0], p0[1], p1[0], release_y, reason=f"reorder_informant_{cur_pos}_to_{dst_idx}")
                    self._park_cursor_neutral()
                    self.input_sink.sleep(0.45)
                    after_rgb = self._capture_fast_rgb()
                    landed = locate_informant_after_drag(obs.frame_rgb, after_rgb, centers, cur_pos, dst_idx)
                    if landed is not None and landed != cur_pos:
                        item = self.informants.pop(cur_pos)
                        self.informants.insert(landed, item)
                        self._shop_reorder_failures = 0
                        self._last_shop_snapshot = ""
                        self._shop_no_change_retries = 0
                    else:
                        self._shop_reorder_failures += 1
                        if landed is None or self._shop_reorder_failures >= 2:
                            self._shop_reorder_disabled = True
                            self.sync_tracker.needs_shop_resync = True
                            self.sync_tracker.resync_reason = "unconfirmed_reorder"
                            self.sync_tracker.shop_resync_attempted = False
                            self.log("[shop] 无法确认拖动后的卡牌顺序，暂停重排并核对知情者")
                    return "shop_reorder"
            return "shop_reorder"

        if dec.action == "sell" and 0 <= dec.informant_index < len(self.informants):
            idx = dec.informant_index
            centers = informant_centers(obs.frame_rgb, max(len(self.informants), hud.informants_owned or 0))
            sell_center = centers[idx] if idx < len(centers) else None
            order_uncertain = self.sync_tracker.needs_shop_resync and (
                self.sync_tracker.shop_resync_attempted or self.sync_tracker.resync_reason == "unconfirmed_reorder"
            )
            if sell_center is not None and not order_uncertain and self._shop_sell_attempts < 3:
                self._shop_sell_attempts += 1
                sx, sy = sell_center
                self.input_sink.click(sx, sy, reason=f"select_informant_{idx}_for_sell")
                # Wait for 'N | 出售' pill popup to animate open to the right of the selected slot
                self.input_sink.sleep(0.32)
                sell_x = sx + BTN_INFORMANT_SELL_OFFSET[0]
                sell_y = sy + BTN_INFORMANT_SELL_OFFSET[1]
                self.input_sink.click(sell_x, sell_y, reason=f"sell_informant_{idx}")
                self.input_sink.sleep(0.35)
                self._park_cursor_neutral()
                self._invalidate_ocr_shop_cache()
                # Always defer pop until next frame confirms HUD count decreased or clues increased (never blind-pop!)
                self._last_sell_idx = idx
                self._last_sell_owned_before = (
                    hud.informants_owned if hud.informants_owned is not None else len(self.informants)
                )
                self._last_sell_clues_before = clues
                return "shop_sell"
            # Sell attempt budget exhausted -> advance safely instead of looping
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("next_round"), y_min=860) or BTN_SHOP_NEXT_ROUND
            self.input_sink.click(btn[0], btn[1], reason="shop_next_round")
            self._in_shop = False
            self._reset_shop_settle_state(leaving_shop=True)
            self._reset_pending_data_leak()
            self.clue_ledger.on_leave_shop()
            return "shop_next_round"

        if dec.action == "buy" and 0 <= dec.slot_index < len(offers):
            off = offers[dec.slot_index]
            sx0, sy0, _, _ = SHOP_SLOT_BOXES[dec.slot_index]
            cx = sx0 + SHOP_BUY_CLICK_REL[0]
            cy = sy0 + SHOP_BUY_CLICK_REL[1]
            self.input_sink.click(cx, cy, reason=f"buy_slot_{dec.slot_index}_{off.card_id}")
            self._park_cursor_neutral()
            self._invalidate_ocr_shop_cache()
            self.clue_ledger.on_spend(off.price)
            # Defer committing hand_levels / informants until next frame verifies the buy actually succeeded!
            self._pending_buy_offer = off
            self._pending_buy_waits = 0
            self._pending_buy_clues_before = clues
            self._pending_buy_owned_before = hud.informants_owned
            self._pending_buy_seals_before = hud.seals_owned
            return "shop_buy"

        if dec.action == "reroll":
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("reroll"), y_min=860) or BTN_SHOP_REROLL
            self.input_sink.click(btn[0], btn[1], reason="shop_reroll")
            self._park_cursor_neutral()
            self._invalidate_ocr_shop_cache()
            self.clue_ledger.on_spend(self.reroll_cost)
            # Defer reroll_cost / rerolls_used increment until next frame confirms offers or clues changed!
            self._pending_reroll = True
            self._pending_reroll_clues_before = clues
            self._reset_shop_settle_state(leaving_shop=False)
            return "shop_reroll"

        btn = find_button_center(obs.ocr_lines, self._ui_keywords("next_round"), y_min=860) or BTN_SHOP_NEXT_ROUND
        self.input_sink.click(btn[0], btn[1], reason="shop_next_round")
        self._in_shop = False
        self._reset_shop_settle_state(leaving_shop=True)
        self._reset_pending_data_leak()
        self.clue_ledger.on_leave_shop()
        return "shop_next_round"

    def _confirm_hand_action(self) -> None:
        """Apply effects once after the game acknowledges the input, before reading new counters."""
        action = self._pending_action
        if action is None:
            return
        self._pending_action = None
        self._confirmed_action = action
        self._hand_wait_since = None
        self._selection_failures = 0
        if action.action == "discard":
            self.scoring.apply_discard(action.played, self.informants)
            if any(e.get("trigger") == "on_discard" for inst in self.informants
                   if (card := self.card_db.get(inst.card_id)) for e in card.effects):
                self.sync_tracker.growth_due = "all"
            self._round_discards_left = max(0, action.discards_before - 1)
            return

        infs = [inf.card_id for inf in self.informants]
        levels = ", ".join(f"{ht}={lv}" for ht, lv in self.hand_levels.items() if lv != 1)
        inf_state = []
        for inf in self.informants:
            state = inf.card_id + (f"/{inf.edition}" if inf.edition else "")
            if inf.scaled_chips or inf.scaled_mult or inf.scaled_mul_mult != 1:
                state += f"({inf.scaled_chips:g},{inf.scaled_mult:g},x{inf.scaled_mul_mult:g})"
            if inf.card_id.startswith("dyn_") and (card := self.card_db.get(inf.card_id)):
                # The cached description may include balances from a different instance.
                meta = rule_metadata(normalize_rule(card.effect_text.get("zh") or card.effect_text.get("en", "")))
                if meta:
                    state += f" [{card.display_name('zh')[:32]} {meta[0][:100]}]"
            inf_state.append(state)
        scoring_args = dict(
            held=list(action.held), plays_left=action.plays_before, discards_left=action.discards_before,
            consecutive_high_card=self.consecutive_high_card, deck_chaos_count=self.tracker.chaos_count,
            deck_insignia_types=self.tracker.insignia_type_count,
        )
        probe = None
        if self._level_recovery is not None:
            probe = LevelProbe(action, [inf.clone() for inf in self.informants], dict(self.hand_levels), scoring_args)
        br = self.scoring.score_play(
            list(action.played), hand_levels=self.hand_levels, informants=self.informants,
            mutate_informants=True, **scoring_args,
        )
        self._round_discards_left = action.discards_before + br.discards_gained
        self.sync_tracker.growth_due = "all"
        level = self.hand_levels.get(br.hand_type, 1)
        if br.hand_upgrade_triggered:
            ht = br.hand_upgrade_triggered
            self.hand_levels[ht] = self.hand_levels.get(ht, 1) + 1
        self._round_plays_left = max(0, action.plays_before - 1)
        self._round_plays_used += 1
        self.consecutive_high_card = self.consecutive_high_card + 1 if br.hand_type == "high_card" else 0
        self._pending_score_check = {
            "level_probe": probe,
            "score_before": action.score_before, "expected_score": br.total_score,
            "hand_type": br.hand_type, "round_num": self.current_round, "informants": infs,
            "cards": [f"{c.rank}:{c.suit[0]}" if not c.insignia else f"{c.rank}:{c.suit[0]}:{c.insignia}"
                      for c in action.played],
            "score_factors": f"Lv{level} {br.chips:g}×{br.mult:g}" + (f" [{levels}]" if levels else ""),
            "informant_state": inf_state,
        }

    def _observe_play_score(self, obs: FrameObservation, cur: int) -> None:
        if self._pending_score_check is None:
            return
        chk = self._pending_score_check
        self._pending_score_check = None
        actual_delta = cur - int(chk["score_before"])
        if actual_delta <= 0:
            return
        if self._level_recovery is not None and (probe := chk.get("level_probe")):
            hand = chk["hand_type"]
            level = self._level_recovery.observe(
                self.scoring, probe, hand, actual_delta, chk["expected_score"], self.hand_levels,
            )
            if level is not None:
                self.hand_levels[hand] = level
                self.log(f"[sync] 根据两手实得分校准牌型等级 {hand} → {level}")
        drift = self.sync_tracker.record_score_observation(
            expected_score=chk["expected_score"],
            actual_delta=actual_delta,
        )
        if drift.drifted:
            self.log(
                f"[sync] 得分预测偏差较大（预期 {drift.expected_score:.0f} vs 实测 {drift.actual_delta}，误差 {drift.rel_error:.0%}），已预约商店闭环校准"
            )
        if self.anomaly_collector is not None and self.anomaly_collector.enabled:
            try:
                self.anomaly_collector.record_score_prediction_drift(
                    expected_score=chk["expected_score"],
                    actual_delta=actual_delta,
                    frame_rgb=obs.frame_rgb,
                    ocr_lines=obs.ocr_lines,
                    round_num=chk["round_num"],
                    hand_type=chk["hand_type"],
                    informant_ids=chk["informants"],
                    cards_summary=chk["cards"],
                    score_factors=chk["score_factors"],
                    informant_state=chk["informant_state"],
                    locale=self.active_locale_key,
                )
            except Exception as exc:
                if not self._anomaly_error_logged:
                    self._anomaly_error_logged = True
                    self.log(f"[feedback] anomaly collector hook skipped: {exc}")

    def _finish_winning_hand(self, obs: FrameObservation) -> None:
        self._confirm_hand_action()
        # A winning play may go straight to the result screen without another deal.
        if self._round_target_cache and self._round_score_max >= self._round_target_cache:
            self._observe_play_score(obs, self._round_score_max)
        else:
            self._pending_score_check = None

    def _handle_in_game(self, obs: FrameObservation, hud: Any) -> str:
        if self._pending_action is not None and self._pending_action.acknowledged(hud):
            self._confirm_hand_action()
        if self._in_shop:
            self._in_shop = False
            self._reset_shop_settle_state(leaving_shop=True)
            self._reset_pending_data_leak()
            self.clue_ledger.on_leave_shop()
        if hud.total_rounds:
            self.total_rounds = hud.total_rounds
        if hud.score_target is not None and hud.score_target >= 100:
            # Lock the highest valid target read in this round (immune to single-frame OCR truncation)
            if self._round_target_cache is None or hud.score_target > self._round_target_cache:
                self._round_target_cache = hud.score_target
        vis_clues = read_clue_balance_visual(obs.frame_rgb, self.digit_bank)
        if vis_clues is not None:
            self.clue_ledger.observe_ocr(vis_clues)
        score_cur_eff = hud.score_current
        if score_cur_eff is not None and score_cur_eff > self._round_score_max:
            if self._last_play_ts > 0.0:
                self._last_score_change_ts = time.monotonic()
            self._round_score_max = score_cur_eff
        cur = max(self._round_score_max, score_cur_eff or 0)
        if hud.plays_left is not None:
            self._round_plays_left = hud.plays_left
        if hud.discards_left is not None:
            self._round_discards_left = hud.discards_left
        plays_left = self._round_plays_left
        discards_left = self._round_discards_left
        target_eff = self._round_target_cache if self._round_target_cache is not None else hud.score_target
        self._reconcile_difficulty_invariants(self.current_round, self.total_rounds, target_eff)
        self._emit_telemetry(
            screen_state="in_game",
            score_current=cur if (score_cur_eff is not None or self._round_score_max > 0) else self._last_telemetry.get("score_current"),
            score_target=target_eff if target_eff is not None else self._last_telemetry.get("score_target"),
            plays_left=plays_left,
            discards_left=discards_left,
        )

        # The old hand can stay visible throughout final scoring. Never reset, discard
        # or play from it, even if the next OCR sample loses the remaining-play label.
        if plays_left <= 0:
            now = time.monotonic()
            if self._no_plays_since is None:
                self._no_plays_since = now
            elif not self.cfg.dry_run and now - self._no_plays_since >= self.cfg.post_play_timeout_s:
                self.log("[play] 出牌次数已用尽，等待结算超时，停止操作")
                self._emit_telemetry(screen_state="stopped_unconfirmed", last_outcome="stopped_unconfirmed")
                return "stopped_unconfirmed"
            return "waiting_round_end"
        self._no_plays_since = None

        if obs.frame_rgb is None:
            return "waiting_frame"
        # Wait cleanly while score counter is actively rolling up from our previous play
        if (
            not self.cfg.dry_run
            and self._last_play_ts > 0.0
            and self._last_score_change_ts > 0.0
            and (time.monotonic() - self._last_score_change_ts) < 1.2
        ):
            return "waiting_scoring_animation"
        vis_cards, meta = self.hand_reader.read_hand(obs.frame_rgb, expected_count=hud.hand_count)
        if meta.get("layout") == "selected":
            # Selection outside our synchronous click/verify operation belongs to the player.
            if self._pending_action is None:
                self._hand_wait_since = None
                return "waiting_manual_selection"
            return "waiting_action_confirmation"
        if not vis_cards or meta.get("layout") != "clean":
            self._stable_small_hand_sig = None
            self._stable_small_hand_ticks = 0
            return "waiting_clean_hand"

        if hud.hand_count is not None and len(vis_cards) != hud.hand_count:
            self._stable_small_hand_sig = None
            self._stable_small_hand_ticks = 0
            return "waiting_hand_deal"
        mods = self.scoring.active_rules(self.informants)
        base_max = max(5, self.opponent.hand_size + int(mods.get("hand_size_delta", 0)))
        expected_max = hud.hand_max if (hud.hand_max is not None and 5 <= hud.hand_max <= 14) else base_max
        deck_has_cards = (hud.deck_left is None) or (hud.deck_left > 0)
        clean_geom = meta.get("geom")
        small_hand_sig = (
            (len(vis_cards), int(clean_geom.get("left", 0)), int(clean_geom.get("right", 0)))
            if clean_geom
            else (len(vis_cards), 0, 0)
        )
        if len(vis_cards) >= expected_max:
            self._stable_small_hand_sig = None
            self._stable_small_hand_ticks = 0
        else:
            if deck_has_cards and (
                (hud.hand_count is not None and hud.hand_count < expected_max)
                or len(vis_cards) < expected_max
            ):
                # Bounded escape hatch if OCR dropped '0/52' (deck_left is None) on a genuine endgame small hand
                if hud.deck_left is None and (hud.hand_count is None or len(vis_cards) == hud.hand_count):
                    prev_sig = self._stable_small_hand_sig
                    if (
                        prev_sig is not None
                        and prev_sig[0] == small_hand_sig[0]
                        and abs(prev_sig[1] - small_hand_sig[1]) <= 6
                        and abs(prev_sig[2] - small_hand_sig[2]) <= 6
                    ):
                        self._stable_small_hand_ticks += 1
                    else:
                        self._stable_small_hand_sig = small_hand_sig
                        self._stable_small_hand_ticks = 1
                    if self._stable_small_hand_ticks < 4:
                        return "waiting_hand_deal"
                else:
                    self._stable_small_hand_sig = None
                    self._stable_small_hand_ticks = 0
                    return "waiting_hand_deal"
            self._stable_small_hand_sig = None
            self._stable_small_hand_ticks = 0

        if self._pending_action is not None:
            if not self._pending_action.replacement_dealt(hud, vis_cards):
                return "waiting_action_confirmation"
            self._confirm_hand_action()
            plays_left, discards_left = self._round_plays_left, self._round_discards_left
            if plays_left <= 0:
                return "waiting_round_end"

        # A counter may update while the previous hand is still on the table.
        previous = self._confirmed_action
        same_deal = previous is not None and previous.same_deal(hud, vis_cards)
        if self._pending_score_check is not None and (not same_deal or cur > self._pending_score_check["score_before"]):
            self._observe_play_score(obs, cur)

        if same_deal:
            return "waiting_hand_deal"
        self._confirmed_action = None

        # Reconcile in-combat Informant count & purple hourglass Fated icons directly against live screen
        if not self.cfg.dry_run:
            trimmed_or_missing, newly_fated = self.sync_tracker.reconcile_combat_count(
                self.informants,
                hud.informants_owned,
                obs.frame_rgb,
            )
            if trimmed_or_missing:
                self.log(
                    f"[sync] 战斗界面校准知情者状态（原因：{self.sync_tracker.resync_reason}，当前内存 {len(self.informants)} 张）"
                )
            if newly_fated > 0:
                self.log(f"[sync] 战斗界面视觉同步了 {newly_fated} 张宿命知情者标记")

        known_slots = [i for i, c in enumerate(vis_cards) if c.rank != "?"]
        if not known_slots:
            return "waiting_clean_hand"
        playing_cards = [
            PlayingCard(rank=c.rank, suit=c.suit, uid=c.slot, insignia=getattr(c, "insignia", None))
            for c in (vis_cards[i] for i in known_slots)
        ]
        self.tracker.mark_observed_hand(playing_cards)

        target_verified = target_eff is not None and target_eff >= 100
        target = target_eff if target_verified else self._estimate_next_threshold(self.current_round)
        if target_verified and score_cur_eff is not None and score_cur_eff >= target:
            # Already beat verified target score; wait cleanly for victory banner instead of burning an extra play!
            return "waiting_victory"

        if refreshed := self._refresh_growth(obs, hud, in_shop=False):
            return refreshed

        rstate = RoundState(
            hand=playing_cards,
            deck_remaining=list(self.tracker.remaining),
            hand_levels=self.hand_levels,
            informants=self.informants,
            score_current=cur,
            score_target=target,
            plays_left=plays_left,
            discards_left=discards_left,
            round_num=self.current_round,
            total_rounds=self.total_rounds,
            clues=self.clue_ledger.current or 0,
            opponent=self.opponent,
            difficulty=self._effective_difficulty_tier(),
            consecutive_high_card=self.consecutive_high_card,
            lagers_used=self.lagers_used,
            seals_used=self.seals_used,
            deck_chaos_count=self.tracker.chaos_count,
            deck_insignia_types=self.tracker.insignia_type_count,
            score_target_verified=target_verified,
        )
        decision = self.play_planner.choose_action(rstate, rng=self._rng)
        chosen_slots = tuple(known_slots[i] for i in decision.indices)
        cards_summary = [f"{vis_cards[i].rank}:{vis_cards[i].suit[0]}" for i in chosen_slots]
        if self.cfg.dry_run:
            play_key = f"{self.current_round}|{cur}|{plays_left}|{discards_left}|{decision.action}|{cards_summary}"
            if play_key != self._last_dry_play_log_key:
                self._last_dry_play_log_key = play_key
                self.log(f"[play R{self.current_round}] [提示] {decision.action} idx={list(chosen_slots)} cards={cards_summary} ({decision.reason})")
        else:
            self.log(
                f"[play R{self.current_round}] {decision.action} idx={list(chosen_slots)} "
                f"cards={cards_summary} "
                f"({decision.reason})"
            )
        selected_set = set(chosen_slots)
        self._emit_telemetry(
            screen_state="in_game",
            score_current=cur,
            score_target=target,
            plays_left=plays_left,
            discards_left=discards_left,
            hand=[
                {
                    "slot": c.slot,
                    "rank": c.rank,
                    "suit": c.suit,
                    "insignia": getattr(c, "insignia", None),
                    "selected": i in selected_set,
                }
                for i, c in enumerate(vis_cards)
            ],
            last_decision={
                "action": decision.action,
                "reason": decision.reason,
                "hand_type": decision.hand_type,
                "expected_score": round(float(decision.expected_score), 1) if decision.expected_score is not None else None,
            },
        )

        # Revalidate the deal and physical slots after planning, before moving the mouse.
        clean_geom = meta.get("geom")
        if (
            not self.cfg.dry_run
            and clean_geom
            and callable(getattr(self.frame_source, "capture_rgb", None))
        ):
            fresh_rgb = self._capture_fast_rgb()
            fresh_cards, fresh_meta = (self.hand_reader.read_hand(fresh_rgb, expected_count=len(vis_cards))
                                       if fresh_rgb is not None else (None, {}))
            fresh_geom = fresh_meta.get("geom")
            if (
                not fresh_cards or hand_signature(fresh_cards) != hand_signature(vis_cards)
                or fresh_meta.get("layout") != "clean" or fresh_geom is None
                or fresh_geom.get("layout") != "clean"
                or fresh_geom.get("estimated_count") != clean_geom.get("estimated_count")
                or abs(int(fresh_geom.get("left", 0)) - int(clean_geom.get("left", 0))) > 14
                or abs(int(fresh_geom.get("right", 0)) - int(clean_geom.get("right", 0))) > 14
            ):
                self.log(
                    "[verify] 手牌内容或位置发生变化，取消点击并重新识别"
                )
                self._park_cursor_neutral()
                return "waiting_hand_stable"

        # Click each selected card with configurable inter-click pacing (no fake sleeps in dry-run)
        card_gap_s = 0.0 if self.cfg.dry_run else max(0.0, min(0.6, self.cfg.click_delay_ms / 1000.0))
        for idx in chosen_slots:
            if not self.cfg.dry_run and self._selection_interrupted():
                self.log("[verify] 选牌期间游戏失焦或收到停止信号，安全中止本次出牌")
                return "paused_unfocused"
            card = vis_cards[idx]
            self.input_sink.click(card.center_x, card.center_y, reason=f"select_card_{idx}_{card.rank}_{card.suit}")
            if card_gap_s > 0.0:
                self.input_sink.sleep(card_gap_s)

        # Hover-zoom guard: move cursor to neutral table area so hovered card drops back to normal scale
        self._park_cursor_neutral()

        # Visual post-click verification: catch missed/extra clicks & repair before confirming!
        should_verify = (
            bool(self.cfg.verify_card_selection)
            and (not self.cfg.dry_run)
            and bool(clean_geom)
            and callable(getattr(self.frame_source, "capture_rgb", None))
        )
        if should_verify:
            settle_s = max(0.16, card_gap_s + 0.08)
            self.input_sink.sleep(settle_s)
            max_retries = max(0, int(self.cfg.max_selection_retries))
            for attempt in range(max_retries + 1):
                if self._selection_interrupted():
                    self.log("[verify] 选牌校验期间游戏失焦或收到停止信号，安全中止本次出牌")
                    return "paused_unfocused"
                after_rgb = self._capture_fast_rgb()
                if after_rgb is None:
                    # Fail-closed: never confirm an unverified play when capture fails!
                    self.log("[verify] 选牌后快速截屏失败，拒绝盲目出牌并等待重读")
                    return "waiting_clean_hand"
                actual_sel, _ = self.hand_reader.detect_selected_slots(
                    after_rgb,
                    clean_geom,
                    len(vis_cards),
                    baseline_rgb=obs.frame_rgb,
                )
                if actual_sel == selected_set:
                    if attempt > 0:
                        self.log(f"[verify] 选牌补正成功（第 {attempt} 次重试，已准确选中 {sorted(actual_sel)}）")
                    break
                # Never toggle a slot the planner deliberately excluded, or cancel an unrelated selection.
                if (actual_sel.difference(known_slots)
                        or (actual_sel and not actual_sel.intersection(selected_set))
                        or actual_sel > selected_set):
                    return "waiting_manual_selection"
                # Guard: if hand already left screen (e.g. user manually played), abort instead of clicking Victory/Shop
                if not self.hand_reader.hand_still_present(after_rgb, clean_geom):
                    self.log("[verify] 手牌区域已离开牌桌，取消补点并等待下一帧")
                    return "waiting_clean_hand"
                if attempt < max_retries:
                    missing = sorted(selected_set - actual_sel)
                    extra = sorted(actual_sel - selected_set)
                    self.log(
                        f"[verify] 选牌校验不一致：目标={sorted(selected_set)} 实测={sorted(actual_sel)}，"
                        f"先取消误选={extra} 再补点={missing}（重试 {attempt + 1}/{max_retries}）"
                    )
                    repair_gap_s = max(card_gap_s, 0.14)
                    # Deselect extra cards FIRST so 5-card selection cap never blocks selecting missing cards!
                    for e_idx in extra:
                        if self._selection_interrupted():
                            self.log("[verify] 取消误选期间游戏失焦或收到停止信号，安全中止")
                            return "paused_unfocused"
                        ec = vis_cards[e_idx]
                        self.input_sink.click(ec.center_x, max(100, ec.center_y - 35), reason=f"repair_deselect_card_{e_idx}")
                        self.input_sink.sleep(repair_gap_s)
                    for m_idx in missing:
                        if self._selection_interrupted():
                            self.log("[verify] 补点期间游戏失焦或收到停止信号，安全中止")
                            return "paused_unfocused"
                        mc = vis_cards[m_idx]
                        self.input_sink.click(mc.center_x, mc.center_y, reason=f"repair_select_card_{m_idx}")
                        self.input_sink.sleep(repair_gap_s)
                    self._park_cursor_neutral()
                    self.input_sink.sleep(settle_s + 0.06)
                else:
                    if not actual_sel:
                        self.log("[verify] 未检测到选牌生效，重新读取手牌")
                        return "in_game_selection_missed"
                    if actual_sel - selected_set:
                        return "waiting_manual_selection"
                    self.log(
                        f"[verify] 连续 {max_retries + 1} 次选牌校验未通过"
                        f"（目标={sorted(selected_set)} 实测={sorted(actual_sel)}），拒绝错误出牌并重置选区"
                    )
                    btn_reset = (
                        find_button_center(obs.ocr_lines, self._ui_keywords("reset"), y_min=740, y_max=900)
                        or BTN_RESET_HAND
                    )
                    self.input_sink.click(btn_reset[0], btn_reset[1], reason="reset_failed_selection")
                    return "in_game_select_reset"

        if card_gap_s > 0.0:
            self.input_sink.sleep(min(0.25, max(0.08, card_gap_s)))

        if not self.cfg.dry_run and self._selection_interrupted():
            self.log("[verify] 确认出牌前游戏失焦或收到停止信号，安全中止本次出牌")
            return "paused_unfocused"

        discard = decision.action == "discard"
        control = "discard" if discard else "play"
        btn = find_button_center(obs.ocr_lines, self._ui_keywords(control), y_min=600, y_max=760)
        btn = btn or (BTN_DISCARD if discard else BTN_PLAY)
        self.input_sink.click(*btn, reason=f"confirm_{control}")
        if not self.cfg.dry_run:
            selected_indices = set(decision.indices)
            self._pending_action = PendingHandAction(
                control, cur, plays_left, discards_left, hud.deck_left, hand_signature(vis_cards),
                tuple(playing_cards[i] for i in decision.indices),
                tuple(c for i, c in enumerate(playing_cards) if i not in selected_indices),
                time.monotonic(),
            )
            if not discard:
                self._last_play_ts = self._pending_action.sent_at
                self._last_play_lethal = decision.expected_score is not None and cur + decision.expected_score >= target
            self._hand_wait_since = self._pending_action.sent_at
        self._park_cursor_neutral()
        return f"in_game_{control}"

    def _replay_enabled(self) -> bool:
        return self.replay_recorder is not None and bool(getattr(self.replay_recorder, "enabled", False))

    def _replay_always_dump(self) -> bool:
        if not self._replay_enabled():
            return False
        cfg = getattr(self.replay_recorder, "config", None)
        return bool(getattr(cfg, "always_dump", False))

    def _safe_replay_dump(self, reason: str, **meta: Any) -> Path | None:
        if not self._replay_enabled():
            return None
        try:
            dump_meta = {
                "opponent_id": self.opponent.id,
                "difficulty": self.cfg.difficulty,
                "round_num": self.current_round,
                "total_rounds": self.total_rounds,
                "last_state": self._last_telemetry.get("screen_state", ""),
                "last_outcome": self._last_telemetry.get("last_outcome", ""),
                **meta,
            }
            out_path = self.replay_recorder.dump(reason, meta=dump_meta)
            if out_path is not None:
                self.log(f"[replay] 已保存回放录像 ({reason}): {out_path}")
            return out_path
        except Exception as exc:
            if not self._replay_error_logged:
                self._replay_error_logged = True
                self.log(f"[replay] 回放录像写入跳过: {exc}")
            return None

    def _record_replay_tick_after_step(self, outcome: str, *, trigger_dumps: bool = True) -> None:
        actions = self._recording_sink.consume_tick_actions() if self._recording_sink is not None else []
        obs = self._tick_obs
        state = self._tick_state or "unknown"
        self._tick_obs = None
        self._tick_state = None
        if not self._replay_enabled() or obs is None:
            return
        try:
            tel = self._last_telemetry
            self.replay_recorder.record_tick(
                frame_rgb=obs.frame_rgb,
                ocr_lines=obs.ocr_lines,
                screen_state=state,
                outcome=outcome,
                round_num=self.current_round,
                total_rounds=self.total_rounds,
                opponent_id=self.opponent.id,
                difficulty=self.cfg.difficulty,
                locale=self.active_locale_key,
                score_current=tel.get("score_current"),
                score_target=tel.get("score_target"),
                plays_left=tel.get("plays_left"),
                discards_left=tel.get("discards_left"),
                clues=tel.get("clues"),
                actions=actions,
                decision=tel.get("last_decision"),
            )
        except Exception as exc:
            if not self._replay_error_logged:
                self._replay_error_logged = True
                self.log(f"[replay] 回放帧记录跳过: {exc}")

        if not trigger_dumps:
            return
        if state in ("round_banner", "in_game", "level_select"):
            self._replay_failure_dumped = False
        if outcome == "stopped_unconfirmed":
            if state == "failure":
                self._replay_failure_dumped = True
            self._safe_replay_dump("stopped_unconfirmed")
            self._replay_dumped_on_last_tick = True
        elif state == "failure" or outcome == "stopped_failure":
            if not self._replay_failure_dumped:
                self._replay_failure_dumped = True
                dump_reason = "stopped_failure" if outcome == "stopped_failure" else "failure"
                self._safe_replay_dump(dump_reason)
                self._replay_dumped_on_last_tick = True

    def _check_hand_progress(self, outcome: str) -> str:
        if outcome in ("waiting_manual_selection", "waiting_action_confirmation"):
            self._emit_telemetry(screen_state=outcome)
        if self.cfg.dry_run:
            return outcome
        if outcome in ("paused_unfocused", "paused_menu", "waiting_manual_selection"):
            self._hand_wait_since = None
            return outcome
        if outcome in SELECTION_FAILURES:
            self._selection_failures += 1
        if outcome not in WAIT_REASONS:
            return outcome
        now = time.monotonic()
        if self._hand_wait_since is None:
            self._hand_wait_since = now
        if self._selection_failures < 3 and now - self._hand_wait_since < self.cfg.post_play_timeout_s:
            return outcome
        self.log(f"[verify] {WAIT_REASONS[outcome]}，已停止操作")
        if self.anomaly_collector is not None and self.anomaly_collector.enabled and self._tick_obs is not None:
            try:
                self.anomaly_collector.record_hand_stall(
                    reason=outcome, frame_rgb=self._tick_obs.frame_rgb, round_num=self.current_round,
                    hand_count=parse_hud_snapshot(self._tick_obs.ocr_lines).hand_count, locale=self.active_locale_key,
                )
            except Exception as exc:
                self.log(f"[feedback] 未能保存手牌异常（{exc}）")
        self._emit_telemetry(screen_state="stopped_unconfirmed", last_outcome="stopped_unconfirmed")
        return "stopped_unconfirmed"

    def step_once(self) -> str:
        """Execute a single perceive -> decide -> act cycle. Ideal entry point for Seam 2 tests."""
        if self._recording_sink is not None:
            self._recording_sink.begin_tick()
        self._tick_obs = None
        self._tick_state = None
        self._replay_dumped_on_last_tick = False
        try:
            outcome = self._check_hand_progress(self._step_once_inner())
        except UnsupportedViewport as exc:
            self._no_plays_since = None
            self._hand_wait_since = None
            if self._last_telemetry.get("blocked_size") != exc.size:
                if self.active_locale_key == "en_US":
                    self.log(f"[viewport] {exc} · Paused until a 16:9 picture is visible. Try 1920×1080 or 1280×720.")
                else:
                    self.log(f"[viewport] {exc} 未检测到 16:9 画面，已暂停。请将游戏设为 1920×1080 或 1280×720。")
            self._emit_telemetry(screen_state="paused_aspect", blocked_size=exc.size, verified_size=None)
            if self._recording_sink is not None:
                self._recording_sink.consume_tick_actions()
            return "paused_aspect"
        except FocusLost:
            self._no_plays_since = None
            self._hand_wait_since = None
            self.log("[focus] game window lost focus during step; pausing gracefully (not stealing focus)")
            self._emit_telemetry(screen_state="paused_unfocused")
            if self._recording_sink is not None:
                self._recording_sink.consume_tick_actions()
            return "paused_unfocused"
        except (InterruptedError, FailsafeTriggered):
            if self._recording_sink is not None:
                self._recording_sink.consume_tick_actions()
            raise
        except Exception as exc:
            if self._tick_obs is not None:
                self._record_replay_tick_after_step(
                    f"exception:{type(exc).__name__}",
                    trigger_dumps=False,
                )
            elif self._recording_sink is not None:
                self._recording_sink.consume_tick_actions()
            raise
        else:
            if outcome == "paused_unfocused":
                self._no_plays_since = None
            self._record_replay_tick_after_step(outcome, trigger_dumps=True)
            return outcome
        finally:
            self._tick_obs = None
            self._tick_state = None

    def _step_once_inner(self) -> str:
        self.input_sink.check_failsafe()
        if not self.input_sink.is_game_focused():
            self.log("[focus] game window is not focused; pausing gracefully (not stealing focus)")
            self._emit_telemetry(screen_state="paused_unfocused")
            self.input_sink.sleep(self.cfg.poll_interval_s)
            return "paused_unfocused"

        ocr_lang = self._active_locale().ocr_language
        try:
            obs = self.frame_source.capture(ocr_lang)
        except TimeoutError:
            self._consecutive_ocr_timeouts += 1
            if self._consecutive_ocr_timeouts <= 2:
                self.log(f"[ocr] OCR 识别超时 ({self._consecutive_ocr_timeouts}/2)，已重启工作进程并重试")
                return "ocr_timeout_retry"
            raise
        self._consecutive_ocr_timeouts = 0
        if self._selection_interrupted():
            self.log("[focus] 截屏/OCR 期间游戏失焦或收到停止信号，丢弃本帧")
            self._emit_telemetry(screen_state="paused_unfocused")
            return "paused_unfocused"
        if obs.viewport is not None:
            self._last_telemetry.update(blocked_size=None, verified_size=(obs.viewport.client_width, obs.viewport.client_height))
        self._tick_obs = obs
        self._tick_state = "unknown"

        if self.cfg.locale == "auto" and obs.ocr_lines:
            self.active_locale_key = detect_locale_from_ocr(obs.ocr_lines, self.locales, current=self.active_locale_key)
        elif self.cfg.locale in self.locales:
            self.active_locale_key = self.cfg.locale

        has_hand = False
        if obs.frame_rgb is not None:
            has_hand = self.hand_reader.detect_hand_geometry(obs.frame_rgb) is not None

        state = classify_screen_state(
            obs.ocr_lines, self.locale_list, has_hand_cards=has_hand,
            confirmed_clear=self._confirmed_clear_summary and not self._in_defeat_settlement,
        )
        prior_panel = self._visual_round_panel
        self._visual_round_panel = None
        if state == "unknown" and not has_hand and obs.frame_rgb is not None:
            if has_shop_layout(obs.frame_rgb):
                state = "shop"
            elif panel := plain_round_panel(obs.frame_rgb):
                self._visual_round_panel = panel
                if panel != prior_panel:
                    return "waiting_round_panel"
                state = panel
        # P0-2 guard: If WinRT drops stylized '竞秘失败' on post-claim 2-button defeat screen,
        # keep routing through defeat settlement unless explicit First-Clear marker is present.
        if state == "clear_first_reward" and self._in_defeat_settlement:
            ocr_compact = re.sub(r"\s+", "", " ".join((ln.get("text") or "") for ln in obs.ocr_lines)).lower()
            has_first_clear_kw = any(
                re.sub(r"\s+", "", kw).lower() in ocr_compact
                for kw in self._ui_keywords("first_clear")
                if kw
            )
            if not has_first_clear_kw:
                state = "failure"
        hud = parse_hud_snapshot(obs.ocr_lines, screen_state=state)
        # The same stray menu label can persist for the entire score animation.
        # Only consecutive frames containing a usable menu control count as a return.
        previous = self._post_play_navigation
        self._post_play_navigation = None
        if self._in_active_run and self._last_play_ts > 0:
            if state in ("opponent_select", "level_select"):
                action = "challenge" if state == "opponent_select" else "start_game"
                button = find_button_center(obs.ocr_lines, self._ui_keywords(action), x_min=1100, y_min=850)
                if has_hand or not button:
                    return "waiting_scoring_animation"
                self._post_play_navigation = state
                if previous != state:
                    return "waiting_scoring_animation"
            elif state == "round_banner" and hud.round_num == self.current_round:
                return "waiting_scoring_animation"
        self._tick_obs = obs
        self._tick_state = state
        if not self.cfg.dry_run and state in (
            "round_banner",
            "in_game",
            "shop",
            "victory",
            "finale_choice",
            "clear_summary",
            "clear_rewards",
            "clear_first_reward",
            "failure",
        ):
            self._session_run_entered = True
        if self.anomaly_collector is not None and self.anomaly_collector.enabled:
            try:
                self.anomaly_collector.observe_screen_state(
                    state,
                    obs.frame_rgb,
                    obs.ocr_lines,
                    round_num=self.current_round,
                    locale=self.active_locale_key,
                )
            except Exception as exc:
                if not self._anomaly_error_logged:
                    self._anomaly_error_logged = True
                    self.log(f"[feedback] anomaly collector hook skipped: {exc}")
        if self._retry_pending:
            if state in ("in_game", "level_select", "opponent_select") or (
                state == "round_banner" and hud.round_num in (None, 1)
            ):
                self._retry_pending = False
                self._retry_ticks = 0
                self.reset_run_state()
            elif state != "stamina_popup":
                self._retry_ticks += 1
                if self._retry_ticks >= 12:
                    self.log("[progress] 未确认进入新局，停止重复挑战")
                    self._emit_telemetry(screen_state="stopped_unconfirmed", last_outcome="stopped_unconfirmed")
                    return "stopped_unconfirmed"
                return "waiting_retry"
        if hud.informants_max is not None and 1 <= hud.informants_max <= 12:
            self._hud_informants_max = hud.informants_max
        ft_pair = parse_free_time(obs.ocr_lines)
        if ft_pair is not None:
            self._free_time_remaining = ft_pair[0]
        pending_claim = self._check_pending_claim(state, obs.ocr_lines, ft_pair[0] if ft_pair else None)
        if pending_claim:
            return pending_claim
        if state != "failure":
            self._retry_layout_ticks = 0
        if state != "in_game":
            if self._pending_action is None:
                self._hand_wait_since = None
            self._no_plays_since = None
            self._stable_small_hand_sig = None
            self._stable_small_hand_ticks = 0
        if state != "stamina_popup":
            self._stamina_popup_retries = 0
        if state != "opponent_select":
            self._opponent_switch_attempts = 0
        if state != "shop":
            self._shop_clues_unreadable_ticks = 0
            self._reset_shop_settle_state(leaving_shop=True)
            self._reset_pending_data_leak()
        if state in ("in_game", "round_banner", "level_select", "opponent_select"):
            self._reset_settlement_claim_state()
        if state in ("victory", "finale_choice", "shop", "clear_rewards"):
            self._in_defeat_settlement = False
        if state in ("level_select", "round_banner"):
            detected = detect_opponent_from_ocr(obs.ocr_lines)
            if state == "level_select" and self._menu_opponent_confirmed is not None:
                if (detected is not None and detected != self.cfg.opponent_id) or (
                    detected is None and not self._menu_opponent_confirmed
                ):
                    target_name = opponent_name_zh(self.rules, self.cfg.opponent_id)
                    actual_name = opponent_name_zh(self.rules, detected)
                    self.log(f"[nav] 选关页无法确认目标对手 {target_name}（识别到 {actual_name}），停止开局")
                    self._emit_telemetry(screen_state="stopped_unconfirmed", last_outcome="opponent_select_mismatch")
                    return "opponent_select_mismatch"
                if detected == self.cfg.opponent_id:
                    self._menu_opponent_confirmed = True
                # A confirmed challenge is sufficient when the next page omits the name.
                detected = self.cfg.opponent_id
            self._sync_detected_opponent_and_lounge(obs.ocr_lines, state, detected, total_rounds_hint=hud.total_rounds)
        if state in ("victory", "finale_choice", "shop", "clear_rewards"):
            self._finish_winning_hand(obs)
        if hud.round_num:
            if hud.round_num == 1 and self.current_round > 1:
                # Guard against single-frame OCR digit drop ('11/12' -> '1/12'): require explicit Round-1 target <= 300!
                corroborated_r1 = (
                    hud.score_target is not None
                    and hud.score_target <= 300
                    and (
                        state == "round_banner"
                        or (state == "in_game" and hud.informants_owned == 0)
                    )
                )
                if corroborated_r1:
                    self.reset_run_state()
                    self.current_round = 1
            elif hud.round_num != self.current_round:
                if hud.round_num == self.current_round + 1:
                    self._finish_winning_hand(obs)
                self._reset_round_trackers()
                self.current_round = hud.round_num
        if hud.total_rounds:
            self.total_rounds = hud.total_rounds
        if state in ("in_game", "round_banner") and hud.score_target is not None and hud.score_target >= 100:
            if self._round_target_cache is None or hud.score_target > self._round_target_cache:
                self._round_target_cache = hud.score_target
        if state in ("in_game", "round_banner"):
            self._reconcile_difficulty_invariants(
                self.current_round,
                self.total_rounds,
                self._round_target_cache if self._round_target_cache is not None else hud.score_target,
            )
        self._emit_telemetry(
            screen_state=state,
            score_current=hud.score_current if hud.score_current is not None else self._last_telemetry.get("score_current"),
            score_target=self._round_target_cache if self._round_target_cache is not None else (
                hud.score_target if hud.score_target is not None else self._last_telemetry.get("score_target")
            ),
            plays_left=hud.plays_left if hud.plays_left is not None else self._last_telemetry.get("plays_left"),
            discards_left=hud.discards_left if hud.discards_left is not None else self._last_telemetry.get("discards_left"),
        )

        if state == "paused_menu":
            return "paused_menu"

        if state == "finale_choice":
            self._saw_clear_victory = True
            self._apply_round_end_informant_scaling()
            gain = parse_victory_clue_gain(obs.ocr_lines)
            if gain is None:
                gain = read_victory_clue_gain_visual(obs.frame_rgb, self.digit_bank)
            self.clue_ledger.on_victory_gain(gain)
            if self.cfg.enter_finale:
                btn = find_button_center(obs.ocr_lines, self._ui_keywords("scarlet_finale"), y_min=860) or BTN_FINALE_CONTINUE
                self.input_sink.click(btn[0], btn[1], reason="finale_choice_continue")
                return "finale_continue"
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("tally"), y_min=860) or BTN_FINALE_TALLY
            self.input_sink.click(btn[0], btn[1], reason="finale_choice_tally")
            self._confirmed_clear_summary = True
            return "finale_tally"

        if state == "victory":
            if self.current_round >= self.total_rounds:
                self._saw_clear_victory = True
            self._apply_round_end_informant_scaling()
            self._round_score_max = 0
            gain = parse_victory_clue_gain(obs.ocr_lines)
            if gain is None:
                gain = read_victory_clue_gain_visual(obs.frame_rgb, self.digit_bank)
            self.clue_ledger.on_victory_gain(gain)
            self.input_sink.click(BTN_CONTINUE[0], BTN_CONTINUE[1], reason="victory_continue")
            return "victory_continue"

        if state == "round_banner":
            # Only a confirmed round change resets the score. Fading HUDs can look like banners.
            self.input_sink.click(BTN_CONTINUE[0], BTN_CONTINUE[1], reason="banner_continue")
            return "banner_continue"

        if state == "modal_confirm":
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("confirm"), y_min=850) or (960, 1010)
            self.input_sink.click(btn[0], btn[1], reason="modal_confirm")
            return "modal_confirm"

        if state == "shop":
            self._round_score_max = 0
            return self._handle_shop(obs, hud)

        if state == "in_game":
            self._in_active_run = True
            return self._handle_in_game(obs, hud)

        if state == "clear_summary":
            if self.cfg.dry_run:
                return "clear_summary_dry"
            summary_txt = " ".join(normalize_text(ln.get("text") or "") for ln in obs.ocr_lines)
            explicit_win = has_clear_heading(summary_txt)
            explicit_loss = "失败" in summary_txt or bool({"defeat", "failed"} & set(summary_txt.split()))
            final_target_reached = (
                self._in_active_run and self.current_round == self.total_rounds
                and self._round_target_cache is not None and self._round_target_cache > 0
                and self._round_score_max >= self._round_target_cache
            )
            if final_target_reached and not explicit_loss:
                self._finish_winning_hand(obs)
            self._confirmed_clear_summary = not explicit_loss and (
                explicit_win or final_target_reached or self._confirmed_clear_summary
            )
            if self._in_active_run:
                if (self._saw_clear_victory or self._confirmed_clear_summary) and not explicit_loss:
                    self._stage_failures = 0
                    self._in_defeat_settlement = False
                else:
                    self._stage_failures += 1
                    self._in_defeat_settlement = True
                self._in_active_run = False
            elif explicit_win and not explicit_loss:
                self._in_defeat_settlement = False
            elif explicit_loss:
                self._in_defeat_settlement = True
            self.input_sink.click(BTN_CONTINUE[0], BTN_CONTINUE[1], reason="clear_summary_continue")
            return "clear_summary_continue"

        if state == "stamina_popup":
            if self.cfg.dry_run:
                return "stamina_popup_dry"
            # Ironclad guard: NEVER spend crystals/items to refill Free Time!
            self._stamina_exhausted = True
            self._expected_post_claim_ft = None
            self._stamina_popup_retries += 1
            if self._stamina_popup_retries > 3:
                self.log("[stamina] 补充/确认弹窗连续 3 次未能关闭，已安全停机（绝不点确定）")
                self._emit_telemetry(screen_state="stamina_done", last_outcome="stopped_stamina_empty")
                return "stopped_stamina_empty"
            self.log("[stamina] 检测到空闲行程不足/确认弹窗，绝不花结晶补充，立即取消并停止领奖")
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("cancel"), y_min=450) or BTN_MODAL_CANCEL
            self.input_sink.click(btn[0], btn[1], reason="stamina_popup_cancel")
            return "stamina_popup_cancel"

        if state == "clear_rewards":
            if self.cfg.dry_run:
                return "clear_rewards_dry"
            if self._want_claim_rewards():
                info = parse_reward_claim_info(obs.ocr_lines)
                ft = info["free_time"]
                cost = info["cost"]
                if ft is not None and ft < 5:
                    self._stamina_exhausted = True
                    self.log(f"[stamina] 剩余空闲行程仅 {ft}/300（不足 5 点），停止领奖并跳过")
                    btn = find_button_center(obs.ocr_lines, ["跳过", "Skip", "退出", "Exit"], y_min=880) or BTN_SKIP_REWARD
                    self.input_sink.click(btn[0], btn[1], reason="clear_rewards_skip_empty")
                    return "clear_rewards_skip_empty"
                # Fail-closed when Free Time or batch cost cannot be read cleanly
                if ft is None or cost is None:
                    self._reward_unreadable_ticks += 1
                    if self._reward_unreadable_ticks <= 2:
                        self.log(f"[stamina] 领奖页体力或消耗暂未读清（ft={ft}, cost={cost}），等待重读")
                        return "clear_rewards_wait_ocr"
                    self.log(f"[stamina] 连续未读清体力/消耗（ft={ft}, cost={cost}），安全回退为跳过以防误触弹窗")
                    btn = find_button_center(obs.ocr_lines, ["跳过", "Skip", "退出", "Exit"], y_min=880) or BTN_SKIP_REWARD
                    self.input_sink.click(btn[0], btn[1], reason="clear_rewards_skip_unreadable")
                    return "clear_rewards_skip_unreadable"
                self._reward_unreadable_ticks = 0
                if ft < cost:
                    if self._reward_adjust_clicks < 16:
                        self._reward_adjust_clicks += 1
                        self.log(f"[stamina] 剩余空闲行程 {ft} < 当前批次消耗 {cost}，自动点 [-] 下调份数")
                        self.input_sink.click(BTN_REWARD_MINUS[0], BTN_REWARD_MINUS[1], reason="clear_rewards_minus")
                        self.input_sink.sleep(0.28)
                        return "clear_rewards_adjust_minus"
                    # Fail-closed: NEVER fall through to claim when ft < cost!
                    self._stamina_exhausted = True
                    self.log(f"[stamina] 多次下调份数后体力仍不足（{ft} < {cost}），拒绝盲领并安全跳过")
                    btn = find_button_center(obs.ocr_lines, ["跳过", "Skip", "退出", "Exit"], y_min=880) or BTN_SKIP_REWARD
                    self.input_sink.click(btn[0], btn[1], reason="clear_rewards_skip_empty")
                    return "clear_rewards_skip_empty"
                btn = find_button_center(
                    obs.ocr_lines,
                    self._ui_keywords("claim_rewards"),
                    y_min=880,
                    x_min=1130,
                    x_max=1470,
                )
                if btn is None:
                    self.log("[stamina] 未识别到领取按钮，停止操作")
                    self._emit_telemetry(screen_state="stopped_unconfirmed", last_outcome="stopped_unconfirmed")
                    return "stopped_unconfirmed"
                return self._request_claim(btn, ft, cost, "clear_rewards_claim")

            # Default / finished claiming: safely skip without spending Free Time
            btn = find_button_center(
                obs.ocr_lines, ["跳过", "Skip", "退出", "Exit"], y_min=880, x_max=830
            ) or BTN_SKIP_REWARD
            self.input_sink.click(btn[0], btn[1], reason="clear_rewards_skip")
            return "clear_rewards_skip"

        if state == "clear_first_reward":
            if self.cfg.dry_run:
                return "first_clear_dry"
            self._saw_clear_victory = True
            self._stage_failures = 0
            self._in_active_run = False
            mode = str(self.cfg.claim_rewards_mode or "off").lower()
            if mode in ("drain", "count") and self._free_time_remaining is not None and self._free_time_remaining < 5:
                self._stamina_exhausted = True
            if not self.cfg.auto_progress and (self._want_claim_rewards() or self.cfg.auto_continue):
                re_btn = self._two_button_retry(obs.ocr_lines)
                if re_btn is not None:
                    return self._request_retry(re_btn, "rechallenge_next_run")
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("exit"), y_min=880) or BTN_FIRST_CLEAR_EXIT
            self.input_sink.click(btn[0], btn[1], reason="first_clear_exit")
            if not self.cfg.auto_progress and not self.cfg.auto_continue and self._stamina_goal_finished():
                stop_outcome, stop_msg = self._stamina_stop_outcome()
                self.log(stop_msg)
                self._emit_telemetry(screen_state="stamina_done", last_outcome=stop_outcome)
                return stop_outcome
            return "first_clear_exit"

        if state == "failure":
            if self.cfg.dry_run:
                return "failure_dry"
            self._in_defeat_settlement = True
            if self._in_active_run:
                self._stage_failures += 1
                self._in_active_run = False

            retry_kws = self._ui_keywords("retry") + self._ui_keywords("rechallenge")
            claim_btn = find_button_center(obs.ocr_lines, self._ui_keywords("claim_rewards"), y_min=860)
            retry_btn = find_button_center(obs.ocr_lines, retry_kws, y_min=860)
            exit_btn = find_button_center(obs.ocr_lines, self._ui_keywords("exit"), y_min=860)

            full_fail_txt = " ".join((ln.get("text") or "") for ln in obs.ocr_lines)
            full_fail_compact = re.sub(r"\s+", "", full_fail_txt).lower()
            has_summary_or_continue = any(
                re.sub(r"\s+", "", kw).lower() in full_fail_compact
                for kw in (self._ui_keywords("summary_markers") + self._ui_keywords("continue_prompt"))
            )

            # Sub-screen 1: Defeat Summary (no bottom Exit/Rechallenge/Claim buttons) -> click blank area to advance
            if claim_btn is None and retry_btn is None and exit_btn is None and has_summary_or_continue:
                self.input_sink.click(BTN_CONTINUE[0], BTN_CONTINUE[1], reason="failure_summary_continue")
                return "failure_summary_continue"

            # Sub-screen 2: Defeat 3-button rewards screen (Exit | Rechallenge | Claim Rewards)
            if claim_btn is not None:
                if self._want_claim_rewards():
                    info = parse_reward_claim_info(obs.ocr_lines)
                    ft = info["free_time"]
                    cost = info["cost"]
                    if ft is not None and ft < 5:
                        self._stamina_exhausted = True
                        self.log(f"[stamina] 失败结算页剩余空闲行程仅 {ft}/300（不足 5 点），停止领奖")
                    elif ft is None or cost is None:
                        self._reward_unreadable_ticks += 1
                        if self._reward_unreadable_ticks <= 2:
                            self.log(f"[stamina] 失败领奖页体力或消耗暂未读清（ft={ft}, cost={cost}），等待重读")
                            return "failure_rewards_wait_ocr"
                        self.log(f"[stamina] 失败领奖页连续未读清体力/消耗（ft={ft}, cost={cost}），拒绝盲领")
                    else:
                        self._reward_unreadable_ticks = 0
                        if ft < cost:
                            if self._reward_adjust_clicks < 16:
                                self._reward_adjust_clicks += 1
                                self.log(f"[stamina] 失败领奖页空闲行程 {ft} < 消耗 {cost}，自动点 [-] 下调份数")
                                self.input_sink.click(BTN_REWARD_MINUS[0], BTN_REWARD_MINUS[1], reason="failure_rewards_minus")
                                self.input_sink.sleep(0.28)
                                return "failure_rewards_adjust_minus"
                            self._stamina_exhausted = True
                            self.log(f"[stamina] 多次下调份数后体力仍不足（{ft} < {cost}），拒绝盲领")
                        elif 1130 <= claim_btn[0] <= 1470:
                            return self._request_claim(claim_btn, ft, cost, "failure_rewards_claim")
                        else:
                            self.log("[stamina] 失败领奖页领取按钮位置异常，停止操作")
                            self._emit_telemetry(screen_state="stopped_unconfirmed", last_outcome="stopped_unconfirmed")
                            return "stopped_unconfirmed"

                # Not claiming (off / exhausted / limit reached / unreadable): NEVER click Claim Rewards!
                if not self.cfg.auto_progress and not self.cfg.auto_continue and self._stamina_goal_finished():
                    stop_outcome, stop_msg = self._stamina_stop_outcome()
                    self.log(stop_msg)
                    self._emit_telemetry(screen_state="stamina_done", last_outcome=stop_outcome)
                    return stop_outcome
                if (self.cfg.auto_progress or self._want_claim_rewards()) and self._stage_failures >= self.cfg.max_stage_retries:
                    self.log(f"[progress] 难度 {self.cfg.difficulty} 连续失败已达上限 ({self.cfg.max_stage_retries})，安全停止")
                    return "stopped_failure"
                if self.cfg.auto_continue or self.cfg.auto_progress or self._want_claim_rewards():
                    forbidden_x = min(claim_btn[0] - 180, 1130)
                    if retry_btn is not None and 840 <= retry_btn[0] < forbidden_x:
                        btn = retry_btn
                    elif BTN_FAILURE_RETRY_3BTN[0] < forbidden_x:
                        btn = BTN_FAILURE_RETRY_3BTN
                    else:
                        self.log("[stamina] 失败 3 按钮页未找到安全重新挑战坐标（避开领取奖励），安全停止")
                        return "stopped_failure"
                    return self._request_retry(btn)
                return "stopped_failure"

            # Sub-screen 3: Defeat Post-Claim / 2-button screen (Exit | Rechallenge, NO Claim Rewards)
            mode = str(self.cfg.claim_rewards_mode or "off").lower()
            if mode in ("drain", "count") and self._free_time_remaining is not None and self._free_time_remaining < 5:
                self._stamina_exhausted = True
            if not self.cfg.auto_progress and not self.cfg.auto_continue and self._stamina_goal_finished():
                stop_outcome, stop_msg = self._stamina_stop_outcome()
                self.log(stop_msg)
                self._emit_telemetry(screen_state="stamina_done", last_outcome=stop_outcome)
                return stop_outcome
            if (self.cfg.auto_progress or self._want_claim_rewards()) and self._stage_failures >= self.cfg.max_stage_retries:
                self.log(f"[progress] 难度 {self.cfg.difficulty} 连续失败已达上限 ({self.cfg.max_stage_retries})，安全停止")
                return "stopped_failure"
            if self.cfg.auto_continue or self.cfg.auto_progress or self._want_claim_rewards():
                has_reward_cues = self._has_reward_cues(obs.ocr_lines) or (exit_btn is not None and exit_btn[0] < 660)
                if retry_btn is not None and 840 <= retry_btn[0] < 1130:
                    return self._request_retry(retry_btn)
                if has_reward_cues:
                    return self._request_retry(BTN_FAILURE_RETRY_3BTN)
                right = self._two_button_retry(obs.ocr_lines)
                if right is not None:
                    return self._request_retry(right)
                self._retry_layout_ticks += 1
                if self._retry_layout_ticks >= 3:
                    self.log("[stamina] 失败结算按钮布局不明，安全停止")
                    self._emit_telemetry(screen_state="stopped_unconfirmed", last_outcome="stopped_unconfirmed")
                    return "stopped_unconfirmed"
                return "waiting_retry_layout"
            return "stopped_failure"

        if state == "level_select":
            if self.cfg.dry_run:
                return "idle_level_select"
            mode = str(self.cfg.claim_rewards_mode or "off").lower()
            if mode in ("drain", "count") and self._free_time_remaining is not None and self._free_time_remaining < 5:
                self._stamina_exhausted = True
            if not self.cfg.auto_progress and not self.cfg.auto_continue and self._stamina_goal_finished():
                stop_outcome, stop_msg = self._stamina_stop_outcome()
                self.log(stop_msg)
                self._emit_telemetry(screen_state="stamina_done", last_outcome=stop_outcome)
                return stop_outcome

            if not self._want_multi_run() and self._session_run_entered:
                self.log("[nav] 本局对局已完成（未开启「自动续局与重开」），安全停机")
                self._emit_telemetry(screen_state="single_run_done", last_outcome="stopped_single_run_done")
                return "stopped_single_run_done"

            if (self.cfg.auto_progress or self._want_claim_rewards()) and self._stage_failures >= self.cfg.max_stage_retries:
                self.log(f"[progress] 难度 {self.cfg.difficulty} 连续失败已达上限 ({self.cfg.max_stage_retries})，安全停止")
                return "stopped_failure"

            selected_visually = False
            if self.cfg.auto_progress:
                if obs.frame_rgb is None:
                    return "waiting_frame"
                stages = inspect_level_select_stages(obs.frame_rgb, opponent_id=self.opponent.id)
                self._stage_progress = [{"difficulty": s.difficulty, "status": s.status} for s in stages]
                self._emit_telemetry(screen_state="level_select")
                self.log(f"[progress] 关卡状态: {format_stage_progress_bar(stages)}")
                if stages and all(s.status == "cleared" for s in stages):
                    if not self._want_claim_rewards():
                        self.log(f"[progress] 全部 {len(stages)} 个难度已通关，自动停止！")
                        self._emit_telemetry(screen_state="all_stages_cleared", last_outcome="all_stages_cleared")
                        return "all_stages_cleared"
                    self.log(f"[stamina] 全部 {len(stages)} 个难度已通关，继续在难度 {self.cfg.difficulty} 完成体力消耗目标")
                else:
                    nxt = pick_next_uncleared_stage(stages)
                    if nxt is None:
                        self.log("[progress] 未检测到可挑战的未通关关卡（均处于锁定状态）")
                        return "stage_locked"
                    self._set_active_difficulty(nxt.difficulty)
                norm_cfg = normalize_opponent_difficulty(self.opponent.id, self.cfg.difficulty)
                selected_visually = [s.difficulty for s in stages if s.selected] == [norm_cfg]
            elif obs.frame_rgb is not None:
                stages = inspect_level_select_stages(obs.frame_rgb, opponent_id=self.opponent.id)
                norm_cfg = normalize_opponent_difficulty(self.opponent.id, self.cfg.difficulty)
                selected_visually = [s.difficulty for s in stages if s.selected] == [norm_cfg]

            # Always observe another frame after clicking a row. A mismatched
            # right-detail pane takes precedence over a transient left highlight.
            target = normalize_opponent_difficulty(self.opponent.id, self.cfg.difficulty)
            details = self._detail_difficulties(obs.ocr_lines)
            det_tier = detect_lounge_tier_from_ocr(obs.ocr_lines)
            lounge_stage: str | None = None
            if det_tier is not None:
                if self.opponent.id == "red_rose":
                    lounge_stage = det_tier
                else:
                    lounge_stage = {"VI": "I", "VII": "II", "VIII": "III"}.get(det_tier)
            if details:
                selected = details == {target}
                # English OCR can merge the last two strokes of a Roman numeral.
                # Require independent confirmation in both panes before starting.
                if (self.active_locale_key == "en_US" and details == {target[:-1]}
                        and selected_visually and lounge_stage == target and obs.frame_rgb is not None):
                    selected = english_difficulty_strokes_match(obs.frame_rgb, target)
            elif lounge_stage is not None:
                selected = lounge_stage == target
            else:
                selected = selected_visually

            if not selected:
                row_center = get_difficulty_row_center(self.opponent.id, target)
                if self._last_selected_stage != target:
                    self._last_selected_stage = target
                    self._selected_stage_clicks = 0
                if row_center is None or self._selected_stage_clicks >= 2:
                    self.log("[nav] 难度切换未确认，停止开局")
                    self._emit_telemetry(screen_state="stopped_unconfirmed", last_outcome="stopped_unconfirmed")
                    return "stopped_unconfirmed"
                self._selected_stage_clicks += 1
                self.input_sink.click(row_center[0], row_center[1], reason=f"select_difficulty_{target}")
                self.input_sink.sleep(0.45)
                return "select_stage"
            self._selected_stage_clicks = 0

            if is_stage_locked(obs.ocr_lines, self.locale_list):
                self.log(f"[nav] difficulty {target} is locked")
                return "stage_locked"
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("start_game"), y_min=880) or BTN_START_STAGE
            self.input_sink.click(btn[0], btn[1], reason=f"start_stage_{target}" if self.cfg.auto_progress else "start_stage")
            self.reset_run_state()
            self._in_active_run = True
            return "level_start"

        if state == "opponent_select":
            if self.cfg.dry_run:
                return "idle_opponent_select"
            mode = str(self.cfg.claim_rewards_mode or "off").lower()
            if mode in ("drain", "count") and self._free_time_remaining is not None and self._free_time_remaining < 5:
                self._stamina_exhausted = True
            if not self.cfg.auto_progress and not self.cfg.auto_continue and self._stamina_goal_finished():
                stop_outcome, stop_msg = self._stamina_stop_outcome()
                self.log(stop_msg)
                self._emit_telemetry(screen_state="stamina_done", last_outcome=stop_outcome)
                return stop_outcome

            if not self._want_multi_run() and self._session_run_entered:
                self.log("[nav] 本局对局已完成（未开启「自动续局与重开」），安全停机")
                self._emit_telemetry(screen_state="single_run_done", last_outcome="stopped_single_run_done")
                return "stopped_single_run_done"

            # Verify highlighted opponent matches target BEFORE checking clear progress or clicking Challenge!
            self._menu_opponent_confirmed = False
            if self.opponent.id != self.cfg.opponent_id:
                self.opponent = OpponentConfig.from_rules(self.rules, self.cfg.opponent_id)
                self._set_active_difficulty(self.cfg.difficulty)
            highlighted_opp = detect_opponent_from_ocr(obs.ocr_lines, left_only=True)
            if highlighted_opp != self.opponent.id:
                if self._opponent_switch_attempts >= 5:
                    self.log(
                        f"[nav] 对手选择页连续 {self._opponent_switch_attempts} 次未能切换至目标对手 "
                        f"{opponent_name_zh(self.rules, self.opponent.id)}"
                        f"（当前对手：{opponent_name_zh(self.rules, highlighted_opp)}），已停止开局"
                    )
                    return "opponent_select_mismatch"
                self._opponent_switch_attempts += 1
                if highlighted_opp is None:
                    # One page turn can expose Argos/Gratia. Always inspect a fresh frame
                    # before challenging, even if the old frame contained the button.
                    if self.opponent.index >= 5 and self._opponent_switch_attempts == 1:
                        self.input_sink.click(*BTN_OPPONENT_PAGE_NEXT, reason="opponent_page_next")
                        self.input_sink.sleep(0.35)
                        return "opponent_select_switch"
                    return "waiting_opponent"

                # 1. Prefer directly clicking target opponent's badge/name if OCR'd in right-side cards
                target_badge = f"{self.opponent.index:02d}"
                opp_raw = self.rules.get("opponents", {}).get(self.opponent.id, {})
                name_zh = normalize_text(str(opp_raw.get("name", {}).get("zh", "")))
                name_en = str(opp_raw.get("name", {}).get("en", "")).strip()
                en_rx = re.compile(rf"\b{re.escape(name_en)}\b", re.IGNORECASE) if name_en else None
                badge_rx = re.compile(rf"^\s*{re.escape(target_badge)}\s*$")
                card_hit: tuple[int, int] | None = None
                for ln in obs.ocr_lines:
                    raw_txt = (ln.get("text") or "").strip()
                    if not raw_txt:
                        continue
                    words = ln.get("words") or []
                    xs = [w["x"] for w in words if "x" in w]
                    ys = [w["y"] for w in words if "y" in w]
                    x2s = [w["x"] + w.get("w", 0) for w in words if "x" in w]
                    y2s = [w["y"] + w.get("h", 0) for w in words if "y" in w]
                    if not xs:
                        continue
                    cx = (min(xs) + max(x2s)) / 2.0
                    cy = (min(ys) + max(y2s)) / 2.0
                    if not (1050.0 <= cx <= 1830.0 and 90.0 <= cy <= 820.0):
                        continue
                    norm_txt = normalize_text(raw_txt)
                    zh_hit = bool(name_zh) and (name_zh in norm_txt)
                    en_hit = bool(en_rx) and bool(en_rx.search(raw_txt))
                    # Exact 2-digit badge ONLY (never false-match '0/2', '02/10', or '102'!)
                    matched_word_cx: float | None = None
                    if "/" not in raw_txt:
                        for w in words:
                            if badge_rx.fullmatch((w.get("text") or "").strip()) and "x" in w:
                                w_cx = w["x"] + w.get("w", 0) / 2.0
                                if 1050.0 <= w_cx <= 1830.0:
                                    matched_word_cx = w_cx
                                    break
                    badge_hit = bool(badge_rx.fullmatch(raw_txt)) or (matched_word_cx is not None)
                    if zh_hit or en_hit or badge_hit:
                        hit_x = (
                            matched_word_cx
                            if (badge_hit and not zh_hit and not en_hit and matched_word_cx is not None)
                            else cx
                        )
                        card_hit = (int(round(hit_x)), int(round(cy)))
                        break
                if card_hit is not None:
                    self.input_sink.click(card_hit[0], 460, reason=f"opponent_select_switch_{self.opponent.id}")
                else:
                    cur_idx = int(self.rules.get("opponents", {}).get(highlighted_opp, {}).get("index", 1))
                    delta = self.opponent.index - cur_idx
                    if 1 <= delta <= len(OPPONENT_CARD_CENTERS):
                        cx, cy = OPPONENT_CARD_CENTERS[delta - 1]
                        self.input_sink.click(cx, cy, reason=f"opponent_select_switch_{self.opponent.id}")
                    elif delta > len(OPPONENT_CARD_CENTERS):
                        self.input_sink.click(
                            BTN_OPPONENT_PAGE_NEXT[0],
                            BTN_OPPONENT_PAGE_NEXT[1],
                            reason="opponent_page_next",
                        )
                    else:
                        self.input_sink.click(
                            BTN_OPPONENT_PAGE_PREV[0],
                            BTN_OPPONENT_PAGE_PREV[1],
                            reason="opponent_page_prev",
                        )
                self.input_sink.sleep(0.4)
                return "opponent_select_switch"

            self._opponent_switch_attempts = 0

            if self.cfg.auto_progress and not self._want_claim_rewards():
                prog = parse_opponent_clear_progress(obs.ocr_lines)
                if prog is not None and prog[0] >= prog[1]:
                    self.log(f"[progress] 全部难度已通关 ({prog[0]}/{prog[1]})，自动停止！")
                    self._emit_telemetry(screen_state="all_stages_cleared", last_outcome="all_stages_cleared")
                    return "all_stages_cleared"
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("challenge"), y_min=850) or BTN_CHALLENGE
            self.input_sink.click(btn[0], btn[1], reason="opponent_challenge")
            self._menu_opponent_confirmed = True
            return "opponent_challenge"

        self.input_sink.sleep(self.cfg.poll_interval_s)
        return "unknown"

    def _interruptible_sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.stop_event is not None and self.stop_event.is_set():
                return
            self.input_sink.sleep(min(0.15, max(0.01, end - time.monotonic())))

    def run(self) -> int:
        steps = 0
        self._replay_dumped_on_last_tick = False
        try:
            while self.cfg.max_steps <= 0 or steps < self.cfg.max_steps:
                if self.stop_event is not None and self.stop_event.is_set():
                    break
                outcome = self.step_once()
                self._emit_telemetry(last_outcome=outcome)
                steps += 1
                if outcome in (
                    "stopped_failure",
                    "stopped_unconfirmed",
                    "stage_locked",
                    "all_stages_cleared",
                    "stopped_stamina_empty",
                    "stopped_rewards_done",
                    "stopped_single_run_done",
                    "opponent_select_mismatch",
                ):
                    break
                if outcome == "in_game_play" and not self.cfg.dry_run:
                    # Scale scoring animation wait with owned Informants & lethal clear to avoid premature next-hand clicks
                    anim_wait = min(6.0, 2.0 + 0.55 * len(self.informants) + (1.2 if self._last_play_lethal else 0.0))
                    self._interruptible_sleep(min(anim_wait, self.cfg.post_play_timeout_s))
                else:
                    self._interruptible_sleep(self.cfg.poll_interval_s)
            if self._replay_always_dump() and not self._replay_dumped_on_last_tick:
                self._safe_replay_dump("run_complete")
            return 0
        except InterruptedError:
            if self._replay_always_dump():
                self._safe_replay_dump("run_complete")
            return 0
        except FailsafeTriggered as exc:
            self.log(f"[FAILSAFE] Stopped safely: {exc}")
            self._emit_telemetry(screen_state="failsafe", last_outcome="failsafe")
            if self._replay_always_dump():
                self._safe_replay_dump("run_complete")
            return 0
        except TimeoutError as exc:
            self._safe_replay_dump("ocr_timeout", error=str(exc))
            raise
        except Exception as exc:
            self._safe_replay_dump("exception", error=str(exc))
            raise
        finally:
            self.frame_source.close()


class LiveWindowFrameSource:
    """Captures the live game client area and OCRs it via HybridOcrEngine (RapidOCR + WinRT fallback)."""

    def __init__(
        self,
        hwnd: int,
        default_lang: str = "zh-Hans-CN",
        *,
        stop_event: threading.Event | None = None,
        timeout_s: float = 15.0,
    ):
        self.hwnd = hwnd
        self.viewport: ViewportTransform | None = None
        self.ocr = HybridOcrEngine(default_lang=default_lang, stop_event=stop_event, timeout_s=timeout_s)

    def capture_rgb(self) -> np.ndarray:
        """Fast raw RGB client-area capture normalized to 1920x1080 (no OCR latency)."""
        viewport = game_viewport(self.hwnd)
        if self.viewport is not None and self.viewport != viewport:
            raise FocusLost("Game window changed during action verification")
        rgb = capture_game_area(self.hwnd, viewport)
        self.viewport = viewport
        return normalize_to_logical_1080p(rgb)

    def capture(self, lang: str) -> FrameObservation:
        self.viewport = None
        rgb1080 = self.capture_rgb()
        res: OcrResult = self.ocr.recognize_rgb(rgb1080, lang=lang)
        return FrameObservation(frame_rgb=rgb1080, ocr_lines=res.lines, viewport=self.viewport)

    def invalidate_shop_cache(self) -> None:
        self.ocr.invalidate_shop_cache()

    def recognize_shop_review(self, rgb: np.ndarray, slot_index: int) -> tuple[str, str]:
        return self.ocr.recognize_shop_review(rgb, slot_index)

    def recognize_informant_popup(self, rgb: np.ndarray, slot_cy: int) -> list[dict[str, Any]]:
        return self.ocr.recognize_informant_popup(rgb, slot_cy)

    def close(self) -> None:
        self.ocr.close()


def _enable_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _find_game_window() -> int:
    window = detect_game_window()
    if not window["found"]:
        if window.get("ambiguous"):
            raise RuntimeError("Multiple candidate Silver Palace windows found. Bring the target game window to the foreground.")
        raise RuntimeError("No visible Silver Palace (UnrealWindow) game window found.")
    return int(window["hwnd"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"{DISPLAY_NAME_EN} · Scarlet Gambit")
    parser.add_argument("--locale", choices=["auto", "zh_CN", "en_US"], default="auto")
    parser.add_argument("--opponent", default="red_rose", choices=["red_rose", "alf", "lorin", "bentham", "argos", "gratia"])
    parser.add_argument("--difficulty", default="II", choices=["I", "II", "III", "IV", "V", "VI", "VII", "VIII"])
    parser.add_argument("--auto-shop", action="store_true", default=True)
    parser.add_argument("--no-auto-shop", dest="auto_shop", action="store_false")
    parser.add_argument("--auto-continue", action="store_true", default=False)
    parser.add_argument("--auto-progress", action="store_true", default=False, help="Auto-scan Level Select green checkmarks/locks and clear all stages sequentially (I -> VIII).")
    parser.add_argument("--max-stage-retries", type=int, default=3)
    parser.add_argument("--enter-finale", action="store_true", default=False)
    parser.add_argument("--click-delay-ms", type=int, default=120, help="Delay in ms between card clicks & before confirm (0-600).")
    parser.add_argument("--no-verify-selection", dest="verify_card_selection", action="store_false", default=True)
    parser.add_argument("--claim-rewards", choices=["off", "count", "drain"], default="off", help="Free Time reward claiming mode (default: off).")
    parser.add_argument("--claim-limit", type=int, default=1, help="Number of reward claims when --claim-rewards=count.")
    parser.add_argument("--play-timeout", type=float, default=45.0)
    parser.add_argument("--mc-samples", type=int, default=80)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument(
        "--replay-seconds",
        type=float,
        default=None,
        help="Enable headless black-box replay buffer with N seconds retention (0 disables).",
    )
    parser.add_argument(
        "--replay-dir",
        type=str,
        default=None,
        help="Override replay output directory (default: tmp/replays).",
    )
    parser.add_argument(
        "--replay-always",
        action="store_true",
        default=False,
        help="Always dump instant replay on clean run exit.",
    )
    args = parser.parse_args(argv)

    _enable_dpi_awareness()
    hwnd = _find_game_window()
    cfg = RunnerConfig(
        locale=args.locale,
        opponent_id=args.opponent,
        difficulty=args.difficulty,
        auto_shop=args.auto_shop,
        auto_continue=args.auto_continue,
        auto_progress=args.auto_progress,
        max_stage_retries=args.max_stage_retries,
        enter_finale=args.enter_finale,
        click_delay_ms=max(0, min(600, args.click_delay_ms)),
        verify_card_selection=args.verify_card_selection,
        claim_rewards_mode=args.claim_rewards,
        claim_rewards_limit=max(1, min(99, args.claim_limit)),
        post_play_timeout_s=args.play_timeout,
        mc_samples=args.mc_samples,
        dry_run=args.dry_run,
    )
    replay_cfg = resolve_cli_replay_config(
        replay_seconds=args.replay_seconds,
        replay_dir=args.replay_dir,
        replay_always=args.replay_always,
    )
    replay_recorder = ReplayRecorder(replay_cfg) if replay_cfg.enabled else None
    source = LiveWindowFrameSource(hwnd)
    driver = Win32InputDriver(hwnd, dry_run=args.dry_run, viewport_at_capture=lambda: source.viewport)
    assistant = ScarletGambitAssistant(cfg, source, driver, replay_recorder=replay_recorder)
    print(f"{DISPLAY_NAME_EN} started. Move mouse to top-left corner or press F12/Pause for emergency stop.")
    return assistant.run()


if __name__ == "__main__":
    sys.exit(main())
