"""Live & headless automation runner with bilingual FSM, safe input, and session clue ledger."""

from .state_machine import (
    HudSnapshot,
    SessionClueLedger,
    classify_screen_state,
    compute_shop_snapshot,
    detect_locale_from_ocr,
    find_button_center,
    is_stage_locked,
    parse_clue_balance,
    parse_free_time,
    parse_hud_snapshot,
    parse_reward_claim_info,
    parse_round,
    parse_victory_clue_gain,
)
from .input_driver import FailsafeTriggered, FakeInputSink, InputSink, Win32InputDriver, focus_game_window
from .replay_recorder import (
    RecordingInputSink,
    ReplayConfig,
    ReplayRecorder,
    resolve_cli_replay_config,
)
from .assistant import RunnerConfig, ScarletGambitAssistant

__all__ = [
    "HudSnapshot",
    "SessionClueLedger",
    "classify_screen_state",
    "compute_shop_snapshot",
    "detect_locale_from_ocr",
    "find_button_center",
    "is_stage_locked",
    "parse_clue_balance",
    "parse_free_time",
    "parse_hud_snapshot",
    "parse_reward_claim_info",
    "parse_round",
    "parse_victory_clue_gain",
    "FailsafeTriggered",
    "FakeInputSink",
    "InputSink",
    "Win32InputDriver",
    "focus_game_window",
    "RecordingInputSink",
    "ReplayConfig",
    "ReplayRecorder",
    "resolve_cli_replay_config",
    "RunnerConfig",
    "ScarletGambitAssistant",
]
