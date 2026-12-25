# Architecture & Symbol Map

High-level module map and **symbol-only** navigation index (no volatile line numbers) for large files.

## Module Overview

### `scarlet_gambit/` — Core & Support
- `data_loader.py` — `CardDatabase`, `CardDef`, `LocalePack`, `load_rules`, `load_all_locales`, `normalize_text`. `CardDatabase.is_known_shop_capture` filters review records independently of purchase decisions. `UnknownQueueDeduper` checks pending and reviewed captures.
- `paths.py` — Unified `app_root()`, `resource_path()`, `is_frozen()` for source and PyInstaller runs.
- `pending_queue.py` — Cross-process locked JSONL storage (`read_queue`, `append_record`, `update_queue_status`). The final duplicate check and append share one lock.
- `settings_store.py` — Unified user settings JSON outside WebView2 privilege-isolated profiles (`SettingsStore`, `validate_mirror_prefix`).
- `updater.py` — GitHub Releases auto-updater (`AppUpdater`, `HttpsOnlyRedirectHandler`, `is_trusted_release_download_url`, `parse_semver`).

### `scarlet_gambit/engine/` — Pure Strategy Engine (Zero UI / Zero Win32)
- `models.py` — Immutable card, hand, informant, and game-state dataclasses.
- `deck_tracker.py` — Deck construction and remaining-card tracking across all 6 opponents.
- `growth.py` — `GrowthRule.read_totals` converts the displayed balance into accumulated growth, excluding any fixed bonus already applied by the scoring rules. `candidate_for_offer` uses the same instance data for valuation and purchase. Only a complete simulated deck supplies an exact marked-card count.
- `scoring.py` — Resolves scoring effects in slot order. `apply_discard`, `apply_card_destroyed`, `apply_seal_used` and `apply_round_end` dispatch effects by event and condition. Unknown condition keys fail the match.
- `play_planner.py` — Play enumeration, two-play finishes from held cards, a guarded final-play upper bound and Monte Carlo discard planning.
- `shop_planner.py` — Archetype-aware valuation, interest control, sell/Fated decisions, Informant reordering, and safe Wax Seal usage.
- `simulator.py` — `HeadlessSimulator` for offline Monte Carlo win-rate benchmarking.

### `scarlet_gambit/vision/` — Hybrid Screen Recognition
- `coordinates.py` — `is_16_9` and `ViewportTransform.verified_crop` validate a native or visibly padded 16:9 picture. Logical `1920x1080` UI coordinates, shop slot boxes, Informant/Wax Seal tray helpers, difficulty tier mapping.
- `ocr_worker.py` / `ocr_worker.ps1` — `PersistentWinRTOcr` warm PowerShell WinRT OCR worker with `1440x810` fallback and temp cleanup.
- `rapid_ocr.py` — `RapidOcrEngine` (PP-OCRv4 ONNX batch fixed-ROI reader), `HybridOcrEngine` (RapidOCR-first in-game/shop with adaptive white-text shop HUD zones, strict block-diff cache, popup cropping at the panel's bottom border, and WinRT menu fallback), and `draw_recognition_overlay`.
- `rule_grammar.py` — Matches complete Chinese and English clauses, separates hand and scoring-card conditions and emits ordered actions for each trigger.
- `generic_card_parser.py` — `parse_generic_card` checks the full description of an Informant, Lager or Wax Seal against supported rules. Instance badges and current counters stay separate from the rule identity. Rules requiring observed values are eligible for automatic purchase only with the required evidence.
- `card_text_model.py` — Verifies the optional PP-OCRv5 Chinese recognizer installed by `tools/prepare_card_ocr.py`. Card areas and popups use the v4 detector with the verified recognizer. The built-in v4 reader handles HUD values and serves as the fallback.
- `cards_vision.py` — `HandVisionReader` fits a slot grid to the card row and checks rank alignment against the HUD count. Silver Chaos faces, unreadable occupied slots and gaps have distinct outcomes.
- `shop_vision.py` — `CardIconBank`, `HudDigitBank`, slot border classification, artwork matching, color pHash, `detect_fated_informant_slots` (purple hourglass visual check), and `locate_informant_after_drag`. Bilingual offers and `parse_informant_popup` share the same counter reader, `_read_growth_state`.
- `stage_vision.py` — Visual checkmark/lock scanner for Level Selection (`inspect_level_select_stages`, `pick_next_uncleared_stage`) and ordinary round transitions (`plain_round_panel`).
- `coffee.py` — `read_coffee_frame` checks the brewing HUD, reads the first order and selected options, and measures the heat or frothing gauge.
- `coffee_menu.py` — Stage names, goals and Free Time costs. `menu_action` checks the active tab, ticket and stage details. `read_peak_summary` and `read_peak_quantity` check the Peak Hours results and reward quantity. `read_settlement` checks the reward controls, cost and balance.

### `scarlet_gambit/runner/` — Automation Orchestrator
- `input_driver.py` — `game_viewport` measures the client. `capture_game_area` checks its pixels before cropping. `UnsupportedViewport` pauses the runner. Input rechecks the window geometry before mouse down. Other entry points include `InputSink`, `FakeInputSink`, `Win32InputDriver`, `detect_game_window`, `_get_window_exe_name`, `focus_game_window`, `FailsafeTriggered`, `FocusLost`.
- `hand_control.py` — `PendingHandAction` keeps the original deal, chosen cards and counters until the HUD or round transition acknowledges play or discard. `hand_signature` identifies unchanged deals.
- `level_sync.py` — After joining a shop mid-run, `LevelProbe` replays scoring with the pre-play inventory. `HandLevelRecovery` uses two different sets of ranks to confirm a missing hand level without replaying purchases.
- `state_machine.py` — `classify_screen_state`, `SessionClueLedger`, `compute_shop_snapshot`, HUD/round/clue/reward/locale parsers.
- `state_sync.py` — `InformantSyncTracker`, `apply_visual_fated_badges`, `inspect_owned_informants_in_shop` and `refresh_growth_totals`. Full inspection requires a complete ordered inventory. Two matching readings can correct a projected total. Additive growth must advance in whole steps from its last confirmed value. A shop reroll only requests checks for counters affected by rerolls.
- `replay_recorder.py` — Headless CLI/env-only black-box ring-buffer recorder (`ReplayConfig`, `ReplayRecorder`, `RecordingInputSink`, `resolve_cli_replay_config`).
- `assistant.py` — Main live/headless runner (see symbol map below).
- `coffee.py` — `CoffeePlan` waits for visual confirmation of selections. `CoffeeAssistant` handles one session and releases held input on exit. Only an explicit `CoffeeSession` selects a stage and starts brewing. Reward permission is scoped to this session.

### `scarlet_gambit/gui/` & `scarlet_gambit/feedback/`
- `gui/app.py` — Native Edge WebView2 (`pywebview`) desktop launcher with browser fallback.
- `gui/server.py` — Zero-dependency local HTTP API + SSE event stream server.
- `gui/card_storage.py` — `PortableCards` external overlay keeping user card edits across updates.
- `gui/controller.py` — Thread-safe backend controller (see symbol map below).
- `gui/web/app.js` — Zero-build vanilla ES module frontend (see symbol map below).
- `feedback/collector.py` — Privacy-first `AnomalyCollector` with strict UID redaction and GitHub Issue link builder.

### `tools/` — DevEx, Build & Data Tooling (Never Imported by `scarlet_gambit/`)
- `verify_all.py` — Unified gate (`default`, `--fast`, `--ci`, `--install-hook`) & AST static guards (`check_static_guards`).
- `check_hygiene.py` — Privacy, binary size, V2 card schema, `card_icons` sync, and locale parity gate.
- `env_snapshot.py` — Read-only privacy-safe environment JSON snapshot (`collect_env_snapshot`, `redact_path`).
- `build_release.py` — Reproducible PyInstaller `--onedir` ZIP + manifest + `SHA256SUMS.txt` builder.
- `build_templates.py` / `card_ingest.py` / `benchmark_sim.py` — Template extraction, pending-card ingestion, and offline strategy benchmarking.

---

## Large-File Symbol Maps (Search by Symbol, Read Slices Only)

### `scarlet_gambit/runner/assistant.py`
- **Config & Types**: `FrameObservation`, `FrameSource`, `RunnerConfig`.
- **State & Reset (`ScarletGambitAssistant`)**: `reset_run_state`, `_reset_round_trackers`, `_reset_shop_settle_state`, `_reset_pending_data_leak`, `_reset_settlement_claim_state`, `_apply_round_end_informant_scaling`.
- **Menu, Opponent & Difficulty Nav**: `_active_locale`, `_detail_difficulties`, `_set_active_difficulty`, `_effective_difficulty_tier`, `_effective_informant_slots`, `_default_round_discards`, `_sync_detected_opponent_and_lounge`, `_ui_keywords`.
- **In-Game Play & Discard**: `_handle_in_game`, `_confirm_hand_action`, `_observe_play_score`, `_finish_winning_hand`, `_check_hand_progress`, `_capture_fast_rgb`, `_park_cursor_neutral`, `_selection_interrupted`.
- **Shop, Buy, Reroll & Unknown Queue**: `_handle_shop`, `_estimate_next_threshold`, `_apply_confirmed_purchase`, `_enqueue_unknown_offers`.
- **Data Leak Wax Seal Flow**: `_find_wax_seal_use_button`, `_detect_wax_seal_popup_card_id`, `_step_pending_data_leak`.
- **Settlement, Stamina & Retry**: `_want_claim_rewards`, `_want_multi_run`, `_stamina_goal_finished`, `_stamina_stop_outcome`, `_request_claim`, `_has_reward_cues`, `_two_button_retry`, `_post_claim_screen_confirmed`, `_check_pending_claim`, `_request_retry`.
- **Loop, Telemetry & Replay**: `step_once`, `_step_once_inner`, `run`, `_interruptible_sleep`, `_emit_telemetry`, `_replay_enabled`, `_replay_always_dump`, `_safe_replay_dump`, `_record_replay_tick_after_step`.
- **Live Win32 Entry**: `LiveWindowFrameSource` (`capture_rgb`, `capture`, `close`), `_enable_dpi_awareness`, `_find_game_window`, `main`.

### `scarlet_gambit/gui/controller.py`
- **Module Utilities**: `is_allowed_external_url`, `is_process_admin`, `_build_elevation_params`, `relaunch_elevated`.
- **Runner Lifecycle & Telemetry (`GuiController`)**: `update_config`, `start_runner`, `_launch_runner`, `stop_runner`, `toggle_runner`, `is_runner_active`, `_on_telemetry`, `_append_log`, `clear_logs`, `get_state_snapshot`, `revision`, `wait_for_change`, `shutdown`.
- **Environment & Hotkeys**: `refresh_environment`, `_env_monitor_loop`, `_hotkey_loop`.
- **Catalog & Pending Queue**: `get_meta`, `get_cards`, `_load_cards`, `get_pending_cards`, `ingest_pending_card`, `dismiss_pending_card`.
- **Simulator, Updater & Feedback**: `get_simulation_status`, `start_simulation`, `cancel_simulation`, `get_app_meta`, `dismiss_welcome`, `open_external_url`, `check_for_update`, `start_update_download`, `cancel_update_download`, `install_downloaded_update`, `update_updater_settings`, `get_feedback_list`, `get_feedback_image`, `toggle_feedback_collect`, `delete_feedback_item`, `clear_feedback_items`, `open_feedback_folder`, `build_feedback_issue_url`.

### `scarlet_gambit/gui/web/app.js`
- **Core Helpers**: `t`, `escapeHtml`, `apiGet`, `apiPost`, `showToast`.
- **Shell, Theme & i18n**: `applyTheme`, `applyLang`, `updateTopbarTitle`, `switchView`, `setMiniMode`.
- **Console & Live State**: `populateMetaSelects`, `syncDifficultyOptions`, `updateConfigFieldHints`, `renderWorkshop`, `renderCoffee`, `renderSnapshot`, `renderLogs`.
- **Scarlet Gambit Menu**: `gambitStages`, `renderGambit`, `renderGambitRewards`, `bindGambit`, `saveGambitConfig`. Opponent cards load local WebP thumbnails from `portraits/<opponent_id>.webp`. The shared menu icons are in `gambit.svg` and layout rules are in `gambit.css`.
- **Catalog, Pending & Simulator Views**: `loadCards`, `renderCatalog`, `openCardModal`, `loadPending`, `renderPendingView`, `renderSimulation`.
- **Guide, Updater & Feedback Views**: `openGuide`, `renderAppMeta`, `renderUpdateBanner`, `loadFeedback`, `renderFeedbackView`.
- **Bootstrap & Wiring**: `bindEvents`, `connectEventStream`, `bootstrap`.

### `tests/` Ownership Map
- `test_engine_seam.py` — Strategy engine, scoring, play/shop planner, and headless simulator.
- `test_language_free_vision.py` / `test_round_survival.py` — Catalog artwork, numeric HUD, round transitions, next-round scoring and two-play decisions. See [recognition and strategy design](SCARLET_DECISIONS.md).
- `test_runner_vision_seam.py` — End-to-end headless `ScarletGambitAssistant` + vision + state machine + shop/Wax Seal/settlement seams.
- `test_observation_contracts.py` — Capture/input alignment, hand grid and special faces, manual control, action acknowledgement, shop evidence and feedback context.
- `test_input_ocr_seam.py` — `Win32InputDriver` focus/PID/UIPI guards and `PersistentWinRTOcr` lifecycle/fallback.
- `test_coffee.py` — Coffee Workshop navigation, order recognition, brewing controls, reward verification, input release and activity switching.
- `test_gui_api.py` — `GuiController`, local HTTP/SSE API, catalog overlay, and pending queue review.
- `test_shop_review.py` — Printed rules, shop capture review and duplicate detection across writers and restarts.
- `test_feedback_updater_star.py` — `SettingsStore`, `AnomalyCollector`, `AppUpdater` (SHA-256, Zip Slip, safe PowerShell handoff).
- `test_replay_recorder_seam.py` — Headless `ReplayRecorder` ring buffer, redaction, and crash dumps.
- `test_review_v102.py` — Windows hardening, `PortableCards` overlay, and concurrency regressions.
- `test_build_release.py` — Release ZIP manifest integrity and symlink/repack safety.
- `test_hygiene_gate.py` — Privacy scan, V2 card schema, `card_icons` sync, and locale parity.
- `test_devex_tools.py` — `verify_all.py` static guards & CLI modes, pre-commit hook, `env_snapshot.py`, and packaging import boundary.
