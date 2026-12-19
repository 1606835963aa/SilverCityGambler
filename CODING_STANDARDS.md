# CODING_STANDARDS.md — Review & Engineering Rubric

Standards that require engineering judgement beyond automated checks in `tools/verify_all.py`.

## 1. TDD & Public-Seam Discipline (`/tdd-matt`)
- **Red -> Green**: write a failing behavioral test before changing production code, observe the expected failure, then implement the minimal clean fix.
- **Test public seams, not private internals**: drive `ScarletGambitAssistant.step_once` / `run`, `GuiController` / HTTP routes, `CardDatabase`, `PortableCards`, `pending_queue`, `ReplayRecorder`, and CLI `main(argv)`.
- **Use real files and real concurrency**: test atomic file writes, lock contention, JSONL updates, and ZIP packaging against real `tempfile.TemporaryDirectory()` trees.
- **Boundary-only mocking**: mock only OS, Win32 hardware, WinRT/PowerShell subprocess, or network boundaries.
  - Never mock private helpers (such as `_locked`, `_write_video_or_fallback`, or internal parsers).
  - Never add redundant production pre-scans or extra indirection just to provide a mock hook.

## 2. Single Sources of Truth & Package Boundaries
- **Game window detection**: always reuse `scarlet_gambit.runner.input_driver.detect_game_window` (and `_get_window_exe_name`). Never duplicate `UnrealWindow` title/exe matching in GUI or `tools/`.
- **Card database & user edits**: canonical definitions live in `data/cards.json` (`CardDatabase`). User GUI edits belong strictly in the external overlay managed by `scarlet_gambit/gui/card_storage.py` (`PortableCards`) so portable app updates never lose user edits or clobber official fixes.
- **Card icon artifacts**: `data/card_icons/*.png`, `data/templates/card_icons_index.json`, `data/templates/card_icons.npz`, and `data/cards.json` must remain 1-to-1 synced (checked by `tools/check_hygiene.py`).
- **Pending card queue**: all live capture, GUI review, and ingestion flows must go through `scarlet_gambit/pending_queue.py` (`read_queue`, `append_record`, `update_queue_status`).
- **Packaging isolation**: `scarlet_gambit/` must NEVER import `tools.*`.

## 3. Cross-Platform Test & CI Portability
- Guard all Windows-only calls (`win32gui`, `win32process`, `msvcrt`, `ctypes.windll`, `powershell.exe`) behind `sys.platform == "win32"` or `os.name == "nt"` with clean non-Windows fallbacks.
- When patching Windows-only attributes on `ctypes` (e.g., `ctypes.WinDLL` or `ctypes.windll`) in tests, always pass `create=True` so tests also pass on Linux/macOS.
- Keep test imports portable (`from tests.xxx import ...` or module-level imports without relying on `PYTHONPATH=.`). Every `tests/test_*.py` must import cleanly in isolation with `PYTHONPATH` stripped.
- Pass `-X utf8` before `-c`/`-m`/script path in every Python subprocess spawned by `tests/` or `tools/` (English Windows CI defaults to `cp1252`).

## 4. Windows Atomic File I/O & Crash Safety
- **Append-mode file pointer**: on Windows `"a+b"`, always call `seek(0, os.SEEK_END)` before checking `tell()` or writing (Windows may report position `0` before the first write).
- **UTF-8 BOM tolerance**: strip leading `\xef\xbb\xbf` (or read with `utf-8-sig`) on user-editable JSON/JSONL files.
- **Atomic replacement retries**: wrap `os.replace(tmp, dst)` with bounded retries on `PermissionError` to survive transient Windows Defender / search-indexer locks, and clean up temp files on error.
- **Explicit lock release**: on Windows, pair `msvcrt.locking(..., msvcrt.LK_LOCK, 1)` at offset `0` with `lock.seek(0)` + `msvcrt.locking(..., msvcrt.LK_UNLCK, 1)` inside `finally` before closing.
- **Non-destructive corruption handling**: if a user settings or overlay JSON file is corrupt/unreadable, raise or fall back read-only — never silently overwrite or truncate the user's file.

## 5. Live Gameplay & Security Safety Invariants
- **No blind fallback clicks on settlement screens**: defeat, victory, finale choice, and reward screens must confirm explicit UI/OCR cues before clicking so the assistant never accidentally spends Free Time or picks the wrong branch.
- **Stamina anti-crystal protection**: `RunnerConfig.claim_rewards_mode` defaults to `"off"`. If any stamina-refill / Reactor Crystal confirmation modal appears, click Cancel (`BTN_MODAL_CANCEL`) and stop cleanly.
- **UIPI elevation handling**: when `SendInput` fails with `0` / `ERROR_ACCESS_DENIED` against an elevated game process, surface clear Admin relaunch guidance instead of looping blindly.
- **External URL & updater safety**: external links must pass `is_allowed_external_url` (strict official GitHub repo allowlist); auto-updates require HTTPS-only redirects, SHA-256 verification, Zip Slip path rejection, and safe detached PowerShell handoff (never `DETACHED_PROCESS`).
- **Headless instant replay**: `ReplayRecorder` stays CLI/env-only (`--replay-*` / `SG_REPLAY_*`) with zero frontend GUI exposure, bounded ring memory, and mandatory UID/header redaction on every captured frame.
