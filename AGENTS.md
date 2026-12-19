# AGENTS.md — SilverCityGambler (白银城赌神)

Modular, bilingual (ZH/EN) visual automation assistant and strategy engine for *Silver Palace* ("Scarlet Gambit" / 红藤秘弈).

## Active Repository Layout
- `scarlet_gambit/` — Production package (`engine/`, `vision/`, `runner/`, `gui/`, `feedback/`, plus `data_loader.py`, `pending_queue.py`, `settings_store.py`, `updater.py`, `paths.py`).
- `data/` — V2 card database (`cards.json`), `rules.json`, `card_icons/*.png`, and `templates/*.npz` + `*_index.json` (must stay 1-to-1 synced).
- `locales/` — Bilingual UI dictionaries (`zh_CN.json`, `en_US.json`; key parity enforced).
- `tests/` — Offline unittest suite (zero live game window, zero OS mouse side effects).
- `tools/` — DevEx, build, benchmark, ingestion, and verification scripts (never imported by `scarlet_gambit/`).
- `packaging/` — PyInstaller frozen desktop entrypoint (`entrypoint.py`).

## Do-Not-Misread Warnings
- `自动化/` holds legacy compatibility wrappers only — **do NOT edit** for new features.
- `SPEC.md` is a historical planning draft — **do NOT treat** it as current architecture.
- Local runtime/build directories (`dist/`, `pending_cards/`, `记录/`, `数据库/`) are git-ignored; never commit raw screenshots or local captures.

## Large-File Navigation Rule
**NEVER** read `scarlet_gambit/runner/assistant.py`, `scarlet_gambit/gui/controller.py`, `scarlet_gambit/gui/web/app.js`, or `tests/test_runner_vision_seam.py` whole. Look up exact symbol anchors in `docs/ARCHITECTURE_MAP.md` first, then read targeted line slices.

## Hard Project Invariants
- **Two-branch workflow**: develop and verify on `beta` first; merge to `main` for releases only.
- **Zero memory reading / DLL injection**: screen capture + WinRT OCR + OS `SendInput` only.
- **Privacy hygiene**: zero real UIDs, zero personal drive/user paths or hostnames, zero unredacted screenshots (enforced by `tools/check_hygiene.py`).
- **Stamina safety**: `claim_rewards_mode` defaults to `"off"`; never click Reactor Crystal refill.
- **Temp workspace discipline**: place any scratch files strictly under repo-root `tmp/` and delete them before finishing.

## Canonical Commands
```bash
# Full local verification gate (diff, JS syntax, AST guards, history hygiene, isolated imports, unittest)
python -X utf8 tools/verify_all.py

# Fast pre-commit / quick check (~1s; skips history scan and unittest)
python -X utf8 tools/verify_all.py --fast

# Install portable .git/hooks/pre-commit hook
python -X utf8 tools/verify_all.py --install-hook

# Read-only, privacy-safe Windows environment & game window diagnostics (JSON)
python -X utf8 tools/env_snapshot.py

# Build portable Windows release ZIP + SHA256SUMS.txt
python -X utf8 tools/build_release.py --version vX.Y.Z
```

## Deep-Dive References
- `CODING_STANDARDS.md` — Review rubric (TDD seam discipline, single sources of truth, Windows I/O & gameplay safety).
- `docs/WINDOWS_LIVE_FACTS.md` — Verified Windows 10/11 + *Silver Palace* quirks (UnrealWindow, Wax Seal coords, WinRT OCR, UIPI, subprocess flags).
- `docs/ARCHITECTURE_MAP.md` — Module map and symbol-only navigation index for large files and tests.
