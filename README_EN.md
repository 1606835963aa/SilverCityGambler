<div align="center">

<img src="assets/logo.png" alt="Alf Assistant logo" width="152" />

# Alf Assistant · 阿芙小助手

**Desktop assistant for Scarlet Gambit and Coffee Workshop in Silver Palace**

Scarlet Gambit supports English and Chinese card recognition and automatic progression. Coffee Workshop supports stage selection and single-session brewing in the Chinese game client.

<p>
  <a href="README.md">简体中文</a> &nbsp;|&nbsp; <b>English</b>
</p>

<p>
  <a href="https://github.com/1606835963aa/SilverCityGambler/releases/latest">
    <img src="https://img.shields.io/github/v/release/1606835963aa/SilverCityGambler?style=flat-square&color=8E1C36&label=Download" alt="Latest Release" />
  </a>
  <a href="https://github.com/1606835963aa/SilverCityGambler/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/1606835963aa/SilverCityGambler/ci.yml?style=flat-square&label=CI" alt="CI Status" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-AGPL--3.0-2F6FEB?style=flat-square" alt="License: AGPL-3.0" />
  </a>
  <img src="https://img.shields.io/badge/Windows-10%20%2F%2011-0078D6?style=flat-square" alt="Windows 10/11" />
  <a href="#benchmarks">
    <img src="https://img.shields.io/badge/Live%20Cleared-Red%20Rose%20I--VIII-1F883D?style=flat-square" alt="Live Verified Red Rose I-VIII" />
  </a>
</p>

<p>
  <a href="#quick-start">📥 Download</a> &nbsp;·&nbsp;
  <a href="#highlights">✨ Highlights</a> &nbsp;·&nbsp;
  <a href="#benchmarks">🏆 Benchmarks</a> &nbsp;·&nbsp;
  <a href="#roadmap">🗺️ Roadmap</a> &nbsp;·&nbsp;
  <a href="#dev">🛠️ Build & Dev</a> &nbsp;·&nbsp;
  <a href="README.md">🇨🇳 简体中文文档</a>
</p>

</div>

---

<p align="center">
  <img src="docs/images/preview_console_light.webp" alt="Alf Assistant console in light mode" />
  <br />
  Opponent artwork from the <a href="https://silverpalace.leyuansu.com/zh-cn/roles">official Silver Palace character gallery</a>.
</p>

> [!IMPORTANT]
> - **Pure Vision · Zero Intrusion**: Built strictly on screen capture, local Windows WinRT OCR, and OS-level mouse input (`SendInput`). **No memory reading, DLL injection, packet interception, or anti-cheat bypass.**
> - **Opt-In Free Time Claiming & Anti-Crystal Guard**: Stamina / Free Time reward claiming is **disabled by default**. When explicitly enabled (by run count or drain mode), it works across both victory and defeat settlement screens, automatically steps down batch size via `[-]` when Free Time is lower than batch cost, and **never confirms Reactor Crystal refill popups**.
> - **Unofficial & Risk Notice**: Licensed under [GNU AGPL-3.0](LICENSE) for computer vision & deckbuilder AI research. Not affiliated with *Silver Palace* or its developers. Automated input may violate online game terms of service — use at your own risk.

---

<a id="quick-start"></a>

## 📥 30-Second Quick Start

No Python installation required — download the standalone Windows desktop app:

1. Download `SilverCityGambler-v1.1.0-win64.zip` from **[GitHub Releases](https://github.com/1606835963aa/SilverCityGambler/releases/latest)**.
2. **Extract the entire ZIP** to any folder, then double-click **`SilverCityGambler.exe`** to open Alf Assistant. Folder names can include Chinese characters.
3. **A 16:9 game picture is required.** Outside combat, press Esc → Settings → Graphics → Basic. Use Full Screen on a 16:9 display. On other displays, choose Windowed and apply a 16:9 resolution that fits. For example, on a 2560×1600 screen, try 2560×1440 or 1920×1080. Leave your Windows resolution unchanged.
4. For [Coffee Workshop](#coffee-workshop), open stage selection in the game, pick a stage in the assistant and click **Start brewing**. For *Scarlet Gambit*, press **F** at the table. Stay on the opponent screen with **Challenge** at the bottom right.
   - In **Live Auto**, pick an opponent card, select a stage number, check the lounge and round count, then click **Start Challenge**. Choose **Auto Progress** to play uncleared stages in order.
   - **Rewards** default to **Skip**. **By run** limits how many runs can pay out. Each reward costs 5 Free Time and a run can pay out multiple rewards. **Use all** stops claiming when fewer than 5 Free Time remain.
   - In **Hints Only**, start the game, play and claim rewards yourself. Press **F9** for play and shop suggestions.
5. Open **Quick start** to check the current window size. Click the in-game screenshot next to step 2 to enlarge the opponent selection screen. The assistant checks the picture between black bars. It pauses if it cannot confirm a 16:9 picture and resumes when the game returns to a supported layout.

> [!TIP]
> - **Administrator Elevation (Windows UIPI)**: **Hints Only** in Scarlet Gambit works with standard privileges. If *Silver Palace* runs as administrator, click **Relaunch as Admin** before starting automatic play or brewing.
> - **Instant Failsafes**: **`F9`** Start/Stop · **`F12`** / **`Pause`** Emergency Stop · Flick mouse to **top-left `(0, 0)`** to abort · Alt-tabbing out pauses gently without stealing window focus.
> - **Checksum Verification**: Because open-source builds are unsigned, Windows SmartScreen may warn on first launch. Verify via `SHA256SUMS.txt` on the release page or build directly from source below.
> - **Portable Card Edits (`user_cards.json`)**: GUI card edits in portable EXE builds are saved to `user_cards.json` beside the EXE so upgrades never erase your local edits. If you ingested cards in v1.0.1, back up `_internal/data/cards.json` (or `data/cards.json`) as `cards-v1.0.1.json` beside the new EXE before upgrading to auto-migrate differences once while keeping the backup; copy `user_cards.json` with the EXE when moving folders.

---

<a id="highlights"></a>

## ✨ Highlights

| Feature | What It Does |
| :--- | :--- |
| 🎯 **Auto Progress** | Red Rose has eight stages. Each other opponent has three. The assistant checks the clear and lock icons and plays unlocked, uncleared stages in order. |
| 🧠 **Zero-UI Strategy Engine** | Exact top-to-bottom scoring simulator modeling Informant triggers, enchantments (Fear / Cunning / Joy / Fated), seals, and rule overrides; pairs a live deck tracker with Monte Carlo draw-EV discard search, 5-clue interest management, Fated-card unsellable protection, and drag-to-reorder positioning. |
| 📖 **Reading new cards** | Shop offers and owned-card popups share the same Chinese and English rules for timing, conditions, targets and effect order. The assistant skips automatic purchases of unfamiliar cards when their descriptions are incomplete or their growth depends on unobserved events. |
| 👁️ **Hybrid Vision & Selection Self-Check** | Pure-vision rank & 4-suit hand recognition (works natively across EN & ZH) with mid-deal stability waits and post-click visual selection verification + auto-repair; backed by card artwork matching and a persistent WinRT OCR worker scaling seamlessly across 720p / 1080p / 2K / 4K (16:9). |
| 🍎 **Desktop App** | The Edge WebView2 app supports light and dark themes and English and Chinese. It includes a live console, Card Review, an always-on-top Mini Pill, **SHA-256 verified updates** and **opt-in UID-redacted anomaly feedback**. |

---

<a id="benchmarks"></a>

## 🏆 Live Verification & Offline Benchmarks

Verified end-to-end on live *Silver Palace* (`1920×1080`) with **Auto Progress** enabled, clearing **Red Rose Difficulties V → VI → VII → VIII** back-to-back (`4/8` → `8/8` auto-stop) with **`0` blocked inputs** and **`0` Free Time spent**:

| Live Stage Cleared | Room Modifiers | Result | Final Round Live Score |
| :--- | :--- | :---: | :---: |
| **Red Rose · Difficulty V** | Round Table Parlor · 12 Rounds | **1st-Try Clear** | R12: `23,816 / 16,000` |
| **Red Rose · Difficulty VI** | Velvet Alcove · 12 Rounds · Fated | **1st-Try Clear** | R12: `40,386` |
| **Red Rose · Difficulty VII** | 14 Rounds · `-1` Discard | **1st-Try Clear** | R14: `42,476` |
| **Red Rose · Difficulty VIII** | 14 Rounds · `-1` Discard · Fated | **Cleared on Auto-Retry #2** | R14: **`44,026 / 37,500`** → auto-stop at `8/8` |

<details>
<summary><b>📊 Expand: Full 6-Opponent Offline Benchmark (10 games each) & Data Honesty Note</b></summary>

<br />

> **Data Honesty Note**: Per-round score thresholds in `data/rules.json` are fully verified for Difficulties I–V and VI R11 (`12000`). A few intermediate rounds in VI (R12), VII (R11–12), and VIII (R10–11) remain flagged `thresholds_verified: false` (live runs always prioritize real-time OCR targets). Opponents 02–06 (Alf through Gratia) support `I/II/III` lounge mapping and pagination in the engine; community live feedback is welcome.

Deterministic seeded benchmark across randomized decks and shops (`python -X utf8 tools/benchmark_sim.py`):

| Opponent | Difficulty | Win Rate | Avg Peak Hand | Avg Ending Clues |
| :--- | :--- | :---: | :---: | :---: |
| 01 Red Rose (红蔷薇) | II (8 Rounds) | **100%** (10/10) | 8,761 | 47.1 |
| 01 Red Rose (红蔷薇) | IV (12 Rounds) | **100%** (10/10) | 20,718 | 45.7 |
| 01 Red Rose (红蔷薇) | VI (Fated) | **100%** (10/10) | 22,074 | 45.6 |
| 01 Red Rose (红蔷薇) | VIII (`-1` Discard, 45% Fated) | **100%** (10/10) | 31,191 | 46.2 |
| 02 Alf (6 Slots, 3 Plays) | I (Velvet Alcove) | **100%** (10/10) | 19,603 | 33.6 |
| 03 Lorraine (No Face Cards) | VI | **100%** (10/10) | 20,786 | 45.2 |
| 04 Bentham (No Interest) | VI | **100%** (10/10) | 18,929 | 16.2 |
| 05 Argos (10 Hand, 4 Slots) | VI | **100%** (10/10) | 17,314 | 48.3 |
| 06 Gratia (2-Suit Deck) | VI | **100%** (10/10) | 19,545 | 45.6 |

</details>

---

<a id="roadmap"></a>

## 🗺️ Long-Term Roadmap (TODO)

> These are early ideas and long-term exploration directions with no fixed release schedule. Priorities and approaches will evolve with game updates and real-world feasibility; every future module will keep the same **pure-vision, zero memory reading/injection** and **resource-safety** guardrails.

- [ ] **Near-Term · *Scarlet Gambit* Polish**: Finish remaining bilingual card entries/artworks, live-calibrate Opponents 03–06, and expand pure-vision hand insignia detection & targeted Wax Seals.
- [x] **Coffee Workshop** supports stage selection and single-session brewing for seven Daily Service stages and Peak Hours.
- [ ] **Mid-Term · Auto-Daily & All-in-One Collection**: Explore automated daily combat/farming and modular one-click routine collection across in-game systems.
- [ ] **Long-Term · Mobile Support**: Explore mobile automation (such as auto-playing *Scarlet Gambit* on mobile, prioritizing practical paths like Android emulators or ADB bridging due to OS input restrictions).

Feel free to share what you would like to see prioritized in [GitHub Issues](https://github.com/1606835963aa/SilverCityGambler/issues) or contribute via Pull Requests.

---

<a id="dev"></a>

## 🛠️ Build from Source & Development

### Coffee Workshop

1. Open Coffee Workshop in the Chinese game client with a 16:9 picture.
2. Choose **Coffee Workshop** in the assistant. Pick a Daily Service ticket or select **Peak Hours**.
3. Review the Free Time cost and optionally turn on **Auto-claim this session**. Click **Start brewing** or **Brew & claim**. The desktop console minimizes and the assistant selects the stage, checks its name, cost and button, then starts one session.

The seven Daily Service stages award stars for revenue, speed and consecutive orders. Peak Hours reports a score, order count and elapsed time. After ingredient selection, the assistant checks whether the game serves the drink directly or asks for heating or frothing.

Auto-claim defaults to off and resets on stage change or session end. In Peak Hours, **each reward costs 2 Free Time**. Leave auto-claim off to choose the quantity on the results screen. With auto-claim on, the assistant verifies the score sheet, selects **one reward** and checks the cost and balance before claiming. It never refills Free Time or retries a session.

If you started the stage manually, press **F9** on the first order’s bean and cup screen to let the assistant take over without claiming rewards. Keep the game in front. Press **F9** to stop or **F12** for an emergency stop.

<details>
<summary><b>💻 Run from Source, Headless CLI & Build Portable Windows EXE</b></summary>

<br />

**Requirements** include Windows 10 or 11, Python 3.10+, Windows OCR and Edge WebView2. RapidOCR runs locally without PyTorch or CUDA.

```powershell
# 1. Clone & install lightweight dependencies
git clone https://github.com/1606835963aa/SilverCityGambler.git
cd SilverCityGambler
pip install -r requirements.txt

# Optional. Install and verify the Chinese card reader. The bundled reader works without it.
python -X utf8 tools/prepare_card_ocr.py

# 2. Launch native desktop app (or double-click launch_gui.bat)
python -X utf8 -m scarlet_gambit.gui.app

# 3. Headless CLI mode (auto-progress / Hints Only)
python -X utf8 -m scarlet_gambit.runner.assistant --locale auto --opponent red_rose --auto-shop --auto-progress
python -X utf8 -m scarlet_gambit.runner.assistant --dry-run

# 4. Build portable standalone Windows ZIP (outputs to dist/SilverCityGambler-v1.1.0-win64.zip)
python -X utf8 tools/build_release.py --version v1.1.0
```

</details>

<details>
<summary><b>🧪 Unit Tests, Benchmarks & Privacy Hygiene Gate</b></summary>

<br />

Before opening a Pull Request, run the unified verification gate and benchmark:

```powershell
# 1. Unified verification gate (diff check + JS syntax + AST guards + history/icon contracts + isolated imports + full unit tests)
python -X utf8 tools/verify_all.py

# (Optional) ~1s fast check or install lightweight local pre-commit hook
python -X utf8 tools/verify_all.py --fast
python -X utf8 tools/verify_all.py --install-hook

# 2. Offline strategy win-rate benchmark
python -X utf8 tools/benchmark_sim.py --difficulties II IV VI VIII --opponent red_rose --games 25
```

</details>

<details>
<summary><b>📂 Repository Layout</b></summary>

<br />

```text
├── LICENSE                    # Full GNU AGPL-3.0 license text
├── README.md / README_EN.md   # Bilingual documentation (Chinese / English)
├── requirements.txt           # Lightweight Python dependencies
├── assets/                    # Transparent project logo (logo.png) & Windows app icon (app_icon.ico)
├── docs/images/               # UID-free Light & Dark desktop preview images
├── launch_gui.bat             # One-click Windows desktop launcher
├── launch_admin.bat           # Elevated CLI auto-progression launcher
├── data/                      # V2 bilingual card DB (87 cards), rules, 54 card icons, vision templates
├── locales/                   # Chinese (zh_CN.json) & English (en_US.json) UI lexicons
├── packaging/                 # PyInstaller standalone desktop entrypoint
├── scarlet_gambit/
│   ├── engine/                # Zero-UI strategy engine (scorer, deck tracker, Monte Carlo, shop AI)
│   ├── vision/                # 16:9 scaling, suit/rank CV, stage check scanner, icon matching, WinRT OCR
│   ├── runner/                # Bilingual FSM, clue ledger, failsafe input driver, sequential runner
│   ├── feedback/              # Opt-in UID-redacted anomaly detector & Scheme-C GitHub feedback collector
│   ├── settings_store.py      # Atomic settings store shared across standard & elevated launches
│   ├── updater.py             # Safe GitHub Releases auto-updater (SHA-256 + Zip Slip + rollback)
│   └── gui/                   # Modern Apple-style desktop GUI (local HTTP/SSE + Edge WebView2 shell)
├── tools/                     # Hygiene gate, card ingestion CLI, simulator benchmark, release builder
└── tests/                     # Windowless deterministic unit tests with redacted OCR fixtures
```

</details>

<details>
<summary><b>🤝 Contributing New Cards & PR Guidelines</b></summary>

<br />

When the assistant cannot identify a shop card, it rechecks the title and effect before saving a deduplicated **UID-free single-card crop** and the recognized text in `pending_cards/`. The **Card Review** badge counts captures that still need review. Saved and dismissed records help prevent duplicates. Check the image, capture time, round and shop slot before adding or dismissing a record. You can also use the CLI.

```powershell
python -X utf8 tools/card_ingest.py list
python -X utf8 tools/card_ingest.py template
# Fill in bilingual names & structured effects in pending_cards/review.json, then apply:
python -X utf8 tools/card_ingest.py apply pending_cards/review.json
```

**Contributions Welcome (Two-Branch Workflow: validate on `beta` first, then promote cleanly to `main`)**:
- Missing English/Chinese card translations and verified effect primitives;
- Exact live round thresholds for Difficulties VI–VIII and live validation for Opponents 02–06 (Alf–Gratia);
- Target `beta` for PRs, always pass `unittest discover` and `tools/check_hygiene.py --check-history`, and **never commit full-screen game screenshots containing personal UIDs**.

</details>

<details>
<summary><b>⚖️ License & Full Disclaimer (GNU AGPL-3.0)</b></summary>

<br />

Licensed under the **[GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE)** (see [LICENSE](LICENSE) for full legal terms):
- You are free to use, study, modify, and redistribute this project;
- Any modified version that is **distributed** or **offered to users over a network / cloud service** must release its **complete corresponding source code under AGPL-3.0** and preserve all copyright and license notices;
- *Silver Palace* (`《白银之城》`), its characters, artwork, and gameplay belong to their respective copyright holders. This software is provided **"AS IS"** without warranty of any kind.

</details>

---

<div align="center">

<sub>
  Alf Assistant · 阿芙小助手 · Silver Palace · 白银之城 · Scarlet Gambit · 红藤秘弈 · Coffee Workshop · 咖啡工坊 · WinRT OCR · AGPL-3.0
</sub>

</div>
