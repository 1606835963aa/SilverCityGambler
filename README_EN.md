<div align="center">

<img src="assets/logo.png" alt="Alf Assistant logo" width="152" />

# Alf Assistant · 阿芙小助手

**Desktop assistant for Scarlet Gambit and Coffee Workshop in Silver Palace**

Pick a portrait to play one of 23 Scarlet Gambit stages, or choose a Coffee Workshop ticket and let Alf handle the orders for one session.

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
</p>

</div>

**[Download for Windows](https://github.com/1606835963aa/SilverCityGambler/releases/latest)** · [Setup](#quick-start) · [Scarlet Gambit](#scarlet) · [Coffee Workshop](#coffee) · [Live tests](#benchmarks) · [Development](#dev)

| Mode | Game language | What Alf can do |
| --- | --- | --- |
| [Scarlet Gambit](#scarlet) | English or Chinese | Play a selected stage, progress automatically, handle discards and shopping, or show suggestions only |
| [Coffee Workshop](#coffee) | Chinese | Select any of seven Daily Service stages or Peak Hours and brew for one session |

> Both modes skip rewards that cost Free Time by default. Press **F12** or **Pause** to stop immediately.

> **Repository rename** · Update to [v1.2.1](https://github.com/1606835963aa/SilverCityGambler/releases/tag/v1.2.1) or later. Once the repository moves to `AlfAssistant`, anyone still on v1.2.0 or earlier will need to download the new version manually once.

<a id="quick-start"></a>

## Setup

1. Get the file ending in `-win64.zip` from the [latest release](https://github.com/1606835963aa/SilverCityGambler/releases/latest). **Alf Assistant** keeps the `SilverCityGambler` name for the repository and executable.
2. Extract the entire archive and run **`SilverCityGambler.exe`** on Windows 10 or 11. No Python installation is required. You can check for updates in the app. When moving to another folder, keep `user_cards.json` beside the executable.
3. Use a **16:9 game picture**, preferably **1920×1080**. On other displays, choose Windowed under **Settings → Graphics → Basic**. Leave your Windows resolution unchanged. Check the window size in **Quick start**.
4. Keep the game in the foreground. If the game runs as administrator, click **Relaunch as Admin** before starting automation. **Hints Only** works with standard permissions.

Alf uses screen captures, local image and text recognition, and Windows mouse input. It never reads game memory or injects code. The desktop app offers English and Chinese menus, a compact always-on-top view and updates verified with SHA-256. Diagnostic feedback is off by default.

<a id="highlights"></a>
<a id="scarlet"></a>

## Scarlet Gambit

<p align="center">
  <img src="docs/images/preview_console_light.webp" alt="Alf Assistant console in light mode" />
  <br />
  Opponent artwork from the <a href="https://silverpalace.leyuansu.com/zh-cn/roles">official Silver Palace character gallery</a>.
</p>

1. Press **F** at the table and stay on the opponent screen with **Challenge** in the lower right.
2. Select **Live Auto** and click a portrait. **Red Rose** has eight stages (I–VIII). **Alf, Lorin, Bentham, Argos and Gratia** each have three (I–III).
3. Pick a stage, check the lounge and round count, then click **Start Challenge**. Choose **Auto Progress** to skip cleared and locked stages and play the rest in order.

**Prefer to play yourself?** Select **Hints Only**, start a game manually and press **F9** for play and shopping suggestions. You control the cards and rewards.

**Rewards** cost 5 Free Time each. **By run** limits the number of runs that pay out. One run can yield several rewards. **Use all** stops claiming when fewer than 5 Free Time remain. Alf will never spend Reactor Crystals on refills.

### How Alf chooses a play

- **Recognition** uses ranks and suits for the hand. In the shop, Alf checks known artwork against prices, buttons and modifiers. The same card can share one rule across languages. Menus, missing artwork and some effects still require text recognition. Alf skips uncertain purchases.
- **Strategy** accounts for the opponent’s deck, hand size, plays and clue rules. With two plays left, Alf compares opening hands and checks whether the remaining cards can cover the gap. Shop choices account for the next round’s target.
- **Verification** checks the actual score after a play and the clue balance and inventory after a purchase. [Recognition and strategy details in Chinese](docs/SCARLET_DECISIONS.md)

<a id="coffee"></a>

## Coffee Workshop

1. Open Coffee Workshop in the Chinese game client with a 16:9 picture.
2. Choose **Coffee Workshop** in the assistant. Pick a Daily Service ticket or select **Peak Hours**.
3. Review the Free Time cost and optionally turn on **Auto-claim this session**. Click **Start brewing** or **Brew & claim**. The desktop console minimizes and the assistant selects the stage, checks its name, cost and button, then starts one session.

The seven Daily Service stages award stars for revenue, speed and consecutive orders. Peak Hours reports a score, order count and elapsed time. After ingredient selection, the assistant checks whether the game serves the drink directly or asks for heating or frothing.

Auto-claim defaults to off and resets on stage change or session end. In Peak Hours, **each reward costs 2 Free Time**. Leave auto-claim off to choose the quantity on the results screen. With auto-claim on, the assistant verifies the score sheet, selects **one reward** and checks the cost and balance before claiming. It never refills Free Time or retries a session.

If you started the stage manually, press **F9** on the first order’s bean and cup screen to let the assistant take over without claiming rewards. Keep the game in front. Press **F9** to stop or **F12** for an emergency stop.

<a id="benchmarks"></a>

## Live tests

These runs used a 1920×1080 game picture with automatic reward claiming off.

| Opponent | Test | Result |
| --- | --- | --- |
| Red Rose | Auto Progress V → VIII | Advanced from 4/8 to 8/8 and stopped. VIII took one retry. |
| Alf and Argos | Stage III for each opponent, English UI | Cleared both stages |
| Lorin | Stage III, English UI, v1.2.0 portable Windows build | Selected the stage, started play, completed 14 rounds, skipped rewards and stopped |

Automated tests cover stalls on **Level Selection** and repeated **Try Again** clicks after a win in English. The 2560×1440 Red Rose VI selection test used a simulated screen. A full English I → VIII run at that resolution still needs live testing.

**If the assistant stalls**, update it and check the game’s aspect ratio. For a small window, try 1920×1080. If the problem persists, [open an issue](https://github.com/1606835963aa/SilverCityGambler/issues) with the app version, game language, window dimensions, stage and the step where it stopped. Hide your player ID in screenshots.

<a id="roadmap"></a>

## What’s next

Current priorities include verifying more card artwork and effects, testing additional opponents and improving hand mark recognition. Daily tasks and mobile support are longer-term ideas.

<a id="dev"></a>

## 🛠️ Build from Source & Development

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

# 4. Build portable standalone Windows ZIP (outputs to dist/SilverCityGambler-v1.2.1-win64.zip)
python -X utf8 tools/build_release.py --version v1.2.1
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

# 2. Offline simulation for comparing strategies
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
├── data/                      # V2 bilingual card DB (94 cards), rules, 89 card icons, vision templates
├── locales/                   # Chinese (zh_CN.json) & English (en_US.json) UI lexicons
├── packaging/                 # PyInstaller standalone desktop entrypoint
├── scarlet_gambit/
│   ├── engine/                # Zero-UI strategy engine (scorer, deck tracker, Monte Carlo, shop AI)
│   ├── vision/                # 16:9 scaling, suit/rank CV, stage check scanner, icon matching, WinRT OCR
│   ├── runner/                # Bilingual FSM, clue ledger, failsafe input driver, sequential runner
│   ├── feedback/              # Opt-in UID-redacted anomaly detector & Scheme-C GitHub feedback collector
│   ├── settings_store.py      # Atomic settings store shared across standard & elevated launches
│   ├── updater.py             # Safe GitHub Releases auto-updater (SHA-256 + Zip Slip + rollback)
│   └── gui/                   # Desktop GUI (local HTTP/SSE + Edge WebView2 shell)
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

Target `beta` for pull requests and run `python -X utf8 tools/verify_all.py`. Submit only reviewed card artwork and rules. Keep raw game captures and screenshots containing player IDs out of the repository.

</details>

## License

Alf Assistant is licensed under [GNU AGPL-3.0](LICENSE). Silver Palace characters and artwork belong to their respective owners.
