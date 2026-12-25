# Windows Live Facts (*Silver Palace* / Windows 10 & 11)

Field-verified behaviors on live Windows 10/11 clients so remote contributors and agents avoid repeating past P0/P1 regressions.

## 1. `UnrealWindow` Detection, Capture & Input
- **Window class & identity**: *Silver Palace* creates a visible top-level window of class `"UnrealWindow"`. Positive matching uses executable basename (`silverpalace*.exe`, excluding `helper`/`launcher`/`updater`/`crash`) first, then localized title (`白银之城`, `白銀之城`, `Silver Palace`) with a blocklist against other Unreal games/editors. Never guess by window size.
- **Minimized (`IsIconic`) trap**: when the game window is minimized, `win32gui.GetClientRect(hwnd)` returns `(0, 0, 0, 0)`. `detect_game_window()` explicitly checks `IsIconic(hwnd)` so GUI diagnostics report `found=True` with `0x0` rather than falsely claiming the game is closed, while `LiveWindowFrameSource.capture_rgb()` raises `FocusLost` instead of capturing empty pixels.
- **Why background clicks fail**: Unreal Engine's input loop ignores synthetic background `PostMessageW` mouse clicks. Reliable clicks require foreground focus + `SendInput` (and `NEUTRAL_CURSOR_POS = (960, 620)` parking to clear card hover-zoom).
- **Capture behavior**: `PrintWindow(..., PW_RENDERFULLCONTENT=2)` can capture DX11/DX12 Unreal surfaces even when occluded, whereas `PIL.ImageGrab.grab` captures visible desktop pixels (requiring the game window to be unoccluded in the foreground).

## 2. Logical 1080p Wax Seal Right-Tray Geometry & HUD Timing
All UI coordinates in `scarlet_gambit/vision/coordinates.py` are calibrated in logical `1920x1080` and scaled via `ViewportTransform`:
- **Right-tray slot centers** (above `火漆印章 k/2` / `Wax Seals k/2` at `y ≈ 437`):
  - `1/2` held seal: `(1609, 372)`
  - `2/2` held seals: `(1570, 372)` and `(1647, 372)`
- **Action pills after clicking a held seal**:
  - Sell pill (`N | 出售`): opens at `dy = +67` (`y ≈ 439`), visually **occluding** the `火漆印章 k/2` counter label.
  - Use pill (`使用` / `Use`): opens at `dy = +122` (`(sx, 494)`). `_find_wax_seal_use_button` restricts matches strictly below the sell pill (`y >= 465`, `1480 <= cx <= 1780`) to prevent accidental sells.
- **Tooltip header vs. shop overlap**:
  - Popup tooltip region is `x0 >= 1200`, `1220 <= cx <= 1565`, `420 <= cy <= 570`.
  - Header lines sit in `y = 420..485`; body lines in `y > 485` can overlap Shop Slot 1/3 text (`SHOP_SLOT_BOXES[1]` / `[3]`). `_detect_wax_seal_popup_card_id` matches the header first and returns `"__conflict__"` on header/body disagreement rather than firing the wrong seal.
- **1-frame HUD lag**: after buying or using a Wax Seal (especially `seal_data_leak`), HUD clue balance and tray counters lag by ~1 frame; wait for settled confirmation before committing ledger/state updates.

## 3. WinRT OCR (`Windows.Media.Ocr`) Quirks
- **Dark artwork** can leave WinRT with no text or just one or two fragments in the upper-left title area. On non-flat frames at least `1600x900`, `PersistentWinRTOcr.recognize_rgb` retries at `1440x810` and maps word boxes back to the original frame. The English opponent menu also checks the Challenge panel for missing Cleared progress.
- **Spaced Chinese characters**: WinRT OCR frequently inserts spaces between CJK glyphs (e.g., `红 藤 秘 弈`). Always normalize via `normalize_text` before matching keywords or card names.
- **Dropped 2-character white titles**: short bright titles over animated shop backgrounds are often missed by OCR; `shop_vision.py` combines slot border color + RGB artwork icon matching (`data/templates/card_icons.npz`) + effect-text lookup to remain resilient.
- **Garbled Fated / edition tags**: OCR frequently corrupts glowing modifier prefixes (`宿命` / `Fated`, editions); rely on tolerant normalization and visual cues rather than brittle exact string checks.
- **PowerShell 5.1 WinRT type loading**: querying `[Windows.Media.Ocr.OcrEngine]` in Windows PowerShell 5.1 requires first loading `[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]` (see `ocr_worker.ps1` and `tools/env_snapshot.py`).

## 4. Windows Subprocess & Updater Traps
- **NEVER use `DETACHED_PROCESS` (`0x00000008`) with `powershell.exe`**: combining `CREATE_NO_WINDOW | DETACHED_PROCESS` breaks PowerShell's console host initialization, causing it to exit `0` silently without executing `-File`.
  - **Required pattern** (`scarlet_gambit/updater.py`): `CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP` (`0x08000000 | 0x00000200`) plus `stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL`.
  - Guarded automatically by `tools/verify_all.py::check_static_guards`.
- **English Windows `cp1252` default encoding**: GitHub Actions `windows-latest` defaults Python stdio/files to `cp1252`. Always spawn Python test/tool subprocesses with `-X utf8` (guarded automatically by `tools/verify_all.py::check_static_guards`).

## 5. UIPI Admin Elevation Boundary
- *Silver Palace* commonly runs elevated (Administrator). An unelevated Python/GUI process can still capture pixels and run OCR, but Windows UIPI silently blocks `SendInput` (`SendInput` returns `0` / `ERROR_ACCESS_DENIED`).
- `GuiController` surfaces `is_process_admin()` in the environment banner and provides `relaunch_elevated()` (UAC `ShellExecuteW(..., "runas", ...)`) so users elevate only when live automation requires input injection.
