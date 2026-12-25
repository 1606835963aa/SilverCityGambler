#!/usr/bin/env python3
"""Reproducible Windows portable package builder for 阿芙小助手 (Alf Assistant).

Builds a fast-starting `--onedir` GUI bundle via PyInstaller, embeds `assets/app_icon.ico`,
includes AGPL-3.0 license & quickstart notes, compresses into a portable ZIP archive, and
emits SHA-256 checksums ready for GitHub Releases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scarlet_gambit import DISPLAY_NAME_EN, DISPLAY_NAME_ZH
from scarlet_gambit.updater import APP_NAME, parse_semver
from scarlet_gambit.vision.card_text_model import MODEL_NAME, verified_model

QUICKSTART_TXT = f"""============================================================
  {DISPLAY_NAME_ZH} ({DISPLAY_NAME_EN}) · Windows 便携版使用说明
============================================================

1. 快速启动
   - 请先将整个压缩包完整解压到普通目录（不要直接在压缩包内双击运行）。
   - 双击 `{APP_NAME}.exe` 打开{DISPLAY_NAME_ZH}。
   - 在控制台打开「新手指南」查看画面比例与开始位置。游戏画面仅支持 16:9。
   - 在游戏中按 Esc，选择「设置 → 图像 → 基础」。非 16:9 屏幕可用窗口模式，
     选择能完整显示的 1920×1080、1600×900 或 1280×720。
   - 到「红藤秘弈」牌桌旁按 F，停在右下角显示「挑战」的对手选择页。
     在「自动实战」下点选对手立绘，再选包厢或「自动推关」，点击「开始竞秘」。
     使用「辅助提示」时，由你操作游戏，助手提供出牌和商店建议。
   - 玩「咖啡工坊」时，在中文游戏里打开选关页，再到助手中选择「咖啡工坊」，
     点选日常营业关卡或峰值营业，点击「开始制作」。
     默认不领奖。峰值营业每份消耗 2 点空闲行程，自动领取只领 1 份。
     如需自选份数，请关闭自动领取，在游戏结算页手动选择。

2. 管理员权限提示（重要）
   - 红藤秘弈的「辅助提示」使用普通权限即可运行。
   - 如果《白银之城》以管理员身份运行，请在自动打牌或制作咖啡前
     点击软件顶部的「以管理员重启」按钮，或右键 `{APP_NAME}.exe`
     选择「以管理员身份运行」。

3. 随时安全急停
   - F9  : 启动 / 停止助手
   - F12 / Pause : 立即急停
   - 也可直接将鼠标快速甩到屏幕左上角 (0, 0) 触发急停。
   - 红藤秘弈的「竞秘奖励」默认不领取。每份消耗 5 点空闲行程，
     一局可能领取多份。助手不会使用反应堆结晶补充空闲行程。

4. 运行环境说明
   - 本软件为独立 Windows 桌面应用（基于系统内置 Edge WebView2 渲染，
     启动时不会弹出浏览器标签页或命令行黑框）。
   - 支持解压到任意中文或英文路径直接双击运行。

5. 安全与开源声明（GNU AGPL-3.0）
   - 本软件为未签名开源打包产物，Windows SmartScreen 或杀软可能会提示未知发布者；
     可核对 GitHub Releases 中的 SHA256SUMS.txt，或直接从源码自行构建：
     https://github.com/1606835963aa/SilverCityGambler
   - 完整开源协议见同目录 `LICENSE` 文件。
"""


def _write_version_file(build_dir: Path, version: str) -> Path:
    """Set localized Windows display names while keeping the executable name used by the updater."""
    parsed = parse_semver(version)
    numbers = parsed[:4] if parsed else (0, 0, 0, 0)
    label = version.lstrip("vV")
    tables = []
    for locale, name in (("080404B0", DISPLAY_NAME_ZH), ("040904B0", DISPLAY_NAME_EN)):
        fields = {
            "ProductName": name,
            "FileDescription": name,
            "OriginalFilename": f"{APP_NAME}.exe",
            "FileVersion": label,
            "ProductVersion": label,
        }
        strings = ", ".join(f"StringStruct({key!r}, {value!r})" for key, value in fields.items())
        tables.append(f"StringTable({locale!r}, [{strings}])")
    build_dir.mkdir(parents=True, exist_ok=True)
    path = build_dir / "version_info.txt"
    path.write_text(
        f"VSVersionInfo(ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}), "
        f"kids=[StringFileInfo([{', '.join(tables)}]), "
        "VarFileInfo([VarStruct('Translation', [2052, 1200, 1033, 1200])])])",
        encoding="utf-8",
    )
    return path.resolve()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _inventory(root: Path) -> dict[str, str]:
    if root.is_symlink():
        raise ValueError(f"Unexpected symlink in release: {root.name}")
    files: dict[str, str] = {}
    for item in sorted(root.rglob("*")):
        if item.is_symlink():
            raise ValueError(f"Unexpected symlink in release: {item.name}")
        if item.is_file():
            files[item.relative_to(root).as_posix()] = _sha256_file(item)
    return files


def build_release(
    version: str,
    *,
    skip_pyinstaller: bool = False,
    dist_dir: Path | None = None,
    build_dir: Path | None = None,
) -> tuple[Path, Path]:
    dist_dir = Path(dist_dir) if dist_dir is not None else (REPO_ROOT / "dist")
    build_dir = Path(build_dir) if build_dir is not None else (REPO_ROOT / "build")
    app_dir = dist_dir / APP_NAME

    if not skip_pyinstaller:
        if app_dir.exists():
            shutil.rmtree(app_dir)
        if build_dir.exists():
            shutil.rmtree(build_dir)

        sep = ";" if sys.platform == "win32" else ":"
        card_model = verified_model(REPO_ROOT / "ocr_models" / MODEL_NAME)
        cmd = [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--onedir",
            "--windowed",
            "--name",
            APP_NAME,
            "--version-file",
            str(_write_version_file(build_dir, version)),
            "--icon",
            str(REPO_ROOT / "assets" / "app_icon.ico"),
            "--workpath",
            str(build_dir),
            "--distpath",
            str(dist_dir),
            "--specpath",
            str(build_dir),
            # Bundle runtime data, locales, logo/ico, GUI web assets, and OCR PowerShell worker
            "--add-data",
            f"{REPO_ROOT / 'data'}{sep}data",
            *(["--add-data", f"{card_model}{sep}ocr_models"] if card_model else []),
            "--add-data",
            f"{REPO_ROOT / 'locales'}{sep}locales",
            "--add-data",
            f"{REPO_ROOT / 'assets'}{sep}assets",
            "--add-data",
            f"{REPO_ROOT / 'scarlet_gambit' / 'gui' / 'web'}{sep}scarlet_gambit/gui/web",
            "--add-data",
            f"{REPO_ROOT / 'scarlet_gambit' / 'vision' / 'ocr_worker.ps1'}{sep}scarlet_gambit/vision",
            # Collect pywebview + pythonnet / WebView2 managed assemblies and local RapidOCR ONNX models
            "--collect-all",
            "webview",
            "--collect-all",
            "clr_loader",
            "--collect-all",
            "pythonnet",
            "--collect-all",
            "rapidocr_onnxruntime",
            "--collect-all",
            "onnxruntime",
            # Explicit Win32 hidden imports
            "--hidden-import",
            "win32gui",
            "--hidden-import",
            "win32api",
            "--hidden-import",
            "win32con",
            "--hidden-import",
            "win32process",
            "--hidden-import",
            "pywintypes",
            "--hidden-import",
            "clr",
            # Trim heavy unused GUI toolkits (Windows uses Edge WebView2 / WinForms only) & dev libs
            "--exclude-module",
            "PyQt5",
            "--exclude-module",
            "PyQt6",
            "--exclude-module",
            "PySide2",
            "--exclude-module",
            "PySide6",
            "--exclude-module",
            "qtpy",
            "--exclude-module",
            "gi",
            "--exclude-module",
            "tkinter",
            "--exclude-module",
            "matplotlib",
            "--exclude-module",
            "scipy",
            "--exclude-module",
            "pytest",
            str(REPO_ROOT / "packaging" / "entrypoint.py"),
        ]
        print("[build] Running PyInstaller...", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

    exe_path = app_dir / f"{APP_NAME}.exe"
    if not exe_path.is_file():
        raise FileNotFoundError(f"Expected built executable not found: {exe_path}")

    # Repacking a directory after running the app risks publishing private
    # captures or user data. Only accept a pristine, previously built tree.
    manifest = dist_dir / f"{APP_NAME}.files.json"
    if skip_pyinstaller:
        if not manifest.is_file():
            raise ValueError("Missing build manifest or modified bundle. Run a clean build before packaging.")
        try:
            expected = json.loads(manifest.read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(
                "Missing build manifest or modified bundle. Run a clean build before packaging."
            ) from exc
        actual = _inventory(app_dir)
        if not isinstance(expected, dict) or expected != actual:
            raise ValueError("Missing build manifest or modified bundle. Run a clean build before packaging.")

    # Include .NET Framework app config (loadFromRemoteSources for Mark-of-the-Web ZIPs),
    # AGPL-3.0 license, README, and quickstart notes alongside executable.
    (app_dir / f"{APP_NAME}.exe.config").write_text(
        '<?xml version="1.0" encoding="utf-8" ?>\n'
        "<configuration>\n"
        "  <runtime>\n"
        '    <loadFromRemoteSources enabled="true" />\n'
        "  </runtime>\n"
        "</configuration>\n",
        encoding="utf-8",
    )
    shutil.copy2(REPO_ROOT / "LICENSE", app_dir / "LICENSE")
    shutil.copy2(REPO_ROOT / "README.md", app_dir / "README.md")
    if (REPO_ROOT / "README_EN.md").is_file():
        shutil.copy2(REPO_ROOT / "README_EN.md", app_dir / "README_EN.md")
    (app_dir / "使用说明.txt").write_text(QUICKSTART_TXT, encoding="utf-8")

    files = _inventory(app_dir)
    manifest.write_text(json.dumps(files, ensure_ascii=False, indent=2), encoding="utf-8")
    zip_name = f"{APP_NAME}-{version}-win64.zip"
    zip_path = dist_dir / zip_name
    if zip_path.exists():
        zip_path.unlink()

    print(f"[build] Compressing {zip_path.name}...", flush=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in files:
            zf.write(app_dir / rel, f"{APP_NAME}/{rel}")

    digest = _sha256_file(zip_path)
    sums_path = dist_dir / "SHA256SUMS.txt"
    sums_path.write_text(f"{digest}  {zip_name}\n", encoding="utf-8")
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[build] Done: {zip_path} ({size_mb:.2f} MiB)", flush=True)
    print(f"[build] SHA-256: {digest}", flush=True)
    return zip_path, sums_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Build the {DISPLAY_NAME_EN} portable Windows ZIP.")
    parser.add_argument("--version", default="v1.0.0", help="Release tag version (default: v1.0.0)")
    parser.add_argument("--zip-only", action="store_true", help="Skip PyInstaller and re-zip existing dist/SilverCityGambler")
    parser.add_argument("--dist-dir", type=Path, default=None, help="Optional alternate output directory (useful if dist/ exe is running)")
    args = parser.parse_args(argv)
    build_release(args.version, skip_pyinstaller=args.zip_only, dist_dir=args.dist_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
