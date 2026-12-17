<div align="center">

<!-- 如需替换项目 Logo，直接覆盖 assets/logo.png 即可 -->
<img src="assets/logo.png" alt="白银城赌神 Logo" width="168" />

# 白银城赌神 · Silver City Gambler

**《白银之城》「红藤秘弈（Scarlet Gambit）」开源策略大脑、视觉识别与全自动推关桌面助手**

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6.svg)](#快速开始)
[![Live Verified](https://img.shields.io/badge/实机验证-红蔷薇%20I～VIII%20全通-8E1C36.svg)](#实机验证与离线胜率基准)

</div>

---

> ### 免责声明与合规边界 / Disclaimer
>
> 1. **技术边界**：本项目严格基于**纯屏幕截图、本地 OCR（Windows 自带光学字符识别）与操作系统级鼠标输入（`SendInput`）**，**绝不包含任何内存读写、DLL 注入、封包拦截或反作弊绕过**。
> 2. **零体力消耗保护**：程序内置硬保护，通关结算时**永不自动点击消耗「空闲行程（Free Time）」的领取奖励按钮**，始终自动跳过。
> 3. **非官方与风险提示**：本项目为开源技术学习、计算机视觉与卡牌策略算法研究项目，与《白银之城》及其官方团队无任何隶属关系；游戏角色、美术及玩法版权归原著作权方所有。在线游戏使用任何自动化输入均可能触及服务条款与风控机制，请自行评估并承担全部使用后果。
> 4. **开源协议约束**：本项目采用 **[GNU AGPL-3.0](LICENSE)** 强传染开源协议，严禁闭源二次打包倒卖或改为收费云服务而不公开源码。

---

## 核心特性

### 1. 一键顺序自动推关（I → VIII）
- **纯像素关卡状态扫描（`scarlet_gambit/vision/stage_vision.py`）**：自动识别关卡列表中的绿色已通对勾（`✓`）、未通可挑战项（`○`）与未解锁锁标（`×`），自动跳过已通关难度，从低到高一路连推。
- **全通自动停机 & 连败熔断**：检测到全部难度通关（如 `已通关 8/8`）后自动安全停止；单个难度连续失败达到设定上限（默认 3 次）自动停止，避免无限空转。
- **全流程托管**：自动处理回合横幅、玩法引导弹窗、终局结算选择（默认稳妥点击「结算 / Tally」）、跳过耗体力奖励与首通奖励退出。

### 2. 现代苹果风格桌面控制中心（`scarlet_gambit/gui/`）
- **原生桌面壳 + 零前端构建**：基于 `pywebview`（Windows 原生 Edge WebView2 渲染），无 Node/npm 构建步骤，并支持 `--web` 浏览器模式一键降级。
- **双主题 & 中英双语**：支持浅色 / 深色外观实时切换、简体中文 / 英文界面切换。
- **四页工作台**：
  - **挂机控制台**：只读演练 / 自动实战一键切换、实时手牌与决策理由透视、连推开关、失焦温和待命、普通权限自动识别并支持一键「以管理员重启」。
  - **卡牌图鉴**：内置 73 张双语卡牌（47 知情者 / 9 拉格 / 17 火漆印章）与 44 张无 UID 轻量立绘小图，支持分类检索。
  - **待入库审核**：商店遇到未知新卡时自动去重并仅裁剪单卡图像入队（不含整屏 UID），支持界面内一键补全中英文名与效果。
  - **离线策略模拟**：无需打开游戏，直接在界面内跑跨对手、跨难度的胜率压测。
- **迷你置顶胶囊 & 全局热键**：一键切换紧凑置顶浮窗，`F9` 随时启停、`F12` 随时急停。

### 3. 零 UI 策略引擎（`scarlet_gambit/engine/`）
- **精确从上到下计分器**：数据驱动效果原子，完整建模知情者结算顺序、附魔（恐惧 / 狡猾 / 愉悦 / 宿命）、印记、包含牌型判定（两对/葫芦/四条均包含成对）以及规则改写（如 `辐射` 全计分、`Clemency` 四张同花/顺子等）。
- **蒙特卡洛期望弃牌 + 局内记牌器**：实时追踪剩余牌堆与得分缺口，抽样评估听牌期望（EV）；自动保护 `苦修` / `穷途之冠` 等残余弃牌加成，并为 `最后一战` 等终局倍率卡留力。
- **经济与构筑商店大脑**：根据当前对手牌堆（如无人物牌的洛林、双花色的格拉蒂娅）动态评估商品边际战力；守 5 线索利息档位（上限 25）、槽满自动卖弱换强（并通过 HUD 计数校验自动识别不可卖出的「宿命」卡防死循环）、自动拖拽重排知情者站位（`+传闻` → `+可信度` → `×可信度`）。

### 4. 双语与视觉混合识别（`scarlet_gambit/vision/`）
- **纯视觉手牌识别**：动态识别 6–12 张手牌点数与 4 种花色（月牙 / 蔷薇 / 雪花 / 羽毛），HSV 色相投票抗印记特效干扰，天然跨中英文。
- **16:9 多分辨率自适应**：支持 720p / 1080p / 2K (1440p) / 4K 及 16:9 窗口模式等比坐标换算。
- **立绘图标库 + 常驻 WinRT OCR 双保险**：按边框颜色分大类，结合轻量立绘特征匹配与常驻 WinRT OCR 进程（含 3D 倾斜文本 `TextAngle` 反算），解决 2 字卡名漏读与单字数字丢帧问题。

---

## 实机验证与离线胜率基准

### 实机通关验证（红蔷薇 难度 V → VI → VII → VIII）
- 已在《白银之城》1920×1080 实机环境下，开启「自动顺序推关」完整连续打通 **红蔷薇 难度 V、VI、VII、VIII**（从 `4/8` 一路推至 `8/8` 自动停机），全程 `0` 次输入拦截、`0` 点空闲行程消耗：
  - **难度 V（圆桌小厅，12 关）**：1 次首通，R12 实测 `23,816 / 16,000`
  - **难度 VI（丝绒耳室，12 关，含宿命）**：1 次首通，R12 实测 `40,386`
  - **难度 VII（14 关，弃牌 -1）**：1 次首通，R14 实测 `42,476`
  - **难度 VIII（14 关，弃牌 -1 + 宿命）**：自动重试后第 2 次通关，R13 实测 `40,260`，R14 决胜局实测 **`44,026 / 37,500`**，随后识别 `8/8` 自动停机

> **诚实说明**：`data/rules.json` 中难度 I–V 的每回合目标分均已核验（`thresholds_verified: true`）；难度 VI（R11–12）、VII（R11–12）、VIII（R10–11）仍有少数中间回合未在实机抓到清晰 OCR 读数，暂标为 `thresholds_verified: false`（实机运行时会优先采用实时读取到的真实目标分）。其余 5 名对手（阿尔夫～格拉蒂娅）已完成离线引擎验证与翻页适配，欢迎社区补充实机反馈。

### 离线策略引擎基准（`python -X utf8 tools/benchmark_sim.py`）
固定随机种子、全随机发牌与商店下每项 10 局离线压测结果（可随时复现）：

| 对手 / Opponent | 难度 / Difficulty | 通关胜率 | 场均单手峰值 | 终局均余线索 |
| :--- | :--- | :---: | :---: | :---: |
| 01 红蔷薇（Red Rose） | II（8 回合） | **100%** (10/10) | 9,531 | 46.8 |
| 01 红蔷薇（Red Rose） | IV（12 回合） | **100%** (10/10) | 21,505 | 45.3 |
| 01 红蔷薇（Red Rose） | VI（宿命） | **100%** (10/10) | 23,711 | 44.4 |
| 01 红蔷薇（Red Rose） | VIII（弃牌 -1，45% 宿命） | **100%** (10/10) | 30,861 | 35.7 |
| 02 阿尔夫（6 槽 3 出牌） | VI | **90%** (9/10) | 23,851 | 23.0 |
| 03 洛林（无人物牌） | VI | **100%** (10/10) | 21,967 | 45.2 |
| 04 边沁（无利息） | VI | **100%** (10/10) | 35,022 | 18.1 |
| 05 阿戈斯（10 手牌 4 槽） | VI | **100%** (10/10) | 25,386 | 42.5 |
| 06 格拉蒂娅（双花色牌堆） | VI | **100%** (10/10) | 22,148 | 43.2 |

---

## 快速开始

### 方式一：下载独立桌面软件（推荐，免安装 Python）

前往 **[GitHub Releases](https://github.com/1606835963aa/SilverCityGambler/releases/latest)** 下载 `SilverCityGambler-v1.0.0-win64.zip`：

1. 将压缩包完整解压到任意目录（支持中文路径，请勿在压缩包内直接双击）；
2. 双击 **`SilverCityGambler.exe`** 直接打开原生独立桌面软件（不会弹浏览器，也不弹黑框）；
3. 若《白银之城》以管理员权限运行，请点击软件右上角「**以管理员重启**」（或右键 `.exe` 以管理员运行）。

> **安全校验提示**：开源打包产物不含商业代码签名，Windows SmartScreen 首次运行可能提示「未知发布者」，可核对 Release 附带的 `SHA256SUMS.txt`，或使用下方源码方式自行运行与构建（`python -X utf8 tools/build_release.py`）。

---

### 方式二：从源码运行 / 自行打包

#### 环境要求
- **操作系统**：Windows 10 / 11（依赖系统内置 WinRT OCR 与 Win32 输入接口，无需安装 PyTorch / CUDA 等重型框架）
- **Python**：3.10 及以上版本
- **游戏分辨率**：任意 16:9 窗口或全屏（推荐 1920×1080），游戏语言支持简体中文 / 英文

#### 1. 安装依赖

```powershell
git clone https://github.com/1606835963aa/SilverCityGambler.git
cd SilverCityGambler
pip install -r requirements.txt
```

#### 2. 启动独立桌面软件（推荐）

双击根目录的 [`launch_gui.bat`](launch_gui.bat)，或在终端运行：

```powershell
# 启动独立原生桌面窗口（浅色/深色主题、中英双语、迷你置顶胶囊）
python -X utf8 -m scarlet_gambit.gui.app

# 如需自行打包免安装 Windows 独立软件（输出至 dist/SilverCityGambler-v1.0.0-win64.zip）
python -X utf8 tools/build_release.py --version v1.0.0
```

> **管理员权限说明（Windows UIPI）**：如果《白银之城》以管理员身份运行，普通权限程序的鼠标点击会被 Windows 系统安全机制拦截。请点击界面顶部的「**以管理员重启**」按钮（或右键 `launch_gui.bat` → 以管理员身份运行）；仅预览识别、逛卡牌图鉴或跑离线模拟时无需管理员权限。

### 3. 命令行模式（无界面极速挂机）

右键 [`launch_admin.bat`](launch_admin.bat) → **以管理员身份运行**（默认开启自动顺序推关 I → VIII），或手动传参：

```powershell
# 自动识别中英文，顺序推关（红蔷薇 I → VIII，全通自动停机）
python -X utf8 -m scarlet_gambit.runner.assistant --locale auto --opponent red_rose --auto-shop --auto-progress

# 只读演练模式（仅识别牌桌与输出策略，绝不点击鼠标）
python -X utf8 -m scarlet_gambit.runner.assistant --dry-run
```

### 4. 安全急停（Failsafe）
- **热键急停**：随时按 **`F12`** 或 **`Pause`** 立即中止（GUI 下按 **`F9`** 启停）。
- **角落急停**：将鼠标快速甩至屏幕**左上角 `(0, 0)`** 立即中止。
- **失焦保护**：切出游戏窗口时自动温和待命，绝不强抢鼠标焦点。

---

## 测试、压测与隐私门禁

提交任何代码或数据变更前，请运行以下检查确保零回归、零隐私泄漏：

```powershell
# 1. 全量离线单元测试（策略引擎 + 视觉/状态机 + 桌面 GUI API + 隐私与数据契约，共 29 项）
python -X utf8 -m unittest discover -s tests -v

# 2. 离线胜率压测
python -X utf8 tools/benchmark_sim.py --difficulties II IV VI VIII --opponent red_rose --games 25

# 3. 仓库隐私与体检门禁（扫描工作区与全部 Git 历史：UID、主机名、绝对路径、大图片、Schema）
python -X utf8 tools/check_hygiene.py --check-history
```

---

## 目录结构

```text
├── LICENSE                    # GNU AGPL-3.0 完整协议原文
├── README.md                  # 项目说明文档
├── requirements.txt           # Python 依赖列表
├── .gitattributes             # 跨平台换行符规范（锁死 .bat/.ps1 为 CRLF）
├── .github/workflows/ci.yml   # GitHub Actions 自动化单测与隐私门禁
├── assets/
│   ├── logo.png               # 项目透明底高清 Logo
│   └── app_icon.ico           # Windows 多尺寸桌面窗口图标
├── launch_gui.bat             # Windows 桌面 GUI 一键启动器
├── launch_admin.bat           # Windows 管理员命令行一键推关启动器
├── data/
│   ├── cards.json             # V2 中英双语结构化卡牌库（73 张）
│   ├── rules.json             # 牌型表、6 名对手参数、难度 I–VIII 配置、附魔与印记定义
│   ├── card_icons/            # 44 张轻量裁剪卡牌立绘小图（不含 UID）
│   └── templates/             # 点数模板 glyphs.npz 与立绘特征包 card_icons.npz
├── locales/
│   ├── zh_CN.json             # 简体中文界面与稀有度词表
│   └── en_US.json             # 英文界面与稀有度词表
├── scarlet_gambit/
│   ├── data_loader.py         # 数据源加载、双语检索、多维未知卡去重
│   ├── engine/                # 零 UI 策略引擎（计分模拟、记牌器、蒙特卡洛弃牌、商店大脑、模拟器）
│   ├── vision/                # 16:9 缩放、手牌花色识别、关卡绿勾/锁标扫描、立绘匹配、常驻 WinRT OCR
│   ├── runner/                # 双语状态机、防抖指纹、线索账本、急停输入驱动、自动推关主控
│   └── gui/                   # 苹果风格原生桌面 GUI（控制器、本地 HTTP/SSE 服务、前端界面、WebView 壳）
├── tools/
│   ├── check_hygiene.py       # 开源前隐私、UID、路径、图片大小与 Schema 门禁脚本
│   ├── card_ingest.py         # 未知卡队列 -> 审核模板 -> 幂等合入 data/cards.json
│   ├── benchmark_sim.py       # 命令行离线胜率评估脚本
│   └── build_templates.py     # 重建 glyphs.npz 与 card_icons.npz
├── tests/                     # 零窗口确定性离线测试套件（含已脱敏 OCR 夹具）
├── SPEC.md                    # 架构设计与重构规格书
└── 研究/                       # 玩法规则研究文档
```

---

## 贡献指南（新卡录入与 PR 规范）

挂机期间遇到尚未收录（或缺少中文/英文名）的卡牌时，助手会自动裁剪单张无 UID 卡面保存到本地 `pending_cards/`（已被 `.gitignore` 忽略）。你可以直接通过 GUI 的「**待入库审核**」页录入，或使用命令行工具：

```powershell
python -X utf8 tools/card_ingest.py list
python -X utf8 tools/card_ingest.py template
# 编辑 pending_cards/review.json 补全中英文名与结构化效果后合入：
python -X utf8 tools/card_ingest.py apply pending_cards/review.json
```

**欢迎贡献**：
- 补全缺失的中文/英文卡牌翻译与实测效果原子；
- 补充难度 VI–VIII 缺失回合的真实门槛数值，以及对手 02–06（阿尔夫～格拉蒂娅）的实机适配；
- 提交 PR 前请务必保证 `unittest discover` 与 `tools/check_hygiene.py --check-history` 全部通过，**切勿提交包含个人 UID 的整屏游戏截图**。

---

## 开源协议 / License

本项目基于 **[GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE)** 协议开源。

简而言之（具体条款以 [LICENSE](LICENSE) 原文为准）：
- 你可以自由使用、学习、修改与分发本项目代码；
- 任何基于本项目的修改版本在**分发**或**作为网络服务（如在线/云端代打工具）提供给他人使用**时，都必须**同样以 AGPL-3.0 协议向用户提供完整对应的源代码**，并保留原始版权与许可声明；
- 本项目按「现状（AS IS）」提供，不附带任何明示或暗示担保。
