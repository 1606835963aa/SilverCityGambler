<div align="center">

<img src="assets/logo.png" alt="阿芙小助手图标" width="152" />

# 阿芙小助手 · Alf Assistant

**《白银之城（Silver Palace）》红藤秘弈与咖啡工坊桌面助手**

红藤秘弈支持中英文卡牌识别和自动推关，咖啡工坊支持中文游戏界面选关与单局制作。

<p>
  <b>简体中文</b> &nbsp;|&nbsp; <a href="README_EN.md">English</a>
</p>

<p>
  <a href="https://github.com/1606835963aa/SilverCityGambler/releases/latest">
    <img src="https://img.shields.io/github/v/release/1606835963aa/SilverCityGambler?style=flat-square&color=8E1C36&label=下载最新版" alt="Latest Release" />
  </a>
  <a href="https://github.com/1606835963aa/SilverCityGambler/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/1606835963aa/SilverCityGambler/ci.yml?style=flat-square&label=CI" alt="CI Status" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-AGPL--3.0-2F6FEB?style=flat-square" alt="License: AGPL-3.0" />
  </a>
  <img src="https://img.shields.io/badge/Windows-10%20%2F%2011-0078D6?style=flat-square" alt="Windows 10/11" />
  <a href="#benchmarks">
    <img src="https://img.shields.io/badge/实机全通-红蔷薇%20I～VIII-1F883D?style=flat-square" alt="Live Verified Red Rose I-VIII" />
  </a>
</p>

<p>
  <a href="#quick-start">📥 下载即用</a> &nbsp;·&nbsp;
  <a href="#highlights">✨ 核心亮点</a> &nbsp;·&nbsp;
  <a href="#benchmarks">🏆 实机战绩</a> &nbsp;·&nbsp;
  <a href="#roadmap">🗺️ 长期规划</a> &nbsp;·&nbsp;
  <a href="#dev">🛠️ 源码与开发</a> &nbsp;·&nbsp;
  <a href="README_EN.md">🌐 English Docs</a>
</p>

</div>

---

<p align="center">
  <img src="docs/images/preview_console_light.webp" alt="阿芙小助手 浅色模式挂机控制台" />
  <br />
  对手立绘取自<a href="https://silverpalace.leyuansu.com/zh-cn/roles">《白银之城》官方角色介绍</a>。
</p>

> [!IMPORTANT]
> - **纯视觉 · 零侵入**：仅通过屏幕截图、Windows 本地 OCR（光学字符识别）与系统鼠标输入（`SendInput`）运行，**绝不含内存读写、DLL 注入或反作弊绕过**。
> - **体力消耗默认关闭 & 防误点保护**：默认**不自动领取**消耗「空闲行程（Free Time）」的奖励；手动开启「消耗体力领奖」后支持按指定轮数或打到空自动领奖（胜负结算页均适用），并在体力不足时自动点 `[-]` 下调份数，内置硬保护**绝不消耗「反应堆结晶」补体力**。
> - **开源合规与风控提示**：本项目采用 [GNU AGPL-3.0](LICENSE) 协议，仅供算法与计算机视觉研究，与《白银之城》官方无隶属关系；自动化输入可能触发在线游戏风控，请自行评估并承担使用后果。

---

<a id="quick-start"></a>

## 📥 30 秒极速上手

无需安装 Python，直接下载独立桌面软件即可使用：

1. 前往 **[GitHub Releases 最新版本](https://github.com/1606835963aa/SilverCityGambler/releases/latest)** 下载 `SilverCityGambler-v1.1.0-win64.zip`。
2. **完整解压**到任意目录，双击 **`SilverCityGambler.exe`** 启动阿芙小助手。支持中文路径。
3. **游戏画面只支持 16:9**。在非战斗场景按 Esc，打开「设置 → 图像 → 基础」。16:9 屏幕可用全屏，其他屏幕请把显示模式设为「窗口」，选择能完整显示的 16:9 分辨率。例如 2560×1600 屏幕可选 2560×1440 或 1920×1080。无需更改 Windows 分辨率。
4. 玩[咖啡工坊](#咖啡工坊)时，先在游戏里打开选关页，再到助手中选关并点击「开始制作」。玩红藤秘弈时，在牌桌旁按 **F**，停在右下角显示「挑战」的对手选择页。
   - **自动实战**下，点对手牌，选择包厢，核对难度和常规回合数后点「开始竞秘」。也可以选「自动推关」，从首个未通关卡开始。
   - **竞秘奖励**默认不领取。按局领限制的是领奖局数，每份消耗 5 点空闲行程，一局可能领取多份。「领到用尽」会在剩余不足 5 点时停止领奖。
   - **辅助提示**下，由你手动开局、出牌和领奖。按 **F9** 查看出牌和商店建议。
5. 打开控制台的「新手指南」查看当前窗口尺寸。点击第 2 步右侧的实机截图，可以放大对照「对手选择」界面。若窗口带黑边，助手会检查中间的画面。未确认 16:9 时暂停操作，切回符合要求的游戏画面后继续。

> [!TIP]
> - **管理员权限（Windows UIPI）**：红藤秘弈的「辅助提示」使用普通权限即可。若《白银之城》以管理员身份运行，请在自动打牌或制作咖啡前点击软件右上角的「**以管理员重启**」。
> - **随时安全急停**：按 **`F9`** 启停 · 按 **`F12`** / **`Pause`** 立即急停 · 将鼠标快速甩至**屏幕左上角 `(0, 0)`** 急停 · 切出游戏自动待命，绝不强抢焦点。
> - **校验提示**：开源产物未购商业代码签名，首次运行如遇 SmartScreen 提示可核对 Release 中的 `SHA256SUMS.txt` 或自行从源码构建。
> - **便携版卡库迁移 (`user_cards.json`)**：便携版通过 GUI 录入/修改的卡牌统一保存在 EXE 同级目录的 `user_cards.json`，升级覆盖程序不会丢失本地修改；若在 v1.0.1 中曾手动入库卡牌，升级前可将旧目录 `_internal/data/cards.json`（旧布局为 `data/cards.json`）另存为 `cards-v1.0.1.json` 放在新版 EXE 旁，首次启动会自动迁移差异并保留备份。迁移安装目录时请一并复制 `user_cards.json`。

---

<a id="highlights"></a>

## ✨ 核心亮点

| 模块 | 解决什么问题 |
| :--- | :--- |
| 🎯 **自动推关** | 红蔷薇有 8 关，其余对手各有 3 关。助手识别通关标记和锁定状态，依次挑战已解锁的未通关卡。 |
| 🧠 **零 UI 策略引擎** | 精确建模知情者结算顺序、附魔（恐惧/狡猾/愉悦/宿命）、印记与规则改写；结合记牌器与蒙特卡洛（概率抽样）弃牌评估，商店自动吃满 5 线索利息、防宿命卡卖出死循环并自动拖拽重排站位。 |
| 📖 **新卡规则识别** | 商店和持有卡弹窗共用一套中英文规则，分别判断触发时机、条件、作用对象和加成顺序。未收录卡的说明读不完整，或成长所需的数据无法确认时，助手会跳过自动购买。 |
| 👁️ **双语视觉混合识别 & 防漏点自检** | 手牌点数与 4 种花色（月牙/蔷薇/雪花/羽毛）纯视觉跨中英识别；内置发牌稳定等待、选牌后视觉校验与自动补点纠错，搭配立绘特征匹配 + 常驻 WinRT OCR 双保险，自适应 720p / 1080p / 2K / 4K 任意 16:9 画面。 |
| 🍎 **独立桌面端** | Edge WebView2 桌面应用支持浅色、深色外观和中英文切换，提供挂机控制台、卡牌识别审核、迷你置顶胶囊、**带 SHA-256 校验的自动更新**与**默认关闭的脱敏异常反馈**。 |

---

<a id="benchmarks"></a>

## 🏆 实机战绩与胜率基准

已在《白银之城》1920×1080 实机环境下开启「自动推关」，从 `4/8` 连续打通 **红蔷薇 难度 V → VI → VII → VIII** 至 `8/8` 自动停机，全程 **`0` 次输入拦截、`0` 点空闲行程消耗**：

| 实机挑战关卡 | 房间规则 | 实测结果 | 决胜回合实测得分 |
| :--- | :--- | :---: | :---: |
| **红蔷薇 · 难度 V** | 圆桌小厅 · 12 关 | **1 次首通** | R12：`23,816 / 16,000` |
| **红蔷薇 · 难度 VI** | 丝绒耳室 · 12 关 · 含宿命 | **1 次首通** | R12：`40,386` |
| **红蔷薇 · 难度 VII** | 14 关 · 弃牌 `-1` | **1 次首通** | R14：`42,476` |
| **红蔷薇 · 难度 VIII** | 14 关 · 弃牌 `-1` · 宿命 | **自动重试第 2 次通关** | R14：**`44,026 / 37,500`** → 识别 `8/8` 停机 |

<details>
<summary><b>📊 展开查看：6 名对手全难度离线压测基准（10 局/项）与数据核验说明</b></summary>

<br />

> **诚实说明**：`data/rules.json` 中难度 I–V 每回合目标分与难度 VI R11（`12000`）已实机核验；难度 VI（R12）、VII（R11–12）、VIII（R10–11）仍有少数中间回合暂标 `thresholds_verified: false`（实机运行时会优先采用实时 OCR 读到的真实门槛）。对手 02–06（阿芙～库拉蒂）已完成 `I/II/III` 难度映射、离线引擎验证与翻页适配，欢迎社区补充实机反馈。

固定随机种子、全随机发牌与商店下离线基准（`python -X utf8 tools/benchmark_sim.py`）：

| 对手 / Opponent | 难度 / Difficulty | 通关胜率 | 场均单手峰值 | 终局均余线索 |
| :--- | :--- | :---: | :---: | :---: |
| 01 红蔷薇（Red Rose） | II（8 回合） | **100%** (10/10) | 8,761 | 47.1 |
| 01 红蔷薇（Red Rose） | IV（12 回合） | **100%** (10/10) | 20,718 | 45.7 |
| 01 红蔷薇（Red Rose） | VI（宿命） | **100%** (10/10) | 22,074 | 45.6 |
| 01 红蔷薇（Red Rose） | VIII（弃牌 -1，45% 宿命） | **100%** (10/10) | 31,191 | 46.2 |
| 02 阿芙（6 槽 3 出牌） | I（丝绒耳室） | **100%** (10/10) | 19,603 | 33.6 |
| 03 劳伦（无人物牌） | VI | **100%** (10/10) | 20,786 | 45.2 |
| 04 边沁（无利息） | VI | **100%** (10/10) | 18,929 | 16.2 |
| 05 尔阁（10 手牌 4 槽） | VI | **100%** (10/10) | 17,314 | 48.3 |
| 06 库拉蒂（双花色牌堆） | VI | **100%** (10/10) | 19,545 | 45.6 |

</details>

---

<a id="roadmap"></a>

## 🗺️ 长期规划（TODO）

> 以下仅代表本项目的长期想法与探索方向，暂不设固定上线时间表，具体顺序与实现方式会随游戏版本和实机可行性动态调整；所有新模块都将坚持**纯视觉、零内存读取/注入**与**防误耗资源**底线。

- [ ] **近期 · 「红藤秘弈」持续打磨**：补齐剩余双语卡牌/立绘、高阶对手（03～06）实机校准，以及手牌印记识别与选牌类火漆适配。
- [x] **咖啡工坊**支持日常营业七关与峰值营业的选关和单局制作。
- [ ] **中期 · 自动日常与一条龙收菜**：探索自动战斗（刷日常副本）及各系统奖励的模块化全自动「一条龙」收菜。
- [ ] **远期 · 移动端 / 手机端适配**：探索手机端自动打牌与日常方案（视平台权限，优先评估安卓模拟器或 ADB 联动等可行路线）。

欢迎在 [GitHub Issues](https://github.com/1606835963aa/SilverCityGambler/issues) 提出你最希望优先支持的功能，或直接提交 PR 一起共建。

---

<a id="dev"></a>

## 🛠️ 进阶：源码运行与开发

### 咖啡工坊

1. 在中文游戏里打开「咖啡工坊」选关页，保持 16:9 画面。
2. 在助手中选择「咖啡工坊」，点选「日常营业」中的关卡票，或切到「峰值营业」。
3. 按需打开「本局自动领奖」，查看本关的空闲行程消耗。点击 **开始制作** 或 **制作并领奖** 后，助手会最小化，自动切换到指定关卡，核对名称、消耗和按钮后开一局。

日常营业有七关，按营收、限时和连续订单评星。峰值营业按经营评分、完成订单数量和完成时间结算。制作时助手根据画面判断选料后直接出杯、控火或打发。

自动领奖默认关闭，换关或结束后重置。峰值营业**每份奖励消耗 2 点空闲行程**。关闭自动领奖时，助手停在结算页，你可以在游戏里自选份数。开启后，助手会核对评分页，将份数调至 **1 份**，确认消耗和余额后领取。助手不会补充行程或重新挑战。

手动开局后，可在首张订单选择咖啡豆与杯型时按 **F9** 让助手接管，结算时不领奖。运行中请保持游戏在前台，按 **F9** 停止，按 **F12** 急停。

<details>
<summary><b>💻 从源码运行、命令行模式与自行打包 Windows 独立软件</b></summary>

<br />

**环境要求**为 Windows 10 / 11、Python 3.10+、Windows OCR 和 Edge WebView2。RapidOCR 在本机运行，无需 PyTorch 或 CUDA。

```powershell
# 1. 克隆并安装依赖
git clone https://github.com/1606835963aa/SilverCityGambler.git
cd SilverCityGambler
pip install -r requirements.txt

# 可选。安装中文卡面识别模型，下载后校验文件。没有此文件时沿用内置模型。
python -X utf8 tools/prepare_card_ocr.py

# 2. 启动独立桌面窗口（或直接双击 launch_gui.bat）
python -X utf8 -m scarlet_gambit.gui.app

# 3. 命令行模式（无界面推关 / 辅助提示）
python -X utf8 -m scarlet_gambit.runner.assistant --locale auto --opponent red_rose --auto-shop --auto-progress
python -X utf8 -m scarlet_gambit.runner.assistant --dry-run

# 4. 自行打包免安装 Windows 独立桌面版（输出至 dist/SilverCityGambler-v1.1.0-win64.zip）
python -X utf8 tools/build_release.py --version v1.1.0
```

</details>

<details>
<summary><b>🧪 单元测试、离线压测与隐私门禁</b></summary>

<br />

提交代码或卡牌数据前，请确保统一验证门禁与压测通过：

```powershell
# 1. 一键统一门禁（diff 检查 + JS 语法 + 静态规则 + 全历史隐私/图标契约 + 隔离导入 + 全量离线单元测试）
python -X utf8 tools/verify_all.py

# （可选）仅跑 ~1 秒快速检查，或安装本机轻量 pre-commit 钩子
python -X utf8 tools/verify_all.py --fast
python -X utf8 tools/verify_all.py --install-hook

# 2. 离线胜率压测
python -X utf8 tools/benchmark_sim.py --difficulties II IV VI VIII --opponent red_rose --games 25
```

</details>

<details>
<summary><b>📂 项目目录结构</b></summary>

<br />

```text
├── LICENSE                    # GNU AGPL-3.0 完整协议原文
├── README.md / README_EN.md   # 中英双语项目说明文档
├── requirements.txt           # Python 轻量依赖列表
├── assets/                    # 透明底项目 Logo (logo.png) 与桌面图标 (app_icon.ico)
├── docs/images/               # 无 UID 浅/深双主题桌面端预览图
├── launch_gui.bat             # Windows 桌面端一键启动器
├── launch_admin.bat           # Windows 管理员命令行一键推关启动器
├── data/                      # V2 双语卡库 (87 张)、对手与难度规则、54 张立绘小图、视觉模板
├── locales/                   # 简体中文 (zh_CN.json) 与英文 (en_US.json) 词表
├── packaging/                 # PyInstaller 独立桌面软件入口
├── scarlet_gambit/
│   ├── engine/                # 零 UI 策略引擎（计分模拟、记牌器、蒙特卡洛弃牌、商店大脑）
│   ├── vision/                # 16:9 缩放、纯视觉手牌识别、关卡绿勾扫描、立绘匹配、常驻 WinRT OCR
│   ├── runner/                # 双语状态机、线索账本、急停输入驱动、自动顺序推关主控
│   ├── feedback/              # 默认关闭的隐私脱敏识别异常自检与 Scheme-C GitHub 反馈收集器
│   ├── settings_store.py      # 普通/管理员双身份共享的原子配置存储
│   ├── updater.py             # GitHub Releases + SHA-256 + Zip Slip 防护安全自动更新器
│   └── gui/                   # 现代苹果风独立桌面控制中心（本地 API/SSE + WebView2 壳）
├── tools/                     # 隐私门禁、新卡合入、离线压测、模板重建、独立软件打包脚本
└── tests/                     # 零窗口确定性离线测试套件（含已脱敏夹具）
```

</details>

<details>
<summary><b>🤝 贡献指南（新卡录入与 PR 规范）</b></summary>

<br />

助手无法确认商店卡牌时，会复核卡名和效果，再把去重后的**单张卡面截图**和识别文字保存在本地 `pending_cards/`。截图不含 UID。「**卡牌识别审核**」只统计仍需核对的记录，已入库或已忽略的记录会保留用于去重。你可以按采集时间、回合和商店位置核对原图，再选择录入或忽略，也可以使用命令行：

```powershell
python -X utf8 tools/card_ingest.py list
python -X utf8 tools/card_ingest.py template
# 编辑 pending_cards/review.json 补全中英文名与结构化效果后合入：
python -X utf8 tools/card_ingest.py apply pending_cards/review.json
```

**欢迎社区贡献（双分支规范：`beta` 测试版优先验证，通过后统一合入 `main` 正式版）**：
- 补全缺失的中文/英文卡牌译名与实测效果原子；
- 补充难度 VI–VIII 缺失回合真实门槛分，以及对手 02–06（阿芙～库拉蒂）实机适配；
- 提交 PR（请优先提向 `beta` 分支）前请务必通过 `unittest discover` 与 `tools/check_hygiene.py --check-history`，**切勿提交包含个人 UID 的整屏游戏截图**。

</details>

<details>
<summary><b>⚖️ 开源协议与完整免责条款（GNU AGPL-3.0）</b></summary>

<br />

本项目基于 **[GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE)** 协议开源（具体条款以 [LICENSE](LICENSE) 原文为准）：
- 你可以自由使用、学习、修改与分发本项目代码；
- 任何修改版本在**分发**或**作为网络/云端服务提供给他人使用**时，都必须**同样以 AGPL-3.0 协议公开完整对应的源代码**，并保留原始版权与许可声明，严禁闭源倒卖或闭源云代打；
- 游戏《白银之城》及其角色、美术、玩法版权归原著作权方所有；本项目按「现状（AS IS）」提供，不附带任何明示或暗示担保。

</details>

---

<div align="center">

<sub>
  阿芙小助手 · Alf Assistant · 白银之城 · Silver Palace · 红藤秘弈 · Scarlet Gambit · 咖啡工坊 · Coffee Workshop · WinRT OCR · AGPL-3.0
</sub>

</div>
