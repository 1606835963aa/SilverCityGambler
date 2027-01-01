<div align="center">

<img src="scarlet_gambit/gui/web/logo.png" alt="阿芙小助手图标" width="152" />

# 阿芙小助手 · Alf Assistant

**《白银之城（Silver Palace）》红藤秘弈与咖啡工坊桌面助手**

点选对手立绘，挑战红藤秘弈的 23 个关卡。也可以切到咖啡工坊，选一张关卡票，让助手完成本局订单。

<p>
  <b>简体中文</b> &nbsp;|&nbsp; <a href="README_EN.md">English</a>
</p>

<p>
  <a href="https://github.com/1606835963aa/SilverCityGambler/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/1606835963aa/SilverCityGambler/ci.yml?style=flat-square&label=CI" alt="CI Status" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-AGPL--3.0-2F6FEB?style=flat-square" alt="License: AGPL-3.0" />
  </a>
  <img src="https://img.shields.io/badge/Windows-10%20%2F%2011-0078D6?style=flat-square" alt="Windows 10/11" />
</p>

</div>

**[下载 Windows 便携版](https://github.com/1606835963aa/SilverCityGambler/releases/latest)**　·　[首次使用](#quick-start)　·　[红藤秘弈](#scarlet)　·　[咖啡工坊](#coffee)　·　[实机测试](#benchmarks)　·　[开发](#dev)

| 玩法 | 游戏界面语言 | 助手可以做什么 |
| --- | --- | --- |
| [红藤秘弈](#scarlet) | 中文、英文 | 指定关卡或自动推关，自动出牌、弃牌和购物，也可只看建议 |
| [咖啡工坊](#coffee) | 中文 | 日常营业 7 关和峰值营业，自动选关并制作一局 |

> 两种玩法默认都跳过需要消耗空闲行程的奖励。需要立即停止时，按 **F12** 或 **Pause**。

> **仓库改名准备**　请先升级到 [v1.2.1](https://github.com/1606835963aa/SilverCityGambler/releases/tag/v1.2.1) 或更高版本。仓库改名为 `AlfAssistant` 后，仍在使用 v1.2.0 或更早版本的用户需要手动下载一次新版。

<a id="quick-start"></a>

## 首次使用

1. 从 [最新发布页](https://github.com/1606835963aa/SilverCityGambler/releases/latest) 下载文件名以 `-win64.zip` 结尾的压缩包。**阿芙小助手**沿用 `SilverCityGambler` 作为仓库和程序文件名。
2. 完整解压，在 Windows 10 或 11 上双击 **`SilverCityGambler.exe`**。无需安装 Python。已有用户可以在助手内检查更新，手动迁移时请保留程序旁的 `user_cards.json`。
3. 把**游戏画面**设为 **16:9**，推荐 **1920×1080**。其他比例的显示器可在「设置 → 图像 → 基础」选择窗口模式，无需改 Windows 分辨率。可在助手的「新手指南」检查窗口尺寸。
4. 保持游戏在前台。如果游戏以管理员身份运行，自动操作前请点助手右上角的「以管理员重启」。使用辅助提示时普通权限即可。

助手通过截图、本地图像和文字识别判断游戏状态，用系统鼠标输入操作，不读取游戏内存或注入代码。桌面端支持中英文切换、迷你置顶窗口和自动更新，安装前会校验下载文件。异常反馈默认关闭。

<a id="highlights"></a>
<a id="scarlet"></a>

## 红藤秘弈

<p align="center">
  <img src="docs/images/gambit-zh.webp" alt="红藤秘弈自动实战界面，已选择阿芙第二关「烛照之台」，不领取奖励" />
  <br />
  对手立绘取自<a href="https://silverpalace.leyuansu.com/zh-cn/roles">《白银之城》官方角色介绍</a>。
</p>

1. 在游戏牌桌旁按 **F**，停在右下角显示「挑战」的对手选择页。
2. 在助手中选择「自动实战」，点击对手立绘。**红蔷薇**有 I–VIII 八关，**阿芙、劳伦、边沁、尔阁、库拉蒂**各有 I–III 三关。
3. 选好包厢，核对难度和回合数，点击「开始竞秘」。要连续挑战，选择「自动推关」，助手会跳过已通关和未解锁的关卡。

**想自己打牌？** 选择「辅助提示」，手动开局后按 **F9** 查看出牌和购物建议，由你操作和领奖。

**竞秘奖励**每份消耗 5 点空闲行程。「按局领」限制领奖的局数，一局可能领多份。「领到用尽」在余额不足 5 点时停止领奖。助手不会用反应堆结晶补充行程。

### 助手怎样认牌和出牌

- **看牌面**。通过点数和花色识别手牌。商店优先匹配已收录的插画，结合价格、按钮和附加属性确认商品。同一张卡可以跨语言共用一份规则。菜单、缺图卡和部分效果仍需文字识别，无法确认时跳过购买。
- **看对手**。助手根据牌组、手牌上限、出牌次数和线索规则调整选择。还剩两次出牌时，会比较第一手打完后，余牌能否补足分数。购物时也会考虑下一回合的目标分。
- **核对结果**。出牌后核对游戏实得分，购买后核对线索和持有数量。[了解识别与决策细节](docs/SCARLET_DECISIONS.md)

<a id="coffee"></a>

## 咖啡工坊

<p align="center">
  <img src="docs/images/coffee-zh.webp" alt="咖啡工坊日常营业第三关「奶与咖的交织」，显示营业目标和本局自动领奖开关" />
</p>

1. 在中文游戏里打开「咖啡工坊」选关页，保持 16:9 画面。
2. 在助手中选择「咖啡工坊」，点选「日常营业」中的关卡票，或切到「峰值营业」。
3. 按需打开「本局自动领奖」，查看本关的空闲行程消耗。点击 **开始制作** 或 **制作并领奖** 后，助手会最小化，自动切换到指定关卡，核对名称、消耗和按钮后开一局。

日常营业有七关，按营收、限时和连续订单评星。峰值营业按经营评分、完成订单数量和完成时间结算。制作时助手根据画面判断选料后直接出杯、控火或打发。

自动领奖默认关闭，换关或结束后重置。峰值营业**每份奖励消耗 2 点空闲行程**。关闭自动领奖时，助手停在结算页，你可以在游戏里自选份数。开启后，助手会核对评分页，将份数调至 **1 份**，确认消耗和余额后领取。助手不会补充行程或重新挑战。

手动开局后，可在首张订单选择咖啡豆与杯型时按 **F9** 让助手接管，结算时不领奖。运行中请保持游戏在前台，按 **F9** 停止，按 **F12** 急停。

**连续制作**：在咖啡工坊面板设置「连续制作局数」（日常营业 1–15，峰值 1–150，超过 1 局时自动强制领奖）。每局领奖后核对空闲行程余额并点击结算页「退出」，确认回到选关页后自动开始下一局；空闲行程不足、达到设定局数、领奖结果不确定或未确认选关页时立即停止。默认仍为 1 局，行为与原来一致。

<a id="benchmarks"></a>

## 实机测试

以下是 1920×1080 游戏画面下的通关记录。测试时关闭了自动领奖。

| 对手 | 测试内容 | 结果 |
| --- | --- | --- |
| 红蔷薇 | 自动推关 V → VIII | 从 4/8 推到 8/8 后停止，VIII 重试一次后通关 |
| 阿芙、尔阁 | 英文界面，分别指定 III | 两位对手均有通关记录 |
| 劳伦 | v1.2.0 Windows 便携版，英文界面，指定 III | 自动选关、开始并完成 14 回合，跳过领奖后停止 |

**英文界面**的选关停顿和胜利后重复点击「Try Again」已有自动测试覆盖。红蔷薇 VI 的 2560×1440 选关用例使用模拟画面，完整的英文 I → VIII 连打仍待该分辨率实测。

**遇到卡住时**，先更新助手并检查游戏画面比例。小窗口可以试试 1920×1080。若仍能复现，请在 [Issues](https://github.com/1606835963aa/SilverCityGambler/issues) 附上助手版本、游戏语言、窗口尺寸、关卡和卡住的步骤。截图请遮住 UID。

<a id="roadmap"></a>

## 后续方向

红藤秘弈还需要补齐部分卡图和效果，继续实测不同对手的高难度关卡，并改进手牌印记识别。自动日常和移动端支持仍在探索中。

<a id="dev"></a>

## 🛠️ 进阶：源码运行与开发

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

# 4. 自行打包免安装 Windows 独立桌面版（输出至 dist/SilverCityGambler-v1.2.1-win64.zip）
python -X utf8 tools/build_release.py --version v1.2.1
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

# 2. 离线策略模拟，结果仅用于比较策略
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
├── docs/images/               # 红藤秘弈和咖啡工坊的中英文界面截图
├── launch_gui.bat             # Windows 桌面端一键启动器
├── launch_admin.bat           # Windows 管理员命令行一键推关启动器
├── data/                      # V2 双语卡库 (94 张)、对手与难度规则、89 张立绘小图、视觉模板
├── locales/                   # 简体中文 (zh_CN.json) 与英文 (en_US.json) 词表
├── packaging/                 # PyInstaller 独立桌面软件入口
├── scarlet_gambit/
│   ├── engine/                # 零 UI 策略引擎（计分模拟、记牌器、蒙特卡洛弃牌、商店大脑）
│   ├── vision/                # 16:9 缩放、纯视觉手牌识别、关卡绿勾扫描、立绘匹配、常驻 WinRT OCR
│   ├── runner/                # 双语状态机、线索账本、急停输入驱动、自动顺序推关主控
│   ├── feedback/              # 默认关闭的隐私脱敏识别异常自检与 Scheme-C GitHub 反馈收集器
│   ├── settings_store.py      # 普通/管理员双身份共享的原子配置存储
│   ├── updater.py             # GitHub Releases + SHA-256 + Zip Slip 防护安全自动更新器
│   └── gui/                   # 桌面控制中心（本地 API/SSE + WebView2 壳）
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

请向 `beta` 提交 PR，运行 `python -X utf8 tools/verify_all.py`，只提交核对过的卡图和规则。请勿上传含 UID 的截图或原始对局记录。

</details>

## 开源协议

阿芙小助手的代码采用 [GNU AGPL-3.0](LICENSE) 协议。《白银之城》的角色和美术归相应权利人所有。
