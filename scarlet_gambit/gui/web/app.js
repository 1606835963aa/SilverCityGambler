/* Alf Assistant desktop interface */

const SESSION_TOKEN = document.querySelector('meta[name="sg-token"]')?.content || "";

const I18N = {
  zh: {
    brand_title: "阿芙小助手",
    brand_sub: "白银之城",
    nav_workspace: "工作台",
    nav_console: "挂机控制台",
    nav_catalog: "卡牌图鉴",
    nav_pending: "卡牌识别审核",
    nav_simulator: "策略模拟",
    nav_feedback: "异常反馈",
    pref_theme: "外观",
    theme_light: "浅色",
    theme_dark: "深色",
    pref_lang: "语言",
    btn_check_update: "检查更新",
    title_update_settings: "更新与镜像设置",
    btn_star_pill: "Star",
    btn_update_now: "立即更新",
    btn_update_install: "立即安装并重启",
    btn_update_changelog: "更新日志",
    btn_update_manual: "手动下载",
    btn_save: "保存设置",
    upd_modal_title: "软件更新与镜像设置",
    upd_changelog_title: "更新日志",
    upd_auto_check_title: "启动时自动检查更新",
    upd_auto_check_desc: "静默查询 GitHub Releases，超时或离线不会影响正常启动",
    upd_mirror_label: "国内下载加速镜像前缀（可选，仅支持 https://）",
    upd_mirror_hint: "留空则直连 GitHub；更新包均强制执行 SHA-256 校验，校验失败自动删除。",
    welcome_title: "新手指南",
    guide_display: "把游戏画面设为 16:9",
    guide_settings: "在非战斗场景按 Esc，打开「设置 → 图像 → 基础」。16:9 屏幕可用全屏，其他屏幕请把「显示模式」改为「窗口」，选择下方任一能完整显示的分辨率并应用。",
    guide_example: "例如 2560×1600 屏幕可选 2560×1440，无需更改 Windows 桌面分辨率。",
    guide_where: "停在「红藤秘弈」对手选择页",
    guide_table: "靠近「红藤秘弈」牌桌后按 F，看到右侧的对手卡片和右下角的「挑战」就停下。",
    guide_zoom: "点击放大实机截图",
    guide_back: "对手选择页 · 点击图片或按 Esc 返回",
    guide_run: "选好对手和关卡，点击开始或按 F9",
    guide_controls: "「自动实战」下，点对手牌，再点关卡或「自动推关」。竞秘奖励默认不领取。「辅助提示」下，由你开局和操作，助手提供出牌和商店建议。保持游戏在前台，无遮挡。按 F9 停止，按 F12 急停。",
    guide_admin: "如果能识别却点不动，点击助手顶部的「以管理员重启」。",
    aspect_missing: "打开游戏或还原窗口后，这里会显示当前分辨率。",
    aspect_native: "游戏窗口符合 16:9",
    aspect_verified: "已确认黑边内的游戏画面为 16:9",
    aspect_check: "仅支持 16:9。开始运行并切回游戏后，将检查黑边内的画面。",
    aspect_blocked: "未检测到 16:9 画面，请改用 1920×1080 或 1280×720 窗口模式。",
    aspect_pause: "已暂停 · 请切换到 16:9",
    aspect_short: "请检查画面比例",
    aspect_pending: "待检查",
    btn_welcome_star: "去 GitHub 点颗 Star",
    btn_welcome_start: "知道了",
    fb_toggle_title: "收集未知/异常卡牌（默认关闭，已自动去除 UID）",
    fb_toggle_desc: "仅保存局部商店卡牌或已抹黑左下角 UID 区域的脱敏截图，全部数据留在本地，审核后由你决定是否前往 GitHub 提交。",
    btn_fb_clear: "清空全部",
    btn_fb_open_folder: "打开脱敏目录",
    btn_fb_submit: "一键前往 GitHub 提交反馈",
    btn_fb_copy: "复制完整报告",
    fb_empty_title: "暂无待反馈的识别异常",
    fb_empty_desc: "开启上方开关后，助手会自动静默捕获 5 类真实异常（未知商店卡、疑似漏识别版本、图文冲突、计分大幅偏差、未知界面卡住），自动裁剪或抹黑左下角 UID 并去重，方便你随时一键反馈帮助完善卡库。",
    fb_state_on: "已开启本地脱敏收集",
    fb_state_off: "收集已关闭（默认）",
    fb_delete: "删除",
    fb_kind_labels: {
      unknown_shop_card: "未知商店卡",
      edition_price_mismatch: "疑似漏识别版本",
      shop_price_mismatch: "商店价格待核对",
      icon_ocr_conflict: "图文识别冲突",
      score_prediction_drift: "计分预测偏差",
      ui_stuck_unknown: "未识别界面",
      hand_stalled: "手牌操作未推进",
    },
    hk_toggle: "启停",
    hk_stop: "急停",
    btn_elevate: "以管理员重启",
    btn_mini: "迷你胶囊",
    uipi_title: "当前以普通权限运行",
    uipi_desc: "如果游戏以管理员身份运行，请在使用自动操作前点击「以管理员重启」。",
    mode_dry: "辅助提示",
    mode_live: "自动实战",
    activity_cards: "红藤秘弈",
    gambit_stages: "关卡选择",
    gambit_decks: {
      lone_thorn: "孤棘牌组", unsated_curiosity: "求知牌组", the_crownless: "无冕牌组",
      flowing_source: "逢源牌组", hearty_banquet: "会饮牌组", pure_of_heart: "纯心牌组",
    },
    gambit_abilities: {
      lone_thorn: "开局额外获得 {bonus} 则秘密线索",
      unsated_curiosity: "最多可收买 {slots} 名知情者，每回合可出牌 {plays} 次",
      the_crownless: "初始牌组不含人物传闻（J、Q、K）",
      flowing_source: "剩余出牌和弃牌次数转为秘密线索，不再获得额外线索",
      hearty_banquet: "手牌上限 {hand} 张，最多可收买 {slots} 名知情者",
      pure_of_heart: "初始牌组只有月牙和羽毛两种花色",
    },
    gambit_rounds: "常规回合数 {n}",
    gambit_progress: { cleared: "已通关", unlocked: "可挑战", locked: "未解锁" },
    gambit_hints: "开启提示",
    gambit_start: "开始竞秘",
    gambit_auto: "开始推关",
    gambit_dry: "辅助提示下由你领奖，切换到「自动实战」可设置自动领奖。",
    gambit_preview: "点选包厢可预览关卡。切换到「自动实战」即可自动推关。",
    gambit_ready_hints: "手动开局后按 F9，查看出牌和商店建议。",
    gambit_waiting: "等待识别游戏关卡",
    gambit_no_game: "请先打开游戏，进入红藤秘弈对手选择页。",
    gambit_claimed: "已领 {n} 局",
    gambit_balance: "剩余 {n} 点空闲行程",
    gambit_continues: "领完后如有未通关卡，会继续推关。",
    gambit_repeats: "领完后继续对局。",
    activity_coffee: "咖啡工坊",
    coffee_order: "当前订单",
    coffee_beans: "选豆与杯型",
    coffee_extras: "加配料",
    coffee_heat: "控火",
    coffee_froth: "打发",
    coffee_daily: "日常营业",
    coffee_peak: "峰值营业",
    coffee_level: "关卡",
    coffee_goals: "营业目标",
    coffee_targets: ["达到 {revenue} 营收", "在 {seconds} 秒内达成 {revenue} 营收", "完成超过 {streak} 次连续订单制作"],
    coffee_peak_heading: "传声管咖啡厅",
    coffee_peak_details: ["高峰时段，顾客购买任意饮品都能获得积分", "按订单制作饮品，挑战最高营收"],
    coffee_reward: "本局自动领奖",
    coffee_cost: "领取一次消耗 {cost} 点空闲行程",
    coffee_peak_reward: "本局自动领取 1 份奖励",
    coffee_peak_cost: "每份消耗 {cost} 点空闲行程。关闭后可在结算页自选份数。",
    coffee_rounds: "连续制作局数",
    coffee_rounds_hint: "每局领奖后自动返回选关页并开始下一局，空闲行程不足或达到局数后停止",
    coffee_loop_claim: "连续制作并领奖",
    coffee_round_progress: "第 {round}/{total} 局",
    coffee_exiting: "正在返回选关页",
    coffee_round_wait: "本局完成，准备下一局",
    coffee_loop_done: "已完成设定局数，已停止",
    coffee_stamina_empty: "空闲行程不足，已结束",
    coffee_once: "开始制作",
    coffee_once_claim: "制作并领奖",
    coffee_pending: "正在启动…",
    coffee_start: "切回游戏，等待首张订单。",
    coffee_idle: "请在游戏中打开咖啡工坊选关页",
    coffee_takeover: "已手动开局？首张订单出现后按 F9 接管，结算时不领奖。",
    coffee_no_game: "请先打开游戏，再进入咖啡工坊",
    coffee_selecting: "正在核对关卡",
    coffee_loading: "等待首张订单",
    coffee_menu_error: "未确认关卡，请检查选关页和解锁状态",
    coffee_timeout: "等待首张订单超时，已停止",
    coffee_stalled: "制作已停止，请检查当前订单",
    coffee_interrupted: "操作中断，已停止",
    coffee_claiming: "正在核对领奖条件",
    coffee_claimed: "已领取本局奖励",
    coffee_unclaimed: "未确认领奖条件，已停在结算页",
    coffee_uncertain: "已点一次领取，请检查到账情况",
    coffee_live: "正在识别订单和制作步骤。按 F12 急停。",
    coffee_unknown: "等待清晰画面",
    coffee_empty: "识别到订单后，这里会显示配方和已选材料。",
    coffee_complete: "营业完成",
    coffee_items: { fruit: "果香型", wine: "酒香型", wood: "木香型", small: "小杯", medium: "中杯", large: "大杯",
      milk: "牛奶", ice: "冰块", water: "热水", vanilla: "经典香草", hazelnut: "馥郁榛果", caramel: "琥珀焦糖", cream: "雪顶" },
    m_round: "当前回合",
    m_score: "本局得分 / 目标",
    m_clues: "秘密线索",
    m_actions: "剩余出牌 / 弃牌",
    unit_clues: "线索",
    unit_pd: "次",
    sec_live_board: "实时手牌与决策透视",
    hand_empty: "启动并切回牌桌后，这里将实时显示识别到的手牌、选中高亮与最优决策理由。",
    dec_idle: "等待策略决策",
    sec_logs: "实时事件日志",
    btn_clear_logs: "清空",
    sec_config: "运行参数",
    cfg_autosave: "修改即时生效",
    cfg_opponent: "对局对手",
    cfg_opponent_hint: "选择目标对手，进局后自动识别实际对手。",
    cfg_opponent_hint_running: "对手已锁定，停止后可切换。",
    cfg_difficulty: "难度阶梯",
    cfg_difficulty_hint_auto: "按顺序挑战未通关的包厢。点选包厢可指定关卡。",
    cfg_difficulty_hint_manual: "挑战指定关卡，点「自动推关」恢复顺序挑战。",
    cfg_ocr_lang: "游戏文字识别",
    opt_auto: "自动中英双语",
    cfg_mc: "蒙特卡洛采样",
    cfg_click_delay: "选牌延时 (ms)",
    cfg_claim_mode: "竞秘奖励",
    opt_claim_off: "不领取",
    opt_claim_count: "按局领",
    opt_claim_drain: "领到用尽",
    cfg_claim_limit: "最多领取局数",
    claim_hint_off: "跳过竞秘奖励，不消耗空闲行程。",
    claim_hint_count: "每份消耗 5 点空闲行程，一局可能领取多份。",
    claim_hint_drain: "每份消耗 5 点空闲行程，剩余不足 5 点时停止领奖。",
    cfg_auto_focus_game: "启动时自动切回游戏窗口",
    cfg_auto_focus_game_desc: "仅在启动自动操作时切回游戏一次，运行中不再切换窗口。",
    cfg_verify_selection: "选牌视觉校验与自动补点",
    cfg_verify_selection_desc: "选完牌自动核对弹起状态，漏点补点、误选取消，多次失败则重置选区绝不错牌",
    cfg_auto_progress: "自动推关",
    cfg_auto_shop: "自动商店构筑",
    cfg_auto_shop_desc: "自动评估流派收益、吃利息、买牌并拖拽排序",
    cfg_auto_continue: "自动续局与重开",
    cfg_auto_continue_desc: "通关结算或失败后自动开始下一局（是否耗体力由上方领奖模式决定）",
    cfg_enter_finale: "进入红藤尽头",
    cfg_enter_finale_desc: "常规回合结束时，如可选择「红藤尽头」，开启后继续挑战，关闭则结算。",
    cfg_save_unknown: "未知卡牌自动入队",
    cfg_save_unknown_desc: "仅保存不含 UID 的卡牌局部裁剪图到待审核队列",
    cat_all: "全部",
    cat_informant: "知情者",
    cat_lager: "拉格",
    cat_seal: "火漆印章",
    pending_empty_title: "当前没有待审核的识别记录",
    pending_empty_desc: "助手无法确认商店卡牌时，会在这里保留卡面截图和识别文字。",
    btn_manual_add: "手动录入新卡牌",
    btn_manual_add_short: "+ 手动新增",
    pending_queue_title: "待审核记录",
    pending_count: "{count} 条商店识别记录待审核",
    pending_latest: "最近采集",
    pending_location: "第 {round} 回合 · 商店第 {slot} 格",
    pending_untitled: "未识别卡名",
    cat_unknown: "类别待确认",
    btn_dismiss: "忽略此条",
    pending_ocr_raw: "商店识别原文",
    pf_card_id: "卡牌编号（如 inf_new_card）",
    pf_cat: "分类",
    pf_rarity: "稀有度",
    pf_price: "基础价格（不含版本加价）",
    pf_name_zh: "中文名称",
    pf_name_en: "英文名称",
    pf_effect_zh: "中文效果描述",
    pf_effect_en: "英文效果描述",
    btn_ingest: "确认并写入双语卡库",
    sim_games: "模拟局数",
    sim_seed: "随机种子",
    btn_cancel: "取消",
    btn_sim_run: "开始离线压测",
    sim_empty_title: "策略引擎离线沙盒",
    sim_empty_desc: "离线模拟完整对局，查看不同对手与难度下的胜率、单手最高分和常用知情者。",
    sim_winrate: "通关胜率",
    sim_rounds: "平均通关回合",
    sim_peak: "平均单手峰值分",
    sim_clues: "平均结余线索",
    sim_runs_title: "单局战绩明细",
    col_result: "结果",
    col_rounds: "回合",
    col_peak: "峰值单手",
    col_clues: "结余",
    col_build: "终局知情者",
    sim_top_inf: "常用知情者",
    sim_pick_rate: "出场率",
    page_titles: {
      console: ["挂机控制台", "纯截屏识别与系统模拟输入 · 绝不抢占游戏焦点"],
      catalog: ["卡牌图鉴", "V2 双语结构化卡库 · 含局部无 UID 立绘与效果原语"],
      pending: ["卡牌识别审核", "对照商店截图核对卡名和效果"],
      simulator: ["策略模拟", "零 UI 离线引擎批量压测 · 实时统计胜率与构筑分布"],
      feedback: ["异常反馈", "默认关闭的隐私脱敏自检队列 · 审核后一键前往 GitHub 提交"],
    },
    start_btn: "开始运行",
    stop_btn: "停止运行",
    mini_start: "开始",
    mini_stop: "停止",
    search_ph: "搜索中英文名或效果…",
    admin_yes: "管理员 · 可自动控制",
    admin_no: "普通权限",
    win_not_found: "未检测到游戏窗口",
    win_focused: "前台就绪",
    win_bg: "后台运行中",
    status_idle_h: "准备就绪",
    status_idle_s: "在游戏对手选择页开始，也可按 F9。",
    status_standby_h: "安全待命 · 等待切回游戏窗口",
    status_standby_s: "请切回《白银之城》牌桌，保持游戏画面无遮挡。",
    status_running_h: "正在运行",
    status_hints_s: "助手会显示出牌和商店建议，由你操作。按 F9 停止。",
    status_running_s: "按 F9 停止，按 F12 急停。",
    status_stopping_h: "正在安全停止…",
    status_stopping_s: "等待当前步骤收尾并释放资源。",
    status_error_h: "运行异常已安全停止",
    cat_labels: { informant: "知情者", lager: "拉格", seal: "火漆印章" },
    rarity_labels: {
      common: "普通", uncommon: "罕见", rare: "稀有",
      epic: "史诗", supreme: "至高", legendary: "传说", none: "常规",
    },
    suit_labels: { rose: "蔷薇", moon: "月牙", snowflake: "雪花", feather: "羽毛", chaos: "混沌", unknown: "未识别" },
    screen_labels: {
      idle: "空闲", in_game: "对局中", shop: "桌边服务", victory: "回合胜利",
      finale_choice: "红藤尽头选择", paused_unfocused: "失焦待命", paused_aspect: "等待 16:9 画面", failsafe: "已急停",
      round_banner: "回合过场", clear_summary: "通关结算", clear_rewards: "奖励结算",
      clear_first_reward: "首通/道具", modal_confirm: "玩法弹窗", stamina_popup: "体力弹窗",
      stamina_done: "体力完成", all_stages_cleared: "全部通关", single_run_done: "本局完成",
      stopped_unconfirmed: "未确认停机", paused_menu: "游戏已暂停",
      waiting_manual_selection: "等待手动选牌结束", waiting_action_confirmation: "等待游戏确认",
      failure: "竞秘失败", level_select: "关卡选择", opponent_select: "对手选择",
    },
    win_badge: "胜利",
    loss_badge: "惜败",
    unit_pts: "分",
    logs_empty: "暂无事件日志",
    max_prefix: "最高",
    locale_tag_prefix: "文字识别",
    locale_names: { auto: "自动双语", zh_CN: "简体中文", en_US: "英文" },
    log_tags: {
      system: "系统", runner: "运行", play: "出牌", shop: "商店",
      focus: "焦点", failsafe: "急停", hotkey: "热键", uipi: "权限",
      unknown: "新卡", ocr: "识别", ingest: "入库", nav: "导航", verify: "校验", stamina: "体力", progress: "推关", error: "异常",
    },
    action_labels: {
      play: "出牌", discard: "弃牌", shop_buy: "商店购买", shop_sell: "出售知情者",
      shop_reroll: "刷新商店", shop_reorder: "调整站位", shop_next_round: "进入下回合",
    },
    hand_type_labels: {
      straight_flush: "族中秘闻", four_of_a_kind: "四家族", full_house: "三二互证",
      flush: "同族", straight: "连环", three_of_a_kind: "三方",
      two_pair: "双发", one_pair: "成对", high_card: "散证",
    },
    sim_status_labels: { idle: "空闲", running: "推演中", done: "已完成", cancelled: "已取消", error: "异常" },
  },
  en: {
    brand_title: "Alf Assistant",
    brand_sub: "Silver Palace",
    nav_workspace: "Workspace",
    nav_console: "Console",
    nav_catalog: "Card Catalog",
    nav_pending: "Card Review",
    nav_simulator: "Simulator",
    nav_feedback: "Feedback",
    pref_theme: "Theme",
    theme_light: "Light",
    theme_dark: "Dark",
    pref_lang: "Language",
    btn_check_update: "Updates",
    title_update_settings: "Update & Mirror Settings",
    btn_star_pill: "Star",
    btn_update_now: "Update Now",
    btn_update_install: "Install & Restart",
    btn_update_changelog: "Changelog",
    btn_update_manual: "Manual Download",
    btn_save: "Save",
    upd_modal_title: "Update & Mirror Settings",
    upd_changelog_title: "Release Notes",
    upd_auto_check_title: "Auto-check updates on startup",
    upd_auto_check_desc: "Silently checks GitHub Releases with a 4s timeout; offline runs never block.",
    upd_mirror_label: "Optional HTTPS Mirror Prefix (https:// only)",
    upd_mirror_hint: "Leave blank for direct GitHub downloads. Every package is strictly SHA-256 verified.",
    welcome_title: "Quick start",
    guide_display: "Set the game to 16:9",
    guide_settings: "Outside combat, press Esc → Settings → Graphics → Basic. Use Full Screen on 16:9 displays. Otherwise set Display Mode to Windowed and apply a size that fits.",
    guide_example: "On a 2560×1600 display, try 2560×1440. Leave Windows settings unchanged.",
    guide_where: "Stop at the opponent selection screen",
    guide_table: "Walk up to the Scarlet Gambit table and press F. Stop when the opponent cards and Challenge button appear on the right.",
    guide_zoom: "Enlarge game screenshot",
    guide_back: "Opponent selection · Click the image or press Esc to return",
    guide_run: "Choose an opponent and stage, then click Start or press F9",
    guide_controls: "In Live Auto, select an opponent card and a stage or Auto Progress. Rewards are skipped by default. With Hints Only, you play and the assistant suggests moves and purchases. Keep the game in front and fully visible. Press F9 to stop or F12 for an emergency stop.",
    guide_admin: "If the assistant can read the game but cannot click, use Relaunch as Admin at the top.",
    aspect_missing: "Open or restore the game to check its resolution.",
    aspect_native: "16:9 game window detected",
    aspect_verified: "16:9 picture confirmed inside the black bars",
    aspect_check: "Only 16:9 is supported. Start with the game in front to check for black bars.",
    aspect_blocked: "No 16:9 picture detected. Try 1920×1080 or 1280×720 in Windowed mode.",
    aspect_pause: "Paused · 16:9 required",
    aspect_short: "Check aspect ratio",
    aspect_pending: "Check",
    btn_welcome_star: "Star on GitHub",
    btn_welcome_start: "Got it",
    fb_toggle_title: "Collect Unknown / Anomaly Cards (Off by Default, UID Auto-Redacted)",
    fb_toggle_desc: "Saves only cropped shop slots or full frames with the bottom-left UID blacked out. Everything stays local until you review and submit on GitHub.",
    btn_fb_clear: "Clear All",
    btn_fb_open_folder: "Open Redacted Folder",
    btn_fb_submit: "Submit Feedback on GitHub",
    btn_fb_copy: "Copy full report",
    fb_empty_title: "No anomalies queued",
    fb_empty_desc: "When enabled above, the assistant silently logs 5 real anomaly types (unknown shop card, missed edition price mismatch, icon-OCR conflict, score drift, unrecognized UI) with automatic UID redaction & dedup.",
    fb_state_on: "Local Redacted Collection On",
    fb_state_off: "Collection Off (Default)",
    fb_delete: "Delete",
    fb_kind_labels: {
      unknown_shop_card: "Unknown Shop Card",
      edition_price_mismatch: "Edition Mismatch",
      shop_price_mismatch: "Unverified shop price",
      icon_ocr_conflict: "Icon/OCR Conflict",
      score_prediction_drift: "Score Drift",
      ui_stuck_unknown: "Unrecognized UI",
      hand_stalled: "Hand action stalled",
    },
    hk_toggle: "Toggle",
    hk_stop: "Stop",
    btn_elevate: "Relaunch as Admin",
    btn_mini: "Mini Pill",
    uipi_title: "Running with standard privileges",
    uipi_desc: "If Silver Palace runs as administrator, choose Relaunch as Admin before starting automation.",
    mode_dry: "Hints Only",
    mode_live: "Live Auto",
    activity_cards: "Scarlet Gambit",
    gambit_stages: "Stage Select",
    gambit_decks: {
      lone_thorn: "Lone Thorn", unsated_curiosity: "Unsated Curiosity", the_crownless: "The Crownless",
      flowing_source: "Flowing Source", hearty_banquet: "Hearty Banquet", pure_of_heart: "Pure of Heart",
    },
    gambit_abilities: {
      lone_thorn: "Start with {bonus} extra Insider Info.",
      unsated_curiosity: "{slots} Informant slots and {plays} plays per round.",
      the_crownless: "The starting deck has no Jacks, Queens or Kings.",
      flowing_source: "Unused plays and discards earn Insider Info. No interest.",
      hearty_banquet: "Hold {hand} cards and recruit up to {slots} Informants.",
      pure_of_heart: "The starting deck contains only Moons and Feathers.",
    },
    gambit_rounds: "{n} rounds",
    gambit_progress: { cleared: "Cleared", unlocked: "Available", locked: "Locked" },
    gambit_hints: "Start Hints",
    gambit_start: "Start Challenge",
    gambit_auto: "Start Progression",
    gambit_dry: "You claim rewards manually. Switch to Live Auto to enable automatic claims.",
    gambit_preview: "Preview a stage here. Auto Progress runs in Live Auto.",
    gambit_ready_hints: "Start a game and press F9 for play and shop suggestions.",
    gambit_waiting: "Waiting to identify the stage",
    gambit_no_game: "Open the game and go to Opponent Select.",
    gambit_claimed: "Runs claimed: {n}",
    gambit_balance: "{n} Free Time left",
    gambit_continues: "Any uncleared stages will still be played.",
    gambit_repeats: "Play continues after claiming.",
    activity_coffee: "Coffee Workshop",
    coffee_order: "Current order",
    coffee_beans: "Beans & cup",
    coffee_extras: "Extras",
    coffee_heat: "Heat",
    coffee_froth: "Froth",
    coffee_daily: "Daily Service",
    coffee_peak: "Peak Hours",
    coffee_level: "Stage",
    coffee_goals: "Service goals",
    coffee_targets: ["Earn {revenue} in revenue", "Earn {revenue} within {seconds} seconds", "Serve more than {streak} orders in a row"],
    coffee_peak_heading: "Café service",
    coffee_peak_details: ["During peak hours, every drink earns customers points", "Serve orders and aim for a new revenue record"],
    coffee_reward: "Auto-claim this session",
    coffee_cost: "One claim costs {cost} Free Time",
    coffee_peak_reward: "Auto-claim 1 reward this session",
    coffee_peak_cost: "Each reward costs {cost} Free Time. Turn off auto-claim to choose the quantity in-game.",
    coffee_rounds: "Rounds to brew",
    coffee_rounds_hint: "After each claim, return to the stage menu and start the next round until Free Time runs out or the round count is reached",
    coffee_loop_claim: "Loop brew & claim",
    coffee_round_progress: "Round {round}/{total}",
    coffee_exiting: "Returning to stage menu",
    coffee_round_wait: "Round complete, preparing next",
    coffee_loop_done: "All rounds completed",
    coffee_stamina_empty: "Not enough Free Time. Loop finished.",
    coffee_once: "Start brewing",
    coffee_once_claim: "Brew & claim",
    coffee_pending: "Starting…",
    coffee_start: "Switch to the game to read the first order.",
    coffee_idle: "Open Coffee Workshop in the Chinese game menu.",
    coffee_takeover: "Already in game? Press F9 on the first order to take over without claiming.",
    coffee_no_game: "Open the game and enter Coffee Workshop.",
    coffee_selecting: "Checking stage",
    coffee_loading: "Waiting for the first order",
    coffee_menu_error: "Check the stage menu and unlock status.",
    coffee_timeout: "No order appeared. Session stopped.",
    coffee_stalled: "Stopped. Check the current order.",
    coffee_interrupted: "Session interrupted",
    coffee_claiming: "Checking the reward and balance",
    coffee_claimed: "Reward claimed",
    coffee_unclaimed: "Could not verify the reward. No claim made.",
    coffee_uncertain: "Claim clicked once. Check the results.",
    coffee_live: "Reading orders and preparing drinks. Press F12 to stop immediately.",
    coffee_unknown: "Waiting for a clear view",
    coffee_empty: "The recipe and selected ingredients will appear here.",
    coffee_complete: "Session complete",
    coffee_items: { fruit: "Fruity", wine: "Wine", wood: "Woody", small: "Small", medium: "Medium", large: "Large",
      milk: "Milk", ice: "Ice", water: "Hot water", vanilla: "Vanilla", hazelnut: "Hazelnut", caramel: "Caramel", cream: "Cream top" },
    m_round: "Current Round",
    m_score: "Score / Target",
    m_clues: "Secret Clues",
    m_actions: "Plays / Discards",
    unit_clues: "clues",
    unit_pd: "left",
    sec_live_board: "Live Hand & Decision Inspector",
    hand_empty: "Start the assistant and switch to the game table to inspect detected cards and chosen moves here.",
    dec_idle: "Waiting for next decision",
    sec_logs: "Live Event Log",
    btn_clear_logs: "Clear",
    sec_config: "Run Parameters",
    cfg_autosave: "Applied instantly",
    cfg_opponent: "Opponent",
    cfg_opponent_hint: "Targets this opponent and detects the actual opponent during play.",
    cfg_opponent_hint_running: "Locked during a run. Stop to switch opponents.",
    cfg_difficulty: "Difficulty",
    cfg_difficulty_hint_auto: "Play uncleared stages in order or pick a stage number.",
    cfg_difficulty_hint_manual: "Play the selected stage. Choose Auto Progress to resume the sequence.",
    cfg_ocr_lang: "Game OCR Language",
    opt_auto: "Auto (ZH / EN)",
    cfg_mc: "Monte Carlo Samples",
    cfg_click_delay: "Card Click Delay (ms)",
    cfg_claim_mode: "Rewards",
    opt_claim_off: "Skip",
    opt_claim_count: "By run",
    opt_claim_drain: "Use all",
    cfg_claim_limit: "Max runs",
    claim_hint_off: "Skip Contention Rewards without spending Free Time.",
    claim_hint_count: "5 Free Time per reward. One run can give multiple rewards.",
    claim_hint_drain: "Spend 5 Free Time per reward until less than 5 remains.",
    cfg_auto_focus_game: "Auto-Focus Game on Live Start",
    cfg_auto_focus_game_desc: "Bring the game to the front once when starting automation.",
    cfg_verify_selection: "Visual Selection Check & Repair",
    cfg_verify_selection_desc: "Verifies raised cards after clicking, repairs missed/extra picks, or resets hand before playing",
    cfg_auto_progress: "Auto Progress",
    cfg_auto_shop: "Auto Shop Builder",
    cfg_auto_shop_desc: "Evaluate archetype EV, protect interest, buy & reorder Informants",
    cfg_auto_continue: "Auto Continue / Retry",
    cfg_auto_continue_desc: "Automatically start next run (Free Time spending obeys the reward mode above)",
    cfg_enter_finale: "Enter Scarlet Finale",
    cfg_enter_finale_desc: "Continue into the finale when offered. Turn this off to tally after the regular rounds.",
    cfg_save_unknown: "Queue Unknown Cards",
    cfg_save_unknown_desc: "Save zero-UID cropped shop portraits for review",
    cat_all: "All",
    cat_informant: "Informants",
    cat_lager: "Lagers",
    cat_seal: "Wax Seals",
    pending_empty_title: "No shop captures to review",
    pending_empty_desc: "When the assistant cannot identify a shop card, it saves the card image and detected text here.",
    btn_manual_add: "Add Card Manually",
    btn_manual_add_short: "+ Add Card",
    pending_queue_title: "Review Queue",
    pending_count: "Shop captures to review · {count}",
    pending_latest: "Last captured",
    pending_location: "Round {round} · Shop slot {slot}",
    pending_untitled: "Unreadable title",
    cat_unknown: "Unknown category",
    btn_dismiss: "Dismiss",
    pending_ocr_raw: "Raw Shop OCR",
    pf_card_id: "Card ID (e.g. inf_new_card)",
    pf_cat: "Category",
    pf_rarity: "Rarity",
    pf_price: "Base Price (excl. edition)",
    pf_name_zh: "Chinese Name",
    pf_name_en: "English Name",
    pf_effect_zh: "Chinese Effect Text",
    pf_effect_en: "English Effect Text",
    btn_ingest: "Save to Bilingual Database",
    sim_games: "Games",
    sim_seed: "Seed",
    btn_cancel: "Cancel",
    btn_sim_run: "Run Offline Benchmark",
    sim_empty_title: "Offline Strategy Sandbox",
    sim_empty_desc: "Run complete games headlessly with the built-in strategy engine to evaluate win rate, peak hand scores, and top Informant builds across opponents and difficulties.",
    sim_winrate: "Win Rate",
    sim_rounds: "Avg Rounds",
    sim_peak: "Avg Peak Hand",
    sim_clues: "Avg Final Clues",
    sim_runs_title: "Per-Run Breakdown",
    col_result: "Result",
    col_rounds: "Rounds",
    col_peak: "Peak Hand",
    col_clues: "Clues",
    col_build: "Final Informants",
    sim_top_inf: "Top Core Informants",
    sim_pick_rate: "Pick Rate",
    page_titles: {
      console: ["Console", "Pure screen-capture vision & OS input · never steals game focus"],
      catalog: ["Card Catalog", "V2 bilingual structured database with cropped UID-free artwork"],
      pending: ["Card Review", "Check names and effects against shop captures"],
      simulator: ["Strategy Simulator", "Headless batch win-rate & archetype benchmark"],
      feedback: ["Anomaly Feedback", "Opt-in UID-redacted diagnostic queue with one-click GitHub issue export"],
    },
    start_btn: "Start",
    stop_btn: "Stop",
    mini_start: "Start",
    mini_stop: "Stop",
    search_ph: "Search EN/ZH name or effect…",
    admin_yes: "Admin · Full Control",
    admin_no: "Standard",
    win_not_found: "Game window not found",
    win_focused: "Focused",
    win_bg: "In Background",
    status_idle_h: "Ready",
    status_idle_s: "Start on Opponent Select or press F9.",
    status_standby_h: "Standby · Switch to Game Window",
    status_standby_s: "Switch to the Scarlet Gambit table and keep the game fully visible.",
    status_running_h: "Running",
    status_hints_s: "You control the game. The assistant suggests moves and shop actions. Press F9 to stop.",
    status_running_s: "F9 to stop. F12 for an emergency stop.",
    status_stopping_h: "Stopping safely…",
    status_stopping_s: "Finishing current step cleanly.",
    status_error_h: "Stopped due to error",
    cat_labels: { informant: "Informant", lager: "Lager", seal: "Wax Seal" },
    rarity_labels: {
      common: "Common", uncommon: "Uncommon", rare: "Rare",
      epic: "Epic", supreme: "Supreme", legendary: "Legendary", none: "Standard",
    },
    suit_labels: { rose: "Rose", moon: "Moon", snowflake: "Snow", feather: "Feather", chaos: "Chaos", unknown: "Unknown" },
    screen_labels: {
      idle: "Idle", in_game: "In Game", shop: "Shop", victory: "Victory",
      finale_choice: "Finale", paused_unfocused: "Standby", paused_aspect: "Waiting for 16:9", failsafe: "Failsafe",
      round_banner: "Round Intro", clear_summary: "Summary", clear_rewards: "Rewards",
      clear_first_reward: "Items", modal_confirm: "Modal", stamina_popup: "Stamina Guard",
      stamina_done: "Stamina Done", all_stages_cleared: "All Cleared", single_run_done: "Run Done",
      stopped_unconfirmed: "Stopped (Unconfirmed)", paused_menu: "Paused",
      waiting_manual_selection: "Manual selection", waiting_action_confirmation: "Waiting for game",
      failure: "Defeat", level_select: "Difficulty", opponent_select: "Opponent",
    },
    win_badge: "Win",
    loss_badge: "Loss",
    unit_pts: "pts",
    logs_empty: "No events yet",
    max_prefix: "max",
    locale_tag_prefix: "OCR",
    locale_names: { auto: "Auto", zh_CN: "ZH", en_US: "EN" },
    log_tags: {
      system: "SYS", runner: "RUN", play: "PLAY", shop: "SHOP",
      focus: "FOCUS", failsafe: "STOP", hotkey: "KEY", uipi: "ADMIN",
      unknown: "NEW", ocr: "OCR", ingest: "DB", nav: "NAV", verify: "CHECK", stamina: "FT", progress: "STAGE", error: "ERR",
    },
    action_labels: {
      play: "Play", discard: "Discard", shop_buy: "Shop Buy", shop_sell: "Sell",
      shop_reroll: "Reroll", shop_reorder: "Reorder", shop_next_round: "Next Round",
    },
    hand_type_labels: {
      straight_flush: "Straight Flush", four_of_a_kind: "Four of a Kind", full_house: "Full House",
      flush: "Flush", straight: "Straight", three_of_a_kind: "Three of a Kind",
      two_pair: "Two Pair", one_pair: "One Pair", high_card: "High Card",
    },
    sim_status_labels: { idle: "Idle", running: "Running", done: "Done", cancelled: "Cancelled", error: "Error" },
  },
};

const state = {
  lang: localStorage.getItem("sg_lang") || "zh",
  theme: localStorage.getItem("sg_theme") || "light",
  view: "console",
  meta: null,
  cardsData: null,
  pendingData: { pending_count: 0, ingested_count: 0, items: [] },
  feedbackData: { enabled: false, count: 0, max_items: 50, items: [] },
  selectedPendingId: null,
  manualAddMode: false,
  catFilter: "all",
  catSearch: "",
  snapshot: null,
  gambitPending: false,
  coffeeLevel: "theory",
  coffeeDaily: "theory",
  coffeeRounds: 1,
  coffeePending: false,
  coffeeActive: false,
  miniMode: false,
  welcomeDismissedLocally: false,
  userInitiatedUpdate: false,
  updateBannerDismissedFor: "",
  lastFeedbackTotal: -1,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function t(key) {
  return I18N[state.lang]?.[key] ?? I18N.zh[key] ?? key;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function apiGet(path) {
  const res = await fetch(path, { cache: "no-store" });
  if (!res.ok) throw new Error(`GET ${path} failed: ${res.status}`);
  return res.json();
}

async function apiPost(path, payload = {}) {
  const res = await fetch(path, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-SG-Token": SESSION_TOKEN,
    },
    body: JSON.stringify(payload),
  });
  return res.json();
}

let toastTimer = null;
function showToast(msg) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
}

/* ==========================================================================
   Theme & Language
   ========================================================================== */

function applyTheme(theme) {
  state.theme = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", state.theme);
  localStorage.setItem("sg_theme", state.theme);
  $$("#seg-theme button").forEach((b) => {
    b.classList.toggle("active", b.dataset.themeVal === state.theme);
  });
}

function syncWindowTitle() {
  document.title = `${t("brand_title")} · ${t("brand_sub")}`;
  const api = window.pywebview?.api;
  if (api?.set_title_language) api.set_title_language(state.lang).catch(console.warn);
}

function applyLang(lang) {
  state.lang = lang === "en" ? "en" : "zh";
  syncWindowTitle();
  document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
  localStorage.setItem("sg_lang", state.lang);
  $$("#seg-lang button").forEach((b) => {
    b.classList.toggle("active", b.dataset.langVal === state.lang);
  });
  $$("[data-i18n]").forEach((el) => {
    const val = t(el.dataset.i18n);
    if (typeof val === "string") el.textContent = val;
  });
  $("#catalog-search").placeholder = t("search_ph");
  $("#btn-close-guide").setAttribute("aria-label", state.lang === "zh" ? "关闭新手指南" : "Close quick start");
  const updSettingsBtn = $("#btn-update-settings");
  if (updSettingsBtn) updSettingsBtn.title = t("title_update_settings");
  updateTopbarTitle();
  if (state.meta) populateMetaSelects();
  if (state.snapshot) {
    renderSnapshot(state.snapshot);
  } else {
    $("#hero-headline").textContent = t("status_idle_h");
    $("#hero-sub").textContent = t("status_idle_s");
    $("#btn-start-label").textContent = t("start_btn");
    $("#m-screen-state").textContent = t("screen_labels").idle;
  }
  if (state.cardsData) renderCatalog();
  renderPendingView();
  renderFeedbackView();
}

function updateTopbarTitle() {
  const pair = t("page_titles")[state.view] || ["", ""];
  $("#topbar-title").textContent = pair[0];
  $("#topbar-subtitle").textContent = pair[1];
}

function switchView(view) {
  if (!$$(".nav-item").some((button) => !button.hidden && button.dataset.view === view)) return;
  state.view = view;
  $$(".nav-item").forEach((btn) => btn.classList.toggle("active", btn.dataset.view === view));
  $$(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${view}`));
  updateTopbarTitle();
  if (view === "catalog" && !state.cardsData) loadCards();
  if (view === "pending") loadPending();
  if (view === "feedback") loadFeedback();
}

/* ==========================================================================
   Metadata & Select Options
   ========================================================================== */

function populateMetaSelects() {
  const opps = state.meta?.opponents || [];
  const sim = $("#sim-opponent");
  const keep = sim.value || "red_rose";
  sim.innerHTML = opps.map((o) =>
    `<option value="${escapeHtml(o.id)}">${escapeHtml(opponentNumber(o))} ${escapeHtml(o.name[state.lang])}</option>`
  ).join("");
  sim.value = opps.some((o) => o.id === keep) ? keep : "red_rose";
  syncDifficultyOptions("#sim-opponent", "#sim-difficulty", $("#sim-difficulty").value || "VI");

  $("#gambit-roster").innerHTML = opps.map((o) =>
    `<button type="button" class="gambit-card" data-opponent="${escapeHtml(o.id)}" aria-pressed="false">
       <span>${escapeHtml(opponentNumber(o))}</span>
       <img src="/portraits/${encodeURIComponent(o.id)}.webp" alt="" draggable="false" />
       <strong>${escapeHtml(o.name[state.lang])}</strong>
     </button>`
  ).join("");
}

function opponentNumber(opponent) {
  return String(opponent.index).padStart(2, "0");
}

function gambitStages(opponent) {
  const tiers = state.meta?.difficulties || [];
  return (opponent?.available_difficulties || []).map((id) => {
    const tier = opponent.difficulty_tier_map?.[id] || id;
    const rule = tiers.find((d) => d.id === tier);
    const lounge = rule?.lounge?.[state.lang];
    const rounds = rule?.regular_rounds;
    const detail = [lounge, rounds && t("gambit_rounds").replace("{n}", rounds)].filter(Boolean).join(" · ");
    return { id, lounge, detail, estimated: rule?.thresholds_verified === false };
  });
}

function syncDifficultyOptions(oppSelId, diffSelId, preferred) {
  const opp = state.meta?.opponents.find((o) => o.id === $(oppSelId).value);
  const stages = gambitStages(opp);
  const sel = $(diffSelId);
  const cur = preferred || sel.value;
  sel.innerHTML = stages.map(({ id, detail, estimated }) => {
    const tag = estimated ? (state.lang === "zh" ? " · 推算" : " · est.") : "";
    return `<option value="${escapeHtml(id)}">${escapeHtml(`${id} · ${detail}${tag}`)}</option>`;
  }).join("");
  sel.value = stages.some((s) => s.id === cur) ? cur : stages[0]?.id || "";
}

/* ==========================================================================
   Snapshot Rendering (Console, Header, Mini Pill, Simulator)
   ========================================================================== */

function updateConfigFieldHints(cfg, active) {
  const isActive = Boolean(active);
  const autoProg = Boolean(cfg?.auto_progress);
  const oppSel = $("#cfg-opponent");
  if (oppSel) oppSel.disabled = isActive;
  const mcInput = $("#cfg-mc");
  if (mcInput) mcInput.disabled = isActive;
  const diffSel = $("#cfg-difficulty");
  if (diffSel) diffSel.disabled = isActive;

  const oppHint = $("#cfg-opponent-hint");
  if (oppHint) {
    oppHint.textContent = isActive ? t("cfg_opponent_hint_running") : t("cfg_opponent_hint");
    oppHint.classList.toggle("is-locked", isActive);
  }
  const diffHint = $("#cfg-difficulty-hint");
  if (diffHint) {
    diffHint.textContent = autoProg ? t("cfg_difficulty_hint_auto") : t("cfg_difficulty_hint_manual");
    diffHint.classList.toggle("is-locked", isActive);
  }
}

function renderGambit(snap, active) {
  const cfg = snap.config;
  const tel = snap.telemetry || {};
  const opponents = state.meta?.opponents || [];
  const runningBoard = active && tel.opponent_id && !["idle", "opponent_select"].includes(tel.screen_state);
  const opponent = opponents.find((o) => o.id === (runningBoard ? tel.opponent_id : cfg.opponent_id));
  const menu = $(".gambit");
  menu.classList.toggle("is-running", active);
  if (!opponent) return;
  for (const card of $$("#gambit-roster button")) {
    card.setAttribute("aria-pressed", String(card.dataset.opponent === opponent.id));
  }
  $("#gambit-index").textContent = opponentNumber(opponent);
  $("#gambit-name").textContent = opponent.name[state.lang];
  $("#gambit-deck").textContent = t("gambit_decks")[opponent.ability] || "";
  $("#gambit-ability").textContent = (t("gambit_abilities")[opponent.ability] || "")
    .replace("{bonus}", opponent.starting_clues_bonus).replace("{slots}", opponent.informant_slots)
    .replace("{plays}", opponent.plays_per_round).replace("{hand}", opponent.hand_size);

  const stages = gambitStages(opponent);
  const current = stages.find((s) => s.id === (runningBoard ? tel.difficulty : cfg.difficulty));
  const progress = runningBoard ? tel.stage_progress || [] : [];
  const auto = cfg.auto_progress;
  const showStage = !auto || (runningBoard && (tel.round_num > 0 || progress.length > 0));
  const list = $("#gambit-stages");
  const key = `${state.lang}/${opponent.id}`;
  if (list.dataset.key !== key) {
    list.dataset.key = key;
    list.dataset.count = stages.length;
    list.innerHTML = stages.map(({ id, lounge, detail }) =>
      `<button type="button" data-stage-id="${escapeHtml(id)}" data-detail="${escapeHtml(detail)}">
         <span>${escapeHtml(id)}</span><strong>${escapeHtml(lounge)}</strong>
       </button>`
    ).join("");
  }
  $("#cfg-auto-progress").setAttribute("aria-pressed", String(auto));
  for (const button of list.children) {
    const id = button.dataset.stageId;
    const status = progress.find((s) => s.difficulty === id)?.status;
    const label = [id, button.dataset.detail, t("gambit_progress")[status]].filter(Boolean).join(" · ");
    button.dataset.progress = status || "";
    button.setAttribute("aria-pressed", String(!auto && id === current?.id));
    button.setAttribute("aria-current", showStage && id === current?.id ? "step" : "false");
    button.setAttribute("aria-label", label);
    button.title = label;
  }
  const detail = showStage && current ? `${current.id} · ${current.detail}`
    : t(active ? "gambit_waiting" : cfg.dry_run ? "gambit_preview" : "cfg_difficulty_hint_auto");
  if ($("#gambit-detail").textContent !== detail) $("#gambit-detail").textContent = detail;
  renderGambitRewards(cfg, tel, active, snap.runner?.status === "stopping");
}

function renderGambitRewards(cfg, tel, active, stopping) {
  const mode = cfg.dry_run ? "off" : cfg.claim_rewards_mode || "off";
  for (const button of $$("#cfg-claim-mode button")) {
    button.setAttribute("aria-pressed", String(button.dataset.claim === mode));
    button.disabled = cfg.dry_run || state.gambitPending || stopping;
  }
  $("#cfg-claim-limit-wrap").hidden = mode !== "count";
  const limit = $("#cfg-claim-limit");
  if (document.activeElement !== limit) limit.value = cfg.claim_rewards_limit ?? 1;
  const notes = [t(cfg.dry_run ? "gambit_dry" : "claim_hint_" + mode)];
  if (mode !== "off") {
    if (cfg.auto_progress) notes.push(t("gambit_continues"));
    else if (cfg.auto_continue) notes.push(t("gambit_repeats"));
    if (active) {
      const total = mode === "count" ? `/${cfg.claim_rewards_limit}` : "";
      const claimed = t("gambit_claimed").replace("{n}", (tel.rewards_claimed || 0) + total);
      notes.push(tel.free_time == null ? claimed : claimed + " · " + t("gambit_balance").replace("{n}", tel.free_time));
    }
  }
  const hint = $("#cfg-claim-hint");
  const message = notes.join(" ");
  if (hint.textContent !== message) hint.textContent = message;
}

async function saveGambitConfig(patch) {
  const snap = state.snapshot;
  if (!snap || state.gambitPending || snap.config.activity !== "cards") return;
  const focused = document.activeElement;
  state.gambitPending = true;
  renderSnapshot(snap);
  try {
    const result = await apiPost("/api/runner/config", patch);
    if (!result.ok) throw new Error(result.message || result.error);
    state.snapshot.config = result.config;
  } catch (error) {
    showToast(error.message);
  } finally {
    state.gambitPending = false;
    renderSnapshot(state.snapshot);
    if (document.activeElement === document.body && focused?.isConnected) focused.focus({ preventScroll: true });
  }
}

function bindGambit() {
  $("#gambit-roster").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-opponent]");
    if (!button || button.matches(":disabled")) return;
    const opponent = state.meta.opponents.find((o) => o.id === button.dataset.opponent);
    const stages = opponent.available_difficulties;
    const current = state.snapshot.config.difficulty;
    saveGambitConfig({ opponent_id: opponent.id, difficulty: stages.includes(current) ? current : stages[0] });
  });
  $("#gambit-stages").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-stage-id]");
    if (button && !button.matches(":disabled")) {
      saveGambitConfig({ difficulty: button.dataset.stageId, auto_progress: false });
    }
  });
  $("#cfg-auto-progress").addEventListener("click", () => saveGambitConfig({ auto_progress: true }));
  for (const button of $$("#cfg-claim-mode button")) {
    button.addEventListener("click", () => saveGambitConfig({ claim_rewards_mode: button.dataset.claim }));
  }
  for (const button of $$("#seg-run-mode button")) {
    button.addEventListener("click", () => {
      const dry = button.dataset.dry === "true";
      saveGambitConfig(dry ? { dry_run: true, claim_rewards_mode: "off" } : { dry_run: false });
    });
  }
}

function renderWorkshop(snap, active) {
  const menu = state.meta?.coffee;
  const levels = menu?.levels || [];
  const session = active && snap.telemetry?.coffee_session;
  if (session) state.coffeeLevel = session.level;
  const level = levels.find((item) => item.id === state.coffeeLevel) || levels[0];
  const launch = $("#btn-coffee-once");
  const claim = $("#coffee-claim");
  const roundsInput = $("#coffee-rounds");
  const tel = snap.telemetry?.coffee;
  const dry = snap.config.dry_run;
  const gw = snap.env?.game_window || {};
  const stage = tel?.stage;
  const busy = active || state.coffeePending;
  const list = $("#coffee-levels");
  if (!level) {
    launch.disabled = claim.disabled = roundsInput.disabled = true;
    return;
  }
  const peak = level.id === "peak";
  const maxRounds = peak ? 150 : 15;
  const rounds = active
    ? Math.min(maxRounds, Math.max(1, Number(tel?.rounds || session?.rounds || state.coffeeRounds) || 1))
    : Math.min(maxRounds, Math.max(1, parseInt(state.coffeeRounds, 10) || 1));
  if (active) state.coffeeRounds = rounds;
  if (!peak) state.coffeeDaily = level.id;
  $(".workshop").classList.toggle("is-peak", peak);
  for (const button of $$(".workshop-tabs button")) {
    button.setAttribute("aria-pressed", String(button.dataset.service === (peak ? "peak" : "daily")));
    button.disabled = busy;
  }
  if (list.dataset.lang !== state.lang) {
    list.dataset.lang = state.lang;
    list.innerHTML = levels.filter((item) => item.id !== "peak").map((item, index) =>
      `<button type="button" class="workshop-ticket" data-level="${escapeHtml(item.id)}">
         <span aria-hidden="true">${String(index + 1).padStart(2, "0")}</span>
         <strong>${escapeHtml(item[state.lang])}</strong>
         <svg aria-hidden="true"><use href="#brew-cup"/></svg>
       </button>`
    ).join("");
  }
  for (const button of $$("#coffee-levels button")) {
    button.setAttribute("aria-pressed", String(button.dataset.level === level.id));
    button.disabled = busy;
  }
  const board = $(".workshop-board");
  const key = state.lang + "/" + level.id;
  if (board.dataset.level !== key) {
    board.dataset.level = key;
    $("#coffee-level-number").textContent = peak ? t("activity_coffee")
      : t("coffee_level") + "  " + String(levels.indexOf(level) + 1).padStart(2, "0");
    $("#coffee-level-title").textContent = level[state.lang];
    const goals = peak ? t("coffee_peak_details") : t("coffee_targets").map((text) =>
      text.replace("{revenue}", level.revenue.toLocaleString("en-US"))
        .replace("{seconds}", level.seconds).replace("{streak}", level.streak));
    $("#coffee-objective-title").textContent = t(peak ? "coffee_peak_heading" : "coffee_goals");
    $("#coffee-objectives").innerHTML = goals.map((goal) =>
      `<li><svg aria-hidden="true"><use href="#brew-leaf"/></svg>${escapeHtml(goal)}</li>`
    ).join("");
    $("#coffee-reward-label").textContent = t(peak ? "coffee_peak_reward" : "coffee_reward");
    $("#coffee-cost").textContent = t(peak ? "coffee_peak_cost" : "coffee_cost").replace("{cost}", level.cost);
  }
  if (active || state.coffeeActive || dry) claim.checked = Boolean(session?.claim) && !dry;
  if (rounds > 1 && !dry) claim.checked = true;
  state.coffeeActive = active;
  claim.disabled = busy || dry || rounds > 1;
  roundsInput.max = String(maxRounds);
  roundsInput.disabled = busy || dry;
  if (active || document.activeElement !== roundsInput) roundsInput.value = String(rounds);
  const blocked = !gw.found || gw.aspect === "blocked";
  const stopping = snap.runner?.status === "stopping";
  launch.disabled = state.coffeePending || stopping || (!active && (blocked || dry));
  launch.classList.toggle("is-stop", active);
  $("#coffee-launch-label").textContent = t(stopping ? "status_stopping_h" : active ? "stop_btn"
    : state.coffeePending ? "coffee_pending"
    : rounds > 1 ? "coffee_loop_claim"
    : claim.checked ? "coffee_once_claim" : "coffee_once");
  const result = ["complete", "claimed", "unclaimed", "uncertain", "menu_error", "stalled", "interrupted", "timeout",
    "exiting", "round_wait", "loop_done", "stamina_empty"].includes(stage);
  const notice = $("#coffee-notice");
  const statusText = snap.runner?.error || t(active ? (snap.runner.status === "standby" ? "coffee_start" : "coffee_" + (stage || "unknown"))
    : !gw.found ? "coffee_no_game" : blocked ? "aspect_short"
    : result && !board.dataset.changed ? "coffee_" + stage : "coffee_idle");
  const progress = active && rounds > 1 && snap.runner.status !== "standby"
    ? t("coffee_round_progress").replace("{round}", String(tel?.round || 1)).replace("{total}", String(rounds)) + " · "
    : "";
  notice.textContent = progress + statusText;
  $("#coffee-progress").hidden = !active;
  $(".workshop-copy").hidden = active;
}

function renderCoffee(data, active) {
  const stage = data?.stage || "unknown";
  const order = data?.order || [];
  const ticket = $("#coffee-ticket");
  $("#coffee-status").textContent = active || stage === "complete" ? t("coffee_" + stage) : t("status_idle_h");
  ticket.textContent = order.length ? "" : t("coffee_empty");
  for (const item of order) {
    const chip = document.createElement("span");
    const selected = data.selected?.includes(item);
    chip.classList.toggle("selected", selected);
    chip.textContent = (selected ? "✓ " : "") + (t("coffee_items")[item] || item);
    ticket.appendChild(chip);
  }
  const session = state.snapshot?.telemetry?.coffee_session;
  const level = state.meta?.coffee?.levels?.find((item) => item.id === session?.level);
  for (const step of $$("#coffee-steps li")) {
    step.hidden = (step.dataset.stage === "froth" && order.length > 0 && !order.includes("cream"))
      || (step.dataset.stage === "heat" && level?.heat === false && stage !== "heat");
    step.classList.toggle("current", active && step.dataset.stage === stage);
  }
  const meter = $("#coffee-meter");
  meter.hidden = !active || data?.position == null || data?.target == null;
  if (!meter.hidden) {
    const percent = (y) => Math.min(100, Math.max(0, (795 - y) / 5.2)) + "%";
    $("#coffee-zone").style.left = percent(data.target);
    $("#coffee-zone").style.width = stage === "heat" ? "3%" : "20%";
    $("#coffee-pointer").style.left = percent(data.position);
  }
}

function renderSnapshot(snap) {
  state.snapshot = snap;
  const env = snap.env || {};
  const gw = env.game_window || {};
  const runner = snap.runner || {};
  const cfg = snap.config || {};
  const tel = snap.telemetry || {};
  const counts = snap.counts || {};

  // Badges
  $("#badge-cards").textContent = counts.cards_total ?? "—";
  const pCount = counts.pending_total ?? 0;
  const pBadge = $("#badge-pending");
  pBadge.textContent = pCount;
  pBadge.title = t("pending_count").replace("{count}", pCount);
  pBadge.classList.toggle("has-pending", pCount > 0);
  const fbCount = counts.feedback_total ?? snap.app?.feedback_count ?? 0;
  const fbBadge = $("#badge-feedback");
  if (fbBadge) {
    fbBadge.textContent = fbCount;
    fbBadge.classList.toggle("has-pending", fbCount > 0);
  }

  // App Meta: First-Run Star Welcome Modal, Update Banner & Feedback Toggle Sync
  if (snap.app) {
    renderAppMeta(snap.app);
    if (state.view === "feedback" && fbCount !== state.lastFeedbackTotal) {
      state.lastFeedbackTotal = fbCount;
      loadFeedback();
    } else {
      state.lastFeedbackTotal = fbCount;
    }
  }

  // Admin Chip & Banner
  const adminChip = $("#chip-admin");
  const isAdmin = Boolean(env.is_admin);
  adminChip.className = `status-chip ${isAdmin ? "success" : "warning"}`;
  $("#chip-admin-text").textContent = isAdmin ? t("admin_yes") : t("admin_no");
  $("#btn-elevate").style.display = isAdmin ? "none" : "inline-flex";
  $("#banner-admin-hint").style.display = isAdmin ? "none" : "flex";

  // Game Window Chip
  const winChip = $("#chip-window");
  const size = gw.width && gw.height ? `${gw.width}×${gw.height}` : "";
  const aspect = gw.aspect || "unavailable";
  const waiting = aspect === "blocked";
  const checkAspect = aspect === "check";
  const aspectText = aspect === "unavailable" ? t("aspect_missing") : `${size} · ${t("aspect_" + aspect)}`;
  const guideStatus = $("#guide-status");
  guideStatus.dataset.kind = aspect;
  if (guideStatus.textContent !== aspectText) guideStatus.textContent = aspectText;
  winChip.title = aspectText;
  if (!gw.found) {
    winChip.className = "status-chip";
    $("#chip-window-text").textContent = t("win_not_found");
  } else if (waiting || checkAspect) {
    winChip.className = "status-chip warning";
    $("#chip-window-text").textContent = `${size} · ${waiting ? "≠ 16:9" : t("aspect_pending")}`;
  } else if (gw.focused) {
    winChip.className = "status-chip success";
    $("#chip-window-text").textContent = `${gw.width}×${gw.height} · ${t("win_focused")}`;
  } else {
    winChip.className = "status-chip info";
    $("#chip-window-text").textContent = `${gw.width}×${gw.height} · ${t("win_bg")}`;
  }

  // Hero Status
  const st = runner.status || "idle";
  const active = st === "running" || st === "standby" || st === "stopping";
  const coffee = cfg.activity === "coffee";
  $("#view-console").classList.toggle("coffee-mode", coffee);
  for (const button of $$("#seg-activity button")) {
    const selected = button.dataset.activity === (cfg.activity || "cards");
    button.classList.toggle("active", selected);
    button.setAttribute("aria-pressed", String(selected));
    button.disabled = active || state.gambitPending || state.coffeePending;
  }
  if (coffee) {
    renderWorkshop(snap, active);
    renderCoffee(tel.coffee, active);
  } else {
    $("#coffee-claim").checked = false;
    renderGambit(snap, active);
  }

  if ((waiting || checkAspect) && st !== "error" && st !== "stopping") {
    $("#hero-headline").textContent = t(waiting && active ? "aspect_pause" : "aspect_short");
    $("#hero-sub").textContent = aspectText;
  } else if (st === "running") {
    $("#hero-headline").textContent = t("status_running_h");
    $("#hero-sub").textContent = t(coffee ? "coffee_live" : cfg.dry_run ? "status_hints_s" : "status_running_s");
  } else if (st === "standby") {
    $("#hero-headline").textContent = t("status_standby_h");
    $("#hero-sub").textContent = t(coffee ? "coffee_start" : "status_standby_s");
  } else if (st === "stopping") {
    $("#hero-headline").textContent = t("status_stopping_h");
    $("#hero-sub").textContent = t("status_stopping_s");
  } else if (st === "error") {
    $("#hero-headline").textContent = t("status_error_h");
    $("#hero-sub").textContent = runner.error || "—";
  } else {
    $("#hero-headline").textContent = t(gw.found ? "status_idle_h" : "win_not_found");
    $("#hero-sub").textContent = t(!gw.found ? "gambit_no_game" : cfg.dry_run ? "gambit_ready_hints" : "status_idle_s");
  }

  // Primary Start/Stop CTA
  const btn = $("#btn-start-stop");
  btn.classList.toggle("is-stop", active);
  btn.disabled = st === "stopping" || (!active && (state.gambitPending || !gw.found || waiting));
  $("#btn-start-label").textContent = t(active ? "stop_btn" : cfg.dry_run ? "gambit_hints"
    : cfg.auto_progress ? "gambit_auto" : "gambit_start");
  $("#btn-start-icon").innerHTML = active
    ? '<rect x="6" y="6" width="12" height="12" rx="2" />'
    : '<polygon points="6 4 20 12 6 20 6 4" />';

  // Segmented Run Mode
  $$("#seg-run-mode button").forEach((b) => {
    const selected = String(Boolean(cfg.dry_run)) === b.dataset.dry;
    b.classList.toggle("active", selected);
    b.setAttribute("aria-pressed", String(selected));
    b.disabled = active || state.gambitPending;
  });

  // Config Sync (avoid clobbering focused inputs)
  $("#cfg-locale").value = cfg.locale || "auto";
  if (document.activeElement !== $("#cfg-mc")) {
    $("#cfg-mc").value = cfg.mc_samples ?? 80;
  }
  if (document.activeElement !== $("#cfg-click-delay")) {
    $("#cfg-click-delay").value = cfg.click_delay_ms ?? 120;
  }
  $("#cfg-auto-focus-game").checked = cfg.auto_focus_game !== false;
  $("#cfg-verify-selection").checked = cfg.verify_card_selection !== false;
  updateConfigFieldHints(cfg, active || state.gambitPending);
  $("#cfg-auto-shop").checked = Boolean(cfg.auto_shop);
  $("#cfg-auto-continue").checked = Boolean(cfg.auto_continue);
  $("#cfg-enter-finale").checked = Boolean(cfg.enter_finale);
  $("#cfg-save-unknown").checked = Boolean(cfg.save_unknown_cards);

  // Telemetry Metrics
  const rNum = tel.round_num || 0;
  const rTot = tel.total_rounds || 8;
  $("#m-round").textContent = rNum > 0 ? `${rNum} / ${rTot}` : "—";
  const screenMap = t("screen_labels");
  $("#m-screen-state").textContent = screenMap[tel.screen_state] || tel.screen_state || "—";

  if (tel.score_current != null || tel.score_target != null) {
    $("#m-score").textContent = tel.score_current != null ? Number(tel.score_current).toLocaleString() : "0";
    $("#m-target").textContent = tel.score_target != null ? `/ ${Number(tel.score_target).toLocaleString()}` : t("unit_pts");
  } else {
    $("#m-score").textContent = "—";
    $("#m-target").textContent = t("unit_pts");
  }

  $("#m-clues").textContent = tel.clues != null ? String(tel.clues) : "—";
  $("#m-plays-discards").textContent =
    tel.plays_left != null || tel.discards_left != null
      ? `${tel.plays_left ?? "—"} / ${tel.discards_left ?? "—"}`
      : "—";

  const locCode = tel.locale || cfg.locale || "auto";
  const locDisplay = t("locale_names")[locCode] || locCode;
  $("#live-locale-tag").textContent = `${t("locale_tag_prefix")} · ${locDisplay}`;

  // Live Hand Stage
  const handStage = $("#hand-stage");
  const hand = tel.hand || [];
  if (hand.length === 0) {
    handStage.innerHTML = `<span class="card-caption">${escapeHtml(t("hand_empty"))}</span>`;
  } else {
    const suitNames = t("suit_labels");
    handStage.innerHTML = hand
      .map(
        (c) => `
        <div class="playing-card ${c.selected ? "selected" : ""}">
          <span class="rank suit-${escapeHtml(c.suit)}">${escapeHtml(c.rank)}</span>
            <span class="suit-tag suit-${escapeHtml(c.suit)}">${escapeHtml(c.insignia === "chaos" ? suitNames.chaos : suitNames[c.suit] || c.suit)}</span>
        </div>`
      )
      .join("");
  }

  // Last Decision
  const dec = tel.last_decision;
  if (dec) {
    const actText = t("action_labels")[dec.action] || dec.action;
    const htText = dec.hand_type ? ` · ${t("hand_type_labels")[dec.hand_type] || dec.hand_type}` : "";
    const scoreBit = dec.expected_score != null
      ? ` · ${state.lang === "zh" ? "预计" : "EV"} ${Math.round(dec.expected_score).toLocaleString()}`
      : "";
    $("#decision-action").textContent = `${actText}${htText}${scoreBit}`;
    $("#decision-reason").textContent = dec.reason || "—";
  } else {
    $("#decision-action").textContent = t("dec_idle");
    $("#decision-reason").textContent = "—";
  }

  // Owned Informants strip
  const infEl = $("#active-informants");
  const infs = tel.informants || [];
  if (infs.length === 0) {
    infEl.style.display = "none";
  } else {
    infEl.style.display = "flex";
    infEl.innerHTML = infs
      .map((inf) => {
        const name = state.lang === "zh" ? inf.name_zh : inf.name_en;
        const img = inf.has_icon ? `<img src="/api/card-icon/${encodeURIComponent(inf.card_id)}.png" alt="" />` : "";
        return `<span class="informant-pill">${img}<span>${escapeHtml(name)}</span></span>`;
      })
      .join("");
  }

  // Logs
  renderLogs(snap.logs || []);

  // Mini Pill Sync (both native mini bar & browser preview dock)
  const dotColor =
    st === "running"
      ? "var(--status-success-dot)"
      : st === "standby"
      ? "var(--status-info-dot)"
      : st === "error"
      ? "var(--status-danger-dot)"
      : "var(--text-muted)";

  const miniTitle =
    coffee && st === "running"
      ? t("activity_coffee") + " · " + t("coffee_" + (tel.coffee?.stage || "unknown"))
      : st === "running"
      ? `${state.lang === "zh" ? `第${rNum || 1}/${rTot}回合` : `R${rNum || 1}/${rTot}`} · ${screenMap[tel.screen_state] || t("status_running_h")}`
      : st === "standby"
      ? t("status_standby_h")
      : `${t("brand_title")} · ${t("status_idle_h")}`;
  const miniSub =
    tel.clues != null
      ? `${t("m_clues")} ${tel.clues} · ${tel.score_current ?? 0}/${tel.score_target ?? "—"}`
      : "F9 启停 · F12 急停";

  for (const [dotId, titleId, subId, btnId] of [
    ["#mini-dot", "#mini-title", "#mini-sub", "#mini-btn-toggle"],
    ["#mini-p-dot", "#mini-p-title", "#mini-p-sub", "#mini-p-toggle"],
  ]) {
    const dot = $(dotId);
    dot.style.background = dotColor;
    dot.classList.toggle("pulse", st === "running" || st === "standby");
    $(titleId).textContent = waiting ? t(active ? "aspect_pause" : "aspect_short") : miniTitle;
    $(subId).textContent = waiting ? `${size} → 1920×1080 / 1280×720` : miniSub;
    const mBtn = $(btnId);
    mBtn.textContent = active ? t("mini_stop") : t("mini_start");
    mBtn.classList.toggle("is-stop", active);
  }

  // Simulator live update
  if (state.view === "simulator" && snap.simulation) renderSimulation(snap.simulation);
}

let lastLogCount = -1;
let lastLogTailId = -1;
let lastLogLang = "";
function renderLogs(logs) {
  const tailId = logs.length ? logs[logs.length - 1].id : -1;
  if (logs.length === lastLogCount && tailId === lastLogTailId && state.lang === lastLogLang) return;
  lastLogCount = logs.length;
  lastLogTailId = tailId;
  lastLogLang = state.lang;

  const box = $("#log-list");
  if (!logs.length) {
    box.innerHTML = `<div class="card-caption" style="padding:18px 8px; text-align:center;">${escapeHtml(t("logs_empty"))}</div>`;
    return;
  }
  const tagMap = t("log_tags");
  box.innerHTML = logs
    .map(
      (l) => `
      <div class="log-row ${escapeHtml(l.level)}">
        <span class="log-ts tabular">${escapeHtml(l.ts)}</span>
        <span class="log-tag">${escapeHtml(tagMap[l.tag] || l.tag)}</span>
        <span class="log-msg">${escapeHtml(l.message)}</span>
      </div>`
    )
    .join("");
  box.scrollTop = box.scrollHeight;
}

/* ==========================================================================
   View 2: Card Catalog
   ========================================================================== */

async function loadCards() {
  try {
    state.cardsData = await apiGet("/api/cards");
    renderCatalog();
  } catch (err) {
    $("#catalog-grid").innerHTML = `<div class="card empty-state" style="grid-column:1/-1;"><p class="empty-desc">${escapeHtml(String(err))}</p></div>`;
  }
}

function renderCatalog() {
  if (!state.cardsData) return;
  const { cards, total, with_icons } = state.cardsData;
  const q = state.catSearch.trim().toLowerCase();
  const filtered = cards.filter((c) => {
    if (state.catFilter !== "all" && c.category !== state.catFilter) return false;
    if (!q) return true;
    const hay = `${c.id} ${c.name?.zh || ""} ${c.name?.en || ""} ${c.effect_text?.zh || ""} ${c.effect_text?.en || ""}`.toLowerCase();
    return hay.includes(q);
  });

  $("#catalog-summary").textContent =
    state.lang === "zh"
      ? `显示 ${filtered.length} / ${total} 张 · 立绘 ${with_icons} 张`
      : `Showing ${filtered.length} / ${total} · ${with_icons} artworks`;

  const catLabels = t("cat_labels");
  const grid = $("#catalog-grid");
  if (!filtered.length) {
    grid.innerHTML = `<div class="card empty-state" style="grid-column:1/-1;"><p class="empty-desc">${
      state.lang === "zh" ? "没有匹配的卡牌，换个关键词试试。" : "No matching cards found."
    }</p></div>`;
    return;
  }

  grid.innerHTML = filtered
    .map((c) => {
      const primaryName = state.lang === "zh" ? c.name?.zh || c.name?.en : c.name?.en || c.name?.zh;
      const secondaryName = state.lang === "zh" ? c.name?.en || c.id : c.name?.zh || c.id;
      const eff = state.lang === "zh" ? c.effect_text?.zh || c.effect_text?.en : c.effect_text?.en || c.effect_text?.zh;
      const thumb = c.has_icon
        ? `<img src="${c.icon_url}" alt="${escapeHtml(primaryName)}" loading="lazy" />`
        : `<div class="thumb-placeholder">
             <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="4" y="3" width="16" height="18" rx="3"/><path d="M12 8l3 4-3 4-3-4 3-4z"/></svg>
             <span>${escapeHtml(catLabels[c.category] || c.category)}</span>
           </div>`;
      const priceBadge = c.base_price != null ? `<span class="card-price-pill tabular">${c.base_price}</span>` : "";
      return `
        <article class="catalog-card" data-card-id="${escapeHtml(c.id)}" tabindex="0">
          <div class="catalog-thumb-wrap">
            ${thumb}
            <span class="card-cat-badge">${escapeHtml(catLabels[c.category] || c.category)}</span>
            ${priceBadge}
          </div>
          <div class="catalog-name-zh">${escapeHtml(primaryName)}</div>
          <div class="catalog-name-en">${escapeHtml(secondaryName)}</div>
          <div class="catalog-effect">${escapeHtml(eff || "—")}</div>
        </article>`;
    })
    .join("");
}

function openCardModal(cardId) {
  const c = state.cardsData?.cards?.find((x) => x.id === cardId);
  if (!c) return;
  const catLabels = t("cat_labels");
  const rarLabels = t("rarity_labels");
  $("#modal-card-title").textContent = state.lang === "zh" ? c.name?.zh || c.name?.en : c.name?.en || c.name?.zh;
  $("#modal-card-sub").textContent = `${state.lang === "zh" ? c.name?.en || "" : c.name?.zh || ""} · ${c.id}`;
  const art = $("#modal-card-art");
  if (c.has_icon) {
    art.src = c.icon_url;
    art.style.display = "block";
  } else {
    art.style.display = "none";
  }
  $("#modal-card-badges").innerHTML = `
    <span class="status-chip info">${escapeHtml(catLabels[c.category] || c.category)}</span>
    <span class="status-chip">${escapeHtml(rarLabels[c.rarity] || c.rarity)}</span>
    ${c.base_price != null ? `<span class="status-chip success tabular">${state.lang === "zh" ? "基础价" : "Base"} ${c.base_price}</span>` : ""}
  `;
  $("#modal-effect-zh").textContent = c.effect_text?.zh || "—";
  $("#modal-effect-en").textContent = c.effect_text?.en || "—";

  const aliases = [...(c.ocr_aliases?.zh || []), ...(c.ocr_aliases?.en || [])].join(", ") || "—";
  const effectsCount = (c.effects || []).length;
  $("#modal-meta-grid").innerHTML = `
    <div><div class="meta-k">${state.lang === "zh" ? "卡牌编号" : "Card ID"}</div><div class="meta-v mono">${escapeHtml(c.id)}</div></div>
    <div><div class="meta-k">${state.lang === "zh" ? "双语核验" : "Verified"}</div><div class="meta-v">${c.confirmed?.zh ? "中文 ✓" : "中文 —"} / ${c.confirmed?.en ? "英文 ✓" : "英文 —"}</div></div>
    <div><div class="meta-k">${state.lang === "zh" ? "识别容错别名" : "OCR Aliases"}</div><div class="meta-v">${escapeHtml(aliases)}</div></div>
    <div><div class="meta-k">${state.lang === "zh" ? "结构化效果原语" : "Structured Primitives"}</div><div class="meta-v tabular">${effectsCount}</div></div>
  `;
  $("#card-modal").classList.add("open");
}

/* ==========================================================================
   View 3: Pending Review Workbench
   ========================================================================== */

async function loadPending() {
  state.pendingData = await apiGet("/api/pending");
  renderPendingView();
}

function captureTime(value) {
  return String(value || "").replace("T", " ").slice(0, 19);
}

function renderPendingView() {
  const items = state.pendingData?.items || [];
  const showWorkbench = items.length > 0 || state.manualAddMode;
  $("#pending-empty").style.display = showWorkbench ? "none" : "block";
  $("#pending-workbench").style.display = showWorkbench ? "grid" : "none";
  if (!showWorkbench) return;

  const listEl = $("#pending-list");
  const last = items.map((item) => captureTime(item.seen_at)).sort().pop();
  $("#pending-summary").textContent = last ? `${t("pending_latest")} · ${last}` : "";
  if (!items.length) {
    listEl.innerHTML = `<div class="card-caption" style="padding:10px;">${
      state.lang === "zh" ? "队列为空，正在手动录入新卡牌。" : "Queue empty · Manual entry mode."
    }</div>`;
  } else {
    if (!state.manualAddMode && (!state.selectedPendingId || !items.some((i) => i.queue_id === state.selectedPendingId))) {
      state.selectedPendingId = items[0].queue_id;
    }
    listEl.innerHTML = items
      .map(
        (it) => `
        <button class="pending-item ${!state.manualAddMode && it.queue_id === state.selectedPendingId ? "active" : ""}" data-qid="${escapeHtml(it.queue_id)}">
          ${it.has_image ? `<img src="${escapeHtml(it.image_url)}" alt="" />` : ""}
          <div style="min-width:0;">
            <div class="catalog-name-zh">${escapeHtml(it.name_guess || t("pending_untitled"))}</div>
            <div class="catalog-name-en tabular">${escapeHtml(t("cat_" + it.category_hint))} · ${escapeHtml(it.price ?? "?")}</div>
          </div>
        </button>`
      )
      .join("");
  }

  if (state.manualAddMode) {
    $("#pending-editor-title").textContent = t("btn_manual_add");
    $("#btn-pending-dismiss").style.display = "none";
    $("#btn-manual-add-card-2").style.display = "none";
    $("#btn-manual-cancel").style.display = "inline-flex";
    $("#pending-preview-wrap").style.display = "none";
    $("#pf-queue-id").value = "";
  } else {
    $("#btn-manual-add-card-2").style.display = "inline-flex";
    $("#btn-manual-cancel").style.display = "none";
    const cur = items.find((i) => i.queue_id === state.selectedPendingId);
    if (!cur) return;
    $("#pending-editor-title").textContent = cur.name_guess || t("pending_untitled");
    $("#btn-pending-dismiss").style.display = "inline-flex";
    $("#pf-queue-id").value = cur.queue_id;
    $("#pf-id").value = "";
    $("#pf-category").value = ["informant", "lager", "seal"].includes(cur.category_hint) ? cur.category_hint : "informant";
    $("#pf-rarity").value = cur.category_hint === "informant" ? "common" : "none";
    $("#pf-price").value = cur.price ?? "";
    $("#pf-name-zh").value = cur.locale === "zh_CN" ? cur.name_guess || "" : "";
    $("#pf-name-en").value = cur.locale === "en_US" ? cur.name_guess || "" : "";
    $("#pf-effect-zh").value = cur.locale === "zh_CN" ? cur.effect_ocr || "" : "";
    $("#pf-effect-en").value = cur.locale === "en_US" ? cur.effect_ocr || "" : "";

    $("#pending-preview-wrap").style.display = "flex";
    const img = $("#pending-preview-img");
    if (cur.has_image) {
      img.src = cur.image_url;
      img.style.display = "block";
    } else {
      img.style.display = "none";
    }
    $("#pending-ocr-text").textContent = cur.effect_ocr || "—";
    const slot = Number.isInteger(cur.slot) && cur.slot >= 0 ? cur.slot + 1 : "?";
    const location = t("pending_location").replace("{round}", cur.round ?? "?").replace("{slot}", slot);
    $("#pending-meta-line").textContent = [captureTime(cur.seen_at), location].filter(Boolean).join(" · ");
  }
}

/* ==========================================================================
   View 4: Strategy Simulator
   ========================================================================== */

function renderSimulation(sim) {
  const running = sim.status === "running";
  $("#btn-sim-run").disabled = running;
  $("#btn-sim-cancel").style.display = running ? "inline-flex" : "none";

  const hasData = sim.games_done > 0 || running;
  $("#sim-empty").style.display = hasData ? "none" : "block";
  $("#sim-results").style.display = hasData ? "block" : "none";
  $("#sim-progress-wrap").style.display = running || sim.games_done > 0 ? "block" : "none";

  const pct = sim.games_total > 0 ? Math.round((sim.games_done / sim.games_total) * 100) : 0;
  $("#sim-progress-fill").style.width = `${pct}%`;

  if (!hasData) return;

  $("#sim-m-winrate").textContent = `${(sim.win_rate * 100).toFixed(1)}%`;
  $("#sim-m-wl").textContent = `${sim.wins} / ${sim.games_done}`;
  $("#sim-m-rounds").textContent = Number(sim.avg_rounds_cleared || 0).toFixed(1);
  $("#sim-m-elapsed").textContent = `${sim.elapsed_s ?? 0}s`;
  $("#sim-m-peak").textContent = Math.round(sim.avg_highest_hand || 0).toLocaleString();
  $("#sim-m-max").textContent = sim.max_highest_hand ? `${t("max_prefix")} ${Number(sim.max_highest_hand).toLocaleString()}` : "";
  $("#sim-m-clues").textContent = Number(sim.avg_final_clues || 0).toFixed(1);
  const oppObj = (state.meta?.opponents || []).find((o) => o.id === sim.opponent_id);
  const oppName = oppObj ? (state.lang === "zh" ? oppObj.name.zh : oppObj.name.en) : sim.opponent_id;
  const stText = t("sim_status_labels")[sim.status] || sim.status;
  $("#sim-status-label").textContent = `${oppName} · ${state.lang === "zh" ? "难度 " : ""}${sim.difficulty} · ${sim.games_done}/${sim.games_total}（${stText}）`;

  const tbody = $("#sim-runs-tbody");
  tbody.innerHTML = (sim.runs || [])
    .map((r) => {
      const badge = r.won
        ? `<span class="status-chip success"><span class="status-dot"></span>${escapeHtml(t("win_badge"))}</span>`
        : `<span class="status-chip danger"><span class="status-dot"></span>${escapeHtml(t("loss_badge"))}</span>`;
      const buildNames = (r.informants || [])
        .slice(0, 4)
        .map((i) => (state.lang === "zh" ? i.name_zh : i.name_en))
        .join(" · ");
      return `
        <tr>
          <td class="tabular" style="color:var(--text-muted);">${r.index}</td>
          <td>${badge}</td>
          <td class="num tabular">${r.rounds_cleared}/${r.total_rounds}</td>
          <td class="num tabular" style="font-weight:600;">${Number(r.highest_hand_score).toLocaleString()}</td>
          <td class="num tabular">${r.final_clues}</td>
          <td style="font-size:12px; color:var(--text-secondary);">${escapeHtml(buildNames || "—")}</td>
        </tr>`;
    })
    .join("");

  const topWrap = $("#sim-top-informants");
  const top = sim.top_informants || [];
  if (!top.length) {
    topWrap.innerHTML = `<div class="card-caption">—</div>`;
  } else {
    topWrap.innerHTML = top
      .map((item) => {
        const name = state.lang === "zh" ? item.name_zh : item.name_en;
        const pctBar = Math.min(100, Math.round(item.rate * 100));
        const img = item.has_icon
          ? `<img src="/api/card-icon/${encodeURIComponent(item.id)}.png" alt="" />`
          : `<div class="rank-bar-fallback" aria-hidden="true"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 4l6 8-6 8-6-8 6-8z"/></svg></div>`;
        return `
          <div class="rank-bar-item">
            ${img}
            <div class="rank-bar-body">
              <div class="rank-bar-head">
                <span style="font-weight:500;">${escapeHtml(name)}</span>
                <span class="tabular" style="color:var(--text-muted);">${pctBar}% (${item.count})</span>
              </div>
              <div class="rank-bar-track"><div class="rank-bar-fill" style="width:${pctBar}%;"></div></div>
            </div>
          </div>`;
      })
      .join("");
  }
}

/* ==========================================================================
   App Meta: First-Run Star Welcome Modal, Auto-Updater & Anomaly Feedback
   ========================================================================== */

function formatBytesMB(bytes) {
  const num = Number(bytes || 0);
  if (!num || num <= 0) return "0 MB";
  return `${(num / (1024 * 1024)).toFixed(1)} MB`;
}

function openGuide() {
  const modal = $("#welcome-modal");
  if (modal.classList.contains("open")) return;
  modal.classList.add("open");
  modal.querySelector(".guide-steps").scrollTop = 0;
  $("#btn-close-guide").focus({ preventScroll: true });
}

function renderAppMeta(appMeta) {
  const ver = appMeta.version || BUILTIN_CHANGELOG[0].version.slice(1);
  const verEl = $("#sidebar-version");
  if (verEl) verEl.textContent = `v${ver}`;
  const modalVerEl = $("#upd-modal-ver");
  if (modalVerEl) {
    modalVerEl.textContent = state.lang === "zh" ? `当前版本 v${ver}` : `Current version v${ver}`;
  }

  const settings = appMeta.settings || {};
  if (settings.welcome_star_shown === false && !state.welcomeDismissedLocally) {
    openGuide();
  }

  // Sync update settings inputs when not actively focused
  const autoCheckEl = $("#upd-auto-check");
  if (autoCheckEl) autoCheckEl.checked = settings.auto_check_updates !== false;
  const mirrorEl = $("#upd-mirror-prefix");
  if (mirrorEl && document.activeElement !== mirrorEl) {
    mirrorEl.value = settings.update_mirror_prefix || "";
  }

  // Sync feedback opt-in toggle
  const fbToggle = $("#cfg-feedback-collect");
  const fbEnabled = Boolean(settings.feedback_collect_enabled);
  if (fbToggle) fbToggle.checked = fbEnabled;
  const fbChip = $("#fb-state-chip");
  const fbText = $("#fb-state-text");
  if (fbChip && fbText) {
    fbChip.className = `status-chip ${fbEnabled ? "success" : ""}`;
    fbText.textContent = fbEnabled ? t("fb_state_on") : t("fb_state_off");
  }

  renderUpdateBanner(appMeta.update || {});
}

const BUILTIN_CHANGELOG = [
  {
    version: "v1.2.1",
    zh: ["支持阿芙小助手新旧仓库地址，仓库改名后仍可在应用内检查、下载和校验更新。"],
    en: ["Updates work with both official repository names, so you can keep downloading verified releases after the rename."],
  },
  {
    version: "v1.2.0",
    zh: [
      "助手更名为「阿芙小助手」，启用透明背景图标。原来的「只读演练」更名为「辅助提示」，咖啡工坊不再显示模式选择。",
      "红藤秘弈可直接点选六位对手的立绘，查看包厢、难度和回合数，选择单关或自动推关。竞秘奖励默认不领取。",
      "修复英文界面卡在选关页、通关后重复挑战同一关的问题。计分期间会复核菜单按钮，减少中途误停。",
      "卡库收录 94 张牌和 89 张卡图。商店结合卡图、价格和附加效果识别商品，改善英文卡名和成长加成识别。",
      "剩两次出牌时会检查两手能否过关，商店会优先考虑下一回合的得分需求。修正累计倍率取整，中途接手时可根据实得分校准牌型等级。",
    ],
    en: [
      "Meet Alf Assistant and its new transparent icon. The suggestion mode is now called Hints Only. Coffee Workshop hides the mode selector.",
      "Pick one of six opponents by portrait in Scarlet Gambit. Preview the lounge, difficulty and round count, then choose a single stage or Auto Progress. Rewards default to Skip.",
      "Fixed stalls on Level Selection and repeated retries of cleared stages in English. The assistant checks for menu buttons during scoring to avoid stopping mid-run.",
      "The catalog includes 94 cards and 89 portraits. Shop recognition checks artwork, prices and modifiers together, with better handling of English names and current bonuses.",
      "The planner checks two-play finishes and prioritizes next-round scoring in the shop. Improved rounding of accumulated multipliers and hand-level recovery when joining a run in progress.",
    ],
  },
  {
    version: "v1.1.0",
    zh: [
      "新增咖啡工坊。在中文游戏中打开选关页，在助手里点选日常营业七关之一或峰值营业，即可自动完成一局。",
      "咖啡工坊默认不领奖。峰值营业每份消耗 2 点空闲行程，开启自动领取只领 1 份，关闭后可在结算页自选份数。",
      "卡库新增亲与爱、白银生长、同盟、互斥集，补全取悦的中文名和效果。卡牌识别审核会核对已收录卡牌，显示完整截图、采集时间和商店位置。",
      "修正公信之冠计分和守财奴的次数识别，改善中英文卡面识别。异常反馈保留采集版本和计分信息，超长报告可复制。",
      "侧栏隐藏卡牌图鉴和策略模拟，保留挂机控制台、卡牌识别审核和异常反馈。",
    ],
    en: [
      "Coffee Workshop supports all seven Daily Service stages and Peak Hours. Open stage selection in the Chinese game client and pick a stage in the assistant to brew for one session.",
      "Auto-claim is off by default. Peak Hours costs 2 Free Time per reward. Auto-claim collects one reward. Leave it off to choose the quantity in-game.",
      "The database now contains 87 cards and a Chinese entry for Ingratiation. Card Review checks for duplicates and shows the full card image, capture time and shop slot.",
      "Improved scoring, play and discard counts, and bilingual card recognition. Feedback reports retain the original version and scoring details. Long reports can be copied.",
      "The sidebar now shows Console, Card Review and Feedback. Card Catalog and Strategy Simulator are hidden.",
    ],
  },
  {
    version: "v1.0.7",
    zh: [
      "游戏画面仅支持 16:9。助手会检查黑边和窗口尺寸，无法确认画面比例时暂停操作，避免点偏。",
      "控制台新增「新手指南」，可查看分辨率设置和开始位置。点击第 2 步的实机截图可放大对照。",
      "修正「孤行之冠」漏算的初始 +5 可信度。商店和持有卡片统一核对初始加成与累计成长，避免漏算或重复计算。",
      "按弹窗边界读取说明，复核模糊的加号和乘号。刷新商店时只复查受刷新影响的成长卡。",
    ],
    en: [
      "The game picture must be 16:9. The assistant checks the window and black bars, then pauses input if it cannot confirm the aspect ratio.",
      "Open Quick start in the console for resolution settings and the correct starting screen. Click the in-game screenshot in step 2 to enlarge it.",
      "Solitary Crown now starts with +5 Integrity. Shop offers and owned cards use the same calculation to separate starting bonuses from accumulated growth.",
      "The reader uses tooltip borders to isolate card text and rechecks unclear plus and multiplication signs. Rerolls only trigger checks for affected cards.",
    ],
  },
  {
    version: "v1.0.6",
    zh: [
      "中文商店和知情者弹窗使用 PP-OCRv5 读字，保留原有文字定位和战斗数字识别。读数不清时会重新核对原图。",
      "新卡按完整说明判断触发条件和加成顺序，区分同花色张数与同族牌型。支持的成长卡会核对当前数值后再估价和计分。",
      "商店价格缺失时单独识别购买按钮。出牌和弃牌后等待游戏确认，再更新手牌和成长状态。",
      "改善混沌牌、宽屏窗口和结算过场识别，减少重复操作和通关误判。内置卡库收录 83 张卡牌。",
    ],
    en: [
      "Chinese shop descriptions and Informant tooltips use PP-OCRv5 with the existing text detector and combat HUD reader. Ambiguous values are checked against the image.",
      "New card rules distinguish same-suit counts from Flush hands and preserve effect order. Supported growth cards use observed values for valuation and scoring.",
      "Missing prices are read from the Buy button. The assistant waits for confirmation after playing or discarding before updating the hand and growth counters.",
      "Improved Chaos card detection, widescreen input alignment and final-round recognition. The built-in database contains 83 cards.",
    ],
  },
  {
    version: "v1.0.5",
    zh: [
      "商店 HUD 改用宽区域自适应白字识别，彻底修复进入商店后线索数切字、漏读知情者/火漆印章与「使用」按钮的问题",
      "新增屏幕真相闭环校准：视觉直检紫色沙漏宿命标记，遇到中途接管或算分偏差时自动点开知情者弹窗重建卡组与实时叠层",
      "升级商店严格分块缓存并在买卖/刷新后强制失效，杜绝刷新后残留旧卡；出牌/弃牌后自动移开鼠标不再遮挡按钮数字",
      "新增「同盟」花色合并通用规则、同步「双射之冠」+8 数值，最后 1 手必死局改为最大化过关胜率弃牌",
      "人物选择页新增 RapidOCR 名片区补强，修复边沁介绍文字误判，补全 03 劳伦 / 05 尔阁 / 06 库拉蒂正式服中文名；全已解锁角色（01~04）实机全通关验证通过",
      "更新面板新增内置与在线更新日志展示，更新前可直观查看全部改动",
    ],
    en: [
      "Adaptive wide-zone white-text shop HUD OCR fixes shifted clue/informant/seal counters and the expanded Wax Seal Use button",
      "Closed-loop Informant sync: visual purple-hourglass Fated badge check plus automatic in-shop tooltip rebuild on drift or mid-run takeover",
      "Strict 4x2 block-diff shop cache with forced invalidation after buy/reroll/sell, plus automatic cursor parking after Play/Discard clicks",
      "Added generic merged-suit rule ('同盟'), updated Bijection Crown to +8, and switched final-play guaranteed-loss discards to maximize win probability",
      "Added RapidOCR opponent nameplate augmentation, fixed Bentham prose misclassification, and added live ZH names (劳伦 / 尔阁 / 库拉蒂); live-verified clearing all unlocked opponents (01–04)",
      "Added formatted Release Notes & built-in changelog viewer inside the Update panel",
    ],
  },
  {
    version: "v1.0.4",
    zh: [
      "修复边沁等对手白色衣物贴近手牌上沿导致卡死不出牌的几何定位问题",
      "自动更新版本号解析支持可选 4 段热修复格式（如 v1.0.4.1）",
    ],
    en: [
      "Fixed hand top-edge geometry shift caused by bright opponent outfits (e.g. Bentham's white coat)",
      "Extended updater SemVer parsing to support optional 4-segment hotfix tags (e.g. v1.0.4.1)",
    ],
  },
  {
    version: "v1.0.3",
    zh: [
      "内置本地 RapidOCR (PP-OCRv4 ONNX) 混合识别引擎，大幅提升局内与商店文字准确率",
      "新增未知商店卡通用双语规则编译器，未收录新卡可直接参与算分与买卡估值",
      "加固难度不变式与保底防降级护栏，避免跨对手或目标分丢读导致保守乱出牌",
    ],
    en: [
      "Bundled local RapidOCR (PP-OCRv4 ONNX) hybrid reader for high-accuracy combat and shop OCR",
      "Added generic bilingual rule compiler so unseen shop cards participate directly in scoring and valuation",
      "Hardened difficulty invariants and PlayPlanner target-verification guardrails",
    ],
  },
];

function renderMarkdownNotesHtml(rawText) {
  const lines = String(rawText || "")
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  if (!lines.length) return "";
  const parts = [];
  let inList = false;
  const closeList = () => {
    if (inList) {
      parts.push("</ul>");
      inList = false;
    }
  };
  for (const line of lines) {
    if (/^#{1,4}\s+/.test(line)) {
      closeList();
      const heading = line.replace(/^#{1,4}\s+/, "").replace(/\*\*/g, "");
      parts.push(`<div class="upd-changelog-heading">${escapeHtml(heading)}</div>`);
    } else if (/^[-*•]\s+/.test(line)) {
      if (!inList) {
        parts.push('<ul class="upd-changelog-list">');
        inList = true;
      }
      const item = line.replace(/^[-*•]\s+/, "").replace(/\*\*/g, "");
      parts.push(`<li>${escapeHtml(item)}</li>`);
    } else {
      closeList();
      parts.push(`<div class="upd-changelog-p">${escapeHtml(line.replace(/\*\*/g, ""))}</div>`);
    }
  }
  closeList();
  return parts.join("");
}

function renderUpdateChangelog(upd) {
  const box = $("#upd-changelog-box");
  const badge = $("#upd-changelog-badge");
  if (!box) return;
  const zh = state.lang === "zh";
  const curVer = state.snapshot?.app?.version ? `v${state.snapshot.app.version}` : BUILTIN_CHANGELOG[0].version;
  const latest = String(upd?.latest_version || "").trim();
  const remoteNotes = String(upd?.release_notes || "").trim();
  const hasRemoteUpdate = Boolean(
    latest &&
      remoteNotes &&
      ["available", "downloading", "verifying", "ready_to_install", "installing"].includes(upd?.state || "")
  );

  if (badge) {
    badge.textContent = hasRemoteUpdate ? `${latest} ${zh ? "新版本" : "New"}` : curVer;
    badge.className = `status-chip tabular ${hasRemoteUpdate ? "success" : "info"}`;
  }

  const blocks = [];
  if (hasRemoteUpdate) {
    blocks.push(
      `<div class="upd-changelog-release">` +
        `<div class="upd-changelog-ver"><span>${escapeHtml(latest)}</span>` +
        `<span class="status-chip success" style="font-size:11px;padding:1px 7px;">${zh ? "最新可更新" : "Latest"}</span></div>` +
        `${renderMarkdownNotesHtml(remoteNotes)}` +
        `</div>`
    );
  }
  for (const entry of BUILTIN_CHANGELOG) {
    if (hasRemoteUpdate && entry.version.toLowerCase() === latest.toLowerCase()) continue;
    const items = zh ? entry.zh : entry.en;
    const isCurrent = entry.version.toLowerCase() === curVer.toLowerCase();
    blocks.push(
      `<div class="upd-changelog-release">` +
        `<div class="upd-changelog-ver"><span>${escapeHtml(entry.version)}</span>` +
        (isCurrent
          ? `<span class="status-chip info" style="font-size:11px;padding:1px 7px;">${zh ? "当前版本" : "Current"}</span>`
          : "") +
        `</div>` +
        `<ul class="upd-changelog-list">${items.map((it) => `<li>${escapeHtml(it)}</li>`).join("")}</ul>` +
        `</div>`
    );
  }
  box.innerHTML = blocks.join("");
}

function renderUpdateBanner(upd) {
  renderUpdateChangelog(upd || {});
  const st = upd.state || "idle";
  const latest = upd.latest_version || "";
  const hasNew = st === "available" || st === "downloading" || st === "verifying" || st === "ready_to_install" || st === "installing";
  const dot = $("#update-nav-dot");
  if (dot) dot.style.display = hasNew ? "inline-block" : "none";

  const banner = $("#update-banner");
  if (!banner) return;

  const showError = st === "error" && state.userInitiatedUpdate;
  const dismissedThisVersion =
    st === "available" && latest && state.updateBannerDismissedFor === latest && !state.userInitiatedUpdate;
  const shouldShow = (hasNew && !dismissedThisVersion) || showError;
  banner.style.display = shouldShow ? "flex" : "none";
  if (!shouldShow) return;

  banner.classList.toggle("is-ready", st === "ready_to_install");
  banner.classList.toggle("is-error", st === "error");

  const verChip = $("#update-ver-chip");
  verChip.textContent = latest || (state.lang === "zh" ? "更新" : "Update");
  verChip.className = `status-chip tabular ${st === "ready_to_install" ? "success" : st === "error" ? "danger" : "info"}`;

  const titleEl = $("#update-banner-title");
  const notesEl = $("#update-banner-notes");
  const progWrap = $("#update-progress-wrap");
  const progFill = $("#update-progress-fill");
  const progLabel = $("#update-progress-label");
  const btnPrimary = $("#btn-update-primary");
  const btnCancel = $("#btn-update-cancel");
  const btnClose = $("#btn-update-banner-close");

  const zh = state.lang === "zh";
  const shortNotes = String(upd.release_notes || "")
    .replace(/[#*`>]/g, "")
    .replace(/\s+/g, " ")
    .trim();

  if (st === "available") {
    titleEl.textContent = zh ? `发现新版本 ${latest}` : `New version ${latest} available`;
    notesEl.textContent = shortNotes || (zh ? "包含最新修复与优化，点击右侧一键校验更新。" : "Includes latest fixes and improvements with SHA-256 verification.");
    progWrap.style.display = "none";
    btnPrimary.style.display = "inline-flex";
    btnPrimary.disabled = false;
    btnPrimary.textContent = t("btn_update_now");
    btnCancel.style.display = "none";
    btnClose.style.display = "inline-flex";
  } else if (st === "downloading") {
    titleEl.textContent = zh ? `正在下载更新 ${latest}…` : `Downloading ${latest}…`;
    notesEl.textContent = upd.mirror_used
      ? (zh ? `正在通过加速镜像下载并准备 SHA-256 校验` : `Downloading via HTTPS mirror (SHA-256 verification enforced)`)
      : (zh ? `下载完成后将自动校验 SHA-256` : `Automatic SHA-256 verification will run after download`);
    progWrap.style.display = "block";
    const pct = Math.max(0, Math.min(100, Number(upd.percent || 0)));
    progFill.style.width = `${pct}%`;
    progLabel.textContent = `${formatBytesMB(upd.bytes_downloaded)} / ${formatBytesMB(upd.total_bytes)} · ${pct}%`;
    btnPrimary.style.display = "none";
    btnCancel.style.display = "inline-flex";
    btnClose.style.display = "none";
  } else if (st === "verifying") {
    titleEl.textContent = zh ? `正在校验 SHA-256 完整性…` : `Verifying SHA-256 checksum…`;
    notesEl.textContent = zh ? "核对官方 SHA256SUMS.txt 与压缩包安全路径" : "Checking official SHA256SUMS.txt & archive safety";
    progWrap.style.display = "block";
    progFill.style.width = "100%";
    progLabel.textContent = "SHA-256…";
    btnPrimary.style.display = "none";
    btnCancel.style.display = "inline-flex";
    btnClose.style.display = "none";
  } else if (st === "ready_to_install") {
    titleEl.textContent = zh ? `${latest} 已通过 SHA-256 校验，可立即安装` : `${latest} verified (SHA-256 OK) — ready to install`;
    notesEl.textContent = zh ? "点击安装后软件将自动关闭、覆盖更新并重新启动。" : "The app will close cleanly, apply files, and relaunch.";
    progWrap.style.display = "none";
    btnPrimary.style.display = "inline-flex";
    btnPrimary.disabled = false;
    btnPrimary.textContent = t("btn_update_install");
    btnCancel.style.display = "none";
    btnClose.style.display = "inline-flex";
  } else if (st === "installing") {
    titleEl.textContent = zh ? "正在应用更新并重启…" : "Applying update and restarting…";
    notesEl.textContent = zh ? "请稍候片刻，窗口即将自动关闭并启动新版本。" : "Please wait while the updater swaps files and relaunches.";
    progWrap.style.display = "none";
    btnPrimary.style.display = "none";
    btnCancel.style.display = "none";
    btnClose.style.display = "none";
  } else if (st === "error") {
    titleEl.textContent = zh ? "更新未完成" : "Update failed";
    notesEl.textContent = [upd.error_message, upd.fallback_hint].filter(Boolean).join(" · ") || "—";
    progWrap.style.display = "none";
    btnPrimary.style.display = latest ? "inline-flex" : "none";
    btnPrimary.disabled = false;
    btnPrimary.textContent = zh ? "重试更新" : "Retry";
    btnCancel.style.display = "none";
    btnClose.style.display = "inline-flex";
  }
}

async function loadFeedback() {
  try {
    state.feedbackData = await apiGet("/api/feedback/list");
    $("#feedback-overflow").hidden = true;
    $("#feedback-full-body").value = "";
    renderFeedbackView();
  } catch (err) {
    showToast(String(err));
  }
}

function renderFeedbackView() {
  const data = state.feedbackData || { enabled: false, count: 0, max_items: 50, items: [] };
  const items = data.items || [];
  const count = items.length;
  const maxItems = data.max_items || 50;

  const countEl = $("#fb-count-label");
  if (countEl) countEl.textContent = `${count} / ${maxItems}`;
  const clearBtn = $("#btn-feedback-clear");
  if (clearBtn) clearBtn.style.display = count > 0 ? "inline-flex" : "none";

  const emptyEl = $("#feedback-empty");
  const gridEl = $("#feedback-grid");
  if (!emptyEl || !gridEl) return;

  if (count === 0) {
    emptyEl.style.display = "block";
    gridEl.style.display = "none";
    gridEl.innerHTML = "";
    return;
  }

  emptyEl.style.display = "none";
  gridEl.style.display = "grid";
  const kindLabels = t("fb_kind_labels") || {};
  const kindClass = {
    unknown_shop_card: "warning",
    edition_price_mismatch: "info",
    shop_price_mismatch: "warning",
    icon_ocr_conflict: "danger",
    score_prediction_drift: "danger",
    ui_stuck_unknown: "warning",
    hand_stalled: "warning",
  };

  gridEl.innerHTML = items
    .map((it) => {
      const kCls = kindClass[it.kind] || "info";
      const kLabel = kindLabels[it.kind] || it.kind;
      const metaBits = [];
      if (it.app_version) metaBits.push(`v${it.app_version}`);
      if (it.round_num != null) metaBits.push(`R${it.round_num}`);
      if (it.slot_index != null) metaBits.push(`S${it.slot_index}`);
      if (it.created_at) metaBits.push(String(it.created_at).slice(11, 19));
      const dimLabel =
        it.image_width && it.image_height
          ? `${it.image_width}×${it.image_height}${it.image_width >= 1000 ? (state.lang === "zh" ? " · UID已抹黑" : " · UID redacted") : (state.lang === "zh" ? " · 局部裁剪" : " · Slot crop")}`
          : state.lang === "zh"
          ? "无图像"
          : "No image";
      const thumb = it.has_image && it.image_url
        ? `<div class="feedback-thumb-wrap"><img src="${escapeHtml(it.image_url)}" alt="${escapeHtml(kLabel)}" loading="lazy" /></div>`
        : "";
      const ocrBlock = it.ocr_text
        ? `<div class="feedback-ocr mono">${escapeHtml(it.ocr_text)}</div>`
        : "";
      return `
        <article class="feedback-card">
          ${thumb}
          <div class="feedback-card-head">
            <span class="status-chip ${kCls}"><span class="status-dot"></span>${escapeHtml(kLabel)}</span>
            <span class="card-caption tabular">${escapeHtml(metaBits.join(" · "))}</span>
          </div>
          <div class="feedback-summary">${escapeHtml(it.summary || it.raw_name || it.id)}</div>
          ${ocrBlock}
          <div class="feedback-card-foot">
            <span class="card-caption tabular">${escapeHtml(dimLabel)}</span>
            <button class="btn btn-ghost btn-sm" data-fb-delete="${escapeHtml(it.id)}">${escapeHtml(t("fb_delete"))}</button>
          </div>
        </article>`;
    })
    .join("");
}

/* ==========================================================================
   Mini Pill Toggle (Native pywebview Window + Browser Fallback)
   ========================================================================== */

async function setMiniMode(enabled) {
  state.miniMode = Boolean(enabled);
  if (window.pywebview?.api?.set_mini_mode) {
    document.body.classList.toggle("mini-mode", state.miniMode);
    try {
      await window.pywebview.api.set_mini_mode(state.miniMode);
    } catch (err) {
      document.body.classList.remove("mini-mode");
      state.miniMode = false;
      showToast(String(err));
    }
  } else {
    // Browser preview fallback: show sleek floating Mini Pill preview dock
    $("#mini-preview-dock").classList.toggle("open", state.miniMode);
  }
}

/* ==========================================================================
   Event Wiring & SSE Live Subscription
   ========================================================================== */

function bindEvents() {
  $$(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  $$("#seg-theme button").forEach((b) => {
    b.addEventListener("click", () => applyTheme(b.dataset.themeVal));
  });

  $$("#seg-lang button").forEach((b) => {
    b.addEventListener("click", () => applyLang(b.dataset.langVal));
  });

  // Safe numeric input helper: ignore empty/NaN while editing, restore on blur, flush before Start
  const numericFields = [
    { sel: "#cfg-mc", key: "mc_samples", min: 20, max: 200, def: 80 },
    { sel: "#cfg-click-delay", key: "click_delay_ms", min: 0, max: 600, def: 120 },
    { sel: "#cfg-claim-limit", key: "claim_rewards_limit", min: 1, max: 99, def: 1 },
  ];
  const commitNumericField = async (spec, restoreIfBlank = false) => {
    const el = $(spec.sel);
    if (!el) return;
    const raw = String(el.value ?? "").trim();
    if (raw === "" || Number.isNaN(Number(raw))) {
      if (restoreIfBlank && state.snapshot?.config) {
        el.value = state.snapshot.config[spec.key] ?? spec.def;
      }
      return;
    }
    const clamped = Math.max(spec.min, Math.min(spec.max, Math.round(Number(raw))));
    await apiPost("/api/runner/config", { [spec.key]: clamped });
  };
  const flushNumericConfigs = async () => {
    const patch = {};
    for (const spec of numericFields) {
      const el = $(spec.sel);
      if (!el) continue;
      const raw = String(el.value ?? "").trim();
      if (raw !== "" && !Number.isNaN(Number(raw))) {
        patch[spec.key] = Math.max(spec.min, Math.min(spec.max, Math.round(Number(raw))));
      }
    }
    if (Object.keys(patch).length > 0) {
      await apiPost("/api/runner/config", patch);
    }
  };

  // Choose an explicit action so a late status change cannot turn Stop into Start.
  let sendingAction = false;
  const doToggle = async () => {
    const snap = state.snapshot;
    if (!snap || sendingAction || snap.runner.status === "stopping") return;
    const stop = ["standby", "running"].includes(snap.runner.status);
    if (!stop && (state.gambitPending || state.coffeePending)) return;
    sendingAction = true;
    try {
      if (!stop && snap.config.activity === "cards") await flushNumericConfigs();
      const result = await apiPost(stop ? "/api/runner/stop" : "/api/runner/start");
      if (!result.ok) showToast(result.message || result.error);
      renderSnapshot(await apiGet("/api/state"));
    } catch (error) {
      showToast(error.message);
    } finally {
      sendingAction = false;
    }
  };
  $("#btn-start-stop").addEventListener("click", doToggle);
  const chooseCoffee = (id) => {
    if (!state.snapshot || state.coffeePending || state.coffeeActive) return;
    if (id !== state.coffeeLevel) $("#coffee-claim").checked = false;
    state.coffeeLevel = id;
    $(".workshop-board").dataset.changed = "true";
    renderSnapshot(state.snapshot);
  };
  $$(".workshop-tabs button").forEach((button) => {
    button.addEventListener("click", () => chooseCoffee(button.dataset.service === "peak" ? "peak" : state.coffeeDaily));
  });
  $("#coffee-levels").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-level]");
    if (button && !button.disabled) chooseCoffee(button.dataset.level);
  });
  $("#coffee-claim").addEventListener("change", () => renderSnapshot(state.snapshot));
  $("#coffee-rounds").addEventListener("change", () => {
    const input = $("#coffee-rounds");
    const value = Math.min(Number(input.max) || 15, Math.max(1, parseInt(input.value, 10) || 1));
    input.value = String(value);
    state.coffeeRounds = value;
    if (value > 1) $("#coffee-claim").checked = true;
    renderSnapshot(state.snapshot);
  });
  const levelList = $("#coffee-levels");
  if (window.ResizeObserver) {
    new ResizeObserver(() => {
      const chosen = levelList.querySelector('[aria-pressed="true"]');
      if (chosen && levelList.scrollWidth > levelList.clientWidth) {
        levelList.scrollLeft += chosen.getBoundingClientRect().left - levelList.getBoundingClientRect().left - 4;
      }
    }).observe(levelList);
  }
  $("#btn-coffee-once").addEventListener("click", async () => {
    const snap = state.snapshot;
    if (!snap || state.coffeePending || snap.config.activity !== "coffee") return;
    const active = ["standby", "running"].includes(snap.runner.status);
    const claim = $("#coffee-claim");
    const roundsInput = $("#coffee-rounds");
    const rounds = Math.min(Number(roundsInput.max) || 15, Math.max(1, parseInt(roundsInput.value, 10) || 1));
    const payload = {
      coffee_level: state.coffeeLevel,
      coffee_claim: rounds > 1 ? true : claim.checked && !claim.disabled,
      coffee_rounds: rounds,
    };
    state.coffeePending = true;
    delete $(".workshop-board").dataset.changed;
    renderSnapshot(snap);
    try {
      const res = active ? await apiPost("/api/runner/stop") : await apiPost("/api/runner/start", payload);
      if (!res.ok) showToast(res.message || res.error);
      renderSnapshot(await apiGet("/api/state"));
    } catch (error) {
      showToast(error.message);
    } finally {
      state.coffeePending = false;
      claim.checked = false;
      renderSnapshot(state.snapshot);
    }
  });
  $("#mini-btn-toggle").addEventListener("click", doToggle);
  $("#mini-p-toggle").addEventListener("click", doToggle);

  $$("#seg-activity button").forEach((b) => {
    b.addEventListener("click", () => apiPost("/api/runner/config", { activity: b.dataset.activity }));
  });

  bindGambit();

  // Config auto-save
  $("#cfg-locale").addEventListener("change", (e) => apiPost("/api/runner/config", { locale: e.target.value }));
  for (const spec of numericFields) {
    let timer = null;
    $(spec.sel).addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(() => commitNumericField(spec, false), 250);
    });
    $(spec.sel).addEventListener("change", () => {
      clearTimeout(timer);
      commitNumericField(spec, true);
    });
    $(spec.sel).addEventListener("blur", () => {
      clearTimeout(timer);
      commitNumericField(spec, true);
    });
  }
  $("#cfg-auto-focus-game").addEventListener("change", (e) => apiPost("/api/runner/config", { auto_focus_game: e.target.checked }));
  $("#cfg-verify-selection").addEventListener("change", (e) => apiPost("/api/runner/config", { verify_card_selection: e.target.checked }));
  $("#cfg-auto-shop").addEventListener("change", (e) => apiPost("/api/runner/config", { auto_shop: e.target.checked }));
  $("#cfg-auto-continue").addEventListener("change", (e) => apiPost("/api/runner/config", { auto_continue: e.target.checked }));
  $("#cfg-enter-finale").addEventListener("change", (e) => apiPost("/api/runner/config", { enter_finale: e.target.checked }));
  $("#cfg-save-unknown").addEventListener("change", (e) => apiPost("/api/runner/config", { save_unknown_cards: e.target.checked }));

  $("#btn-clear-logs").addEventListener("click", () => apiPost("/api/logs/clear"));

  $("#btn-refresh-env").addEventListener("click", async () => {
    await apiPost("/api/system/refresh-env");
    showToast(state.lang === "zh" ? "已刷新游戏窗口状态" : "Window status refreshed");
  });

  const doElevate = async () => {
    const res = await apiPost("/api/system/relaunch-admin");
    showToast(res.message || (res.ok ? "正在启动管理员窗口…" : "提权已取消"));
  };
  $("#btn-elevate").addEventListener("click", doElevate);
  $("#btn-banner-elevate").addEventListener("click", doElevate);

  $("#btn-mini-mode").addEventListener("click", () => setMiniMode(!state.miniMode));
  $("#mini-btn-expand").addEventListener("click", () => setMiniMode(false));
  $("#mini-p-close").addEventListener("click", () => setMiniMode(false));

  // Catalog filters & modal
  $$("#seg-cat-filter button").forEach((b) => {
    b.addEventListener("click", () => {
      state.catFilter = b.dataset.cat;
      $$("#seg-cat-filter button").forEach((x) => x.classList.toggle("active", x === b));
      renderCatalog();
    });
  });
  $("#catalog-search").addEventListener("input", (e) => {
    state.catSearch = e.target.value;
    renderCatalog();
  });
  $("#catalog-grid").addEventListener("click", (e) => {
    const card = e.target.closest(".catalog-card");
    if (card) openCardModal(card.dataset.cardId);
  });
  $("#catalog-grid").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      const card = e.target.closest(".catalog-card");
      if (card) {
        e.preventDefault();
        openCardModal(card.dataset.cardId);
      }
    }
  });
  $("#btn-close-modal").addEventListener("click", () => $("#card-modal").classList.remove("open"));
  $("#card-modal").addEventListener("click", (e) => {
    if (e.target.id === "card-modal") $("#card-modal").classList.remove("open");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if ($("#guide-image-dialog").open) return;
      $("#card-modal").classList.remove("open");
      $("#update-settings-modal")?.classList.remove("open");
      if ($("#welcome-modal")?.classList.contains("open")) {
        dismissWelcomeModal();
      }
    }
  });

  // Guide and GitHub links
  const getRepoUrl = () => state.snapshot?.app?.repo_url || "https://github.com/1606835963aa/SilverCityGambler";
  const getReleasesUrl = () => state.snapshot?.app?.update?.html_url || state.snapshot?.app?.releases_url || `${getRepoUrl()}/releases`;

  const openExternalSafe = async (url) => {
    try {
      const res = await apiPost("/api/open-url", { url });
      if (!res.ok) showToast(res.message || res.error || (state.lang === "zh" ? "无法打开外部链接" : "Failed to open URL"));
      return res;
    } catch (err) {
      showToast(String(err.message || err));
      return { ok: false };
    }
  };

  const dismissWelcomeModal = async () => {
    const firstUse = !state.welcomeDismissedLocally && state.snapshot?.app?.settings?.welcome_star_shown === false;
    state.welcomeDismissedLocally = true;
    $("#welcome-modal")?.classList.remove("open");
    $("#btn-guide").focus({ preventScroll: true });
    if (!firstUse) return;
    try {
      const res = await apiPost("/api/welcome/dismiss");
      if (!res.ok && res.message) showToast(res.message);
    } catch (err) {
      showToast(String(err.message || err));
    }
  };
  $("#btn-welcome-star")?.addEventListener("click", async () => {
    await dismissWelcomeModal();
    await openExternalSafe(getRepoUrl());
  });
  $("#btn-welcome-start")?.addEventListener("click", dismissWelcomeModal);
  $("#btn-guide").addEventListener("click", openGuide);
  const guideImage = $("#guide-image-dialog");
  $("#guide-preview").addEventListener("click", () => guideImage.showModal());
  guideImage.addEventListener("click", () => guideImage.close());
  $("#btn-close-guide").addEventListener("click", dismissWelcomeModal);
  $("#welcome-modal").addEventListener("keydown", (event) => {
    if (event.key !== "Tab") return;
    const first = $("#btn-close-guide"), last = $("#btn-welcome-start");
    if ((event.shiftKey && event.target === first) || (!event.shiftKey && event.target === last)) {
      event.preventDefault();
      (event.shiftKey ? last : first).focus();
    }
  });
  $("#welcome-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "welcome-modal") dismissWelcomeModal();
  });
  $("#btn-topbar-star")?.addEventListener("click", () => openExternalSafe(getRepoUrl()));

  // Auto-Updater Controls & Update Settings Modal
  const triggerManualCheck = async () => {
    const checkBtn = $("#btn-check-update");
    const modalCheckBtn = $("#btn-upd-modal-check");
    if (checkBtn) checkBtn.disabled = true;
    if (modalCheckBtn) modalCheckBtn.disabled = true;
    state.userInitiatedUpdate = true;
    state.updateBannerDismissedFor = "";
    showToast(state.lang === "zh" ? "正在检查最新版本…" : "Checking for updates…");
    try {
      const res = await apiPost("/api/update/check");
      const upd = res.update || {};
      if (upd.status === "up_to_date") {
        showToast(state.lang === "zh" ? `当前已是最新版本 (v${upd.current_version})` : `Already up to date (v${upd.current_version})`);
      } else if (upd.status === "update_available") {
        showToast(state.lang === "zh" ? `发现新版本 ${upd.latest_version}` : `Update available: ${upd.latest_version}`);
      } else if (upd.error_message) {
        showToast(upd.error_message);
      }
    } catch (err) {
      showToast(state.lang === "zh" ? `检查更新失败：${err.message || err}` : `Update check failed: ${err.message || err}`);
    } finally {
      if (checkBtn) checkBtn.disabled = false;
      if (modalCheckBtn) modalCheckBtn.disabled = false;
    }
  };
  $("#btn-check-update")?.addEventListener("click", triggerManualCheck);
  const openUpdateSettingsModal = () => {
    const settings = state.snapshot?.app?.settings || {};
    const autoCheckEl = $("#upd-auto-check");
    const mirrorEl = $("#upd-mirror-prefix");
    if (autoCheckEl) autoCheckEl.checked = settings.auto_check_updates !== false;
    if (mirrorEl) mirrorEl.value = settings.update_mirror_prefix || "";
    renderUpdateChangelog(state.snapshot?.app?.update || {});
    $("#update-settings-modal")?.classList.add("open");
    $("#btn-close-update-modal")?.focus();
  };
  $("#btn-update-settings")?.addEventListener("click", openUpdateSettingsModal);
  $("#btn-update-changelog")?.addEventListener("click", openUpdateSettingsModal);
  $("#btn-close-update-modal")?.addEventListener("click", () => {
    $("#update-settings-modal")?.classList.remove("open");
  });
  $("#update-settings-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "update-settings-modal") $("#update-settings-modal").classList.remove("open");
  });
  $("#btn-upd-modal-save")?.addEventListener("click", async () => {
    const saveBtn = $("#btn-upd-modal-save");
    if (saveBtn) saveBtn.disabled = true;
    try {
      const res = await apiPost("/api/update/settings", {
        auto_check_updates: Boolean($("#upd-auto-check")?.checked),
        update_mirror_prefix: ($("#upd-mirror-prefix")?.value || "").trim(),
      });
      if (!res.ok) {
        showToast(res.message || (state.lang === "zh" ? "镜像前缀必须以 https:// 开头" : "Mirror prefix must start with https://"));
        return;
      }
      showToast(state.lang === "zh" ? "更新设置已保存" : "Update settings saved");
      $("#update-settings-modal")?.classList.remove("open");
    } catch (err) {
      showToast(String(err.message || err));
    } finally {
      if (saveBtn) saveBtn.disabled = false;
    }
  });
  $("#btn-upd-modal-check")?.addEventListener("click", async () => {
    $("#update-settings-modal")?.classList.remove("open");
    await triggerManualCheck();
  });
  $("#btn-upd-modal-releases")?.addEventListener("click", () => openExternalSafe(getReleasesUrl()));
  $("#btn-update-primary")?.addEventListener("click", async () => {
    const btn = $("#btn-update-primary");
    if (btn?.disabled) return;
    if (btn) btn.disabled = true;
    state.userInitiatedUpdate = true;
    const st = state.snapshot?.app?.update?.state || "";
    try {
      if (st === "ready_to_install") {
        const res = await apiPost("/api/update/install");
        if (res.message) showToast(res.message);
        if (!res.ok && btn) btn.disabled = false;
        return;
      }
      const res = await apiPost("/api/update/download");
      if (!res.ok) {
        if (res.message) showToast(res.message);
        if (btn) btn.disabled = false;
      }
    } catch (err) {
      showToast(String(err.message || err));
      if (btn) btn.disabled = false;
    }
  });
  $("#btn-update-cancel")?.addEventListener("click", async () => {
    try {
      await apiPost("/api/update/cancel");
      showToast(state.lang === "zh" ? "已取消下载" : "Download cancelled");
    } catch (err) {
      showToast(String(err.message || err));
    }
  });
  $("#btn-update-manual")?.addEventListener("click", () => openExternalSafe(getReleasesUrl()));
  $("#btn-update-banner-close")?.addEventListener("click", () => {
    const latest = state.snapshot?.app?.update?.latest_version || "";
    state.updateBannerDismissedFor = latest;
    state.userInitiatedUpdate = false;
    $("#update-banner").style.display = "none";
  });

  // Anomaly Feedback View
  $("#cfg-feedback-collect")?.addEventListener("change", async (e) => {
    const want = e.target.checked;
    try {
      const res = await apiPost("/api/feedback/toggle", { enabled: want });
      if (!res.ok) {
        e.target.checked = !want;
        showToast(res.message || res.error || (state.lang === "zh" ? "切换失败" : "Toggle failed"));
        return;
      }
      showToast(
        want
          ? state.lang === "zh"
            ? "已开启异常收集（自动去 UID，仅本地保存）"
            : "Redacted local anomaly collection enabled"
          : state.lang === "zh"
          ? "已关闭异常收集"
          : "Anomaly collection disabled"
      );
      await loadFeedback();
    } catch (err) {
      e.target.checked = !want;
      showToast(String(err.message || err));
    }
  });
  $("#btn-feedback-open-folder")?.addEventListener("click", async () => {
    try {
      const res = await apiPost("/api/feedback/open-folder");
      showToast(res.ok ? (state.lang === "zh" ? "已打开本地脱敏目录" : "Opened local redacted folder") : (res.path || "Error"));
    } catch (err) {
      showToast(String(err.message || err));
    }
  });
  $("#btn-feedback-clear")?.addEventListener("click", async () => {
    try {
      const res = await apiPost("/api/feedback/clear");
      if (!res.ok) {
        showToast(res.message || res.error || "Clear failed");
        return;
      }
      showToast(state.lang === "zh" ? "已清空所有异常记录" : "Cleared all anomaly items");
      await loadFeedback();
    } catch (err) {
      showToast(String(err.message || err));
    }
  });
  $("#btn-feedback-copy")?.addEventListener("click", async () => {
    const report = $("#feedback-full-body");
    if (!report.value) return;
    try {
      await navigator.clipboard.writeText(report.value);
      showToast(state.lang === "zh" ? "已复制，请替换 GitHub 正文" : "Copied. Replace the GitHub description.");
    } catch {
      report.focus();
      report.select();
      showToast(state.lang === "zh" ? "已选中完整报告，按 Ctrl+C 复制" : "Report selected. Press Ctrl+C to copy.");
    }
  });

  $("#btn-feedback-submit")?.addEventListener("click", async () => {
    try {
      const res = await apiPost("/api/feedback/issue-url", {
        locale: state.lang === "en" ? "en_US" : "zh_CN",
        open: true,
      });
      $("#feedback-overflow").hidden = !res.full_body;
      $("#feedback-full-body").value = res.full_body || "";
      if (res.full_body) {
        $("#feedback-overflow-count").textContent = state.lang === "zh"
          ? `链接未包含 ${res.omitted} 条，请复制全部 ${res.count} 条替换 GitHub 正文。`
          : `The link omits ${res.omitted} records. Copy all ${res.count} to replace the GitHub description.`;
      }
      if (res.ok && res.opened && res.full_body) {
        showToast($("#feedback-overflow-count").textContent);
      } else if (res.ok && res.opened) {
        showToast(
          state.lang === "zh"
            ? "已打开预填 GitHub 反馈页，可将脱敏目录中的 PNG 拖入附图"
            : "Opened pre-filled GitHub Issue; drag PNGs from the redacted folder to attach"
        );
      } else if (res.ok && !res.opened) {
        showToast(
          state.lang === "zh"
            ? "已生成反馈链接但未能自动打开浏览器，请手动访问 GitHub Issues 提交"
            : "Issue URL generated, but browser could not be opened automatically"
        );
      } else {
        showToast(res.message || res.error || (state.lang === "zh" ? "生成反馈链接失败" : "Failed to build issue URL"));
      }
    } catch (err) {
      showToast(String(err.message || err));
    }
  });
  $("#feedback-grid")?.addEventListener("click", async (e) => {
    const delBtn = e.target.closest("[data-fb-delete]");
    if (!delBtn) return;
    const itemId = delBtn.dataset.fbDelete;
    if (!itemId) return;
    try {
      const res = await apiPost("/api/feedback/delete", { item_id: itemId });
      if (!res.ok) {
        showToast(state.lang === "zh" ? "删除失败" : "Delete failed");
        return;
      }
      showToast(state.lang === "zh" ? "已删除该条异常记录" : "Deleted anomaly item");
      await loadFeedback();
    } catch (err) {
      showToast(String(err.message || err));
    }
  });

  // Pending review actions
  const enterManualAdd = () => {
    state.manualAddMode = true;
    $("#pending-form").reset();
    renderPendingView();
  };
  $("#btn-manual-add-card").addEventListener("click", enterManualAdd);
  $("#btn-manual-add-card-2").addEventListener("click", enterManualAdd);
  $("#btn-manual-cancel").addEventListener("click", () => {
    state.manualAddMode = false;
    renderPendingView();
  });

  $("#pending-list").addEventListener("click", (e) => {
    const item = e.target.closest(".pending-item");
    if (!item) return;
    state.manualAddMode = false;
    state.selectedPendingId = item.dataset.qid;
    renderPendingView();
  });

  $("#btn-pending-dismiss").addEventListener("click", async () => {
    const qid = $("#pf-queue-id").value;
    if (!qid) return;
    const res = await apiPost("/api/pending/dismiss", { queue_id: qid });
    if (res.ok) {
      showToast(state.lang === "zh" ? "已忽略该待审核条目" : "Pending item dismissed");
    } else {
      showToast(res.message || (state.lang === "zh" ? "条目状态已变更，请重新查看" : "The item has changed. Check the updated list."));
    }
    await loadPending();
  });

  $("#pending-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const res = await apiPost("/api/pending/ingest", {
      queue_id: $("#pf-queue-id").value,
      id: $("#pf-id").value,
      category: $("#pf-category").value,
      rarity: $("#pf-rarity").value,
      base_price: $("#pf-price").value,
      name_zh: $("#pf-name-zh").value,
      name_en: $("#pf-name-en").value,
      effect_zh: $("#pf-effect-zh").value,
      effect_en: $("#pf-effect-en").value,
    });
    if (!res.ok) {
      showToast(res.message || res.error || "保存失败");
      return;
    }
    state.manualAddMode = false;
    state.cardsData = null; // Force refresh next time catalog is opened
    showToast(state.lang === "zh" ? `已写入卡库：${res.id}` : `Saved to catalog: ${res.id}`);
    await loadPending();
  });

  // Simulator
  $("#sim-opponent").addEventListener("change", () => syncDifficultyOptions("#sim-opponent", "#sim-difficulty"));
  $("#btn-sim-run").addEventListener("click", async () => {
    const res = await apiPost("/api/sim/start", {
      opponent_id: $("#sim-opponent").value,
      difficulty: $("#sim-difficulty").value,
      games: Number($("#sim-games").value) || 12,
      seed: Number($("#sim-seed").value) || 1000,
    });
    if (!res.ok && res.error) showToast(res.error);
  });
  $("#btn-sim-cancel").addEventListener("click", () => apiPost("/api/sim/cancel"));
}

function connectEventStream() {
  const es = new EventSource("/api/events");
  es.addEventListener("state", (ev) => {
    try {
      const snap = JSON.parse(ev.data);
      renderSnapshot(snap);
    } catch {
      // Ignore malformed chunk
    }
  });
  es.onerror = () => {
    es.close();
    setTimeout(connectEventStream, 1500);
  };
}

async function bootstrap() {
  window.addEventListener("pywebviewready", syncWindowTitle, { once: true });
  applyTheme(state.theme);
  bindEvents();
  applyLang(state.lang);
  try {
    state.meta = await apiGet("/api/meta");
    const snap = await apiGet("/api/state");
    state.snapshot = snap;
    populateMetaSelects();
    renderSnapshot(snap);
    connectEventStream();
  } catch (err) {
    showToast(`Connection error: ${err.message || err}`);
  }
}

bootstrap();
