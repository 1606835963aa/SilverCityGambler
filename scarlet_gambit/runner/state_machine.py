"""Bilingual screen state machine, HUD/round/clue parsers, and noise-immune shop snapshots."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Sequence

from scarlet_gambit.data_loader import LocalePack, normalize_text
from scarlet_gambit.engine.models import ShopOffer


_PLAYER_SCORE = re.compile(r"(?:我方|Your\s*Score|Player|^\s*You)\s*[:：]?\s*(\d[\d,\s]*)", re.IGNORECASE)


@dataclass(frozen=True)
class HudSnapshot:
    round_num: int | None = None
    total_rounds: int | None = None
    score_current: int | None = None
    score_target: int | None = None
    plays_left: int | None = None
    discards_left: int | None = None
    informants_owned: int | None = None
    informants_max: int | None = None
    seals_owned: int | None = None
    seals_max: int | None = None
    clues: int | None = None
    hand_count: int | None = None
    hand_max: int | None = None
    deck_left: int | None = None
    deck_total: int | None = None


def _extract_lines(ocr_or_lines: Any) -> list[dict[str, Any]]:
    if isinstance(ocr_or_lines, dict):
        return list(ocr_or_lines.get("lines", []))
    if isinstance(ocr_or_lines, list):
        out: list[dict[str, Any]] = []
        for item in ocr_or_lines:
            if isinstance(item, dict):
                out.append(item)
            else:
                out.append({"text": str(item), "words": []})
        return out
    if isinstance(ocr_or_lines, str):
        return [{"text": ln, "words": []} for ln in ocr_or_lines.splitlines() if ln.strip()]
    return []


def _line_bbox(line: dict[str, Any]) -> tuple[float, float, float, float]:
    words = [w for w in (line.get("words") or []) if "x" in w and "y" in w]
    if words:
        xs = [w["x"] for w in words]
        ys = [w["y"] for w in words]
        x2s = [w["x"] + w.get("w", 0) for w in words]
        y2s = [w["y"] + w.get("h", 0) for w in words]
        return float(min(xs)), float(min(ys)), float(max(x2s)), float(max(y2s))
    return 0.0, 0.0, 0.0, 0.0


def _line_center(line: dict[str, Any]) -> tuple[float, float]:
    x0, y0, x1, y1 = _line_bbox(line)
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def _player_score(line: dict[str, Any]) -> int | None:
    text = (line.get("text") or "").strip()
    m = _PLAYER_SCORE.search(text)
    if m:
        return int(re.sub(r"[\s,]+", "", m.group(1)))
    # Only accept a clipped 'You' or a zero read as O inside the player's score box.
    x, y = _line_center(line)
    if 1480 <= x <= 1685 and 130 <= y <= 180:
        clipped = re.fullmatch(r"You?\s*[:：]?\s*(\d+|O)", text, re.IGNORECASE)
        if clipped:
            return 0 if clipped.group(1).lower() == "o" else int(clipped.group(1))
    return None


def _any_kw(text_norm: str, raw_text: str, keywords: Sequence[str]) -> bool:
    """Keep OCR whitespace tolerance, but distinguish English labels from prose.

    In text_norm a space separates OCR lines, never words within one line.
    """
    for kw in keywords:
        nkw = normalize_text(kw)
        if not nkw or nkw not in text_norm:
            continue
        if nkw in ("start", "begin"):
            # "Round Start" and card descriptions such as "Starts at +50 Chips".
            if re.search(rf"(?:^| ){nkw}(?:game|match|stage|challenge)?(?: |$)", text_norm):
                return True
        elif nkw in ("defeat", "failed"):
            # A result heading is a label. Chamber effects also mention defeating Contenders.
            if nkw in text_norm.split():
                return True
        elif nkw == "opponent":
            if re.search(r"(?:^| )(?:selectopponent|opponent(?:selection|select)?)(?: |$)", text_norm):
                return True
        elif nkw in ("locked", "play", "discard", "ok"):
            # Retain word boundaries for "Stage Locked" vs "Unlocked" and Play vs Plays.
            if re.search(rf"(?<![a-z]){nkw}(?![a-z])", raw_text, re.IGNORECASE):
                return True
        else:
            return True
    return False


def detect_locale_from_ocr(ocr_or_lines: Any, locales: dict[str, LocalePack], current: str | None = None) -> str:
    """Auto-detect whether a screen frame is zh_CN or en_US from OCR text.

    Guards against loading/transition frames that only contain 'UID: ...' and '49ms',
    which previously flipped auto-locale permanently from zh_CN to en_US!
    """
    lines = _extract_lines(ocr_or_lines)
    joined = " ".join((ln.get("text") or "") for ln in lines)
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", joined))
    if cjk_count >= 3 and "zh_CN" in locales:
        return "zh_CN"
    # Strip universal HUD/telemetry tokens (UID, ms, Lv, fps) before counting real English words
    cleaned = re.sub(r"\b(?:uid|ms|fps|lv\d*)\b", " ", joined, flags=re.IGNORECASE)
    en_words = re.findall(r"[A-Za-z]{3,}", cleaned)
    if len(en_words) >= 3 and cjk_count == 0 and "en_US" in locales:
        return "en_US"
    if current and current in locales:
        return current
    return "zh_CN" if "zh_CN" in locales else next(iter(locales.keys()))


def has_clear_heading(normalized_text: str) -> bool:
    """Recognize a clear result on the summary and reward screens."""
    return "success" in normalized_text.split() or any(k in normalized_text for k in (
        "竞秘成功", "窥秘成功", "完美通关", "perfectclear", "victory", "contentionsuccess",
    ))


def classify_screen_state(
    ocr_or_lines: Any,
    locales: Sequence[LocalePack],
    has_hand_cards: bool = False,
    *,
    confirmed_clear: bool = False,
) -> str:
    """Classify the current Scarlet Gambit screen state across zh_CN and en_US clients.

    Priority order fixes legacy misclassification bugs:
      - `finale_choice` (12/12 Tally vs Scarlet Finale) takes strict precedence over `victory`
      - `clear_rewards` & `clear_first_reward` & `clear_summary` take precedence over `victory`
    """
    lines = _extract_lines(ocr_or_lines)
    texts = [ln.get("text") or "" for ln in lines]
    full_norm = " ".join(map(normalize_text, texts))
    raw_text = "\n".join(texts)

    def has_ui(key: str) -> bool:
        for loc in locales:
            if _any_kw(full_norm, raw_text, loc.ui.get(key, [])):
                return True
        return False

    def has_combat_button(key: str) -> bool:
        """Match actual Play/Discard action buttons (never prose descriptions like Bentham's passive text!)."""
        kws = [kw for loc in locales for kw in loc.ui.get(key, [])]
        if not kws:
            return False
        for ln in lines:
            txt = ln.get("text") or ""
            norm = normalize_text(txt)
            if not _any_kw(norm, txt, kws):
                continue
            words = ln.get("words") or []
            if words:
                cy = sum(float(w.get("y", 0)) + float(w.get("h", 0)) * 0.5 for w in words) / len(words)
                # Real Play/Discard buttons live strictly in the mid-lower table band (y=600..760)
                if not (580.0 <= cy <= 780.0):
                    continue
            # Also reject long prose sentences (e.g. "回合结束时，根据剩余出牌与弃牌次数...")
            if len(norm) > 14 and not re.search(r"[（(]\s*\d+\s*[)）]", txt):
                continue
            return True
        return False

    has_play_btn = has_combat_button("play")
    has_discard_btn = has_combat_button("discard")

    # 0.5 Ironclad anti-refill guard: NEVER confirm a Free Time / stamina refill popup,
    # and NEVER auto-confirm any dual-button Cancel+Confirm dialog!
    if has_ui("stamina_refill"):
        return "stamina_popup"
    if (
        has_ui("cancel")
        and has_ui("confirm")
        and not has_play_btn
        and not has_ui("start_game")
        and not has_ui("shop_headers")
    ):
        return "stamina_popup"

    # 0.75 Pause menu (user pressed ESC / pause icon) -> NEVER click anything!
    if has_ui("pause_markers"):
        return "paused_menu"

    if has_ui("level_select") and (has_ui("regular_rounds_label") or has_ui("start_game")):
        return "level_select"

    # 1. Diff IV+ 12/12 dual-button Finale Choice (MUST precede victory!)
    if has_ui("tally") and has_ui("scarlet_finale"):
        return "finale_choice"

    # Both a completed finale and a defeat can offer Exit, Rechallenge and Claim.
    if has_ui("failure_markers"):
        return "failure"
    if has_ui("rechallenge") and has_ui("exit"):
        won = confirmed_clear or has_clear_heading(full_norm)
        if has_ui("claim_rewards"):
            return "clear_rewards" if won or has_ui("first_clear") else "failure"
        if won:
            return "clear_first_reward"

    # 3. Clear rewards (Free Time Contention page — never auto-spend!)
    if (
        (has_ui("contention_rewards") and (has_ui("claim_rewards") or "跳过" in full_norm or "skip" in full_norm))
        or (has_ui("claim_rewards") and ("跳过" in full_norm or "skip" in full_norm))
    ):
        return "clear_rewards"

    # 4. First-clear reward popup (distinct from level_select which also mentions first_clear)
    if (
        (has_ui("first_clear") or (has_ui("obtained_items") and has_ui("exit")))
        and not has_ui("claim_rewards")
        and not has_ui("level_select")
        and not has_ui("start_game")
        and not has_ui("regular_rounds_label")
    ):
        return "clear_first_reward"

    # 5. End-of-run clear summary
    if has_ui("summary_markers"):
        return "clear_summary"

    # 6. Explicit stage labels precede shop headers (room effects can mention Table Service).
    if has_ui("level_select"):
        return "level_select"

    # OCR can split "Round Start" or "Opponent Score" across two lines. Check
    # corroborating controls before treating an isolated Start/Opponent as navigation.
    if has_ui("next_round") and (has_ui("reroll") or has_ui("purchase")):
        return "shop"
    if (
        re.search(r"\b(?:round\s*start|opponent\s*score)\b", raw_text, re.IGNORECASE)
        and parse_round(lines) is not None
        and not has_hand_cards
        and not has_play_btn
        and not has_ui("victory_clues")
    ):
        return "round_banner"
    if has_ui("start_game"):
        return "level_select"

    # 7. Shop (Table Service) — guard against tutorial popups mentioning '桌边服务' in body text!
    has_shop_action = has_ui("next_round") or has_ui("reroll") or has_ui("purchase")
    has_bottom_confirm = find_button_center(
        lines,
        [kw for loc in locales for kw in loc.ui.get("confirm", [])],
        y_min=850,
    ) is not None
    if has_ui("shop_headers") and not has_bottom_confirm:
        return "shop"

    # 7.5 Tutorial / info modal popup with bottom Confirm ('确定') button (NEVER when Cancel is present!)
    if has_bottom_confirm and not has_ui("cancel") and not has_shop_action and not has_play_btn and not has_ui("start_game"):
        return "modal_confirm"

    # 8. Opponent selection screen (also handle dropped stylized '藤' / missing header when
    # Challenge coexists with '已通关 X/Y' / 'Cleared X/Y', game title, or opponent identity,
    # guarding against in_game / level_select / Rechallenge+Exit post-run dialogs)
    has_game_title = any(
        normalize_text(loc.game_title) and normalize_text(loc.game_title) in full_norm
        for loc in locales
    )
    has_opponent_challenge_context = (
        has_ui("challenge")
        and (
            parse_opponent_clear_progress(lines) is not None
            or has_game_title
            or detect_opponent_from_ocr(lines) is not None
        )
        and not has_ui("rechallenge")
        and not has_ui("exit")
        and not has_play_btn
        and not has_ui("start_game")
    )
    if (has_ui("opponent_markers") or has_opponent_challenge_context) and not has_play_btn and not has_ui("rechallenge"):
        return "opponent_select"

    # 9. In-game active hand screen
    if (has_play_btn and has_discard_btn) or has_hand_cards:
        return "in_game"

    # 10. Round start banner MUST precede victory (round start banner also displays '胜利奖励' preview!)
    if has_ui("round_start") or (
        ("对手得分" in full_norm or "opponentscore" in full_norm)
        and not has_ui("victory_clues")
        and "竞秘成功" not in full_norm
    ):
        return "round_banner"

    # 11. Round victory banner (after ruling out finale_choice, clear_summary & round_start)
    if has_ui("victory_clues") or has_ui("victory_reward") or "竞秘成功" in full_norm or "success" in full_norm:
        return "victory"

    # During scoring both action buttons disappear, but the player's HUD remains.
    if parse_round(lines) is not None and any(_player_score(ln) is not None for ln in lines):
        return "in_game"

    # 12. Other round transition banner
    if has_ui("continue_prompt") or parse_round(lines) is not None:
        return "round_banner"

    return "unknown"


def _compact_cjk(text: str) -> str:
    """Collapse spaces between CJK characters (WinRT OCR quirk) and normalize fullwidth punctuation."""
    s = (text or "").replace("／", "/").replace("：", ":").replace("（", "(").replace("）", ")")
    # Remove whitespace adjacent to CJK characters while preserving English word spacing
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff0-9/：:()（）\[\]])", "", s)
    s = re.sub(r"(?<=[0-9/：:()（）\[\]])\s+(?=[\u4e00-\u9fff])", "", s)
    return s.strip()


def parse_free_time(ocr_or_lines: Any) -> tuple[int, int] | None:
    """Parse top-right Free Time (空闲行程) counter such as '279/300' or '293 / 300 +'."""
    lines = _extract_lines(ocr_or_lines)
    rx = re.compile(r"(?<!\d)0?(\d{1,3})\s*/\s*(300)(?!\d)")
    for ln in lines:
        words = ln.get("words") or []
        if words:
            # Filter out oversized ticket-icon misreads (icon word height ~35-42px vs digit height ~14-22px)
            clean_words = [
                str(w.get("text") or "")
                for w in words
                if float(w.get("h", 0)) <= 28 or "/" in str(w.get("text") or "")
            ]
            raw_txt = " ".join(clean_words) if clean_words else str(ln.get("text") or "")
        else:
            raw_txt = str(ln.get("text") or "")
        txt = _compact_cjk(raw_txt)
        if not txt:
            continue
        x0, y0, x1, y1 = _line_bbox(ln)
        # When bboxes exist, Free Time HUD sits strictly in the top-right bar (y <= 150, x >= 1200)
        if x1 > 0 and (y0 > 150 or x1 < 1200):
            continue
        m = rx.search(txt)
        if m:
            cur, cap = int(m.group(1)), int(m.group(2))
            if 0 <= cur <= 999:
                return (cur, cap)
    return None


def parse_reward_claim_info(ocr_or_lines: Any) -> dict[str, int | None]:
    """Parse chest batch ratio (e.g. '6/6'), Free Time cost (e.g. '消耗：30'), and current Free Time."""
    lines = _extract_lines(ocr_or_lines)
    ft_pair = parse_free_time(lines)
    free_time = ft_pair[0] if ft_pair is not None else None

    selected_chests: int | None = None
    max_chests: int | None = None
    raw_cost: int | None = None

    rx_chests = re.compile(r"^\s*(\d{1,2})\s*/\s*(\d{1,2})\s*$")
    rx_cost = re.compile(r"(?:消耗|Cost)\s*[:：]?\s*\D*0?\s*(\d{1,3})(?!\d)", re.IGNORECASE)

    for ln in lines:
        txt = _compact_cjk(ln.get("text") or "")
        if not txt:
            continue
        x0, y0, x1, y1 = _line_bbox(ln)

        m_cost = rx_cost.search(txt)
        if m_cost:
            val = int(m_cost.group(1))
            if 5 <= val <= 100 and val % 5 == 0:
                raw_cost = val
            continue

        if selected_chests is None:
            m_ch = rx_chests.match(txt)
            if m_ch:
                # When bboxes exist, chest count '6/6' sits centered below the chest icon (y in 480..740)
                if y1 > 0 and not (450 <= y0 <= 760 and 700 <= x0 <= 1220):
                    continue
                sel, mx = int(m_ch.group(1)), int(m_ch.group(2))
                if 1 <= sel <= mx <= 16:
                    selected_chests = sel
                    max_chests = mx

    # Each contention reward chest costs 5 Free Time; prefer selected_chests * 5 to avoid icon OCR digits (e.g. '030' / '830')
    effective_cost: int | None = None
    if selected_chests is not None:
        effective_cost = selected_chests * 5
    elif raw_cost is not None:
        effective_cost = raw_cost

    return {
        "selected_chests": selected_chests,
        "max_chests": max_chests,
        "cost": effective_cost,
        "free_time": free_time,
    }


def parse_opponent_clear_progress(ocr_or_lines: Any) -> tuple[int, int] | None:
    """Parse '已通关 5 / 8' or 'Cleared 5/8' from the opponent_select screen."""
    lines = _extract_lines(ocr_or_lines)
    rx = re.compile(r"(?:已通关|通关|Cleared)\s*[:：]?\s*(\d{1,2})\s*/\s*(\d{1,2})", re.IGNORECASE)
    for ln in lines:
        txt = _compact_cjk(ln.get("text") or "")
        m = rx.search(txt)
        if m:
            c, tot = int(m.group(1)), int(m.group(2))
            if 0 <= c <= tot <= 12 and tot > 0:
                return (c, tot)
    return None


_OPPONENT_ZH_NAME_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("red_rose", ("红蔷薇", "红蔷")),
    ("alf", ("阿芙", "阿尔夫")),
    ("lorin", ("劳伦", "洛林")),
    ("bentham", ("边沁",)),
    ("argos", ("尔阁", "阿戈斯")),
    ("gratia", ("库拉蒂", "格拉蒂娅", "格拉蒂")),
]

_OPPONENT_EN_NAME_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("red_rose", re.compile(r"\bred\s*rose\b", re.IGNORECASE)),
    ("alf", re.compile(r"\balf\b", re.IGNORECASE)),
    ("lorin", re.compile(r"\blorin\b", re.IGNORECASE)),
    ("bentham", re.compile(r"\bbentham\b", re.IGNORECASE)),
    ("argos", re.compile(r"\bargos\b", re.IGNORECASE)),
    ("gratia", re.compile(r"\bgratia\b", re.IGNORECASE)),
]

_OPPONENT_ABILITY_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("red_rose", ("额外获得10则秘密线", "10则秘密线", "extra10insider", "10insiderinfo")),
    ("alf", ("可收买知情者的数量上限", "知情者的数量上限", "知情者数量上限+1", "每回合出牌次数-1", "informantslots+1")),
    ("lorin", ("无人物传闻", "不含人物传闻", "没有人物传闻", "nofacecard", "withoutfacecard")),
    ("bentham", ("无法获得利息", "不获得利息", "无利息奖励", "不获得额外线索", "不再获得额外线索", "剩余出牌与弃牌次数", "nointerest")),
    ("argos", ("手牌上限+2", "手牌数量上限+2", "手牌上限变为10", "数量上限-1", "handsize+2")),
    ("gratia", ("仅包含月牙", "月牙和羽毛", "月牙与羽毛", "26张月亮牌", "26张羽毛牌", "onlymoon", "moonandfeather")),
]

_LOUNGE_TIER_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("I", ("门外人大厅", "外客大厅", "outsidershall", "outsiderhall")),
    ("II", ("公共休息室", "publicparlour", "publicparlor")),
    ("III", ("静默廊道", "静谧长廊", "silentcorridor")),
    ("IV", ("竞秘者沙龙", "竞逐休息室", "contenderlounge")),
    ("V", ("圆桌小厅", "roundtablehall")),
    ("VI", ("丝绒耳室", "velvetchamber")),
    ("VII", ("烛照之台", "烛光高台", "candlelitdais")),
    ("VIII", ("红藤深处", "绯红深渊", "scarletdepths")),
]


def detect_opponent_from_ocr(ocr_or_lines: Any, *, left_only: bool = False) -> str | None:
    """Detect the currently active/highlighted opponent from OCR names or unique ability text.

    When `left_only=True` (on `opponent_select`), ignores right-side card slots (x > 1050)
    except the bottom-right '已通关 X/8' counter (which uniquely identifies Red Rose).
    """
    lines = _extract_lines(ocr_or_lines)
    raw_texts: list[str] = []
    norm_texts: list[str] = []
    for ln in lines:
        txt = ln.get("text") or ""
        if not txt.strip():
            continue
        x0, y0, x1, y1 = _line_bbox(ln)
        cx = (x0 + x1) / 2.0
        if left_only and x1 > 0 and cx > 1050:
            continue
        raw_texts.append(txt)
        norm_texts.append(normalize_text(txt))

    joined_raw = " ".join(raw_texts)
    joined_norm = " ".join(norm_texts)

    # 1. Exact ZH name match
    for opp_id, kws in _OPPONENT_ZH_NAME_PATTERNS:
        if any(normalize_text(kw) in joined_norm for kw in kws):
            return opp_id

    # 2. Word-boundary EN name match
    for opp_id, rx in _OPPONENT_EN_NAME_PATTERNS:
        if rx.search(joined_raw):
            return opp_id

    # 3. Unique opponent ability text match (critical when stylized title font drops in WinRT!)
    ability_text = "".join(norm_texts)
    for opp_id, kws in _OPPONENT_ABILITY_PATTERNS:
        if any(normalize_text(kw) in ability_text for kw in kws):
            return opp_id

    # 4. On opponent_select, '已通关 X/8' uniquely identifies Red Rose (only opponent with 8 difficulties)
    prog = parse_opponent_clear_progress(lines)
    if prog is not None and prog[1] == 8:
        return "red_rose"

    return None


def detect_lounge_tier_from_ocr(ocr_or_lines: Any) -> str | None:
    """Detect the canonical difficulty tier ('I'..'VIII') from lounge name on level_select or round_banner."""
    lines = _extract_lines(ocr_or_lines)
    joined_norm = " ".join(normalize_text(ln.get("text") or "") for ln in lines)
    for tier, kws in _LOUNGE_TIER_KEYWORDS:
        if any(normalize_text(kw) in joined_norm for kw in kws):
            return tier
    return None


def parse_round(ocr_or_lines: Any) -> tuple[int, int] | None:
    """Read a labelled round counter on one line, including the extended Scarlet Finale."""
    lines = _extract_lines(ocr_or_lines)
    rx = re.compile(r"(?:回合|Round)\s*(\d{1,2})\s*/\s*(\d{1,2})(?!\d)", re.IGNORECASE)
    for ln in lines:
        txt = _compact_cjk(ln.get("text") or "")
        if not txt:
            continue
        # Explicitly exclude Next Round button text
        if "下一回合" in txt or "nextround" in normalize_text(txt):
            continue
        m = rx.search(txt)
        if m:
            r, tot = int(m.group(1)), int(m.group(2))
            # Accept extended counts such as 13/22 while keeping deck-sized ratios out.
            if 1 <= r <= tot < 40:
                return (r, tot)
    return None


def parse_clue_balance(
    ocr_or_lines: Any,
    screen_state: str = "shop",
) -> int | None:
    """Read top-left clue balance ONLY on valid screens (shop / in_game) within top-left ROI."""
    if screen_state not in ("shop", "in_game"):
        return None
    lines = _extract_lines(ocr_or_lines)
    candidates: list[tuple[float, int]] = []
    for ln in lines:
        txt = (ln.get("text") or "").strip()
        if not txt or "/" in txt or "ms" in txt.lower() or "x" in txt.lower():
            continue
        # Reject signed spend/gain animation deltas ('-4', '-8', '+3', unicode minus)
        if re.search(r"[+\-−－–]", txt):
            continue
        x0, y0, x1, y1 = _line_bbox(ln)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        # Top-left clue counter sits around x in [280..480], y in [30..95]
        # Exclude speed button "1.0x" (x~205) and top-right HUD (x>1400)
        if x1 > 0 and not (260 <= cx <= 520 and 20 <= cy <= 105):
            continue
        m = re.fullmatch(r"\D*(\d{1,3})\D*", txt)
        if m:
            val = int(m.group(1))
            if 0 <= val <= 999:
                candidates.append((abs(cx - 385.0), val))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def parse_victory_clue_gain(ocr_or_lines: Any) -> int | None:
    """Parse total Insider Info gained on the victory / finale_choice screen (right panel)."""
    lines = _extract_lines(ocr_or_lines)
    # Pattern 1: same line "[秘密线索]获得 10" or "Obtained Insider Info 10"
    rx_same = re.compile(r"(?:秘密线索\]?获得|Obtained\s*Insider\s*Info)\D*(\d{1,2})", re.IGNORECASE)
    header_y: float | None = None
    for ln in lines:
        txt = _compact_cjk(ln.get("text") or "")
        m = rx_same.search(txt)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 40:
                return val
        if any(k in txt for k in ("秘密线索", "Insider Info")):
            _, cy = _line_center(ln)
            if cy > 250:
                header_y = cy

    # Pattern 2: total number on right side aligned horizontally with header_y
    if header_y is not None:
        for ln in lines:
            txt = _compact_cjk(ln.get("text") or "")
            cx, cy = _line_center(ln)
            if cx > 1300 and abs(cy - header_y) <= 45:
                m = re.fullmatch(r"\D*(\d{1,2})\D*", txt)
                if m:
                    val = int(m.group(1))
                    if 1 <= val <= 40:
                        return val

    # Pattern 3: sum individual lines (Victory Reward + Remaining Plays + Bonus Info)
    parts: list[int] = []
    for ln in lines:
        txt = _compact_cjk(ln.get("text") or "")
        if any(k in txt for k in ("胜利奖励", "获胜奖励", "剩余出牌", "额外线索", "Victory Reward", "Remaining Play", "Bonus Info")):
            nums = re.findall(r"(?<!最高)\b(\d{1,2})\b", txt)
            if nums:
                parts.append(int(nums[-1]))
    if len(parts) >= 2:
        total = sum(parts)
        if 1 <= total <= 40:
            return total
    return None


def _positioned_counts(lines: list[dict[str, Any]], state: str) -> dict[str, tuple[int, ...]]:
    """Accept only unambiguous numeric shapes in the corresponding 1080p HUD boxes."""
    readings: dict[str, set[tuple[int, ...]]] = {}
    if state not in ("in_game", "shop", "round_banner"):
        return {}
    for ln in lines:
        x, y = _line_center(ln)
        if not x:
            continue
        text = unicodedata.normalize("NFKC", ln.get("text") or "").strip()
        ratio = re.fullmatch(r"[^\d/]*(\d{1,2})\s*/\s*(\d{1,2})", text)
        if state == "round_banner":
            if ratio and 330 <= x <= 575 and 552 <= y <= 605 and 1 <= int(ratio[1]) <= int(ratio[2]) < 40:
                readings.setdefault("round", set()).add((int(ratio[1]), int(ratio[2])))
            if 1510 <= x <= 1660 and 502 <= y <= 553 and re.fullmatch(r"\d{3,7}|\d{1,3}[ ,.]\d{3}", text):
                target = int(re.sub(r"\D", "", text))
                if target >= 100:
                    readings.setdefault("target", set()).add((target,))
            continue
        if ratio:
            a, b = map(int, ratio.groups())
            if not 0 <= a <= b:
                continue
            if state == "in_game" and 1605 <= x <= 1775 and 70 <= y <= 108 and 1 <= a <= b < 40:
                readings.setdefault("round", set()).add((a, b))
            elif 245 <= x <= 440 and (110 <= y <= 163 if state == "in_game" else 205 <= y <= 260) and 1 <= b <= 12:
                readings.setdefault("informants", set()).add((a, b))
            elif 1490 <= x <= 1740 and (315 <= y <= 382 if state == "in_game" else 388 <= y <= 535) and 1 <= b <= 8:
                readings.setdefault("seals", set()).add((a, b))
        if state != "in_game":
            continue
        if 670 <= y <= 714:
            counter = re.fullmatch(r"[^\d()]*\(\s*(\d{1,2})\s*\)", text)
            if counter and int(counter[1]) <= 15:
                if 590 <= x <= 795:
                    readings.setdefault("discards", set()).add((int(counter[1]),))
                elif 1120 <= x <= 1335:
                    readings.setdefault("plays", set()).add((int(counter[1]),))
        if 140 <= y <= 174:
            score = re.fullmatch(r"[^\d/+\-]*(\d{1,9}|\d{1,3}(?:[ ,.\u202f]\d{3}){1,2})", text)
            if score:
                value = int(re.sub(r"\D", "", score[1]))
                if 1485 <= x <= 1680:
                    readings.setdefault("current", set()).add((value,))
                elif 1718 <= x <= 1912 and value >= 100:
                    readings.setdefault("target", set()).add((value,))
    return {k: next(iter(v)) for k, v in readings.items() if len(v) == 1}


def parse_hud_snapshot(
    ocr_or_lines: Any,
    screen_state: str = "in_game",
) -> HudSnapshot:
    """Parse dynamic HUD counters (round, scores, plays/discards, informant/seal counts, clues)."""
    lines = _extract_lines(ocr_or_lines)
    rnd = parse_round(lines)
    round_num, total_rounds = rnd if rnd else (None, None)

    score_cur: int | None = None
    score_tgt: int | None = None
    plays_left: int | None = None
    discards_left: int | None = None
    inf_owned: int | None = None
    inf_max: int | None = None
    seal_owned: int | None = None
    seal_max: int | None = None
    hand_count: int | None = None
    hand_max: int | None = None
    deck_left: int | None = None
    deck_total: int | None = None

    rx_ratio = re.compile(r"^\s*(\d{1,3})\s*/\s*(\d{1,3})\s*$")

    for ln in lines:
        txt = _compact_cjk(ln.get("text") or "")
        if not txt:
            continue
        x0, y0, x1, y1 = _line_bbox(ln)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

        # Our score & opponent target score (tolerate OCR spaces inside thousands like '5 250')
        player_score = _player_score(ln)
        if player_score is not None:
            score_cur = player_score
        m_opp = re.search(
            r"(?:对手|对方|Target|Opponent)(?:得分|情报价值|\s*Score)?\s*[:：]?\s*(\d[\d,\s]*)",
            txt,
            re.IGNORECASE,
        )
        if m_opp:
            digits = re.sub(r"[\s,]+", "", m_opp.group(1))
            if digits.isdigit():
                val = int(digits)
                # Minimum real Scarlet Gambit round target is 120 (Diff I R1); reject truncated noise like '5'
                if val >= 100:
                    score_tgt = val

        # Play / Discard button counters: "出牌(4)" / "Play (4)" / "弃牌(3)" / "Discard (3)"
        m_play = re.search(r"(?:出牌|Play)\s*[（(]\s*(\d+)\s*[)）]", txt, re.IGNORECASE)
        if m_play:
            plays_left = int(m_play.group(1))
        m_disc = re.search(r"(?:弃牌|Discard)\s*[（(]\s*(\d+)\s*[)）]", txt, re.IGNORECASE)
        if m_disc:
            discards_left = int(m_disc.group(1))

        # Informants k/max: "知情者1/5" / "Informants 2/6"
        m_inf = re.search(r"(?:知情者|Informants?|Confidants?)\s*[:：]?\s*(\d+)\s*/\s*(\d+)", txt, re.IGNORECASE)
        if m_inf:
            inf_owned, inf_max = int(m_inf.group(1)), int(m_inf.group(2))

        # Wax Seals k/max: "火漆印章 0/2" / "Wax Seals 1/2"
        m_seal = re.search(r"(?:火漆印章|Wax\s*Seals?)\s*[:：]?\s*(\d+)\s*/\s*(\d+)", txt, re.IGNORECASE)
        if m_seal:
            seal_owned, seal_max = int(m_seal.group(1)), int(m_seal.group(2))

        # Bottom-center hand counter (X/Y near x=860..1060, y=965..1045) & bottom-right deck counter (D/T near x=1480..1820, y=955..1055)
        m_rat = rx_ratio.match(txt)
        if m_rat:
            a, b = int(m_rat.group(1)), int(m_rat.group(2))
            if x1 > 0:
                if 860 <= cx <= 1060 and 965 <= cy <= 1045 and 0 <= a <= b <= 15 and b >= 1:
                    hand_count, hand_max = a, b
                elif 1480 <= cx <= 1820 and 955 <= cy <= 1055 and 0 <= a <= b <= 120 and b >= 20:
                    deck_left, deck_total = a, b
            elif 0 <= a <= b <= 120 and b >= 30 and b != 300:
                deck_left, deck_total = a, b

    # Cross-line round banner target fallback: '对手得分' and '25000' are physically 160px apart
    if score_tgt is None:
        banner_label_y: float | None = None
        for ln in lines:
            t_comp = _compact_cjk(ln.get("text") or "")
            if not t_comp:
                continue
            bx0, by0, bx1, by1 = _line_bbox(ln)
            if bx1 <= 0:
                continue
            if re.search(r"(?:对手得分|情报价值|Target\s*Score|Opponent\s*Score)", t_comp, re.IGNORECASE):
                banner_label_y = (by0 + by1) / 2.0
                break
        if banner_label_y is not None:
            for ln in lines:
                t_clean = re.sub(r"[\s,]+", "", ln.get("text") or "")
                bx0, by0, bx1, by1 = _line_bbox(ln)
                if bx1 <= 0:
                    continue
                bcx, bcy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
                if abs(bcy - banner_label_y) <= 32 and bcx >= 1400 and t_clean.isdigit():
                    val = int(t_clean)
                    if val >= 100:
                        score_tgt = val
                        break

    counts = _positioned_counts(lines, screen_state)
    if round_num is None and "round" in counts:
        round_num, total_rounds = counts["round"]
    if inf_owned is None and "informants" in counts:
        inf_owned, inf_max = counts["informants"]
    if seal_owned is None and "seals" in counts:
        seal_owned, seal_max = counts["seals"]
    if plays_left is None and "plays" in counts:
        plays_left = counts["plays"][0]
    if discards_left is None and "discards" in counts:
        discards_left = counts["discards"][0]
    if score_cur is None and "current" in counts:
        score_cur = counts["current"][0]
    if score_tgt is None and "target" in counts:
        score_tgt = counts["target"][0]
    clues = parse_clue_balance(lines, screen_state=screen_state)
    return HudSnapshot(
        round_num=round_num,
        total_rounds=total_rounds,
        score_current=score_cur,
        score_target=score_tgt,
        plays_left=plays_left,
        discards_left=discards_left,
        informants_owned=inf_owned,
        informants_max=inf_max,
        seals_owned=seal_owned,
        seals_max=seal_max,
        clues=clues,
        hand_count=hand_count,
        hand_max=hand_max,
        deck_left=deck_left,
        deck_total=deck_total,
    )


def compute_shop_snapshot(
    offers: Sequence[ShopOffer],
    clues: int | None,
    informants_owned: int | None,
) -> str:
    """Noise-immune shop state fingerprint (strictly excludes ping '49ms', UID, and 3D background).

    Fixes legacy false positive where a 1ms network ping change fooled the bot into thinking a
    failed purchase had succeeded.
    """
    payload = {
        "clues": clues,
        "informants_owned": informants_owned,
        "slots": [
            {
                "i": o.slot_index,
                "id": o.card_id,
                "cat": o.category,
                "p": o.price,
                "ed": o.edition,
                "sold": o.sold_out,
                "name": "" if o.card_id else normalize_text(o.raw_name),
                "fated": o.fated,
                "review": o.review_reason,
                "price_conflict": o.price_conflict,
            }
            for o in offers
        ],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def is_stage_locked(ocr_or_lines: Any, locales: Sequence[LocalePack]) -> bool:
    """Explicit lock detection without false positives from stage modifiers containing '锁'."""
    lines = _extract_lines(ocr_or_lines)
    texts = [ln.get("text") or "" for ln in lines]
    full_norm = " ".join(map(normalize_text, texts))
    raw_text = "\n".join(texts)
    for loc in locales:
        if _any_kw(full_norm, raw_text, loc.ui.get("locked_markers", [])):
            return True
    return False


def find_button_center(
    ocr_or_lines: Any,
    keywords: Sequence[str],
    y_min: float = 0.0,
    y_max: float = 1080.0,
    x_min: float = 0.0,
    x_max: float = 1920.0,
) -> tuple[int, int] | None:
    """Locate the center of a clickable UI button matching any keyword within bounds."""
    lines = _extract_lines(ocr_or_lines)
    for ln in lines:
        raw = ln.get("text") or ""
        if not raw or not _any_kw(normalize_text(raw), raw, keywords):
            continue
        x0, y0, x1, y1 = _line_bbox(ln)
        if x1 <= x0 and y1 <= y0:
            continue
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        if x_min <= cx <= x_max and y_min <= cy <= y_max:
            return int(round(cx)), int(round(cy))
    return None


class SessionClueLedger:
    """Tracks clues safely across rounds without ever leaking stale leftover shop balances.

    Fixes legacy bug where missing OCR on entering a fresh shop silently reused the prior
    round's post-spending leftover clues (e.g. 14 instead of real 23).
    """

    def __init__(self, initial_clues: int | None = None):
        self._clues: int | None = initial_clues
        self._is_stale: bool = initial_clues is None
        self._pending_victory_gain: int = 0

    @property
    def current(self) -> int | None:
        return None if self._is_stale else self._clues

    def observe_ocr(self, ocr_clues: int | None) -> int | None:
        """Accept live OCR clue reading as authoritative ground truth."""
        if ocr_clues is not None:
            self._clues = ocr_clues
            self._is_stale = False
            self._pending_victory_gain = 0
        elif self._is_stale and self._clues is not None and self._pending_victory_gain > 0:
            # If victory gain was explicitly observed on the previous screen, synthesize fresh estimate
            self._clues += self._pending_victory_gain
            self._pending_victory_gain = 0
            self._is_stale = False
        return self.current

    def on_victory_gain(self, gained: int | None) -> None:
        if gained is not None and gained > 0:
            self._pending_victory_gain = gained

    def on_spend(self, amount: int) -> None:
        if self._clues is not None and not self._is_stale:
            self._clues = max(0, self._clues - amount)

    def on_gain(self, amount: int) -> None:
        if self._clues is not None and not self._is_stale:
            self._clues += amount

    def on_leave_shop(self) -> None:
        """Mark balance stale when exiting shop so next round cannot silently reuse old leftover."""
        self._is_stale = True
        self._pending_victory_gain = 0
