"""Generic bilingual rule compiler for unseen/unregistered Scarlet Gambit shop cards.

Compiles clean OCR card effect text (from RapidOCR or WinRT) directly into standard
`CardDef` effect primitives understood natively by `ScoringEngine` and `ShopPlanner`,
eliminating the need to manually ingest every new card before the bot can evaluate,
buy, order, and score it.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Sequence

from scarlet_gambit.data_loader import CardDef, LocalePack, normalize_text

# Strip bottom edition / tag lines on Informants before compiling base card rules,
# since ShopOffer.edition / ShopOffer.fated already models those independently.
_RX_EDITION_LINE = re.compile(
    r"(?:宿命|狡猾|恐惧|愉悦|狂喜|狂热|Fated|Cunning|Fear|Delight|Ecstatic)\s*[:：]\s*"
    r"(?:无法卖出或摧毁|无法卖出|可信度\s*\+\s*10|\+\s*10\s*可信度|传闻\s*\+\s*50|\+\s*50\s*传闻|"
    r"[x×]\s*1\.5\s*可信度|可信度\s*[x×]\s*1\.5|"
    r"知情者(?:数量)?上限\s*\+\s*1|Cannot\s*be\s*sold[^.;\n]*|\+10\s*Mult|\+50\s*Chips|"
    r"[x×]\s*1\.5\s*Mult|\+1\s*Informant\s*Slot)",
    re.IGNORECASE,
)

_RX_MERGED_SUIT_CLAUSE = re.compile(
    r"([^，,；;。\n]*?)(?:视[为作]\s*同[一]?\s*[花族]色|[花族]色\s*视[为作]\s*相同|"
    r"(?:count|treat(?:ed)?|consider(?:ed)?|share)\s+(?:as\s+)?(?:the\s+)?same\s+suit|"
    r"are\s+(?:the\s+)?same\s+suit|same\s+suit)",
    re.IGNORECASE,
)

_RX_CURRENT_MUL = re.compile(
    r"(?:当前可信度|Current\s*Mult)\s*[x×]\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RX_CURRENT_MULT_ADD = re.compile(
    r"(?:当前可信度|Current\s*Mult)\s*\+\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RX_CURRENT_CHIPS_ADD = re.compile(
    r"(?:当前传闻|Current\s*Chips)\s*\+\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_HAND_TYPE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("straight_flush", ("同花顺", "族中秘闻", "straight flush")),
    ("four_of_a_kind", ("四条", "四彩族", "四彩", "four of a kind")),
    ("full_house", ("葫芦", "三二互证", "full house")),
    ("flush", ("同花", "同族", "flush")),
    ("straight", ("顺子", "连环", "straight")),
    ("three_of_a_kind", ("三条", "三方", "three of a kind")),
    ("two_pair", ("两对", "双发", "two pair")),
    ("one_pair", ("一对", "成对", "one pair", "pair")),
    ("high_card", ("高牌", "散证", "high card")),
)

_SUIT_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("moon", ("月牙", "金月", "moon", "crescent")),
    ("rose", ("蔷薇", "玫瑰", "rose")),
    ("snowflake", ("雪花", "霜雪", "snowflake", "frost")),
    ("feather", ("羽毛", "长风", "feather")),
)


def _detect_hand_type(text: str, locales: Sequence[LocalePack] = ()) -> str | None:
    for loc in locales:
        ht = loc.detect_hand_type(text)
        if ht:
            return ht
    low = text.lower()
    for ht, tokens in _HAND_TYPE_PATTERNS:
        if any(tok in low for tok in tokens):
            return ht
    return None


def _extract_merged_suits(text: str) -> tuple[list[list[str]], str]:
    """Extract bilingual suit-merge passive groups (e.g. Moon+Rose, Snowflake+Feather) and return remaining text."""
    groups: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    spans_to_remove: list[tuple[int, int]] = []

    for m in _RX_MERGED_SUIT_CLAUSE.finditer(text):
        seg_low = m.group(1).lower()
        found_pos: list[tuple[int, str]] = []
        for suit_key, tokens in _SUIT_PATTERNS:
            earliest: int | None = None
            for tok in tokens:
                idx = seg_low.find(tok)
                if idx != -1 and (earliest is None or idx < earliest):
                    earliest = idx
            if earliest is not None:
                found_pos.append((earliest, suit_key))
        found_pos.sort(key=lambda item: item[0])
        suits_in_clause = [sk for _, sk in found_pos]
        if len(suits_in_clause) >= 2:
            key = tuple(sorted(suits_in_clause))
            if key not in seen:
                seen.add(key)
                groups.append(suits_in_clause)
            spans_to_remove.append(m.span())

    if not spans_to_remove:
        return [], text

    parts: list[str] = []
    cursor = 0
    for start, end in spans_to_remove:
        if start > cursor:
            parts.append(text[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(text):
        parts.append(text[cursor:])
    remainder = re.sub(r"[\s，,；;。]+", " ", " ".join(parts)).strip()
    return groups, remainder


def _strip_informant_editions(text: str) -> str:
    cleaned = _RX_EDITION_LINE.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _stable_dynamic_id(category: str, raw_name: str, body: str) -> str:
    key = normalize_text(raw_name) or normalize_text(body)[:32]
    digest = hashlib.sha1(f"{category}:{key}".encode("utf-8")).hexdigest()[:8]
    prefix = {"informant": "dyn_inf", "lager": "dyn_lag", "seal": "dyn_seal"}.get(category, "dyn_card")
    return f"{prefix}_{digest}"


def parse_generic_card(
    *,
    raw_name: str,
    effect_body: str,
    category_hint: str = "unknown",
    price: int | None = None,
    rarity: str = "common",
    locales: Sequence[LocalePack] = (),
) -> CardDef | None:
    """Compile an unregistered card's OCR name + effect text into a runnable dynamic `CardDef`.

    Returns `None` if no recognizable mechanical effect can be extracted (preserving unknown-card queueing
    for genuinely unreadable or empty/noise slots).
    """
    body_raw = (effect_body or "").strip()
    if not body_raw:
        return None
    # Normalize multiplication signs and full-width symbols
    norm_body = (
        body_raw.replace("×", "x")
        .replace("X", "x")
        .replace("＋", "+")
        .replace("－", "-")
        .replace("：", ":")
    )

    # 1. Detect category refinement from body semantics
    cat = category_hint if category_hint in ("informant", "lager", "seal") else "unknown"
    is_lager_text = bool(
        re.search(r"(?:提升.+?等级|upgrade.+?level)", norm_body, re.IGNORECASE)
        or "拉格" in raw_name
        or "lager" in raw_name.lower()
    )
    is_seal_text = bool(
        re.search(
            r"(?:为\s*\d+\s*张选定传闻|将最多\s*\d+\s*张选定传闻|摧毁最多\s*\d+\s*张|"
            r"selected\s+cards?|add\s+.+?\s+insignia\s+to\s+\d+|秘密线索数量加倍)",
            norm_body,
            re.IGNORECASE,
        )
    )
    if cat == "unknown":
        if is_lager_text:
            cat = "lager"
        elif is_seal_text:
            cat = "seal"
        else:
            cat = "informant"

    # 2. Lager compilation (instant hand-type upgrade)
    if cat == "lager" or is_lager_text:
        ht = _detect_hand_type(norm_body, locales)
        if ht:
            cid = _stable_dynamic_id("lager", raw_name, norm_body)
            return CardDef(
                id=cid,
                category="lager",
                rarity="none",
                base_price=price or 3,
                name={"zh": raw_name, "en": raw_name},
                ocr_aliases={"zh": [], "en": []},
                effect_text={"zh": body_raw, "en": body_raw},
                upgrade_hand_type=ht,
                effects=[{"trigger": "on_use", "op": "upgrade_hand", "hand_type": ht, "levels": 1}],
                confirmed={"en": False, "zh": False},
                notes="auto_parsed_generic",
            )
        return None

    # 3. Wax Seal compilation (e.g. 取悦: add Delight x1.5 insignia to 1 selected card)
    if cat == "seal" or is_seal_text:
        seal_effs: list[dict[str, Any]] = []
        if re.search(r"(?:愉悦|delight)", norm_body, re.IGNORECASE):
            seal_effs.append({"trigger": "on_use", "op": "apply_insignia", "insignia": "delight", "targets": 1})
        elif re.search(r"(?:献身|sacrifice)", norm_body, re.IGNORECASE):
            seal_effs.append({"trigger": "on_use", "op": "apply_insignia", "insignia": "sacrifice", "targets": 1})
        elif re.search(r"(?:混沌|chaos)", norm_body, re.IGNORECASE):
            seal_effs.append({"trigger": "on_use", "op": "apply_insignia", "insignia": "chaos", "targets": 1})
        elif re.search(r"(?:潜伏|lurk)", norm_body, re.IGNORECASE):
            seal_effs.append({"trigger": "on_use", "op": "apply_insignia", "insignia": "lurk", "targets": 1})
        elif re.search(r"(?:恐惧|fear)", norm_body, re.IGNORECASE):
            seal_effs.append({"trigger": "on_use", "op": "apply_insignia", "insignia": "fear", "targets": 1})
        elif re.search(r"(?:狡猾|cunning)", norm_body, re.IGNORECASE):
            seal_effs.append({"trigger": "on_use", "op": "apply_insignia", "insignia": "cunning", "targets": 1})
        elif re.search(r"(?:转换为|convert)", norm_body, re.IGNORECASE):
            seal_effs.append({"trigger": "on_use", "op": "convert_suit", "targets": 3})
        elif re.search(r"(?:摧毁|destroy)", norm_body, re.IGNORECASE):
            seal_effs.append({"trigger": "on_use", "op": "destroy_cards", "targets": 2})
        if seal_effs:
            cid = _stable_dynamic_id("seal", raw_name, norm_body)
            return CardDef(
                id=cid,
                category="seal",
                rarity="none",
                base_price=price or 3,
                name={"zh": raw_name, "en": raw_name},
                ocr_aliases={"zh": [], "en": []},
                effect_text={"zh": body_raw, "en": body_raw},
                upgrade_hand_type=None,
                effects=seal_effs,
                confirmed={"en": False, "zh": False},
                notes="auto_parsed_generic",
            )
        return None

    # 4. Informant compilation (strip trailing edition tag lines first!)
    core = _strip_informant_editions(norm_body)
    # Remove current-counter readouts after extracting them so they don't misparse as flat multipliers
    m_cur_mul = _RX_CURRENT_MUL.search(core)
    cur_mul_val = float(m_cur_mul.group(1)) if m_cur_mul else 1.0
    m_cur_mult_add = _RX_CURRENT_MULT_ADD.search(core)
    cur_mult_add = float(m_cur_mult_add.group(1)) if m_cur_mult_add else 0.0
    m_cur_chips_add = _RX_CURRENT_CHIPS_ADD.search(core)
    cur_chips_add = float(m_cur_chips_add.group(1)) if m_cur_chips_add else 0.0
    core_clean = _RX_CURRENT_MUL.sub(" ", core)
    core_clean = _RX_CURRENT_MULT_ADD.sub(" ", core_clean)
    core_clean = _RX_CURRENT_CHIPS_ADD.sub(" ", core_clean)
    core_clean = re.sub(r"\s+", " ", core_clean).strip()

    effects: list[dict[str, Any]] = []

    # 4a. Passive rules
    m_hsize = re.search(r"(?:手牌上限|hand\s*size)\s*([+-]\s*\d+)", core_clean, re.IGNORECASE)
    if m_hsize:
        val = int(re.sub(r"\s+", "", m_hsize.group(1)))
        if val != 0:
            effects.append({"trigger": "passive_rule", "op": "modify_rule", "rule": "hand_size_delta", "value": val})

    m_disc_delta = re.search(r"(?:每回合)?(?:弃牌次数|discards?)\s*([+-]\s*\d+)", core_clean, re.IGNORECASE)
    if m_disc_delta and "剩余弃牌" not in core_clean and "remaining" not in core_clean.lower():
        val = int(re.sub(r"\s+", "", m_disc_delta.group(1)))
        if val != 0:
            effects.append({"trigger": "passive_rule", "op": "modify_rule", "rule": "discards_delta", "value": val})

    if re.search(r"(?:同族.{0,6}连环.{0,8}4\s*张|flush.{0,12}straight.{0,12}4\s*cards)", core_clean, re.IGNORECASE):
        effects.append({"trigger": "passive_rule", "op": "modify_rule", "rule": "four_card_flush_straight", "value": True})

    if re.search(r"(?:所有传闻.{0,6}人物传闻|all\s+cards?.{0,12}face\s+cards?)", core_clean, re.IGNORECASE):
        effects.append({"trigger": "passive_rule", "op": "modify_rule", "rule": "all_cards_are_face", "value": True})

    if re.search(r"(?:每张打出的传闻都会被计分|all\s+played\s+cards?\s+score)", core_clean, re.IGNORECASE):
        effects.append({"trigger": "passive_rule", "op": "modify_rule", "rule": "all_played_cards_score", "value": True})

    if re.search(r"(?:连环.{0,8}跳过\s*1\s*个点数|straight.{0,12}gap\s*of\s*1)", core_clean, re.IGNORECASE):
        effects.append({"trigger": "passive_rule", "op": "modify_rule", "rule": "shortcut_straight", "value": True})

    merged_groups, core_clean = _extract_merged_suits(core_clean)
    if merged_groups:
        effects.append(
            {
                "trigger": "passive_rule",
                "op": "modify_rule",
                "rule": "merged_suits",
                "groups": merged_groups,
            }
        )

    # 4b. Round-start deck mutation (e.g. 混沌召唤: 回合开始时，增加1张混沌印记传闻到牌组中)
    if re.search(r"(?:回合开始时.{0,14}混沌印记|start\s+of\s+round.{0,20}chaos)", core_clean, re.IGNORECASE):
        effects.append({"trigger": "on_round_start", "op": "add_chaos_to_deck", "value": 1})

    # 4c. Per-card scored triggers (on_card_scored): odd/even/face/suit/unenhanced
    card_cond: dict[str, Any] = {}
    if re.search(r"(?:奇数传闻|奇数牌|odd\s+(?:rank|card))", core_clean, re.IGNORECASE):
        card_cond["is_odd_rank"] = True
    elif re.search(r"(?:偶数传闻|偶数牌|even\s+(?:rank|card))", core_clean, re.IGNORECASE):
        card_cond["is_even_rank"] = True
    elif re.search(r"(?:人物传闻|人头牌|face\s+cards?)", core_clean, re.IGNORECASE) and not re.search(
        r"(?:所有传闻|弃掉|discard)", core_clean, re.IGNORECASE
    ):
        card_cond["is_face_card"] = True
    elif re.search(r"(?:未强化|unenhanced)", core_clean, re.IGNORECASE):
        card_cond["is_unenhanced"] = True
    else:
        for suit_key, tokens in _SUIT_PATTERNS:
            if any(tok in core_clean.lower() for tok in tokens) and re.search(
                r"(?:计分时|scored|花色)", core_clean, re.IGNORECASE
            ):
                card_cond["suit"] = suit_key
                break

    if card_cond:
        m_retrig = re.search(r"(?:额外触发\s*(\d+)\s*次|retrigger(?:\s*(\d+)\s*times?)?)", core_clean, re.IGNORECASE)
        if m_retrig:
            n_tr = int(m_retrig.group(1) or m_retrig.group(2) or 1)
            effects.append({"trigger": "on_card_scored", "op": "retrigger", "value": n_tr, "condition": dict(card_cond)})
        m_c_chips = re.search(r"\+\s*(\d+(?:\.\d+)?)\s*(?:传闻|chips?)", core_clean, re.IGNORECASE)
        if m_c_chips:
            effects.append(
                {
                    "trigger": "on_card_scored",
                    "op": "add_chips",
                    "value": float(m_c_chips.group(1)),
                    "condition": dict(card_cond),
                }
            )
        m_c_mult = re.search(r"\+\s*(\d+(?:\.\d+)?)\s*(?:可信度|mult)", core_clean, re.IGNORECASE)
        if m_c_mult:
            effects.append(
                {
                    "trigger": "on_card_scored",
                    "op": "add_mult",
                    "value": float(m_c_mult.group(1)),
                    "condition": dict(card_cond),
                }
            )
        m_c_mul = re.search(r"x\s*(\d+(?:\.\d+)?)\s*(?:可信度|mult)", core_clean, re.IGNORECASE)
        if m_c_mul and float(m_c_mul.group(1)) > 1.0:
            effects.append(
                {
                    "trigger": "on_card_scored",
                    "op": "mul_mult",
                    "value": float(m_c_mul.group(1)),
                    "condition": dict(card_cond),
                }
            )

    # 4d. Scaling / deck-based multiplicative informants (e.g. 蛰伏者: 每有2张印记传闻 x0.15可信度; 博爱: 每向牌组中添加1张传闻 x0.2可信度)
    if not card_cond:
        is_per_clause = bool(re.search(r"(?:每有|每向|每增加|每使用|每打出|每弃掉|每摧毁|every|per\s+)", core_clean, re.IGNORECASE))
        m_mul = re.search(r"x\s*(\d+(?:\.\d+)?)\s*(?:可信度|mult)", core_clean, re.IGNORECASE)
        if m_mul:
            mv = float(m_mul.group(1))
            if is_per_clause or mv < 1.0:
                # Scaling xMult informant (starts at current_mul_val, grows by mv per step)
                m_step = re.search(r"每(?:有|累计)?\s*(\d+)\s*张", core_clean)
                step_n = max(1, int(m_step.group(1))) if m_step else 1
                is_deck_insignia = bool(re.search(r"印记传闻|insignia", core_clean, re.IGNORECASE))
                is_deck_add = bool(re.search(r"(?:添加|增加).{0,8}牌组|add.{0,12}deck", core_clean, re.IGNORECASE))
                # Conservative projected per-round growth rate for ShopPlanner valuation
                if is_deck_insignia:
                    proj_rate = (mv / step_n) * 1.4
                elif is_deck_add:
                    proj_rate = mv * 0.65
                else:
                    proj_rate = mv * 0.6
                effects.append(
                    {
                        "trigger": "on_hand_played",
                        "op": "mul_scaled_mult",
                        "initial_mul_mult": max(1.0, cur_mul_val),
                        "scaling_step_value": mv,
                        "projected_mul_rate": round(proj_rate, 4),
                    }
                )
            elif mv >= 1.1:
                play_cond = _extract_play_condition(core_clean, locales)
                eff: dict[str, Any] = {"trigger": "on_hand_played", "op": "mul_mult", "value": mv}
                if play_cond:
                    eff["condition"] = play_cond
                effects.append(eff)

        # 4e. Flat / conditional on_hand_played +Chips / +Mult (e.g. 互斥集: 不少于2张且点数各不相同时 +60传闻)
        play_cond = _extract_play_condition(core_clean, locales)
        m_chips = re.search(r"\+\s*(\d+(?:\.\d+)?)\s*(?:传闻|chips?)", core_clean, re.IGNORECASE)
        if m_chips:
            cv = float(m_chips.group(1))
            if is_per_clause and not play_cond:
                effects.append(
                    {
                        "trigger": "on_hand_played",
                        "op": "add_scaled_chips",
                        "initial_chips": cur_chips_add,
                        "projected_chips_rate": round(cv * 0.8, 2),
                    }
                )
            else:
                eff = {"trigger": "on_hand_played", "op": "add_chips", "value": cv}
                if play_cond:
                    eff["condition"] = dict(play_cond)
                effects.append(eff)

        m_mult = re.search(r"\+\s*(\d+(?:\.\d+)?)\s*(?:可信度|mult)", core_clean, re.IGNORECASE)
        if m_mult:
            mv = float(m_mult.group(1))
            if is_per_clause and not play_cond:
                effects.append(
                    {
                        "trigger": "on_hand_played",
                        "op": "add_scaled_mult",
                        "initial_mult": cur_mult_add,
                        "projected_mult_rate": round(mv * 0.8, 2),
                    }
                )
            else:
                eff = {"trigger": "on_hand_played", "op": "add_mult", "value": mv}
                if play_cond:
                    eff["condition"] = dict(play_cond)
                effects.append(eff)

        m_clues = re.search(r"(?:获得\s*(\d+)\s*则?秘密线索|\+\s*(\d+)\s*clues?)", core_clean, re.IGNORECASE)
        if m_clues:
            clv = int(m_clues.group(1) or m_clues.group(2))
            eff = {"trigger": "on_hand_played", "op": "grant_clues", "value": clv}
            if play_cond:
                eff["condition"] = dict(play_cond)
            effects.append(eff)

    if not effects:
        return None

    cid = _stable_dynamic_id("informant", raw_name, norm_body)
    return CardDef(
        id=cid,
        category="informant",
        rarity=rarity if rarity in ("common", "uncommon", "rare", "supreme") else "common",
        base_price=price or 6,
        name={"zh": raw_name, "en": raw_name},
        ocr_aliases={"zh": [], "en": []},
        effect_text={"zh": body_raw, "en": body_raw},
        upgrade_hand_type=None,
        effects=effects,
        confirmed={"en": False, "zh": False},
        notes="auto_parsed_generic",
    )


def _extract_play_condition(text: str, locales: Sequence[LocalePack] = ()) -> dict[str, Any]:
    cond: dict[str, Any] = {}
    if re.search(r"(?:点数各不相同|各不相同|distinct\s+ranks?)", text, re.IGNORECASE):
        m_min = re.search(r"(?:不少于|至少|at\s*least|>=?)\s*(\d+)\s*张?", text, re.IGNORECASE)
        cond["distinct_scoring_ranks_min"] = int(m_min.group(1)) if m_min else 2

    if re.search(r"(?:最后一次出牌|final\s+play|last\s+play)", text, re.IGNORECASE):
        cond["is_last_play"] = True

    m_rem_disc = re.search(r"(?:剩余弃牌(?:次数)?(?:大于等于|不少于|>=)\s*(\d+)|remaining\s+discards?\s*>=\s*(\d+))", text, re.IGNORECASE)
    if m_rem_disc:
        cond["remaining_discards_gte"] = int(m_rem_disc.group(1) or m_rem_disc.group(2))

    if re.search(r"(?:打出的5张传闻均参与计分|all\s+5\s+played\s+cards?\s+score)", text, re.IGNORECASE):
        cond["all_five_score"] = True

    m_sc_eq = re.search(r"(?:只有|恰好)\s*(\d+)\s*张(?:参与)?计分", text)
    if m_sc_eq:
        cond["scoring_count_eq"] = int(m_sc_eq.group(1))

    m_unsc_eq = re.search(r"(?:恰好|只有)\s*(\d+)\s*张.{0,6}不(?:参与)?计分", text)
    if m_unsc_eq:
        cond["unscored_count_eq"] = int(m_unsc_eq.group(1))

    if re.search(r"(?:包含|contains?)", text, re.IGNORECASE):
        ht = _detect_hand_type(text, locales)
        if ht:
            cond["contains_hand"] = ht
    elif re.search(r"(?:打出.{0,4}类型|if\s+played\s+hand\s+is)", text, re.IGNORECASE):
        ht = _detect_hand_type(text, locales)
        if ht:
            cond["hand_type"] = ht

    return cond
