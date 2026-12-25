"""Whole-clause grammar for printed hand and scoring-card effects.

Every production consumes its own text. A partial match never grants a bonus.
"""
from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

from scarlet_gambit.data_loader import LocalePack, normalize_text
from scarlet_gambit.engine.models import EVEN_RANKS, ODD_RANKS

Effect = dict[str, Any]
Condition = dict[str, Any]

_HANDS = {
    "straight_flush": ("同花顺", "族中秘闻", "straight flush"),
    "four_of_a_kind": ("四条", "四家族", "四彩族", "four of a kind"),
    "full_house": ("葫芦", "三二互证", "full house"),
    "flush": ("同花", "同族", "flush"),
    "straight": ("顺子", "连环", "straight"),
    "three_of_a_kind": ("三条", "三方", "three of a kind"),
    "two_pair": ("两对", "双发", "two pair"),
    "one_pair": ("一对", "成对", "one pair", "pair"),
    "high_card": ("高牌", "散证", "high card"),
}
SUITS = {
    "moon": ("月牙", "金月", "moon", "crescent"),
    "rose": ("蔷薇", "玫瑰", "rose"),
    "snowflake": ("雪花", "霜雪", "snowflake", "frost"),
    "feather": ("羽毛", "长风", "feather"),
}
_RANK = r"(?:10|[2-9AJQK])"
_JOIN = r"(?:、|,|/|或|与|和|\band\b|\bor\b)"
_RANKS = re.compile(rf"{_RANK}(?:\s*{_JOIN}\s*{_RANK})*", re.I)
_NUMBER = r"(?:0|[1-9]\d{0,5})(?:\.\d{1,4})?"
_AMOUNT = re.compile(rf"(?P<sign>[+x])\s*(?P<n>{_NUMBER})\s*(?P<unit>传闻|可信度|chips?|mult|integrity)", re.I)
_LINK = re.compile(r"\s*,?\s*(?:然后|并且|再|并|以及|\band\b|\bthen\b)?\s*", re.I)


def hand_name(token: str, locales: Sequence[LocalePack]) -> str | None:
    """Resolve a complete noun phrase, never a substring of another condition."""
    name = re.sub(r"\s+", "", token).casefold()
    matches = {
        key for table in (_HANDS, *(loc.hand_types for loc in locales))
        for key, words in table.items() if key in _HANDS
        and any(name == normalize_text(word) for word in words)
    }
    return next(iter(matches)) if len(matches) == 1 else None


def suit_name(token: str) -> str | None:
    return next((key for key, words in SUITS.items() if token.strip().casefold() in words), None)


def _predicate(text: str, locales: Sequence[LocalePack]) -> Condition | None:
    """A single predicate applies to the whole played hand."""
    text = text.strip(" ,")
    m = re.fullmatch(
        r"(?:打出的?(?:传闻|手牌|牌)?|手牌)?包含(.+?)(?:类型|牌型)?|"
        r"(?:(?:the )?(?:played )?hand )?contains? (?:a |an )?(.+)", text, re.I,
    )
    if m:
        ht = hand_name(m[1] or m[2], locales)
        if ht:
            return {"contains_hand": ht}
    m = re.fullmatch(
        r"(?:打出的?(?:传闻|手牌|牌)?(?:类型)?(?:为|是)?)(.+?)(?:类型|牌型)|"
        r"(?:the )?(?:played )?hand is (?:a |an )?(.+)", text, re.I,
    )
    if m:
        ht = hand_name(m[1] or m[2], locales)
        return {"hand_type": ht} if ht else None
    m = re.fullmatch(
        r"(?:打出的?(?:传闻|手牌)?中?)?(?:有|拥有|包含)?(?:至少|不少于|>=)?\s*([1-5])\s*张"
        r"(?:(?:相同|同一|同)[花族]色(?:的)?(?:传闻|牌)?|(?:传闻|牌)(?:的)?[花族]色相同)|"
        r"(?:(?:the )?(?:played )?hand )?(?:has |with )?(?:at least )?([1-5]) cards? (?:of |with )?(?:the )?same suit",
        text, re.I,
    )
    if m:
        return {"min_same_suit_cards": int(m[1] or m[2])}
    if re.fullmatch(r"(?:每回合的?|本回合的?)?最后一次出牌|(?:the )?(?:last|final) play", text, re.I):
        return {"is_last_play": True}
    m = re.fullmatch(r"(?:剩余弃牌(?:次数)?(?:大于等于|不少于|至少|>=)|"
                     r"remaining discards?\s*>=)\s*(\d{1,2})\s*次?", text, re.I)
    if m:
        return {"remaining_discards_gte": int(m[1])}
    if re.fullmatch(r"打出的5张传闻均参与计分|all 5 played cards? score", text, re.I):
        return {"all_five_score": True}
    m = re.fullmatch(r"(?:打出的传闻)?(?:恰好|只有)([0-5])张(?:(?:打出的)?传闻)?(未|不)?(?:参与|被)?计分|"
                     r"exactly ([0-5]) played cards? (do not )?score", text, re.I)
    if m:
        return {"unscored_count_eq" if m[2] or m[4] else "scoring_count_eq": int(m[1] or m[3])}
    if re.fullmatch(r"连续打出散证|playing high card consecutively", text, re.I):
        return {"consecutive_hand": "high_card"}
    return None


def hand_condition(prefix: str, locales: Sequence[LocalePack]) -> Condition | None:
    """Return {} only for an explicit flat effect. None means the rule is incomplete."""
    if not prefix:
        return {}
    text = re.sub(r"^(?:若|如果|if\b)\s*", "", prefix, flags=re.I)
    text = re.sub(r"时$", "", text.strip(" ,")).strip()
    # The minimum count and distinctness together quantify the same set of scoring cards.
    distinct = re.fullmatch(
        r"(?:打出的)?(?:可计分的?|参与计分的?)?传闻(?:不少于|至少|>=)\s*([1-5])\s*张(?:且|并且)点数各不相同|"
        r"at least ([1-5]) (?:(?:scoring cards with )?distinct ranks|cards score and all scoring ranks are distinct)",
        text, re.I,
    )
    if distinct:
        return {"distinct_scoring_ranks_min": int(distinct[1] or distinct[2])}
    result: Condition = {}
    for part in re.split(r"\s*,?\s*(?:并且|且|同时满足|\band\b)\s*", text, flags=re.I):
        atom = _predicate(part, locales)
        if not atom or atom.keys() & result.keys():
            return None
        result.update(atom)
    return result or None


def _card_subject(text: str) -> Condition | None:
    text = re.sub(r"^(?:打出的|每有1张|每张|each |played )", "", text.strip(), flags=re.I)
    for word, rank in (("ace", "A"), ("king", "K"), ("queen", "Q"), ("jack", "J")):
        text = re.sub(rf"\b{word}s?\b", rank, text, flags=re.I)
    if re.fullmatch(r"人物传闻|人头牌|face cards?", text, re.I):
        return {"is_face_card": True}
    if re.fullmatch(r"未强化的?(?:传闻|牌)|unenhanced cards?", text, re.I):
        return {"is_unenhanced": True}
    m = re.fullmatch(r"(奇数|偶数|odd |even )(?:传闻|牌|ranks?|cards?)(?:\s*\(([^()]+)\))?", text, re.I)
    if m:
        odd = m[1].strip().casefold() in ("奇数", "odd")
        if m[2]:
            if not _RANKS.fullmatch(m[2]) or set(re.findall(_RANK, m[2].upper())) != (ODD_RANKS if odd else EVEN_RANKS):
                return None
        return {"is_odd_rank" if odd else "is_even_rank": True}
    subject = re.sub(r"(?:[花族]色)?(?:的?(?:传闻|牌)| cards?)?$", "", text, flags=re.I).strip()
    if _RANKS.fullmatch(subject):
        return {"rank_in": [s.strip().upper() for s in re.split(_JOIN, subject, flags=re.I)]}
    suits = [suit_name(s) for s in re.split(_JOIN, subject, flags=re.I)]
    if all(suits):
        return {"suit": suits[0]} if len(suits) == 1 else {"suits": suits}
    return None


def _card_condition(prefix: str) -> Condition | None:
    m = re.fullmatch(r"(?:计分时|when scored)\s*,?\s*(.+)|(.+?)(?:计分时| when scored)|"
                     r"when (.+?) (?:is|are) scored", prefix, re.I)
    if not m:
        return None
    return _card_subject(next(group for group in m.groups() if group))


def _amounts(text: str) -> list[tuple[str, float]] | None:
    """Consume a sequence left to right. A connector must introduce another operation."""
    values: list[tuple[str, float]] = []
    while text:
        m = _AMOUNT.match(text)
        if not m:
            return None
        value = float(m["n"])
        chips = m["unit"].casefold() in ("传闻", "chip", "chips")
        multiply = m["sign"].lower() == "x"
        if value <= 0 or (chips and multiply):
            return None
        op = "add_chips" if chips else "mul_mult" if multiply else "add_mult"
        values.append((op, value))
        text = text[m.end():]
        if text:
            text = text[_LINK.match(text).end():]
            if not text:
                return None
    return values or None


def _quantified(text: str, locales: Sequence[LocalePack]) -> list[Effect] | None:
    """Only operations whose unit and source are explicit can consume a per-item quantity."""
    trigger = "on_hand_played"
    for pattern, op, fields in (
        (r"打出的传闻类型每有1级,?(?:这名知情者)?\s*\+(\d+)传闻|\+(\d+) chips per level of the played hand type",
         "add_chips_per_played_hand_level", {}),
        (r"将当前传闻类型等级总和\s*x\s*(\d+)增加至可信度|adds \(sum of all hand levels x (\d+)\) to integrity|"
         r"adds the level sum of the current cards x\s*(\d+) to integrity",
         "add_mult_per_total_hand_levels", {}),
        (r"adds \(total level upgrades across hand types x (\d+)\) to integrity",
         "add_mult_per_total_hand_upgrades", {}),
        (r"牌组中每有1张混沌印记传闻\s*\+(\d+)传闻|\+(\d+) chips per chaos insignia card in deck",
         "add_chips_per_deck_insignia", {"insignia": "chaos"}),
        (r"计分时,?每有1张不计分的传闻\s*\+(\d+)传闻|\+(\d+) chips for each played card that does not score",
         "add_chips_per_unscored_played", {}),
        (r"每有1名知情者,?这名知情者获得\+(\d+)可信度|(?:this informant gains )?\+(\d+) integrity for each informant you own",
         "add_mult_per_owned_informant", {}),
        (r"牌组中每有1种不同的印记,?\s*x(\d+(?:\.\d+)?)可信度|gains x(\d+(?:\.\d+)?) integrity for each distinct insignia type in your deck",
         "mul_mult_per_deck_insignia_type", {}),
    ):
        if m := re.fullmatch(pattern, text, re.I):
            value = next(group for group in m.groups() if group is not None)
            return [{"trigger": trigger, "op": op, "value": float(value), **fields}]
    # A count of unscored cards is a condition here, not a permanent increase.
    m = re.fullmatch(r"计分时,?若恰好仅有([0-5])张传闻不参与计分,这名知情者获得\s*\+(\d+)可信度|"
                     r"this informant gains \+(\d+) integrity during scoring if exactly \+?([0-5]) cards are not included in scoring",
                     text, re.I)
    if m:
        return [{"trigger": trigger, "op": "add_mult", "condition": {"unscored_count_eq": int(m[1] or m[4])},
                 "value": int(m[2] or m[3])}]
    m = re.fullmatch(r"有([1-9]\d?)%\s*概率提升打出的传闻类型等级|"
                     r"([1-9]\d?)% chance to increase the levels of cards played", text, re.I)
    if m:
        return [{"trigger": trigger, "op": "chance_upgrade_hand", "chance": int(m[1] or m[2]) / 100,
                 "requires_observation": True}]
    m = re.fullmatch(r"本回合内,?每累计打出([1-9])张印记传闻\s*剩余弃牌次数\+([1-9])|"
                     r"every ([1-9]) insignia cards played this round grants \+([1-9]) discards?", text, re.I)
    if m:
        return [{"trigger": trigger, "op": "grant_discard_per_insignia_played",
                 "every": int(m[1] or m[3]), "value": int(m[2] or m[4])}]
    m = re.fullmatch(r"每打出([1-9]\d?)次(.+?)类型传闻,提升1次(.+?)类型等级|"
                     r"every ([1-9]\d?) (.+?) hands played, upgrade (.+?) by 1 level", text, re.I)
    if m:
        match = hand_name(m[2] or m[5], locales)
        upgrade = hand_name(m[3] or m[6], locales)
        if match and match == upgrade:
            return [{"trigger": trigger, "op": "periodic_upgrade_hand", "condition": {"hand_type": match},
                     "hand_type": upgrade, "every": int(m[1] or m[4])}]
    m = re.fullmatch(r"每打出1张未被计分的传闻,这名知情者获得\s*\+([1-9]\d*)可信度(?:\(初始\+(\d+)可信度\))?|"
                     r"(?:starts at \+(\d+) integrity;\s*)?gains \+([1-9]\d*) integrity for each played card that does not score",
                     text, re.I)
    if m:
        effects = [{"trigger": trigger, "op": "scale_stat_per_unscored_played", "stat": "mult", "value": int(m[1] or m[4])}]
        if initial := m[2] or m[3]:
            effects.append({"trigger": trigger, "op": "add_mult", "value": int(initial)})
        return [*effects, {"trigger": trigger, "op": "add_scaled_mult"}]
    return None


def _action_order(text: str) -> str:
    """Convert effect-first sentences into the same subject → action grammar."""
    m = re.fullmatch(r"(.+?) (?:gives?|grant[s]?) (.+?) when scored", text, re.I)
    if m:
        return f"when scored, {m[1]} {m[2]}"
    m = re.fullmatch(r"retrigger all played (.+?) ([1-9]) additional times? during scoring", text, re.I)
    if m:
        return f"when scored, {m[1]} retrigger {m[2]} times"
    m = re.fullmatch(r"(.+?) per unenhanced scoring card", text, re.I)
    if m:
        return f"when scored, unenhanced cards {m[1]}"
    m = re.fullmatch(r"([+x].+?) on the (last|final) play of each round", text, re.I)
    if m:
        return f"{m[2]} play {m[1]}"
    m = re.fullmatch(r"([+x].+?) if (.+)", text, re.I)
    if m:
        return f"if {m[2]}, {m[1]}"
    m = re.fullmatch(r"(?:starts at (\+\d+ (?:chips|integrity));\s*)?gains ([+x].+?) whenever (.+)", text, re.I)
    if m:
        initial = f"(初始{m[1]})" if m[1] else ""
        return f"if {m[3]}, 这名知情者获得{m[2]}{initial}"
    m = re.fullmatch(r"grants (\d+) insider info when (.+)", text, re.I)
    if m:
        return f"{m[2]}获得{m[1]}则秘密线索"
    return text



def event_clause(text: str, locales: Sequence[LocalePack] = ()) -> list[Effect] | None:
    """Map an observed game event to growth or income, never to an immediate hand bonus."""
    m = re.fullmatch(r"回合结束时,?获得([1-9]\d{0,2})则秘密线索|"
                     r"at (?:the )?end of (?:the )?round, (?:gain|grants) ([1-9]\d{0,2}) insider info", text, re.I)
    if m:
        return [{"trigger": "on_round_end", "op": "grant_clues", "value": int(m[1] or m[2])}]
    m = re.fullmatch(
        r"若1次出牌即获得胜利,这名知情者获得\s*x(0\.\d{1,4})可信度;?\s*否则,获得(\d{1,3})则秘密线索|"
        r"this informant gains x(0\.\d{1,4}) integrity if you win within 1 play\. "
        r"otherwise, gain (\d{1,3}) insider info", text, re.I,
    )
    if m:
        effects = _growth("on_round_end", {"plays_used_eq": 1}, "mul_mult", float(m[1] or m[3]))
        effects.insert(1, {"trigger": "on_round_end", "condition": {"plays_used_gt": 1},
                           "op": "grant_clues", "value": int(m[2] or m[4])})
        return effects
    m = re.fullmatch(
        r"若打出(.+?)类型,为计分传闻添加随机印记效果\s*\(不覆盖当前已存在印记\)|"
        r"when playing (.+?), add a random insignia to the scoring card \(does not overwrite existing insignia\)",
        text, re.I,
    )
    if m and (ht := hand_name(m[1] or m[2], locales)):
        return [{"trigger": "on_hand_played", "condition": {"hand_type": ht}, "op": "add_random_insignia_to_scoring"}]
    m = re.fullmatch(
        r"计分时,每打出1张印记传闻,移除该传闻的印记效果,这名知情者获得\s*x(0\.\d{1,4})可信度|"
        r"for every 1 insignia card played, remove the insignia effect from that card during scoring\. "
        r"this informant gains x(0\.\d{1,4}) integrity", text, re.I,
    )
    if m:
        return [{"trigger": "on_hand_played", "op": "devour_played_insignias", "stat": "mul_mult",
                 "value": float(m[1] or m[2])},
                {"trigger": "on_hand_played", "op": "mul_scaled_mult"}]
    m = re.fullmatch(
        r"(?:若在一次弃牌中舍弃|单次弃掉)([1-5])张及以上的?印记传闻(?:时)?,获得(\d{1,3})则秘密线索|"
        r"grants (\d{1,3}) insider info when discarding ([1-5]) or more insignia cards", text, re.I,
    )
    if m:
        return [{"trigger": "on_discard_batch", "condition": {"insignia_count_gte": int(m[1] or m[4])},
                 "op": "grant_clues", "value": int(m[2] or m[3])}]
    m = re.fullmatch(
        r"每有1次剩余弃牌次数,这名知情者获得\s*\+(\d{1,4})传闻|"
        r"(?:this\s*informant\s*gains\s*)?\+\s*(\d{1,4})\s*chips\s*(?:for\s*each|per)\s*remaining\s*discard",
        text, re.I,
    )
    if m:
        return [{"trigger": "on_hand_played", "op": "add_chips_per_remaining_discard", "value": int(m[1] or m[2])}]
    m = re.fullmatch(
        r"(?:回合结束时,本局每使用1瓶拉格获得|本局每饮用过1瓶拉格汽水,回合结束时获得)(\d+)则秘密线索|"
        r"at end of round, grants (\d+) insider info per lager consumed this run", text, re.I,
    )
    if m:
        return [{"trigger": "on_round_end", "op": "grant_clues_per_lager_used", "value": int(m[1] or m[2])}]
    # A change of the current value and the application of that value are separate events.
    growth_text = re.sub(r"^this\s*informant\s*(?=gains)", "", text, flags=re.I)
    for pattern, trigger, condition, stat in (
        (r"每弃掉1张人物传闻,这名知情者获得\s*\+(\d+)传闻|gains \+(\d+) chips for each face card discarded",
         "on_discard", {"is_face_card": True}, "chips"),
        (r"每摧毁(?:1|一)张传闻,该知情[人者]获得\s*\+(\d+)传闻|gains \+(\d+) chips for each card destroyed this run",
         "on_card_destroyed", {}, "chips"),
        (r"每摧毁(?:1|一)张人物传闻,该知情者获得\s*x(0\.\d+)可信度|gains x(0\.\d+) integrity for each face card destroyed",
         "on_card_destroyed", {"is_face_card": True}, "mul_mult"),
        (r"每使用1枚火漆印章,这名知情者获得\s*x(0\.\d+)可信度|gains x(0\.\d+) integrity for each wax seal used this run",
         "on_seal_used", {}, "mul_mult"),
        (r"每向牌组中添加1张传闻,这名知情者获得\s*x(0\.\d+)可信度|gains x(0\.\d+) integrity for each card added to your deck",
         "on_card_added", {}, "mul_mult"),
    ):
        # Word gaps can vanish on a wrapped line. Keep the numeric tokens intact.
        if m := re.fullmatch(pattern.replace(" ", r"\s*"), growth_text, re.I):
            return _growth(trigger, condition, stat, float(m[1] or m[2]))
    m = re.fullmatch(
        r"回合结束时,若剩余弃牌次数大于等于(\d+)次?,这名知情者获得\s*x(0\.\d+)可信度|"
        r"at end of round, if remaining discards >= (\d+), gains x(0\.\d+) integrity", text, re.I,
    )
    if m:
        return _growth("on_round_end", {"remaining_discards_gte": int(m[1] or m[3])}, "mul_mult", float(m[2] or m[4]))
    return None


def _growth(trigger: str, condition: Condition, stat: str, value: float) -> list[Effect]:
    op = "mul_scaled_mult" if stat == "mul_mult" else f"add_scaled_{stat}"
    return [{"trigger": trigger, "op": "scale_stat", "stat": stat, "value": value,
             **({"condition": condition} if condition else {})},
            {"trigger": "on_hand_played", "op": op}]


def scoring_clause(text: str, locales: Sequence[LocalePack]) -> list[Effect] | None:
    """Separate subject and action before matching either; preserve the printed effect order."""
    if measured := _quantified(text, locales):
        return measured
    text = _action_order(text)
    action = re.search(r"[+x]\s*\d|(?:将)?额外触发|retrigger|获得\s*\d+\s*则秘密线索", text, re.I)
    if not action:
        return None
    prefix, tail = text[:action.start()].strip(" ,"), text[action.start():]
    grow = re.search(r"(?:这名|该)知情[者人]获得$|(?<=均参与计分,)获得$", prefix)
    if grow:
        prefix = prefix[:grow.start()].strip(" ,")
    else:
        prefix = re.sub(r"(?:则给予|则获得|则|给予|获得|grants?|gives?|then)$", "", prefix, flags=re.I).strip(" ,")
    card_cond = _card_condition(prefix)
    trigger = "on_card_scored" if card_cond else "on_hand_played"
    cond = card_cond or hand_condition(prefix, locales)
    if cond is None:
        return None
    retrigger = re.fullmatch(r"(?:将)?额外触发\s*([1-9])\s*次|retrigger(?:\s*([1-9])\s*times?)?", tail, re.I)
    if retrigger and card_cond and not grow:
        return [{"trigger": trigger, "op": "retrigger", "condition": cond, "value": int(retrigger[1] or retrigger[2] or 1)}]
    clues = re.fullmatch(r"获得\s*(\d{1,3})\s*则秘密线索", tail)
    if clues and not card_cond and not grow:
        return [{"trigger": trigger, "op": "grant_clues", "condition": cond, "value": int(clues[1])}]
    initial = re.search(r"\(初始(\+\d+\s*(?:传闻|可信度|chips|integrity))\)$", tail, re.I)
    if initial:
        tail = tail[:initial.start()].strip()
    amounts = _amounts(tail)
    if not amounts:
        return None
    if grow:
        if not cond or card_cond or len(amounts) != 1:
            return None
        op, value = amounts[0]
        stat = {"add_chips": "chips", "add_mult": "mult", "mul_mult": "mul_mult"}[op]
        effects = _growth(trigger, cond, stat, value)
        if initial:
            base = _amounts(initial[1])
            if not base or base[0][0] != op:
                return None
            effects.insert(1, {"trigger": trigger, "op": op, "value": base[0][1]})
        return effects
    if initial:
        return None
    return [{"trigger": trigger, "op": op, "value": value, **({"condition": cond} if cond else {})}
            for op, value in amounts]
