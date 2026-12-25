"""Compile complete bilingual card descriptions into the engine's native effects."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import re
import unicodedata
from types import MappingProxyType
from typing import Mapping, Sequence

from scarlet_gambit.data_loader import CardDef, LocalePack, load_rules, normalize_text
from scarlet_gambit.engine.growth import GrowthRule
from .rule_grammar import Effect, event_clause, hand_name, scoring_clause, suit_name


@lru_cache(maxsize=1)
def _levels() -> dict:
    return load_rules()["hand_types"]


def normalize_rule(text: str) -> str:
    """Join OCR line breaks without conflating adjacent English words or dropping operators."""
    text = unicodedata.normalize("NFKC", text).replace("×", "x").replace("≥", ">=")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*:\s*", ":", text)
    text = re.sub(r"\s*,\s*(?=[\u4e00-\u9fff])", ",", text)
    text = re.sub(r"(?<=[\u4e00-\u9fff]) (?=[\u4e00-\u9fff0-9])|(?<=\d) (?=[\u4e00-\u9fff0-9])", "", text)
    # Chinese OCR can read a printed plus as 十. Only disambiguate a labelled numeric balance.
    text = re.sub(r"(当前(?:传闻|可信度|秘密线索)):?\s*十\s*(?=\d)", r"\1+", text)
    # English tooltips can lose the space in a counter label. Only a standalone
    # O in a signed balance denotes zero, never a digit inside a number.
    text = re.sub(r"\bCurrent(Chips|Integrity|Mult)(?=:?\s*[+x])", r"Current \1", text, flags=re.I)
    text = re.sub(r"\b(Current (?:Chips|Integrity):?\s*\+\s*)O(?=\s|$)", r"\g<1>0", text, flags=re.I)
    return text.strip(" 。.;")


# Only complete, matching edition lines are annotations. Their bonuses are on the owned instance.
_TAGS = {
    "fated": r"(?:宿命|Fated?):\s*(?:无法卖出(?:或摧毁)?|cannot\s*be\s*sold(?:\s*or\s*destroyed)?)",
    "fear": r"(?:恐惧|Fear):\s*(?:传闻\s*\+\s*50|\+\s*50\s*(?:传闻|chips))",
    "cunning": r"(?:狡猾|Cunning):\s*(?:可信度\s*\+\s*10|\+\s*10\s*(?:可信度|mult|integrity))",
    "delight": r"(?:愉悦|狂喜|Delight):\s*(?:可信度\s*x\s*1\.5|x\s*1\.5\s*(?:可信度|mult|integrity))",
    "ecstatic": r"(?:狂热|Ecstatic|Fervour):\s*(?:知情者(?:数量)?上限\s*\+\s*1|\+\s*1\s*informant\s*(?:slot|limit))",
}
_TAG_ENDS = {key: re.compile(pattern + r"$", re.I) for key, pattern in _TAGS.items()}
_COUNTER = re.compile(
    r"(当前可信度|当前传闻|当前秘密线索|Current (?:Chips|Mult|Integrity|Insider Info)):?\s*([+x])\s*(\d{1,7}(?:\.\d{1,4})?)$", re.I,
)


@lru_cache(maxsize=128)
def rule_metadata(text: str) -> tuple[str, frozenset[str], Mapping[str, float]] | None:
    """Keep each displayed unit separate. A second value for one unit is ambiguous."""
    counters: dict[str, float] = {}
    tags: set[str] = set()
    while text:
        for key, pattern in _TAG_ENDS.items():
            m = pattern.search(text)
            if m:
                if key in tags or (key != "fated" and tags - {"fated"}):
                    return None
                tags.add(key)
                break
        else:
            m = _COUNTER.search(text)
            if not m:
                break
            chips = m[1].casefold() in ("当前传闻", "current chips")
            clues = m[1].casefold() in ("当前秘密线索", "current insider info")
            if (chips or clues) and m[2] != "+":
                return None
            name = "clues" if clues else "chips" if chips else "mult" if m[2] == "+" else "mul_mult"
            if name in counters or (name == "mul_mult" and float(m[3]) < 1):
                return None
            counters[name] = float(m[3])
        text = text[:m.start()].rstrip(" 。.,;")
    return text, frozenset(tags), MappingProxyType(counters)


def _passive(text: str) -> list[Effect] | None:
    def modify(rule: str, value: int | None = None) -> Effect:
        return {"trigger": "passive_rule", "op": "modify_rule", "rule": rule,
                **({"value": value} if value is not None else {})}

    deltas = []
    for part in re.split(r"\s*,\s*", text):
        m = re.fullmatch(r"(手牌上限|(?:每回合)?[弃出]牌次数|(?:maximum )?hand size|discards?(?: per round)?|plays per round)"
                         r"\s*([+-])\s*([1-9])", part, re.I)
        if not m:
            break
        if "手牌" in m[1] or "hand" in m[1].lower():
            kind = "hand_size_delta"
        elif "出牌" in m[1] or "plays" in m[1].lower():
            kind = "plays_delta"
        else:
            kind = "discards_delta"
        deltas.append(modify(kind, int(m[2] + m[3])))
    else:
        return deltas
    rules = {
        "all_played_cards_score": r"每张打出的传闻都会被计分|all played cards score|every played card counts in scoring",
        "all_cards_are_face": r"所有传闻(?:均|都)?视为人物传闻|all cards (?:are(?: considered)?|count as) face cards",
        "four_card_flush_straight": (
            r"同族(?:类型)?(?:和|与|、)连环(?:类型)?(?:只需|仅需|可以由)4张(?:传闻)?(?:组成)?|"
            r"flush(?:es)? and straights? (?:require|need|can be formed with) (?:only )?4 cards"
        ),
        "shortcut_straight": (
            r"连环(?:类型)?(?:可以|可)跳过1个点数|straights? (?:can |may )?(?:have|allow) a gap of 1|"
            r"straights can be made with gaps of 1 rank"
        ),
    }
    for rule, pattern in rules.items():
        if re.fullmatch(pattern, text, re.I):
            return [modify(rule)]
    if re.fullmatch(r"回合开始时,?增加1张混沌印记传闻到牌组中|"
                    r"at (?:the )?start of (?:the )?round,? add (?:one|1) chaos card to (?:the |your )?deck|"
                    r"add 1 chaos card to your deck at the start of the round", text, re.I):
        return [{"trigger": "on_round_start", "op": "add_chaos_to_deck", "value": 1, "requires_observation": True}]
    return None


def _merged(text: str) -> list[Effect] | None:
    groups = []
    for part in re.split(r"\s*[,;。]\s*", text):
        m = re.fullmatch(
            r"(.+?)\s*(?:视[为作]同一?[花族]色|[花族]色视[为作]相同|(?:are|count as|are treated as) (?:the )?same suit)",
            part, re.I,
        )
        if not m:
            return None
        group = [suit_name(t) for t in re.split(r"和|与|、|\band\b", m[1], flags=re.I)]
        if not all(group) or len(set(group)) != len(group) or len(group) < 2:
            return None
        groups.append(group)
    return [{"trigger": "passive_rule", "op": "modify_rule", "rule": "merged_suits", "groups": groups}]


def _informant(text: str, locales: Sequence[LocalePack], counters: Mapping[str, float]) -> list[Effect] | None:
    # A displayed stack describes the present. Projected growth must not drive an automatic purchase.
    deck = re.fullmatch(
        r"牌组中每有([1-9]\d?)张印记传闻\s*x\s*(0\.\d{1,4})\s*可信度|"
        r"(?:gains )?x(0\.\d{1,4}) integrity for every ([1-9]\d?) insignia cards? in your deck", text, re.I)
    proc = re.fullmatch(
        r"每成功触发1次契机印记,?(?:这名|该)知情者获得\s*x\s*(0\.\d{1,4})\s*可信度|"
        r"(?:gains )?x(0\.\d{1,4}) integrity each time an opportunity insignia successfully triggers", text, re.I)
    reroll = re.fullmatch(
        r"每在桌边服务中更换(?:一|1)次商品,这名知情者获得\s*\+\s*([1-9]\d{0,3})传闻\s*x\s*(0\.\d{1,4})\s*可信度|"
        r"(?:this informant )?gains \+([1-9]\d{0,3}) chips and x(0\.\d{1,4}) integrity (?:for )?each time you reroll the shop|"
        r"for each refresh in table service, this informant gains \+([1-9]\d{0,3}) chips and (0\.\d{1,4})x integrity",
        text, re.I)
    shortfall = re.fullmatch(
        r"当前牌组每比完整牌组少([1-9]\d?)张\s*\+([1-9]\d{0,3})可信度|"
        r"\+([1-9]\d{0,3}) integrity (?:for each|per) card missing from your full deck", text, re.I)
    if deck or proc or reroll or shortfall:
        if deck:
            rule = GrowthRule("deck_insignias", float(deck[2] or deck[3]), int(deck[1] or deck[4]))
        elif shortfall:
            rule = GrowthRule("deck_shortfall", int(shortfall[2] or shortfall[3]), int(shortfall[1] or 1))
        elif reroll:
            chips, factor = (value for value in reroll.groups() if value is not None)
            rule = GrowthRule("shop_rerolls", float(factor), chips_step=int(chips))
        else:
            rule = GrowthRule("insignia_triggers", float(proc[1] or proc[2]), insignia="opportunity")
        # Static descriptions define these rules without a live card's current balances.
        # Their effects still require a separate observation before purchase.
        if not counters and (deck or reroll or shortfall) and rule.step > 0:
            return rule.effects()
        if counters.keys() - {"mul_mult", "chips", "mult"} or not rule.accepts(
                counters.get("mul_mult"), counters.get("chips"), counters.get("mult")):
            return None
        return rule.effects()

    if len(counters) > 1:
        return None
    counter = next(iter(counters.items()), None)
    if counter is None:
        merged = _merged(text)
        if merged:
            return merged
    # "Otherwise" and two-part event descriptions bind across punctuation.
    effects = scoring_clause(text, locales) if re.match(r"starts at ", text, re.I) else event_clause(text, locales)
    if effects is None:
        effects = []
        for clause in re.split(r"\s*(?:[;。]|\.(?=\s))\s*", text):
            if not clause:
                return None
            parsed = _passive(clause) or event_clause(clause, locales) or scoring_clause(clause, locales)
            if not parsed:
                return None
            effects.extend(parsed)
    if counter is not None and not any(
        (e.get("op") in ("scale_stat", "scale_stat_per_unscored_played", "devour_played_insignias")
         and e.get("stat") == counter[0])
        or (e.get("op") == "add_chips_per_remaining_discard" and counter[0] == "chips")
        or (e.get("op") == "add_mult_per_owned_informant" and counter[0] == "mult")
        or (e.get("op") == "add_mult_per_total_hand_levels" and counter[0] == "mult")
        or (e.get("op") == "grant_clues_per_lager_used" and counter[0] == "clues")
        for e in effects
    ):
        return None
    return effects or None


def _lager(text: str, locales: Sequence[LocalePack]) -> list[Effect] | None:
    m = re.fullmatch(
        r"(?:提升(.+?)(?:类型)?等级|upgrade (?:the )?(.+?)(?: level|:))"
        r"(?:\s*,?\s*\+(\d+)\s*(?:传闻|chips)\s*,?\s*\+(\d+)\s*(?:可信度|mult|integrity))?", text, re.I,
    )
    if not m:
        return None
    ht = hand_name(m[1] or m[2], locales)
    if not ht:
        return None
    levels = _levels()[ht]
    if m[3] and (int(m[3]), int(m[4])) != (levels["level_chips"], levels["level_mult"]):
        return None
    return [{"trigger": "on_purchase", "op": "upgrade_hand", "hand_type": ht,
             "chips": levels["level_chips"], "mult": levels["level_mult"]}]


_MARKS = {
    "愉悦": "delight", "献身": "sacrifice", "蛰伏": "lurk", "潜伏": "lurk", "恐惧": "fear",
    "混沌": "chaos", "狡猾": "cunning", "重啸": "bellow", "劫夺": "seize", "契机": "opportunity",
    "形变": "morph", "挟持": "bind",
}


@lru_cache(maxsize=1)
def _insignia_notes() -> dict[str, tuple[str, str]]:
    """Check the explanation against the same values used by the scoring engine."""
    marks = load_rules()["insignias"]
    notes = {}
    for name, rule in marks.items():
        value = rule.get("value", 0)
        if name == "morph":
            pair = ("可被视作任意花色", "counts as any suit")
        elif name == "chaos":
            pair = (f"+{value}传闻,无点数无花色", f"+{value} Chips, no rank or suit")
        elif name == "bind":
            pair = (f"回合结束时,此传闻还在手牌之中,获得{value}则秘密线索", f"held at round end: +{value} Insider Info")
        elif name == "lurk":
            pair = (f"此传闻留在手牌中时,x{value:g}可信度", f"held in hand: x{value:g} Integrity")
        elif name == "sacrifice":
            chance = f"{rule['destroy_chance']:.0%}"
            pair = (f"x{value:g}可信度,此传闻被打出时有{chance}概率被摧毁",
                    f"x{value:g} Integrity, {chance} chance to be destroyed when played")
        elif name == "opportunity":
            p, q = f"{rule['mult_chance']:.0%}", f"{rule['clue_chance']:.0%}"
            mult, clues = rule["mult_value"], rule["clue_value"]
            pair = (f"{p}概率+{mult}可信度;{q}概率获得{clues}则秘密线索",
                    f"{p} +{mult} Integrity; {q} +{clues} Insider Info")
        elif rule["op"] == "add_chips":
            pair = (f"+{value}传闻", f"+{value} Chips")
        else:
            sign = "x" if rule["op"] == "mul_mult" else "+"
            pair = (f"{sign}{value:g}可信度", f"{sign}{value:g} Integrity")
        notes[name] = pair
    return notes


def _seal(text: str) -> list[Effect] | None:
    m = re.fullmatch(r"秘密线索数量加倍,最高([1-9]\d{0,2})|double insider info \(max \+([1-9]\d{0,2})\)", text, re.I)
    if m:
        return [{"trigger": "on_use_immediate", "op": "double_clues", "cap": int(m[1] or m[2]), "targets_needed": 0}]
    m = re.fullmatch(
        r"为([1-5])张选定传闻添加([\u4e00-\u9fff]{2})(?:印记|效果)\s*(?:\(?([^()]+)\))?|"
        r"add (?:a |the )?(\w+)(?: insignia| effect)?(?: \(([^()]+)\))? to ([1-5]) selected cards?", text, re.I,
    )
    if m:
        tag = _MARKS.get(m[2]) if m[2] else m[4].casefold()
        if tag not in _insignia_notes():
            return None
        if note := m[3] or m[5]:
            zh, en = _insignia_notes()[tag]
            expected = [m[2] + suffix + ":" + zh for suffix in ("印记", "")] if m[2] else [en]
            compact = re.sub(r"\s+", "", note).casefold()
            if not any(compact == re.sub(r"\s+", "", item).casefold() for item in expected):
                return None
        return [{"trigger": "on_use_cards", "op": "add_insignia", "insignia": tag, "max_targets": int(m[1] or m[6])}]
    m = re.fullmatch(r"将最多([1-5])张选定传闻转换为(.+?)花色|convert up to ([1-5]) selected (?:non-face )?cards? to (\w+)(?: suit)?", text, re.I)
    if m and (suit := suit_name(m[2] or m[4])):
        return [{"trigger": "on_use_cards", "op": "convert_suit", "suit": suit,
                 "max_targets": int(m[1] or m[3]), "exclude_face": True}]
    m = re.fullmatch(r"摧毁最多([1-5])张选定传闻|destroy up to ([1-5]) selected cards?", text, re.I)
    if m:
        return [{"trigger": "on_use_cards", "op": "destroy_cards", "max_targets": int(m[1] or m[2])}]
    return None


def parse_generic_card(
    *,
    raw_name: str,
    effect_body: str,
    category_hint: str = "unknown",
    price: int | None = None,
    rarity: str = "common",
    locales: Sequence[LocalePack] = (),
) -> CardDef | None:
    """Parse a complete printed rule. Uninterpreted mechanics are left for review."""
    body = normalize_rule(effect_body)
    if not body or len(body) > 600:
        return None
    effects = None
    category = category_hint
    if category in ("unknown", "lager"):
        effects = _lager(body, locales)
        if effects:
            category = "lager"
    if not effects and category in ("unknown", "seal"):
        effects = _seal(body)
        if effects:
            category = "seal"
    if not effects and category in ("unknown", "informant"):
        meta = rule_metadata(body)
        if meta is None or not meta[0]:
            return None
        core, _, counter = meta
        effects = _informant(core, locales, counter)
        category = "informant"
    if not effects:
        return None

    # Two readings with the same name can have different conditions or operations.
    # Price, edition and current stacks belong to the instance, not its identity.
    semantic_key = json.dumps([category, normalize_text(raw_name), effects], sort_keys=True)
    digest = hashlib.sha256(semantic_key.encode("utf-8")).hexdigest()[:16]
    prefix = {"informant": "dyn_inf", "lager": "dyn_lag", "seal": "dyn_seal"}[category]
    return CardDef(
        id=f"{prefix}_{digest}", category=category,
        rarity=rarity if category == "informant" else "none",
        base_price=price if price is not None else (6 if category == "informant" else 3),
        name={"zh": raw_name, "en": raw_name}, ocr_aliases={"zh": [], "en": []},
        effect_text={"zh": effect_body.strip(), "en": effect_body.strip()},
        upgrade_hand_type=effects[0]["hand_type"] if category == "lager" else None,
        effects=effects, confirmed={"en": False, "zh": False}, notes="auto_parsed_generic",
    )
