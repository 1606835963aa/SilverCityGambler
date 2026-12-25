"""Contract between new-card text, automatic choices and actual scoring."""
from __future__ import annotations

import itertools
from random import Random
import unittest

from scarlet_gambit.data_loader import CardDatabase, load_all_locales
from scarlet_gambit.engine.growth import candidate_for_offer
from scarlet_gambit.engine.models import OwnedInformant, PlayingCard, automated_offers
from scarlet_gambit.engine.scoring import ScoringEngine
from scarlet_gambit.vision.coordinates import SHOP_SLOT_BOXES
from scarlet_gambit.vision.generic_card_parser import parse_generic_card
from scarlet_gambit.vision.shop_vision import parse_informant_popup, parse_shop_offers


RULE = "若打出的传闻包含连环类型且有3张相同花色的传闻时，+60传闻"


def line(text, dx, dy):
    x, y = SHOP_SLOT_BOXES[0][:2]
    return {"text": text, "words": [{"text": text, "x": x + dx, "y": y + dy, "w": 108, "h": 20}]}


def hand(ranks, suits):
    return [PlayingCard(rank, ("moon", "rose", "snowflake", "feather")[s]) for rank, s in zip(ranks, suits)]


class RuleContract(unittest.TestCase):
    def setUp(self):
        self.db = CardDatabase.load()
        self.locales = list(load_all_locales().values())
        self.engine = ScoringEngine(self.db)

    def parse(self, body, name="离线测试样本", category="informant"):
        return parse_generic_card(raw_name=name, effect_body=body, category_hint=category, locales=self.locales)

    def offer(self, *parts, name="离线测试样本"):
        lines = [line(name, 152, 16), line("4购买", 360, 184)]
        lines += [line(body, 155, 62 + 25*i) for i, body in enumerate(parts)]
        return parse_shop_offers(lines, self.db, self.locales)[0]

    def test_compound_rule_from_shop_to_actual_score(self):
        offer = self.offer("若打出的传闻包含连环类型", "且有3张相同花色的传闻时，+60传闻")
        self.assertIsNotNone(offer.card_id)
        inst = OwnedInformant(offer.card_id)
        for ranks, suits, total in [
            ("23456", [0,0,0,1,3], 480),
            ("23569", [0,0,0,0,0], 450),
            ("23456", [0,0,1,2,3], 240),
        ]:
            self.assertEqual(self.engine.score_play(hand(ranks, suits), informants=[inst]).total_score, total)

    def test_even_supremacy_repeats_only_even_scoring_cards(self):
        card = self.db.lookup_exact("Even Supremacy")
        self.assertIsNotNone(card)
        self.assertEqual((card.rarity, card.base_price), ("rare", 6))
        offer = self.offer("Even-rankedcards(2,4,6,8,and10)", "playedtrigger1extratimeduring",
                           "scoring.", "Fate:Cannotbesoldordestroyed.", name="EvenSupremacy")
        self.assertEqual((offer.card_id, offer.fated), (card.id, True))
        for rank in ("2", "4", "6", "8", "10", "9", "K", "A"):
            pair = hand([rank, rank], [0, 1])
            played = pair + hand(["4" if rank != "4" else "8"], [2])
            repeats = 2 if rank in {"2", "4", "6", "8", "10"} else 1
            result = self.engine.score_play(played, informants=[offer.as_informant()])
            self.assertEqual(result.total_score, (30 + repeats * sum(c.chip_value for c in pair)) * 2)

    def test_shop_uses_printed_acquaintances_rule_and_mirror_crown_cost(self):
        offer = self.offer("ThisInformantgains+3Integrityforeach", "Informantyouown.",
                           "CurrentIntegrity+O", name="Acquaintances")
        self.assertEqual(offer.card_id, "inf_acquaintances")
        self.assertEqual(self.db.lookup_exact("Mirror Crown").base_price, 5)
        wax = self.db.lookup_exact("Wax Collector")
        self.assertIsNotNone(wax)
        self.assertEqual((wax.id, wax.rarity), ("inf_wax_collector", "rare"))
        self.assertEqual(wax.id, self.db.lookup_exact("Seal Collector").id)

    def test_printed_informant_names_share_one_id_with_their_aliases(self):
        for name, alias, zh in (
            ("Family Crown", "Crown of Kinship", "同乐之冠"),
            ("Gemini Crown", "Pair Chips Crown", "孪生之冠"),
            ("Elite Privilege", "High Society", "上流阶层"),
            ("Family Ties", "Kinship and Love", "亲与爱"),
            ("Diversity Set", "Disjoint Set", "互斥集"),
            ("Streak Crown", "Steadfast Crown", "初衷之冠"),
            ("Flow Crown", "Flowing Crown", "流淌之冠"),
            ("Final Throes", "Last Stand", "最后一战"),
            ("Collector", "Completionist", "全成就者"),
        ):
            with self.subTest(name=name):
                card = self.db.lookup_exact(zh)
                self.assertEqual(card.name["en"], name)
                self.assertEqual(self.db.lookup_exact(name.replace(" ", "")), card)
                self.assertEqual(self.db.lookup_exact(alias), card)

    def test_slot_bonus_with_fate_is_an_instance_modifier(self):
        offer = self.offer("Gain+60Chips ifthecardsplayedincludeaTwoPair.", "Fervour:+1 Informant Limit.",
                           "Fate:Cannotbesoldordestroyed.", name="Synergy Crown")
        self.assertEqual((offer.edition, offer.fated), ("ecstatic", True))
        self.assertEqual(self.engine.active_rules([offer.as_informant()])["informant_slots_delta"], 1)

    def test_english_shop_art_names_reuse_effects_and_live_balances(self):
        assassin = self.offer("Gain+10Integrity foreachcardthatyourcurrentdeckis",
                              "shortofyourfulldeck.", "CurrentIntegrity+0",
                              "Fate:Cannotbesoldordestroyed.", name="Assassin")
        self.assertEqual((assassin.card_id, assassin.observed_mult, assassin.fated),
                         ("inf_assassin", 0, True))
        self.assertEqual(self.db.lookup_exact("刺客").id, assassin.card_id)
        self.assertEqual(self.db.lookup_exact("The Fastidious").id, self.db.lookup_exact("Picky").id)
        offer = self.offer("ForeachrefreshinTableService，this Informantgains",
                           "+20Chips and 0.1xIntegrity.", "CurrentChips+20", "CurrentIntegrityx1",
                           name="Refreshing Approach")
        self.assertEqual(offer.card_id, "inf_refreshing_approach")
        self.assertEqual(self.db.lookup_exact("好事之徒").id, offer.card_id)
        inst = offer.as_informant()
        self.assertEqual((inst.scaled_chips, inst.scaled_mul_mult), (20, 1))
        self.engine.apply_shop_reroll([inst])
        self.assertEqual((inst.scaled_chips, inst.scaled_mul_mult), (40, 1.1))

    def test_high_stability_has_one_identity_and_no_permanent_growth(self):
        body = "计分时，若恰好仅有2张传闻不参与计分，这名知情者获得+10可信度"
        offer = self.offer(body, name="稳定结构")
        self.assertEqual(offer.card_id, "inf_high_stability")
        self.assertEqual(self.db.lookup_exact("High Stability").id, offer.card_id)
        self.assertEqual(self.parse(body).effects, self.db.get(offer.card_id).effects)
        inst = offer.as_informant()
        for ranks, expected in (("AAKQ", 12), ("AAK", 2), ("AAKQ9", 2), ("AAKQ", 12)):
            result = self.engine.score_play(hand(ranks, [0,1,2,3,0]), informants=[inst], mutate_informants=True)
            self.assertEqual(result.mult, expected)
        self.assertIsNone(self.offer(body.replace("+10", "+100"), name="稳定结构").card_id)

    def test_miser_adds_two_slots_and_costs_one_play(self):
        for name, body in (("守财奴", "手牌上限+2，每回合出牌次数-1"),
                           ("Miser", "Maximum hand size +2. Plays per round -1.")):
            with self.subTest(name=name):
                offer = self.offer(body, name=name)
                self.assertIsNotNone(offer.card_id)
                rules = self.engine.active_rules([offer.as_informant()])
                self.assertEqual((rules["hand_size_delta"], rules["plays_delta"], rules["discards_delta"]), (2, -1, 0))
        self.assertIsNone(self.offer("手牌上限+2，每回合出牌次数-?", name="守财奴").card_id)

    def test_recognition_does_not_assume_unobserved_deck_or_level_changes(self):
        for name, text, op in (
            ("混沌召唤", "回合开始时，增加1张混沌印记传闻到牌组中", "add_chaos_to_deck"),
            ("Chaos Summoner", "Add 1 Chaos card to your deck at the start of the round.", "add_chaos_to_deck"),
            ("幸运之冠", "有25%概率提升打出的传闻类型等级", "chance_upgrade_hand"),
            ("Fortune Crown", "25% chance to increase the levels of cards played.", "chance_upgrade_hand"),
        ):
            with self.subTest(name=name):
                offer = self.offer(text, name=name)
                self.assertIsNotNone(offer.card_id)
                definition = self.db.get(offer.card_id)
                self.assertEqual(definition.effects[0]["op"], op)
                expected = "inf_fortune_crown" if op == "chance_upgrade_hand" else "inf_chaos_summoner"
                self.assertEqual(offer.card_id, expected)
                self.assertIsNone(candidate_for_offer(definition, offer))
                popup = parse_informant_popup([line(name, 150, 16), line(text, 150, 62)], self.db, self.locales)
                self.assertEqual(popup.card_id, offer.card_id)
                if op == "chance_upgrade_hand":
                    for rng, simulate, upgrade in ((None, True, None), (Random(1), False, None),
                                                   (Random(1), True, "one_pair"), (Random(2), True, None)):
                        result = self.engine.score_play(hand("AA", [0,1]), informants=[popup],
                                                        chance_rng=rng, mutate_informants=simulate)
                        self.assertEqual(result.hand_upgrade_triggered, upgrade)
        for bad in ("有125%概率提升打出的传闻类型等级", "有25%概率提升", "手牌上限+2，仅首回合"):
            self.assertIsNone(self.offer(bad).card_id)

    def test_same_suit_and_hand_are_separate_predicates_in_both_languages(self):
        for body in (
            RULE, RULE.replace("花色", "族色"),
            "若有至少3张同花色的牌且打出的传闻包含顺子时，则给予+60传闻",
            "If the played hand contains a Straight and at least 3 cards of the same suit, +60 Chips",
            "If the hand contains a Straight and has 3 cards of the same suit, +60 Chips",
        ):
            with self.subTest(body=body):
                rule = self.parse(body)
                self.assertIsNotNone(rule)
                self.assertEqual(rule.effects, [{"trigger": "on_hand_played", "op": "add_chips",
                    "condition": {"contains_hand": "straight", "min_same_suit_cards": 3}, "value": 60}])

    def test_different_thresholds_are_evaluated_for_each_hand_independently(self):
        for needed, amount in itertools.product(range(2, 6), [7, 31]):
            rule = self.parse(RULE.replace("3张", f"{needed}张").replace("+60", f"+{amount}"))
            self.assertIsNotNone(rule)
            inst = OwnedInformant(self.db.register_dynamic(rule).id)
            for n, straight in itertools.product(range(2, 6), (True, False)):
                cards = hand("23456" if straight else "23569", [0]*n + [1, 2, 3][:5-n])
                base = self.engine.score_play(cards)
                total = self.engine.score_play(cards, informants=[inst])
                self.assertEqual(total.chips - base.chips, amount if straight and n >= needed else 0)

    def test_partially_understood_text_is_not_a_runnable_rule(self):
        bad = [
            "若打出的传闻包含连环类型且本回合未弃牌，+60传闻",
            "若打出的传闻包含连环类型或有3张相同花色的传闻时，+60传闻",
            "若打出的传闻不包含连环类型，+60传闻",
            "打出的传闻包含双发类型 +60传闻 仅对特殊牌有效",
            "若打出的传闻包含连环类型且有?张相同花色的传闻时，+60传闻",
            "打出的传闻包含连环类型，+60传闻，但每回合最多触发1次",
            "打出的传闻包含连环类型且剩余弃牌次数大于等于2且剩余弃牌次数大于等于3，+60传闻",
            "若打出的传闻包含连环类型，计分时，人物传闻+6可信度",
            "以20%概率，计分时，人物传闻+6可信度",
            "计分时，K与Q x2可信度 如果触发契机印记",
            "打出的传闻包含连环类型，+60传闻 +10未知效果",
            "手牌上限+1，若满足未知条件，获得奖励",
            "If the hand contains a Straight unless it is the last play, +60 Chips",
            "If the hand contains a Straight and ???, +60 Chips",
            "Whenever a face card is scored, +10 Mult once per round",
            "若有3张相同花色的传闻且打出的传闻包含连环类型，+60传闻或×2可信度",
        ]
        for body in bad:
            with self.subTest(body=body):
                self.assertIsNone(self.parse(body))
                self.assertIsNone(automated_offers([self.offer(body)])[0].card_id)
                self.assertIsNone(parse_informant_popup([line("离线测试样本", 150, 16), line(body, 150, 56)],
                                                       self.db, self.locales))

    def test_same_name_different_meanings_do_not_poison_each_other(self):
        first = self.offer(RULE)
        second = self.offer(RULE.replace("+60", "+35"))
        self.assertIsNotNone(first.card_id)
        self.assertNotEqual(first.card_id, second.card_id)
        self.assertEqual(self.db.get(first.card_id).effects[0]["value"], 60)
        self.assertEqual(self.db.get(second.card_id).effects[0]["value"], 35)
        self.assertIsNone(self.offer(RULE + "，但是条件不明").card_id)
        popup = parse_informant_popup([line("离线测试样本", 140, 10), line(RULE, 140, 80),
                                       line("狡猾：可信度+10", 140, 100)], self.db, self.locales)
        self.assertEqual(popup.card_id, first.card_id)
        self.assertEqual(popup.edition, "cunning")

    def test_close_name_or_similar_body_cannot_overrule_an_unknown_guard(self):
        for name in ("承继之冕", "新承继之冠", "离线测试样本"):
            with self.subTest(name=name):
                self.assertIsNone(self.offer("打出的传闻包含连环类型 +60传闻 只限首轮", name=name).card_id)
        self.assertEqual(self.offer("打出的传闻包含连环类型 +60传闻", name="承继之冠").card_id, "inf_succession_crown")

    def test_a_title_is_not_an_edition_or_a_license_to_ignore_a_conflict(self):
        body = "计分时，K与Q ×2可信度"
        for title in ("宿命的恐惧", "狡猾之冠", "Delight in Fear"):
            offer = self.offer(body, name=title)
            popup = parse_informant_popup([line(title, 140, 10), line(body, 140, 70)], self.db, self.locales)
            for instance in (offer, popup):
                self.assertIsNotNone(instance.card_id)
                self.assertIsNone(instance.edition)
                self.assertFalse(instance.fated)
        known = self.db.get("inf_succession_crown")
        for changed in (RULE, known.effect_text["zh"].replace("+60", "+600"),
                        known.effect_text["zh"] + "，但仅限首局"):
            self.assertIsNone(self.offer(changed, name=known.name["zh"]).card_id)
            self.assertIsNone(parse_informant_popup([line(known.name["zh"], 135, 10), line(changed, 140, 40)],
                                                   self.db, self.locales))

    def test_separate_qualifier_cannot_vanish_as_a_rarity_or_purchase_label(self):
        for part in ("仅普通", "购买时", "???"):
            self.assertIsNone(self.offer(part, "+60传闻").card_id)
            self.assertIsNone(parse_informant_popup(
                [line("离线测试样本", 100, 10), line(part, 100, 40), line("+60传闻", 100, 70)],
                self.db, self.locales))

    def test_contains_can_refer_to_a_quantity_instead_of_a_hand_name(self):
        for prefix in ("若打出的传闻包含3张相同花色的传闻时", "若包含3张相同花色的传闻"):
            card = self.parse(prefix + "，+60传闻")
            self.assertIsNotNone(card)
            self.assertEqual(card.effects[0]["condition"], {"min_same_suit_cards": 3})

    def test_no_unconsumed_mechanics_for_consumables_or_counters(self):
        for body, kind in [
            ("提升同族等级，另有未知效果", "lager"),
            ("为1张选定传闻添加愉悦效果，然后摧毁另外一张传闻", "seal"),
            ("未知条件使手牌上限+1", "informant"),
            ("计分时，K与Q x2可信度 当前传闻+50", "informant"),
            ("计分时，人物传闻 +6可信度 狡猾：可信度+99", "informant"),
        ]:
            with self.subTest(body=body):
                self.assertIsNone(self.parse(body, category=kind))
        self.assertEqual(self.parse("为2张选定传闻添加混沌印记", category="seal").effects[0]["max_targets"], 2)
        self.assertEqual(self.parse("提升同族等级，+15传闻+3可信度", category="lager").upgrade_hand_type, "flush")
        self.assertIsNone(self.parse("提升同族等级，+40传闻+5可信度", category="lager"))

    def test_order_scope_and_conditional_growth(self):
        cards = hand("23456", [0,0,0,1,3])
        for suffix, expected in [("+3可信度，然后×2可信度", 14), ("×2可信度，再+3可信度", 11)]:
            rule = self.parse(RULE.replace("+60传闻", suffix))
            self.assertIsNotNone(rule)
            inst = OwnedInformant(self.db.register_dynamic(rule).id)
            self.assertEqual(self.engine.score_play(cards, informants=[inst]).mult, expected)
            self.assertEqual(self.engine.score_play(hand("23456", [0,0,1,2,3]), informants=[inst]).mult, 4)
        growth = self.parse("若打出的传闻包含连环类型且有3张相同族色的传闻时，这名知情者获得+50传闻（初始+50传闻）")
        self.assertIsNotNone(growth)
        inst = OwnedInformant(self.db.register_dynamic(growth).id)
        self.assertEqual(self.engine.score_play(cards, informants=[inst], mutate_informants=True).chips, 160)
        self.assertEqual(inst.scaled_chips, 50)
        self.assertEqual(self.engine.score_play(hand("23456", [0,0,1,2,3]), informants=[inst]).chips, 160)

    def test_score_engine_does_not_ignore_unknown_predicate_keys(self):
        for rule in (self.parse("计分时，K与Q ×2可信度"), self.parse(RULE)):
            rule.effects[0]["condition"]["unavailable_condition"] = True
            inst = OwnedInformant(self.db.register_dynamic(rule).id)
            cards = hand(["10","J","Q","K","A"], [0,0,0,1,3])
            self.assertEqual(self.engine.score_play(cards, informants=[inst]).total_score,
                             self.engine.score_play(cards).total_score)

    def test_known_bilingual_rules_agree_without_title_lookup(self):
        for card in self.db.cards:
            for lang, body in card.effect_text.items():
                if not body:
                    continue
                with self.subTest(card=card.id, lang=lang):
                    parsed = self.parse(body, category=card.category)
                    self.assertIsNotNone(parsed)
                    self.assertEqual(parsed.effects, card.effects)
                    self.assertEqual(parsed.upgrade_hand_type, card.upgrade_hand_type)

    def test_wrapped_printed_descriptions_and_incomplete_ocr(self):
        for body, ref in [
            ("打出的传闻类型每有1级，这名知情者 +15传闻", "inf_higher_education"),
            ("为1张选定传闻添加契机印记 契机印记：20%概率+20可信度；7%概 率获得20则秘密线索）", "seal_opportunity"),
            ("若1次出牌即获得胜利，这名知情者获得 x0.1可信度 否则，获得3则秘密线索 当前可信度x1 恐惧：传闻+50",
             "inf_double_dealer"),
        ]:
            with self.subTest(ref=ref):
                known = self.db.get(ref)
                parsed = self.parse(body, category=known.category)
                self.assertIsNotNone(parsed)
                self.assertEqual(parsed.effects, known.effects)
        self.assertIsNone(self.parse("若打出的传闻只有2张参与计分 +15可信度 恐惧：传闻+50 宿命：无法卖出或烘"))
        self.assertIsNone(self.offer("每向牌组中添加1张传闻，这名知情者获得x0.2可信度").card_id)

    def test_finale_bonus_and_otherwise_are_mutually_exclusive(self):
        for lang in ("zh", "en"):
            body = self.db.get("inf_double_dealer").effect_text[lang]
            rule = self.parse(body)
            self.assertIsNotNone(rule)
            inst = OwnedInformant(self.db.register_dynamic(rule).id)
            for used, gain in [(1, 0), (2, 3)]:
                self.assertEqual(self.engine.apply_round_end([inst], plays_used=used, discards_left=0,
                                                             lagers_used=0), gain)
                self.assertAlmostEqual(inst.scaled_mul_mult, 1.1)
            self.assertIsNone(self.parse(body + " 限定首局"))

    def test_conflicting_insignia_explanation_is_not_discarded(self):
        for body in ("为1张选定传闻添加混沌印记（混沌印记：+500传闻，无点数无花色）",
                     "为1张选定传闻添加愉悦效果（恐惧：+50传闻）",
                     "Add Seize Insignia (+30 Chips, x2 Integrity) to 1 selected card"):
            self.assertIsNone(self.parse(body, category="seal"))

    def test_an_observed_multiplier_is_not_a_forecast(self):
        text = "每成功触发1次契机印记，这名知情者获得x0.2可信度 当前可信度x1.6"
        offer = self.offer(text, name="投机者")
        self.assertIsNotNone(offer.card_id)
        self.assertEqual(offer.observed_multiplier, 1.6)
        popup = parse_informant_popup(
            [line("投机者", 100, 10), line(text, 100, 50)], self.db, self.locales)
        self.assertAlmostEqual(popup.scaled_mul_mult, 1.6)
        self.assertEqual(offer.card_id, popup.card_id)
        self.assertTrue(self.db.get(popup.card_id).requires_observation)
        self.assertIsNone(self.parse(text.split(" 当前")[0]))

    def test_scaling_is_dispatched_by_event_and_condition_instead_of_card_id(self):
        def instance(body):
            definition = self.parse(body)
            self.assertIsNotNone(definition)
            return OwnedInformant(self.db.register_dynamic(definition).id)

        discard = instance("每弃掉1张人物传闻，这名知情者获得+7传闻")
        seal = instance("每使用1枚火漆印章，这名知情者获得×0.2可信度")
        saved = instance("回合结束时，若剩余弃牌次数大于等于2次，这名知情者获得×0.4可信度")
        batch = instance("若在一次弃牌中舍弃2张及以上的印记传闻，获得5则秘密线索")
        infs = [discard, seal, saved, batch]
        self.assertEqual(self.engine.apply_discard(hand("KQ7", [0,1,2]), infs), 0)
        self.assertEqual(discard.scaled_chips, 14)
        marked = [PlayingCard("2", "moon", insignia="seize"), PlayingCard("3", "rose", insignia="chaos")]
        self.assertEqual(self.engine.apply_discard(marked, infs), 5)
        self.assertEqual(discard.scaled_chips, 14)
        self.assertEqual(seal.scaled_mul_mult, 1)
        self.engine.apply_seal_used(infs)
        self.assertAlmostEqual(seal.scaled_mul_mult, 1.2)
        self.engine.apply_round_end(infs, plays_used=2, discards_left=1, lagers_used=0)
        self.assertAlmostEqual(saved.scaled_mul_mult, 1)
        self.engine.apply_round_end(infs, plays_used=2, discards_left=2, lagers_used=0)
        self.assertAlmostEqual(saved.scaled_mul_mult, 1.4)

    def test_per_remaining_discard_uses_live_count_and_never_accumulates(self):
        offer = self.offer("每有1次剩余弃牌次数，这名知情者获得", "+25传闻", "当前传闻+0", "宿命：无法卖出或摧毁", name="节俭")
        self.assertIsNotNone(offer.card_id)
        self.assertTrue(offer.fated)
        inst = OwnedInformant(offer.card_id)
        for n in (3, 1, 0, 2):
            br = self.engine.score_play(hand("A", [0]), discards_left=n, informants=[inst], mutate_informants=True)
            self.assertEqual(br.chips, 21 + 25*n)
            self.assertEqual(inst.scaled_chips, 0)

    def test_english_remaining_discard_bonus_and_fate_match_shop_and_popup(self):
        parts = ("ThisInformantgains+25Chipsforeach", "remainingdiscard.",
                 "Current Chips+0", "Fate:Cannotbesoldordestroyed.")
        offer = self.offer(*parts, name="Frugality")
        self.assertIsNotNone(offer.card_id)
        self.assertTrue(offer.fated)
        lines = [line(s, 155, 20 + 25*i) for i, s in enumerate(("Frugality", *parts))]
        item = parse_informant_popup(lines, self.db, self.locales)
        self.assertIsNotNone(item)
        self.assertEqual((item.card_id, item.fated), (offer.card_id, True))
        for remaining in (3, 0, 2):
            br = self.engine.score_play(hand("QQ", [2, 3]), discards_left=remaining, informants=[item])
            self.assertEqual(br.chips, 50 + 25 * remaining)

        printed = "This Informant gains +25 Chips for each remaining discard."
        normal = self.offer(printed, "Current Chips +0", name="Frugality")
        self.assertEqual(normal.card_id, offer.card_id)
        self.assertFalse(normal.fated)
        for bad in ("only once", "Fate: Can be sold.", "Current Integrity +10"):
            self.assertIsNone(self.parse(printed + " " + bad, name="Frugality"))

    def test_remaining_discard_bonus_and_delight_in_two_observed_hands(self):
        offer = self.offer("每有1次剩余弃牌次数，这名知情者获得", "+25传闻", "当前传闻+0",
                           "愉悦：可信度x1.5", name="节俭")
        self.assertIsNotNone(offer.card_id)
        self.assertEqual(offer.edition, "delight")
        lineup = [OwnedInformant("inf_crescent_crown", edition="cunning"), OwnedInformant("inf_mirror_crown"),
                  OwnedInformant("inf_duality_crown"), OwnedInformant(offer.card_id, edition=offer.edition)]
        for played, actual, no_discards in [
            (hand("33", [0, 1]), 6120, 1620),
            (hand("QQ99", [0, 1, 1, 3]), 8910, 4410),
        ]:
            if len(played) == 4:
                lineup.insert(-1, OwnedInformant("inf_gale_crown"))
            for n, expected in ((4, actual), (0, no_discards)):
                result = self.engine.score_play(played, informants=lineup, hand_levels={"two_pair": 2},
                                                discards_left=n, mutate_informants=True)
                self.assertEqual(result.total_score, expected)

    def test_incomplete_or_extra_conditions_cannot_be_absorbed_by_a_known_suffix(self):
        for extra in ("仅首局", "但每回合限1次", "且未弃牌", "除外", "未识别", "另加+3能量", "only once per round"):
            for rule in (RULE, "计分时，K与Q x2可信度", "手牌上限+1", "+8 Integrity if played hand contains a One Pair"):
                with self.subTest(extra=extra, rule=rule):
                    self.assertIsNone(self.parse(rule + " " + extra))
                    self.assertIsNone(self.parse(extra + " " + rule))
