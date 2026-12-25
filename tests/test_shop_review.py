"""Card definitions, shop capture review and persistent queue identity."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scarlet_gambit.data_loader import CardDatabase, UnknownQueueDeduper, load_all_locales
from scarlet_gambit.pending_queue import read_queue, update_queue_status
from scarlet_gambit.runner.assistant import FrameObservation, RunnerConfig, ScarletGambitAssistant
from scarlet_gambit.runner.input_driver import FakeInputSink
from scarlet_gambit.vision.coordinates import SHOP_SLOT_BOXES
from scarlet_gambit.vision.generic_card_parser import parse_generic_card
from scarlet_gambit.vision.shop_vision import parse_shop_offers


def line(text, x, y):
    return {"text": text, "words": [{"text": text, "x": x, "y": y, "w": 125, "h": 20}]}


def shop_lines(title, body, price):
    x, y = SHOP_SLOT_BOXES[0][:2]
    return [
        line("桌边服务", 800, 100), line("知情者 0/5", 100, 180),
        line("12", 350, 55), line("下一回合", 1160, 960),
        line(title, x + 155, y + 15), line(body, x + 155, y + 80),
        line(f"{price} 购买", x + 360, y + 180),
    ]


class ShopFrames:
    def __init__(self, lines, reread):
        self.lines = lines
        self.reread = reread
        self.frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def capture(self, lang):
        return FrameObservation(self.frame, self.lines)

    def recognize_shop_review(self, rgb, slot_index):
        return self.reread

    def close(self):
        pass


class ShopReviewTests(unittest.TestCase):
    def test_printed_cards_use_permanent_ids_and_playable_effects(self):
        db = CardDatabase.load()
        locales = list(load_all_locales().values())
        for title, price, rarity, body in (
            ("亲与爱", 8, "epic", "如果打出的传闻包含同族类型，则给予x2可信度"),
            ("白银生长", 6, "common", "回合结束时获得4则秘密线索。"),
            ("同盟", 7, "uncommon", "月牙和蔷薇视为同一花色，雪花和羽毛视为同一花色。"),
            ("互斥集", 3, "common", "若打出的可计分传闻不少于2张且点数各不相同时 +60传闻"),
            ("取悦", 7, "none", "为1张选定传闻添加愉悦效果（愉悦：x1.5可信度）"),
        ):
            with self.subTest(title=title):
                card = db.lookup_exact(" ".join(title))
                self.assertIsNotNone(card)
                self.assertTrue(card.confirmed["zh"])
                self.assertEqual((card.base_price, card.rarity), (price, rarity))
                self.assertEqual([item.id for item in db.cards if item.name.get("zh") == title], [card.id])
                parsed = parse_generic_card(raw_name=title, effect_body=body, locales=locales)
                self.assertEqual(card.effects, parsed.effects)
                off = parse_shop_offers(shop_lines(title, body, price), db, locales)[0]
                self.assertEqual(off.card_id, card.id)
                self.assertFalse(off.price_conflict)
        self.assertIs(db.lookup_exact("取悦"), db.lookup_exact("Ingratiation"))
        self.assertIs(db.lookup_exact("亲与爱"), db.lookup_exact("Family Ties"))

    def test_review_evidence_does_not_unlock_a_purchase_or_hide_an_unknown_title(self):
        for title, body, reread, expected in (
            ("特 权", "回合结束时获得4则秘密线索。", ("", ""), 0),
            ("提 升 三 二 互 证 等 级 ， +25 传 闻 +3 可 信 度", "", ("", ""), 0),
            ("崔毁", "级，+20传闻+2可信度", ("设双料拉格", "提升双发等级，+20传闻+2可信度"), 0),
            ("", "受遮挡", ("孤独拉格", "提升散证等级，+10传闻+2可信度"), 0),
            ("无法卖出或毁", "提示遮挡", ("", "提升成对等级，+15传闻+2可信度"), 0),
            ("崔毁", "级，+20传闻+2可信度", ("", "级，+20传闻+2可信度"), 1),
            ("未知拉格", "受遮挡", ("未知拉格", "提升双发等级，+20传闻+2可信度"), 1),
            ("新卡", "待确认", ("", ""), 1),
        ):
            with self.subTest(title=title, reread=reread), tempfile.TemporaryDirectory() as root:
                cfg = RunnerConfig(dry_run=True, auto_shop=False, pending_dir=Path(root))
                source = ShopFrames(shop_lines(title, body, 3), reread)
                sink = FakeInputSink()
                bot = ScarletGambitAssistant(cfg, source, sink, logger=lambda _: None)
                offers = parse_shop_offers(source.lines, bot.card_db, bot.locale_list, source.frame, bot.icon_bank)
                self.assertIsNone(offers[0].card_id)
                self.assertFalse(offers[0].sold_out)
                self.assertEqual(bot.step_once(), "shop_waiting_settle")
                bot.step_once()
                bot.step_once()
                self.assertEqual(len(read_queue(cfg.pending_dir / "queue.jsonl")), expected)
                self.assertEqual(len(list(cfg.pending_dir.glob("crops/*.png"))), expected)
                self.assertFalse(sink.physical_clicks)

    def test_reviewed_captures_stay_deduplicated_across_writers_and_restarts(self):
        for status in ("dismissed", "ingested"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as root:
                path = Path(root) / "queue.jsonl"
                first = UnknownQueueDeduper(path)
                second = UnknownQueueDeduper(path)
                args = dict(category_hint="informant", price=4, effect_ocr="无法确认的效果")
                item = first.enqueue(name_guess="新 卡", **args)
                self.assertTrue(update_queue_status(path, {item["id"]}, status))
                self.assertIsNone(second.enqueue(name_guess="新卡", **args))
                self.assertIsNone(UnknownQueueDeduper(path).enqueue(name_guess="新卡", **args))
                self.assertEqual([r["status"] for r in read_queue(path)], [status])
