"""The card reader can change without changing the HUD or requiring a network connection."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np

from scarlet_gambit.vision.rapid_ocr import HybridOcrEngine


class CardTextModels(unittest.TestCase):
    def test_only_card_text_uses_specialized_reader_with_fallback(self):
        hud = Mock()
        hud.is_available.return_value = True
        hud.recognize_lines_batch.return_value = {"shop_title": {"text": "桌边服务"}}
        hud.recognize_crop.return_value = []
        cards = Mock()
        cards.is_available.return_value = True
        cards.recognize_crop.return_value = [{"text": "测试知情者"}]
        engine = HybridOcrEngine(rapid=hud, card_reader=cards, enable_winrt_fallback=False)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        observed = engine.recognize_rgb(frame)
        self.assertEqual(sum(line.get("text") == "测试知情者" for line in observed.lines), 4)
        self.assertEqual(cards.recognize_crop.call_count, 4)
        self.assertFalse(cards.recognize_lines_batch.called)
        self.assertEqual(engine.recognize_informant_popup(frame, 285), [{"text": "测试知情者"}])
        cards.is_available.return_value = False
        self.assertEqual(engine.recognize_informant_popup(frame, 285), [])
        engine.invalidate_shop_cache()
        self.assertFalse(any(line.get("text") == "测试知情者" for line in engine.recognize_rgb(frame).lines))

    def test_model_must_be_present_and_valid_before_loading(self):
        from scarlet_gambit.vision.card_text_model import verified_model
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.onnx"
            self.assertIsNone(verified_model(path))
            path.write_bytes(b"incomplete")
            self.assertIsNone(verified_model(path))

    def test_orphan_conjunction_requires_consensus_on_missing_prefix(self):
        tail = "和蔷薇视为同一花色，雪花和羽毛视为"
        for extra, expected in (("月牙" + tail, "月牙" + tail), ("月" + tail, tail), ("月牙和蔷薇", tail)):
            hud, cards = Mock(), Mock()
            cards.recognize_crop.return_value = [
                {"text": tail, "words": [{"x": 1143, "y": 331, "w": 323, "h": 16, "text": tail}]}]
            cards.recognize_lines_batch.return_value = {"line": {"text": extra}}
            hud.recognize_lines_batch.return_value = {"line": {"text": "月牙" + tail}}
            engine = HybridOcrEngine(rapid=hud, card_reader=cards)
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            self.assertEqual(engine.recognize_informant_popup(frame, 300)[0]["text"], expected)

    def test_unclear_counter_must_be_reread_from_pixels_without_changing_digits(self):
        for raw, other, expected in (
            ("当前可信度v1", "当前可信度×1", "当前可信度x1"),
            ("当前可信度Xl", "当前可信度X1", "当前可信度x1"),
            ("当前可信度1", "当前可信度x1.6", "当前可信度1"),
            ("当前可信度1.6", "当前可信度×1", "当前可信度1.6"),
            ("当前可信度1", "当前传闻+1", "当前可信度1"),
        ):
            with self.subTest(text=raw, alternative=other):
                hud, cards = Mock(), Mock()
                initial = {"text": raw, "words": [{"x": 420, "y": 380, "w": 110, "h": 16, "text": raw}]}
                cards.recognize_crop.return_value = [initial]
                cards.recognize_lines_batch.return_value = {"counter": {"text": "当前可信度x1"}}
                hud.recognize_lines_batch.return_value = {"counter": {"text": other}}
                engine = HybridOcrEngine(rapid=hud, card_reader=cards)
                frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
                observed = engine.recognize_informant_popup(frame, 300)
                self.assertEqual(observed[0]["text"], expected)
                self.assertEqual(observed[0]["words"][0]["text"], expected)
                self.assertEqual(hud.recognize_lines_batch.call_args.args[1][0][1], (418, 378, 532, 398))
