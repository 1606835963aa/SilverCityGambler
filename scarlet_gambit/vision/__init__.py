"""Hybrid vision layer: multi-res scaling, rank/suit detection, shop art matching, persistent OCR."""

from .coordinates import LOGICAL_H, LOGICAL_W, ViewportTransform
from .cards_vision import CardVisionResult, GlyphTemplateBank, HandVisionReader
from .shop_vision import (
    CardIconBank,
    classify_card_border_category,
    compute_color_phash,
    parse_shop_offers,
    prepare_upscaled_ocr_crop,
)
from .ocr_worker import OcrLine, OcrResult, OcrWord, PersistentWinRTOcr
from .rapid_ocr import HybridOcrEngine, RapidOcrEngine
from .generic_card_parser import parse_generic_card

__all__ = [
    "LOGICAL_W",
    "LOGICAL_H",
    "ViewportTransform",
    "CardVisionResult",
    "GlyphTemplateBank",
    "HandVisionReader",
    "CardIconBank",
    "classify_card_border_category",
    "compute_color_phash",
    "parse_shop_offers",
    "prepare_upscaled_ocr_crop",
    "OcrWord",
    "OcrLine",
    "OcrResult",
    "PersistentWinRTOcr",
    "RapidOcrEngine",
    "HybridOcrEngine",
    "parse_generic_card",
]
