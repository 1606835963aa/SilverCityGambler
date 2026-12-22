"""Pinned, optional PP-OCRv5 recognizer for Chinese shop descriptions and tooltips."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from scarlet_gambit.paths import resource_path

MODEL_NAME = "ch_PP-OCRv5_rec_mobile.onnx"
MODEL_URL = f"https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/{MODEL_NAME}"
MODEL_SHA256 = "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5"


def verified_model(path: Path | None = None) -> Path | None:
    """Missing or incomplete optional assets leave the built-in reader available."""
    path = path or resource_path("ocr_models", MODEL_NAME)
    digest = sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        return None
    return path if digest.hexdigest() == MODEL_SHA256 else None
