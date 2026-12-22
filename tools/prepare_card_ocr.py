"""Install the optional Chinese card text recognizer into the project's bundled data."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scarlet_gambit.vision.card_text_model import MODEL_NAME, MODEL_URL, verified_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use a local model copy for offline installation.")
    args = parser.parse_args()
    target = ROOT / "ocr_models" / MODEL_NAME
    if verified_model(target):
        print(f"{MODEL_NAME} verified")
        return
    scratch = ROOT / "tmp"
    created = not scratch.exists()
    scratch.mkdir(exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            part = Path(folder) / MODEL_NAME
            with (args.source.open("rb") if args.source else urlopen(MODEL_URL, timeout=60)) as source:
                with part.open("wb") as output:
                    shutil.copyfileobj(source, output)
            if not verified_model(part):
                raise SystemExit("Card recognition model checksum mismatch")
            target.parent.mkdir(parents=True, exist_ok=True)
            part.replace(target)
    finally:
        if created and not any(scratch.iterdir()):
            scratch.rmdir()
    print(f"{MODEL_NAME} verified and installed")


if __name__ == "__main__":
    main()
