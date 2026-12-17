#!/usr/bin/env python3
"""Backward-compatible CLI entry point forwarding to tools.card_ingest."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.card_ingest import main

if __name__ == "__main__":
    sys.exit(main())
