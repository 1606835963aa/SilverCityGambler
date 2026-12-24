"""PyInstaller frozen entry point for 阿芙小助手 (Alf Assistant)."""

from __future__ import annotations

import multiprocessing
import sys

from scarlet_gambit.gui.app import main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
