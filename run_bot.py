"""Удобная точка запуска: python run_bot.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from bot.main import main

if __name__ == "__main__":
    main()
