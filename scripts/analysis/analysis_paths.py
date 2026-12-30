"""Paths shared by the paper analyses and table generators."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("LUCOS_DATA", ROOT / "artifacts" / "metrics")).resolve()
PAPER = Path(os.environ.get("LUCOS_PAPER", ROOT / "artifacts" / "paper")).resolve()
SUMMARIES = Path(os.environ.get("LUCOS_SUMMARIES", PAPER / "statistics")).resolve()
for folder in (SUMMARIES, PAPER / "tables", PAPER / "figures"):
    folder.mkdir(parents=True, exist_ok=True)
