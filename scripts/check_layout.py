"""Fails in seconds, naming the missing file, if the repo upload missed something."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
NEED = ["requirements.txt", "scripts/common.py", "scripts/fetch_pbp.py", "scripts/xg.py", "scripts/ratings.py",
        "scripts/goalmodel.py", "scripts/espn_odds.py", "scripts/backtest.py", "scripts/report.py",
        ".github/workflows/phase1.yml"]
missing = [p for p in NEED if not (ROOT / p).exists()]
if missing:
    print(f"\nSTOPPED: missing {', '.join(missing)}. Upload it into the folder shown and run again.\n")
    sys.exit(1)
print("repo layout OK")
