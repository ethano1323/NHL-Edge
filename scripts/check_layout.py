"""Fails in seconds, naming the missing file, if the repo upload missed something.
   python scripts/check_layout.py         # Phase 1 backtest files
   python scripts/check_layout.py live    # + Phase 2 site files"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
NEED = ["requirements.txt", "scripts/common.py", "scripts/fetch_pbp.py", "scripts/xg.py", "scripts/ratings.py",
        "scripts/goalmodel.py", "scripts/espn_odds.py", "scripts/backtest.py", "scripts/report.py",
        ".github/workflows/phase1.yml"]
LIVE = ["scripts/s1.py", "scripts/live.py", "index.html", ".github/workflows/live.yml"]
need = NEED + (LIVE if len(sys.argv) > 1 and sys.argv[1] == "live" else [])
missing = [p for p in need if not (ROOT / p).exists()]
if missing:
    print(f"\nSTOPPED: missing {', '.join(missing)}. Upload it into the folder shown and run again.\n")
    sys.exit(1)
print("repo layout OK")
