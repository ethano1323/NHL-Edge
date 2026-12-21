"""Shared paths, season settings and small helpers for the NHL Edge model (Phase 1)."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HIST = DATA / "hist"
REPORTS = ROOT / "reports"
for _p in (DATA, HIST, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

# Seasons are named by the year they END in: 2024 = the 2023-24 season.
FIRST_SEASON = 2014          # warm-up only: builds the priors for 2015
FIT_SEASONS = [2015, 2016, 2017, 2018, 2019, 2020, 2022]   # model fitting + rule choice
VALID_SEASONS = [2023, 2024, 2025, 2026]                   # never used to choose anything
SKIP_FIT = {2021}            # 2020-21: 56 games, no fans, division-only. Used for ratings only.
# 2019-20 playoffs were played in a no-fans bubble; they are excluded from fitting too.

PBP_URL = ("https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
           "nhl_pbp_full/play_by_play_{season}.parquet")

UNIT = 1.0                   # every play is a flat 1u


def current_season(now=None) -> int:
    """Season (end year) in progress, or the next one in the offseason."""
    import datetime as dt
    now = now or dt.datetime.now(dt.timezone.utc)
    return now.year + 1 if now.month >= 8 else now.year


def all_seasons(last: int | None = None) -> list[int]:
    last = last or current_season()
    return list(range(FIRST_SEASON, last + 1))


def parse_seasons(spec: str | None) -> list[int]:
    if not spec:
        return all_seasons()
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stop(msg: str) -> None:
    """Fail fast with one clear line (shows up at the bottom of the Actions log)."""
    print(f"\nSTOPPED: {msg}\n", flush=True)
    sys.exit(1)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)


def read_json(path: Path, default=None):
    if not Path(path).exists():
        return default
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ---------- odds helpers ----------

def american_to_decimal(a) -> float:
    try:
        a = float(a)
    except (TypeError, ValueError):     # None / blank / text from the odds feed
        return float("nan")
    if a >= 100:
        return 1 + a / 100
    if a <= -100:
        return 1 + 100 / -a
    return float("nan")


def implied(a) -> float:
    d = american_to_decimal(a)
    return 1 / d if d == d else float("nan")


def novig_two_way(a1, a2) -> tuple[float, float]:
    p1, p2 = implied(a1), implied(a2)
    s = p1 + p2
    return p1 / s, p2 / s


def ev(p_win: float, p_push: float, american) -> float:
    """Expected profit per 1u staked."""
    d = american_to_decimal(american)
    return p_win * (d - 1) - (1 - p_win - p_push)


def profit(result: str, american) -> float:
    if result == "W":
        return american_to_decimal(american) - 1
    if result == "L":
        return -1.0
    return 0.0


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def fmt_pct(x, d=1):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:+.{d}f}%"


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip() not in ("", "0", "false", "False")


if __name__ == "__main__":
    # helper for the workflow: `python scripts/common.py --expand 2014-2027` prints one season per line
    if len(sys.argv) >= 2 and sys.argv[1] == "--expand":
        spec = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] not in ("", "all") else None
        print("\n".join(str(s) for s in parse_seasons(spec)))
