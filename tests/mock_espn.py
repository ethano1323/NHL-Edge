"""Offline test for the live job: writes fake ESPN scoreboards in tests/fixtures/.

  python tests/mock_espn.py            # yesterday (real finished games) + today (8 fake games, pre-game)
  python tests/mock_espn.py --finish   # mark today's fake games final (random winners) to test grading

Then run with:  ESPN_MOCK_DIR=tests/fixtures NHL_NOW=2026-12-21T22:00:00+00:00 python scripts/live.py odds
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"
FIX.mkdir(parents=True, exist_ok=True)
INV = {"LAK": "LA", "NJD": "NJ", "SJS": "SJ", "TBL": "TB", "UTA": "UTAH"}


def comp(team, side, score=None, winner=None):
    c = {"homeAway": side, "team": {"abbreviation": INV.get(team, team)}}
    if score is not None:
        c["score"] = str(score)
        c["winner"] = winner
    return c


def event(eid, start, home, away, state, odds=None, hs=None, as_=None):
    hw = None if hs is None else hs > as_
    return {"id": str(eid), "date": start,
            "competitions": [{"status": {"type": {"state": state}},
                              "competitors": [comp(home, "home", hs, hw), comp(away, "away", as_, None if hw is None else not hw)],
                              "odds": [odds] if odds else []}]}


def main(finish: bool, today: str):
    rng = np.random.default_rng(5)
    d = dt.date.fromisoformat(today)
    g = pd.read_parquet(ROOT / "data" / "hist" / f"games_{d.year + 1 if d.month >= 8 else d.year}.parquet")
    last = g[g.game_date == g.game_date.max()]
    yday = d - dt.timedelta(days=1)
    yev = [event(9000 + i, f"{yday}T23:00Z", r.home, r.away, "post", hs=int(r.h_final), as_=int(r.a_final))
           for i, r in enumerate(last.itertuples())]
    json.dump({"events": yev}, open(FIX / f"scoreboard_{yday:%Y%m%d}.json", "w"))
    teams = sorted(set(g.home))
    played = list(set(last.home) | set(last.away))
    rest = [t for t in teams if t not in played]
    rng.shuffle(rest)
    pairs = [(played[0], rest[0]), (rest[1], played[1])] + [(rest[2 + 2 * i], rest[3 + 2 * i]) for i in range(6)]
    tev = []
    for i, (h, a) in enumerate(pairs):
        p = float(np.clip(rng.normal(0.55, 0.1), 0.3, 0.78))
        am = lambda q: round(-100 * q / (1 - q)) if q >= 0.5 else round(100 * (1 - q) / q)
        odds = {"provider": {"name": "Draft Kings"},
                "moneyline": {"home": {"close": {"odds": str(am(p * 1.022))}},
                              "away": {"close": {"odds": str(am((1 - p) * 1.022))}}}}
        if finish:
            hs, as_ = int(rng.integers(0, 6)), int(rng.integers(0, 6))
            if hs == as_:
                hs += 1
            tev.append(event(1000 + i, f"{d}T23:{(i % 2) * 30:02d}Z", h, a, "post", odds, hs, as_))
        else:
            tev.append(event(1000 + i, f"{d}T23:{(i % 2) * 30:02d}Z", h, a, "pre", odds))
    json.dump({"events": tev}, open(FIX / f"scoreboard_{d:%Y%m%d}.json", "w"))
    print(f"fixtures: {len(yev)} finished games on {yday}, {len(tev)} games on {d} ({'final' if finish else 'pre-game'})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--finish", action="store_true")
    ap.add_argument("--today", default="2026-12-21")
    a = ap.parse_args()
    main(a.finish, a.today)
