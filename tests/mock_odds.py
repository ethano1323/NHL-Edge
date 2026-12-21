"""Offline test: fake ESPN closing lines so the backtest can run without network access.

The fake 'market' = the model's own probabilities + noise + vig, so results here are meaningless.
It only proves the pipeline runs end to end. --exact makes the market equal the model (plus vig):
then the rules should find almost no bets and w is meaningless, a check that EV math is right.

  python tests/mock_odds.py [--from-season 2014] [--exact]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import DATA, HIST  # noqa: E402
from goalmodel import MARGINS, TOTALS  # noqa: E402


def to_am(p):
    p = np.clip(p, 0.03, 0.97)
    return np.where(p >= 0.5, -100 * p / (1 - p), 100 * (1 - p) / p).round()


def two_way(p, vig=0.045):
    return to_am(p * (1 + vig)), to_am((1 - p) * (1 + vig))


def main(from_season: int, exact: bool, seed: int = 1):
    rng = np.random.default_rng(seed)
    p = pd.read_parquet(DATA / "predictions.parquet")
    marg = p[[f"m{x}" for x in MARGINS]].values
    tot = p[[f"t{x}" for x in TOTALS]].values
    ph = p.p_home.values.copy()
    noise = lambda: rng.normal(0, 0.0 if exact else 0.12, len(p))
    lg = lambda x: np.log(x / (1 - x))
    sg = lambda x: 1 / (1 + np.exp(-x))
    pm = sg(lg(np.clip(ph, .02, .98)) + noise())
    ml_h, ml_a = two_way(pm)
    po = sg(lg(pm) + rng.normal(0, 0.08, len(p)))
    mo_h, mo_a = two_way(po)
    fav = pm >= 0.5
    line = np.where(fav, -1.5, 1.5)
    p_cov = np.array([marg[i, MARGINS > -line[i]].sum() for i in range(len(p))])
    pc = sg(lg(np.clip(p_cov, .02, .98)) + noise())
    pl_h, pl_a = two_way(pc)
    exp_t = (tot * TOTALS).sum(1)
    tl = np.where(exp_t + rng.normal(0, 0.15, len(p)) > 6.05, 6.5, 5.5)
    p_over = np.array([tot[i, TOTALS > tl[i]].sum() for i in range(len(p))])
    pov = sg(lg(np.clip(p_over, .02, .98)) + noise())
    ov, un = two_way(pov)
    df = pd.DataFrame({"game_id": p.game_id, "season": p.season, "provider": "MOCK", "ml_h": ml_h, "ml_a": ml_a,
                       "ml_h_open": mo_h, "ml_a_open": mo_a, "pl_line_h": line, "pl_h": pl_h, "pl_a": pl_a,
                       "tot_line": tl, "over": ov, "under": un, "tot_line_open": tl})
    for s, g in df.groupby("season"):
        g = g.drop(columns="season")
        if s < from_season:
            g = g.iloc[:0]
        g.to_parquet(HIST / f"odds_{s}.parquet", index=False)
    print(f"mock odds written for {df.season.nunique()} seasons (lines from {from_season}, exact={exact})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-season", type=int, default=2014)
    ap.add_argument("--exact", action="store_true")
    a = ap.parse_args()
    main(a.from_season, a.exact)
