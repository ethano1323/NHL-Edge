"""Expected-goals (xG) model for unblocked shots.

Logistic regression on shot distance, angle, type, strength, rebound, rush and extra attacker.
Each season's xG comes from a model that never saw that season (leave-one-season-out), so the
backtest can't leak results into the ratings. The live season uses a model fit on every completed season.

Adds an `xg` column to data/hist/shots_<season>.parquet and writes data/xg_report.json.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from common import DATA, HIST, current_season, log, write_json

STYPES = ["wrist", "snap", "slap", "tip-in", "backhand", "deflected", "wrap-around"]


def design(s: pd.DataFrame) -> np.ndarray:
    dist = s.dist.fillna(35).clip(0, 100).values
    ang = s.angle.fillna(30).clip(0, 90).values / 90
    cols = [np.log1p(dist), dist / 100, (dist / 100) ** 2, ang, ang ** 2, ang * dist / 100]
    for t in STYPES:
        cols.append((s.stype.values == t).astype(float))
    diff = (s.own_sk.fillna(5) - s.opp_sk.fillna(5)).clip(-2, 2).values
    cols += [(diff > 0).astype(float), (diff < 0).astype(float), (s.own_sk + s.opp_sk < 10).astype(float) * (diff == 0),
             s.rebound.values, s.rush.values, s.extra_att.values, s.ot.values,
             s.rebound.values * ang, s.rush.values * np.log1p(dist)]
    return np.column_stack(cols)


def usable(s: pd.DataFrame) -> pd.Series:
    """Shots the xG model is fit on: not at an empty net, not penalty shots."""
    return (s.empty_net == 0) & (s.own_sk >= 3) & (s.opp_sk >= 3)


def load_all(seasons) -> pd.DataFrame:
    parts = [pd.read_parquet(HIST / f"shots_{y}.parquet") for y in seasons if (HIST / f"shots_{y}.parquet").exists()]
    return pd.concat(parts, ignore_index=True)


def run(seasons: list[int]) -> None:
    s = load_all(seasons)
    ok = usable(s).values
    X, y = design(s), s.goal.values
    done = [yr for yr in seasons if yr != current_season()]
    s["xg"] = np.nan
    report = {}
    for yr in seasons:
        test = (s.season.values == yr)
        train = ok & ~test & np.isin(s.season.values, done)
        m = LogisticRegression(C=10.0, max_iter=400)
        m.fit(X[train], y[train])
        p = m.predict_proba(X[test])[:, 1]
        s.loc[test, "xg"] = p
        tt = test & ok
        report[yr] = {"shots": int(tt.sum()), "goals": int(y[tt].sum()), "xg": float(s.xg.values[tt].sum()),
                      "auc": float(roc_auc_score(y[tt], s.xg.values[tt])),
                      "log_loss": float(log_loss(y[tt], s.xg.values[tt])),
                      "log_loss_const": float(log_loss(y[tt], np.full(tt.sum(), y[tt].mean())))}
        log(f"xG {yr}: AUC {report[yr]['auc']:.3f}  goals {report[yr]['goals']:,} vs xG {report[yr]['xg']:,.0f}")
    # empty-net shots: empirical rate by distance band (they don't feed team or goalie ratings)
    en = s.empty_net.values == 1
    if en.any():
        band = np.minimum(s.dist.values[en] // 30, 3)
        rate = pd.Series(y[en]).groupby(band).mean()
        s.loc[en, "xg"] = pd.Series(band).map(rate).values
    for yr in seasons:
        part = s[s.season == yr]
        part.to_parquet(HIST / f"shots_{yr}.parquet", index=False)
    write_json(DATA / "xg_report.json", report)


if __name__ == "__main__":
    import argparse
    from common import parse_seasons
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default=None)
    run(parse_seasons(ap.parse_args().seasons))
