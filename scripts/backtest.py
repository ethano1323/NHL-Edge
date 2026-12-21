"""Phase 1 backtest: does the model know something the closing line doesn't?

Everything is judged at ESPN's closing price (you bet in the hours before puck drop, so the
close is your price). Every play is a flat 1u.

1. Accuracy: model vs. no-vig closing line (log loss), and the market-anchored blend
   anchored = market + w x (model - market) on the log-odds scale, w fitted on the fit seasons.
   w > 0 means the model adds information the close doesn't have.
2. Six edge rules per market, written down before the backtest (below). The best one on the fit
   seasons is then checked on 2022-23 to 2025-26, which were never used to choose anything.
3. Edge-idea tests (luck regression, back-to-backs, backup goalies, favorite/underdog pricing).
4. Calibration of alt-line probabilities (the backtest has no alt-line prices).
5. Model CLV: does the line move toward the model between ESPN's open and close?

Writes reports/phase1_report.md, data/backtest.json, reports/backtest_bets.csv.gz
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import (DATA, FIT_SEASONS, HIST, REPORTS, VALID_SEASONS, current_season, ev, implied, log, logit,
                    novig_two_way, sigmoid, write_json)
from goalmodel import MARGINS, TOTALS

# Pre-registered rule sets (identical for each market). EV = expected profit per 1u at the closing price.
RULES = {
    "R1": {"label": "Anchored EV ≥ 2%", "anc": 0.02, "pure": None},
    "R2": {"label": "Anchored EV ≥ 4%", "anc": 0.04, "pure": None},
    "R3": {"label": "Anchored EV ≥ 6%", "anc": 0.06, "pure": None},
    "R4": {"label": "Pure EV ≥ 5%", "anc": None, "pure": 0.05},
    "R5": {"label": "Pure EV ≥ 10%", "anc": None, "pure": 0.10},
    "R6": {"label": "Both: anchored ≥ 3% and pure ≥ 6%", "anc": 0.03, "pure": 0.06},
}
# Phase 1b additions (written down Dec 21, 2026, before re-running). Both ideas came from looking at
# the first run's results, so they count as "post-hoc": they can only reach PROVEN by also winning live.
PL_DOG_RULES = {
    "D4": {"label": "Underdog +1.5 only, pure EV ≥ 5%", "anc": None, "pure": 0.05, "plus_only": True},
    "D5": {"label": "Underdog +1.5 only, pure EV ≥ 10%", "anc": None, "pure": 0.10, "plus_only": True},
}
SIGNAL_RULES = {
    "S1": {"label": "Market + signals EV ≥ 2%", "ev": 0.02},
    "S2": {"label": "Market + signals EV ≥ 4%", "ev": 0.04},
}
SIGNALS = [("b2b", "Back-to-back (away minus home)"), ("luck", "Luck, last 20 (home minus away, per 10 goals)"),
           ("miss", "Missing regulars (away minus home, ice-time share)")]
MARKETS = {"ml": "Moneyline", "pl": "Puck line ±1.5", "tot": "Totals"}
MIN_BETS = 150
PROVEN_Z, PROMISING_Z, LIVE_MIN = 2.5, 1.5, 50


# ---------------- assemble sides ----------------

def load(seasons) -> pd.DataFrame:
    p = pd.read_parquet(DATA / "predictions.parquet")
    odds = [pd.read_parquet(HIST / f"odds_{y}.parquet") for y in seasons if (HIST / f"odds_{y}.parquet").exists()]
    o = pd.concat([x for x in odds if len(x)], ignore_index=True) if odds else pd.DataFrame({"game_id": []})
    o = o.drop_duplicates("game_id")
    # ESPN fields can arrive as None/text: force every odds column to a number (missing -> NaN)
    for c in ["ml_h", "ml_a", "ml_h_open", "ml_a_open", "pl_line_h", "pl_h", "pl_a",
              "tot_line", "over", "under", "tot_line_open"]:
        if c in o:
            o[c] = pd.to_numeric(o[c], errors="coerce")
    df = p.merge(o, on="game_id", how="left")
    df = fix_puck_line_side(df)
    return drop_live_snapshots(df)


def fix_puck_line_side(df: pd.DataFrame) -> pd.DataFrame:
    """The -1.5 always belongs to the moneyline favorite (reverse puck lines don't exist in practice).
    ESPN's 'favorite' flag sometimes disagrees in near-even games, which mislabeled ~1% of games
    (e.g. CHI +1.5 at +230 when CHI was the -1.5 side). Prices stay with their team; only the sign is fixed.
    If the prices still don't fit (the -1.5 side priced shorter while the favorite is under 70%), drop the line."""
    df = df.copy()
    df["pl_fixed"] = False
    need = {"ml_h", "ml_a", "pl_line_h", "pl_h", "pl_a"}
    if not need.issubset(df.columns):
        return df
    ok = df.ml_h.notna() & df.ml_a.notna() & df.pl_line_h.abs().eq(1.5)
    ph = df.ml_h.map(lambda a: implied(a) if pd.notna(a) else np.nan)
    pa = df.ml_a.map(lambda a: implied(a) if pd.notna(a) else np.nan)
    fav_home = ph > pa
    want = np.where(fav_home, -1.5, 1.5)
    flip = ok & (df.pl_line_h != want) & (ph != pa)
    df.loc[flip, "pl_line_h"] = want[flip.values]
    df.loc[flip, "pl_fixed"] = True
    # price check: the -1.5 side should carry the longer price unless the favorite is very heavy
    minus_price = np.where(df.pl_line_h < 0, df.pl_h, df.pl_a)
    plus_price = np.where(df.pl_line_h < 0, df.pl_a, df.pl_h)
    fav_p = np.maximum(ph, pa) / (ph + pa)
    bad = ok & (minus_price < plus_price) & (fav_p < 0.70)
    df.loc[bad, ["pl_line_h", "pl_h", "pl_a"]] = np.nan
    if flip.any() or bad.any():
        log(f"puck line: fixed the -1.5 side on {int(flip.sum())} games, dropped {int(bad.sum())} inconsistent lines")
    return df


ODDS_COLS = ["ml_h", "ml_a", "ml_h_open", "ml_a_open", "pl_line_h", "pl_h", "pl_a", "tot_line", "over", "under",
             "tot_line_open"]


def drop_live_snapshots(df: pd.DataFrame) -> pd.DataFrame:
    """ESPN sometimes stored IN-GAME odds as the line (e.g. April 9-21, 2024: LAK +9000).
    A pre-game NHL line never looks like that, so any date with one is treated as a bad snapshot,
    together with every date between bad dates that are within a week of each other."""
    df = df.copy()
    df["odds_dropped"] = False
    if "ml_h" not in df:
        return df
    ml_hi = df[["ml_h", "ml_a"]].max(axis=1)
    ml_lo = df[["ml_h", "ml_a"]].min(axis=1)
    pl_bad = (df[["pl_h", "pl_a"]].abs().max(axis=1) > 600) if "pl_h" in df else False
    tot_bad = ((df.tot_line < 4.5) | (df.tot_line > 7.5)) if "tot_line" in df else False
    live = (ml_hi >= 700) | (ml_lo <= -1000) | pl_bad | tot_bad
    dates = pd.to_datetime(df.game_date)
    bad = np.sort(dates[live.fillna(False)].unique())
    drop = pd.Series(False, index=df.index)
    if len(bad):
        start = prev = pd.Timestamp(bad[0])
        spans = []
        for d in map(pd.Timestamp, bad[1:]):
            if (d - prev).days > 7:
                spans.append((start, prev))
                start = d
            prev = d
        spans.append((start, prev))
        for a, b in spans:
            drop |= (dates >= a) & (dates <= b)
    df.loc[drop, [c for c in ODDS_COLS if c in df]] = np.nan
    df.loc[drop, "odds_dropped"] = True
    if drop.any():
        log(f"dropped ESPN lines on {dates[drop].dt.date.nunique()} dates ({int(drop.sum())} games) "
            "that look like in-game snapshots")
    return df


def market_frame(df: pd.DataFrame, mkt: str) -> pd.DataFrame:
    """One row per game for a market: model P(side A), market no-vig P(side A), prices, result."""
    marg = df[[f"m{x}" for x in MARGINS]].values
    tot = df[[f"t{x}" for x in TOTALS]].values
    margin = (df.h_final - df.a_final).values
    total = (df.h_final + df.a_final).values
    if mkt == "ml":
        ok = df.ml_h.notna().values if "ml_h" in df else np.zeros(len(df), bool)
        pa, push = df.p_home.values, np.zeros(len(df))
        price_a, price_b = df.get("ml_h"), df.get("ml_a")
        res = np.where(margin > 0, 1.0, 0.0)
        line = np.full(len(df), np.nan)
        open_a, open_b = df.get("ml_h_open"), df.get("ml_a_open")
        name_a, name_b = df.home.values, df.away.values
    elif mkt == "pl":
        ok = df.pl_h.notna().values if "pl_h" in df else np.zeros(len(df), bool)
        line = df.get("pl_line_h", pd.Series(np.nan, index=df.index)).fillna(-1.5).values
        pa = np.array([marg[i, MARGINS > -line[i]].sum() for i in range(len(df))])
        push = np.zeros(len(df))
        price_a, price_b = df.get("pl_h"), df.get("pl_a")
        res = np.where(margin + line > 0, 1.0, 0.0)
        open_a = open_b = None
        name_a = [f"{h} {l:+.1f}" for h, l in zip(df.home, line)]
        name_b = [f"{a} {-l:+.1f}" for a, l in zip(df.away, line)]
    else:
        ok = df.over.notna().values if "over" in df else np.zeros(len(df), bool)
        line = df.get("tot_line", pd.Series(np.nan, index=df.index)).fillna(6.0).values
        gt = np.array([tot[i, TOTALS > line[i]].sum() for i in range(len(df))])
        eq = np.array([tot[i, TOTALS == line[i]].sum() if float(line[i]).is_integer() else 0.0 for i in range(len(df))])
        pa, push = gt, eq
        price_a, price_b = df.get("over"), df.get("under")
        res = np.where(total > line, 1.0, np.where(total == line, 0.5, 0.0))
        open_a = open_b = None
        name_a = [f"Over {l:g}" for l in line]
        name_b = [f"Under {l:g}" for l in line]
    f = pd.DataFrame({"game_id": df.game_id.values, "season": df.season.values, "date": df.game_date.values,
                      "game": [f"{a} @ {h}" for h, a in zip(df.home, df.away)],
                      "side_a": name_a, "side_b": name_b, "line": line,
                      "p_model_a": pa, "p_push": push, "res_a": res})
    f["price_a"] = price_a.values if price_a is not None else np.nan
    f["price_b"] = price_b.values if price_b is not None else np.nan
    f["open_a"] = open_a.values if open_a is not None else np.nan
    f["open_b"] = open_b.values if open_b is not None else np.nan
    f = f[ok].copy()
    nv = np.array([novig_two_way(a, b)[0] for a, b in zip(f.price_a, f.price_b)])
    f["p_mkt_a"] = nv
    # model probability conditional on no push (what the two-way market prices)
    f["p_model_c"] = np.clip(f.p_model_a / (1 - f.p_push).clip(lower=1e-6), 1e-4, 1 - 1e-4)
    if f.open_a.notna().any():
        f["p_open_a"] = [novig_two_way(a, b)[0] if pd.notna(a) and pd.notna(b) else np.nan
                         for a, b in zip(f.open_a, f.open_b)]
    else:
        f["p_open_a"] = np.nan
    return f


# ---------------- accuracy ----------------

def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_w(f: pd.DataFrame):
    """Max-likelihood w (and its standard error) in logit(p) = logit(mkt) + w*(logit(model) - logit(mkt))."""
    y = f.res_a.values
    keep = (y == 0) | (y == 1)
    a, b, y = logit(f.p_mkt_a.values[keep]), (logit(f.p_model_c.values[keep]) - logit(f.p_mkt_a.values[keep])), y[keep]
    w = 0.0
    for _ in range(50):
        p = sigmoid(a + w * b)
        g = np.sum((y - p) * b)
        h = np.sum(p * (1 - p) * b * b)
        if h <= 0:
            break
        step = g / h
        w += step
        if abs(step) < 1e-8:
            break
    p = sigmoid(a + w * b)
    se = 1 / np.sqrt(max(np.sum(p * (1 - p) * b * b), 1e-12))
    return float(w), float(se)


def accuracy(f: pd.DataFrame, w: float, rng) -> dict:
    y = f.res_a.values
    keep = (y == 0) | (y == 1)
    y = y[keep]
    pm, pk = f.p_mkt_a.values[keep], f.p_model_c.values[keep]
    pa = sigmoid(logit(pm) + w * (logit(pk) - logit(pm)))
    l_m, l_k, l_a = ll(y, pm), ll(y, pk), ll(y, pa)
    d = l_a - l_m
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)] if len(d) > 30 else [np.nan]
    return {"n": int(len(y)), "ll_market": float(l_m.mean()), "ll_model": float(l_k.mean()),
            "ll_anchored": float(l_a.mean()), "anchored_minus_market": float(d.mean()),
            "ci95": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))]}


# ---------------- rules ----------------

def add_evs(f: pd.DataFrame, w: float) -> pd.DataFrame:
    f = f.copy()
    pm = f.p_mkt_a.values
    pk = f.p_model_c.values
    f["p_anc_a"] = sigmoid(logit(pm) + w * (logit(pk) - logit(pm)))
    nopush = 1 - f.p_push.values
    for side, sgn in (("a", 1), ("b", -1)):
        price = f[f"price_{side}"].values
        pure = pk if side == "a" else 1 - pk
        anc = f.p_anc_a.values if side == "a" else 1 - f.p_anc_a.values
        f[f"ev_pure_{side}"] = [ev(p * q, 1 - q, pr) for p, q, pr in zip(pure, nopush, price)]
        f[f"ev_anc_{side}"] = [ev(p * q, 1 - q, pr) for p, q, pr in zip(anc, nopush, price)]
    return f


def apply_rule(f: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Pick at most one side per game; flat 1u; graded at the closing price."""
    rows = []
    for side in ("a", "b"):
        ok = np.ones(len(f), bool)
        if rule["anc"] is not None:
            ok &= f[f"ev_anc_{side}"].values >= rule["anc"]
        if rule["pure"] is not None:
            ok &= f[f"ev_pure_{side}"].values >= rule["pure"]
        # pure model must lean the same way as the bet
        lean = (f.p_model_c.values - f.p_mkt_a.values) * (1 if side == "a" else -1)
        ok &= lean > 0
        if rule.get("plus_only"):
            ok &= f[f"side_{side}"].astype(str).str.contains(r"\+1\.5").values
        b = f[ok].copy()
        b["side"] = b[f"side_{side}"]
        b["price"] = b[f"price_{side}"]
        b["ev_pure"] = b[f"ev_pure_{side}"]
        b["ev_anc"] = b[f"ev_anc_{side}"]
        r = b.res_a.values if side == "a" else 1 - b.res_a.values
        b["result"] = np.where(r == 1, "W", np.where(r == 0, "L", "P"))
        b["p_mkt"] = b.p_mkt_a if side == "a" else 1 - b.p_mkt_a
        b["p_model"] = b.p_model_c if side == "a" else 1 - b.p_model_c
        b["p_open"] = b.p_open_a if side == "a" else 1 - b.p_open_a
        rows.append(b)
    bets = pd.concat(rows).sort_values("ev_anc", ascending=False).drop_duplicates("game_id")
    dec = np.where(bets.price >= 100, 1 + bets.price / 100, 1 + 100 / -bets.price)
    bets["profit"] = np.where(bets.result == "W", dec - 1, np.where(bets.result == "L", -1.0, 0.0))
    return bets.sort_values("date")


def summary(b: pd.DataFrame) -> dict:
    if len(b) == 0:
        return {"bets": 0, "w": 0, "l": 0, "p": 0, "roi": None, "se": None, "units": 0.0}
    n = len(b)
    return {"bets": n, "w": int((b.result == "W").sum()), "l": int((b.result == "L").sum()),
            "p": int((b.result == "P").sum()), "units": float(b.profit.sum()),
            "roi": float(b.profit.mean()), "se": float(b.profit.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
            "avg_price": float(b.price.median())}


# ---------------- edge-idea tests ----------------

def offset_test(y, base_logit, x):
    """Logistic regression y ~ offset(base) + beta*x. Returns beta, se, z."""
    m = np.isfinite(x) & np.isfinite(base_logit) & ((y == 0) | (y == 1))
    y, a, x = y[m], base_logit[m], x[m]
    if len(y) < 200 or np.std(x) == 0:
        return {"n": int(len(y)), "beta": None, "se": None, "z": None}
    beta = 0.0
    for _ in range(50):
        p = sigmoid(a + beta * x)
        g, h = np.sum((y - p) * x), np.sum(p * (1 - p) * x * x)
        step = g / h
        beta += step
        if abs(step) < 1e-9:
            break
    p = sigmoid(a + beta * x)
    se = 1 / np.sqrt(np.sum(p * (1 - p) * x * x))
    return {"n": int(len(y)), "beta": float(beta), "se": float(se), "z": float(beta / se)}


def hypotheses(ml: pd.DataFrame, pred: pd.DataFrame, fit_s, val_s) -> list[dict]:
    d = ml.merge(pred[["game_id", "h_luck20", "a_luck20", "h_rest", "a_rest", "h_backup", "a_backup",
                       "h_miss", "a_miss"]], on="game_id")
    y = d.res_a.values
    base = logit(d.p_mkt_a.values)
    tests = [
        ("Luck regression", "Home minus away (goals − xG) differential, last 20 games, per 10 goals. "
         "Negative = the market overrates teams on a lucky run.", (d.h_luck20 - d.a_luck20).values / 10),
        ("Back-to-backs", "Away team on a back-to-back minus home team on one. "
         "Positive = the market underrates fatigue.", ((d.a_rest <= 1).astype(float) - (d.h_rest <= 1).astype(float)).values),
        ("Backup goalies", "Away backup starting minus home backup starting. "
         "Positive = the market underrates the backup drop-off.", (d.a_backup - d.h_backup).values),
        ("Missing regulars", "Away minus home ice-time share of regulars out tonight (1.0 ≈ two to three "
         "regulars). Positive = the market underrates missing players.", (d.a_miss - d.h_miss).fillna(0).values),
        ("Favorite/underdog pricing", "Calibration of the close itself (log-odds). "
         "Negative = favorites are overpriced and underdogs are value.", base),
        ("Model edge (pure)", "Model log-odds minus market. Positive = the model adds information.",
         logit(d.p_model_c.values) - base),
    ]
    out = []
    for name, desc, x in tests:
        row = {"name": name, "desc": desc}
        for tag, ss in (("fit", fit_s), ("valid", val_s)):
            m = d.season.isin(ss).values
            row[tag] = offset_test(y[m], base[m], x[m])
        out.append(row)
    return out


# ---------------- calibration of alt lines ----------------

def calibration(pred: pd.DataFrame, seasons) -> list[dict]:
    p = pred[pred.season.isin(seasons)]
    marg = p[[f"m{x}" for x in MARGINS]].values
    tot = p[[f"t{x}" for x in TOTALS]].values
    margin = (p.h_final - p.a_final).values
    total = (p.h_final + p.a_final).values
    events = {
        "Home wins by 2+ (home −1.5)": (marg[:, MARGINS >= 2].sum(1), margin >= 2),
        "Home wins by 3+ (home −2.5)": (marg[:, MARGINS >= 3].sum(1), margin >= 3),
        "Away wins by 2+ (away −1.5)": (marg[:, MARGINS <= -2].sum(1), margin <= -2),
        "Away wins by 3+ (away −2.5)": (marg[:, MARGINS <= -3].sum(1), margin <= -3),
        "Goes to OT/SO": (p.p_reg_tie.values, p.went_ot.values == 1),
        "Total 5 or fewer (Under 5.5)": (tot[:, TOTALS <= 5].sum(1), total <= 5),
        "Total 7+ (Over 6.5)": (tot[:, TOTALS >= 7].sum(1), total >= 7),
        "Total 8+ (Over 7.5)": (tot[:, TOTALS >= 8].sum(1), total >= 8),
        "Total 4 or fewer (Under 4.5)": (tot[:, TOTALS <= 4].sum(1), total <= 4),
    }
    out = []
    for name, (pp, hit) in events.items():
        bins = pd.qcut(pp, 5, labels=False, duplicates="drop")
        lo_hi = pd.DataFrame({"p": pp, "h": hit, "b": bins}).groupby("b").agg(pred=("p", "mean"), act=("h", "mean"))
        out.append({"event": name, "pred": float(pp.mean()), "actual": float(hit.mean()), "n": int(len(pp)),
                    "brier": float(np.mean((pp - hit) ** 2)), "lowest_fifth": lo_hi.iloc[0].tolist(),
                    "highest_fifth": lo_hi.iloc[-1].tolist()})
    return out


# ---------------- data health ----------------

def data_health(df: pd.DataFrame) -> list[dict]:
    rows = []
    for s, g in df.groupby("season"):
        n = len(g)
        pct = lambda c: float(g[c].notna().mean()) if c in g else 0.0
        rows.append({"season": int(s), "games": n, "ml": pct("ml_h"), "pl": pct("pl_h"), "tot": pct("over"),
                     "open": pct("ml_h_open"), "dropped": int(g.odds_dropped.sum()) if "odds_dropped" in g else 0,
                     "pl_fixed": int(g.pl_fixed.sum()) if "pl_fixed" in g else 0,
                     "provider": (g.provider.mode().iloc[0] if "provider" in g and g.provider.notna().any() else "—")})
    return rows


# ---------------- market + signals model (moneyline) ----------------

def signal_matrix(ml: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    d = ml.merge(pred[["game_id", "h_luck20", "a_luck20", "h_rest", "a_rest", "h_miss", "a_miss"]], on="game_id")
    X = np.column_stack([
        (d.a_rest <= 1).astype(float) - (d.h_rest <= 1).astype(float),
        ((d.h_luck20 - d.a_luck20) / 10).fillna(0),
        (d.a_miss - d.h_miss).fillna(0),
    ])
    return d, X


def fit_offset_logit(y, a, X):
    """Multivariable logistic regression with the market log-odds as a fixed offset."""
    keep = (y == 0) | (y == 1)
    y, a, X = y[keep], a[keep], X[keep]
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = sigmoid(a + X @ b)
        g = X.T @ (y - p)
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-9:
            break
    p = sigmoid(a + X @ b)
    H = (X * (p * (1 - p))[:, None]).T @ X
    se = np.sqrt(np.diag(np.linalg.inv(H + 1e-9 * np.eye(X.shape[1]))))
    return b, se


def signals_model(ml: pd.DataFrame, pred: pd.DataFrame, fit_s, val_s, live) -> tuple[dict, list]:
    d, X = signal_matrix(ml, pred)
    y = d.res_a.values
    a = logit(d.p_mkt_a.values)
    fm, vm = d.season.isin(fit_s).values, d.season.isin(val_s).values
    beta, se = fit_offset_logit(y[fm], a[fm], X[fm])
    bv, sev = fit_offset_logit(y[vm], a[vm], X[vm]) if vm.sum() > 300 else (np.full(3, np.nan), np.full(3, np.nan))
    d["p_sig_a"] = sigmoid(a + X @ beta)              # coefficients from the fit seasons only
    rules, bets = {}, []
    for rk, rule in SIGNAL_RULES.items():
        rows = []
        for side in ("a", "b"):
            p = d.p_sig_a.values if side == "a" else 1 - d.p_sig_a.values
            e = np.array([ev(pp, 0.0, pr) for pp, pr in zip(p, d[f"price_{side}"].values)])
            b = d[e >= rule["ev"]].copy()
            b["side"], b["price"], b["ev_anc"] = b[f"side_{side}"], b[f"price_{side}"], e[e >= rule["ev"]]
            r = b.res_a.values if side == "a" else 1 - b.res_a.values
            b["result"] = np.where(r == 1, "W", "L")
            b["p_mkt"] = b.p_mkt_a if side == "a" else 1 - b.p_mkt_a
            b["p_model"] = b.p_sig_a if side == "a" else 1 - b.p_sig_a
            b["ev_pure"] = np.nan
            rows.append(b)
        b = pd.concat(rows).sort_values("ev_anc", ascending=False).drop_duplicates("game_id").sort_values("date")
        dec = np.where(b.price >= 100, 1 + b.price / 100, 1 + 100 / -b.price)
        b["profit"] = np.where(b.result == "W", dec - 1, -1.0)
        rules[rk] = {tag: summary(b[b.season.isin(ss)]) for tag, ss in (("fit", fit_s), ("valid", val_s), ("live", live))}
        b["rule"], b["market"] = rk, "ml"
        bets.append(b)
    info = {"signals": [{"name": n, "fit_beta": float(beta[i]), "fit_se": float(se[i]),
                         "valid_beta": float(bv[i]), "valid_se": float(sev[i])} for i, (_, n) in enumerate(SIGNALS)],
            "rules": rules}
    return info, bets


# ---------------- candidates, verdict, live tracker ----------------

def combine(a: dict, b: dict) -> dict:
    """Pool two period summaries into one ROI, standard error and z."""
    n = a["bets"] + b["bets"]
    if not n or a["roi"] is None or b["roi"] is None or a["se"] is None or b["se"] is None:
        return {"bets": n, "roi": None, "se": None, "z": None}
    roi = (a["roi"] * a["bets"] + b["roi"] * b["bets"]) / n
    var = ((a["se"] * a["bets"]) ** 2 + (b["se"] * b["bets"]) ** 2) / n ** 2
    se = float(np.sqrt(var))
    return {"bets": n, "roi": float(roi), "se": se, "z": float(roi / se) if se else None}


def judge(fit: dict, valid: dict, live: dict, posthoc: bool) -> tuple[str, dict]:
    c = combine(fit, valid)
    both = (fit["roi"] or -1) > 0 and (valid["roi"] or -1) > 0
    z = c["z"] or 0
    live_ok = live["bets"] >= LIVE_MIN and (live["roi"] or -1) > 0
    if both and z >= PROVEN_Z and (not posthoc or live_ok):
        return "PROVEN", c
    if both and z >= PROMISING_Z:
        return "PROMISING", c
    return "NO EDGE", c


def candidates(out: dict) -> list[dict]:
    cands = []
    for mkt, m in out["markets"].items():
        if m.get("status") != "ok":
            continue
        if m.get("pick"):
            r = m["rules"][m["pick"]]
            cands.append({"market": mkt, "rule": m["pick"], "label": RULES[m["pick"]]["label"], "posthoc": False, **r})
        for rk, r in m.get("extra_rules", {}).items():
            lab = PL_DOG_RULES.get(rk, {}).get("label", rk)
            cands.append({"market": mkt, "rule": rk, "label": lab, "posthoc": True, **r})
    if out.get("signals"):
        for rk, r in out["signals"]["rules"].items():
            cands.append({"market": "ml", "rule": rk, "label": SIGNAL_RULES[rk]["label"], "posthoc": True, **r})
    for c in cands:
        c["status"], c["combined"] = judge(c["fit"], c["valid"], c["live"], c["posthoc"])
    return cands


def live_tracker(bets: pd.DataFrame, cands: list[dict], live) -> list[dict]:
    out = []
    for c in cands:
        b = bets[(bets.market == c["market"]) & (bets.rule == c["rule"]) & bets.season.isin(live)]
        if len(b) == 0:
            continue
        last = b.sort_values("date").tail(10)
        out.append({"market": c["market"], "rule": c["rule"], "label": c["label"], "record": summary(b),
                    "last": [{"date": str(r.date)[:10], "game": r.game, "side": r.side, "price": float(r.price),
                              "result": r.result, "profit": float(r.profit)} for r in last.itertuples()]})
    return out


# ---------------- main ----------------

def choose_periods(df: pd.DataFrame):
    cov = df.groupby("season").apply(lambda g: g.ml_h.notna().mean() if "ml_h" in g else 0.0)
    with_odds = [int(s) for s, c in cov.items() if c >= 0.5 and s != current_season()]
    fit = [s for s in FIT_SEASONS if s in with_odds]
    val = [s for s in VALID_SEASONS if s in with_odds]
    note = None
    if len(fit) < 4 and 2021 in with_odds:
        # ESPN lines start late: use 2020-21 for choosing rules too (not for fitting the goal model)
        fit = sorted(set(fit) | {2021})
        note = (f"ESPN lines start in {with_odds[0] - 1}-{str(with_odds[0])[2:]}, so rules are chosen on "
                f"{fit[0] - 1}-{str(fit[0])[2:]} to {fit[-1] - 1}-{str(fit[-1])[2:]}, including 2020-21 "
                "(the goal model itself still skips 2020-21).")
    if len(fit) < 2 and len(with_odds) >= 3:
        # ESPN lines don't reach back far enough: split the seasons that do have lines
        half = len(with_odds) // 2
        fit, val = with_odds[:half], with_odds[half:]
        note = (f"ESPN only has lines for {with_odds[0]}–{with_odds[-1]}, so rules were chosen on "
                f"{fit[0]}–{fit[-1]} and checked on {val[0]}–{val[-1]}.")
    return fit, val, note


def run(seasons) -> dict:
    rng = np.random.default_rng(7)
    df = load(seasons)
    pred = pd.read_parquet(DATA / "predictions.parquet")
    fit_s, val_s, note = choose_periods(df)
    live = [current_season()]
    import datetime as _dt
    out = {"built": _dt.date.today().isoformat(), "periods": {"fit": fit_s, "valid": val_s, "live": live, "note": note},
           "health": data_health(df), "markets": {}}
    all_bets = []
    for mkt in MARKETS:
        f = market_frame(df, mkt)
        if len(f) < 200 or not fit_s:
            out["markets"][mkt] = {"status": "no lines", "n": int(len(f))}
            continue
        w, se = fit_w(f[f.season.isin(fit_s)])
        w_val, se_val = fit_w(f[f.season.isin(val_s)]) if f.season.isin(val_s).sum() > 200 else (None, None)
        w_use = float(np.clip(w, 0, 1))     # blend weight on the model can't be < 0 or > 1
        f = add_evs(f, w_use)
        acc = {tag: accuracy(f[f.season.isin(ss)], w_use, rng) for tag, ss in
               (("fit", fit_s), ("valid", val_s), ("live", live)) if f.season.isin(ss).sum() > 30}
        rules = {}
        for rk, rule in RULES.items():
            b = apply_rule(f, rule)
            rules[rk] = {tag: summary(b[b.season.isin(ss)]) for tag, ss in
                         (("fit", fit_s), ("valid", val_s), ("live", live))}
            b["rule"], b["market"] = rk, mkt
            all_bets.append(b)
        extra = {}
        if mkt == "pl":
            for rk, rule in PL_DOG_RULES.items():
                b = apply_rule(f, rule)
                extra[rk] = {tag: summary(b[b.season.isin(ss)]) for tag, ss in
                             (("fit", fit_s), ("valid", val_s), ("live", live))}
                b["rule"], b["market"] = rk, mkt
                all_bets.append(b)
            # no-model baseline: every +1.5 underdog at the close
            rows = []
            for side in ("a", "b"):
                b = f[f[f"side_{side}"].astype(str).str.contains(r"\+1\.5")].copy()
                r = b.res_a.values if side == "a" else 1 - b.res_a.values
                pr = b[f"price_{side}"].values
                dec = np.where(pr >= 100, 1 + pr / 100, 1 + 100 / -pr)
                b["profit"] = np.where(r == 1, dec - 1, -1.0)
                b["result"] = np.where(r == 1, "W", "L")
                b["price"] = pr
                rows.append(b)
            base = pd.concat(rows)
            baseline = {tag: summary(base[base.season.isin(ss)]) for tag, ss in
                        (("fit", fit_s), ("valid", val_s), ("live", live))}
        elig = {k: v for k, v in rules.items() if v["fit"]["bets"] >= MIN_BETS and v["fit"]["roi"] is not None}
        pick = max(elig, key=lambda k: elig[k]["fit"]["roi"]) if elig else None
        on = bool(pick and rules[pick]["fit"]["roi"] > 0 and (rules[pick]["valid"]["roi"] or -1) > 0)
        # model CLV (needs ESPN opening lines)
        clv = None
        if f.p_open_a.notna().sum() > 200 and pick:
            b = apply_rule(f, RULES[pick])
            b = b[b.p_open.notna()]
            if len(b) > 50:
                clv = {"bets": int(len(b)), "toward": float((b.p_mkt > b.p_open).mean()),
                       "avg_move_pts": float((b.p_mkt - b.p_open).mean() * 100)}
        out["markets"][mkt] = {"status": "ok", "w": w, "w_se": se, "w_used": w_use, "w_valid": w_val, "w_valid_se": se_val,
                               "accuracy": acc, "rules": rules, "pick": pick, "on": on, "clv": clv,
                               "n": int(len(f)), "extra_rules": extra}
        if mkt == "pl":
            out["markets"][mkt]["baseline_plus"] = baseline
        if mkt == "ml":
            out["hypotheses"] = hypotheses(f, pred, fit_s, val_s)
            out["signals"], sbets = signals_model(f, pred, fit_s, val_s, live)
            all_bets += sbets
        log(f"{MARKETS[mkt]}: w={w:.3f}±{se:.3f}, pick {pick}, {'ON' if on else 'OFF'}")
    out["calibration"] = calibration(pred, val_s or VALID_SEASONS)
    out["candidates"] = candidates(out)
    out["verdict"] = verdict(out)
    if all_bets:
        cols = ["market", "rule", "season", "date", "game", "side", "price", "p_model", "p_mkt", "ev_pure",
                "ev_anc", "result", "profit"]
        allb = pd.concat(all_bets)[cols]
        allb.to_csv(REPORTS / "backtest_bets.csv.gz", index=False, compression="gzip")
        out["live_tracker"] = live_tracker(allb, out["candidates"], live)
    write_json(DATA / "backtest.json", out)
    from report import write_report
    write_report(out)
    return out


def verdict(out: dict) -> dict:
    """PASS needs a PROVEN rule: profitable in fit AND validation, pooled z >= 2.5, and for ideas found
    by looking at earlier results, also profitable live on 50+ bets. Accuracy alone never passes."""
    ml = out["markets"].get("ml", {})
    if ml.get("status") != "ok":
        return {"result": "NO DATA", "why": "ESPN moneylines were not found for enough games; see Data health."}
    acc = ml["accuracy"].get("valid") or {}
    sig = bool(acc and acc["ci95"][1] < 0)
    cands = out.get("candidates", [])
    proven = [c for c in cands if c["status"] == "PROVEN"]
    promising = [c for c in cands if c["status"] == "PROMISING"]
    name = lambda c: f"{MARKETS[c['market']]} {c['rule']} ({c['label']})"
    why = [("The anchored model is significantly more accurate than the closing moneyline on validation."
            if sig else "The anchored model is not significantly more accurate than the closing moneyline "
            f"on validation (difference {acc.get('anchored_minus_market', float('nan')):+.4f}, "
            "95% CI includes zero).")]
    if proven:
        res = "PASS"
        why.append("Proven edge: " + "; ".join(name(c) for c in proven) + ".")
    elif promising:
        res = "BORDERLINE"
        why.append("Promising but not proven: " + "; ".join(
            f"{name(c)}, pooled {c['combined']['roi'] * 100:+.1f}% (z {c['combined']['z']:.1f})" for c in promising)
            + ". These need more live bets.")
    else:
        res = "FAIL"
        why.append("No rule is profitable in both periods with a pooled z of 1.5 or more.")
    return {"result": res, "why": " ".join(why), "significant": sig,
            "proven": [name(c) for c in proven], "promising": [name(c) for c in promising]}


if __name__ == "__main__":
    import argparse
    from common import parse_seasons
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default=None)
    run(parse_seasons(ap.parse_args().seasons))
