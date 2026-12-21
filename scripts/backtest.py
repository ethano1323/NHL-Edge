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

from common import (DATA, FIT_SEASONS, HIST, REPORTS, VALID_SEASONS, current_season, ev, log, logit,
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
MARKETS = {"ml": "Moneyline", "pl": "Puck line ±1.5", "tot": "Totals"}
MIN_BETS = 150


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
    return p.merge(o, on="game_id", how="left")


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
    d = ml.merge(pred[["game_id", "h_luck20", "a_luck20", "h_rest", "a_rest", "h_backup", "a_backup"]], on="game_id")
    y = d.res_a.values
    base = logit(d.p_mkt_a.values)
    tests = [
        ("Luck regression", "Home minus away (goals − xG) differential, last 20 games, per 10 goals. "
         "Negative = the market overrates teams on a lucky run.", (d.h_luck20 - d.a_luck20).values / 10),
        ("Back-to-backs", "Away team on a back-to-back minus home team on one. "
         "Positive = the market underrates fatigue.", ((d.a_rest <= 1).astype(float) - (d.h_rest <= 1).astype(float)).values),
        ("Backup goalies", "Away backup starting minus home backup starting. "
         "Positive = the market underrates the backup drop-off.", (d.a_backup - d.h_backup).values),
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
                     "open": pct("ml_h_open"),
                     "provider": (g.provider.mode().iloc[0] if "provider" in g and g.provider.notna().any() else "—")})
    return rows


# ---------------- main ----------------

def choose_periods(df: pd.DataFrame):
    cov = df.groupby("season").apply(lambda g: g.ml_h.notna().mean() if "ml_h" in g else 0.0)
    with_odds = [int(s) for s, c in cov.items() if c >= 0.5 and s != current_season()]
    fit = [s for s in FIT_SEASONS if s in with_odds]
    val = [s for s in VALID_SEASONS if s in with_odds]
    note = None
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
    out = {"periods": {"fit": fit_s, "valid": val_s, "live": live, "note": note},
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
                               "n": int(len(f))}
        if mkt == "ml":
            out["hypotheses"] = hypotheses(f, pred, fit_s, val_s)
        log(f"{MARKETS[mkt]}: w={w:.3f}±{se:.3f}, pick {pick}, {'ON' if on else 'OFF'}")
    out["calibration"] = calibration(pred, val_s or VALID_SEASONS)
    out["verdict"] = verdict(out)
    if all_bets:
        cols = ["market", "rule", "season", "date", "game", "side", "price", "p_model", "p_mkt", "ev_pure",
                "ev_anc", "result", "profit"]
        pd.concat(all_bets)[cols].to_csv(REPORTS / "backtest_bets.csv.gz", index=False, compression="gzip")
    write_json(DATA / "backtest.json", out)
    from report import write_report
    write_report(out)
    return out


def verdict(out: dict) -> dict:
    ml = out["markets"].get("ml", {})
    if ml.get("status") != "ok":
        return {"result": "NO DATA", "why": "ESPN moneylines were not found for enough games; see Data health."}
    acc = ml["accuracy"].get("valid")
    beats = bool(acc and acc["anchored_minus_market"] < 0)
    sig = bool(acc and acc["ci95"][1] < 0)
    profitable = [MARKETS[k] for k, v in out["markets"].items() if v.get("on")]
    if beats and profitable:
        res = "PASS"
    elif beats or profitable:
        res = "BORDERLINE"
    else:
        res = "FAIL"
    why = []
    vs = out["periods"]["valid"]
    per = f"{vs[0] - 1}-{str(vs[0])[2:]} to {vs[-1] - 1}-{str(vs[-1])[2:]}" if vs else "validation"
    why.append((f"The anchored model beat the closing moneyline on {per} log loss"
                + (" (95% CI excludes zero)." if sig else " (but the 95% CI includes zero).")) if beats
               else f"The anchored model did not beat the closing moneyline on {per} log loss.")
    why.append(("Profitable in both periods: " + ", ".join(profitable) + ".") if profitable
               else "No market's chosen rule was profitable in both periods.")
    return {"result": res, "why": " ".join(why), "beats_close": beats, "significant": sig, "markets_on": profitable}


if __name__ == "__main__":
    import argparse
    from common import parse_seasons
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default=None)
    run(parse_seasons(ap.parse_args().seasons))
