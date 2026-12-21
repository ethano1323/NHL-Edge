"""The goal model: pre-game inputs -> a full final-score distribution -> prices for every market.

1. Poisson regression (one row per team per game) predicts each team's regulation goals
   excluding empty-net goals (lambda). Core inputs: expected xG for that matchup, the opposing
   starter's goals saved above expected, home ice. Extra inputs are kept only if they improve
   leave-one-season-out accuracy on the fit seasons.
2. Two Poisson distributions are reshaped so ties and one-goal games happen as often as they
   really do (trailing teams pull the goalie and tie it late): factors k0 (ties) and k1 (1-goal games).
3. Overtime/shootout: the stronger team (by lambda) wins a little more than half.
4. Empty-net goals: when one team leads by 1, 2 or 3+, the chance it adds 0, 1 or 2 empty-netters
   is taken from the previous two seasons (it has roughly doubled since 2014).
Steps 2-4 are re-estimated for each season from the two seasons before it, so nothing leaks.

Output: data/predictions.parquet with lambdas, P(home win incl. OT), and margin/total distributions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression, PoissonRegressor

from common import DATA, FIT_SEASONS, log, write_json

G = 13                       # 0..12 base goals per team
MARGINS = np.arange(-16, 17)
TOTALS = np.arange(0, 33)
CORE = ["log_xexp", "opp_gsax", "home"]
CANDIDATES = ["log_league", "log_gexp", "opp_log_xexp", "opp_log_gexp", "miss", "opp_miss", "b2b", "opp_b2b", "opp_g_new", "playoff"]
MIN_GAIN = 0.0002            # mean Poisson deviance a candidate must cut to be kept


def league_level(f: pd.DataFrame) -> pd.Series:
    """League non-empty-net regulation goals per team-game over the previous ~300 games (scoring trend)."""
    base = ((f.h_reg - f.h_reg_en) + (f.a_reg - f.a_reg_en)) / 2
    daily = pd.DataFrame({"d": pd.to_datetime(f.game_date), "g": base}).groupby("d").g.agg(["sum", "count"])
    roll = daily.rolling(25, min_periods=5).sum().shift(1)      # 25 game days ~ 300 games, before today
    lvl = (roll["sum"] / roll["count"]).reindex(pd.to_datetime(f.game_date)).values
    return pd.Series(lvl, index=f.index).fillna(base.mean())


def fit_rows(f: pd.DataFrame) -> pd.DataFrame:
    lg = np.log(league_level(f))
    rows = []
    for pre, op, home in (("h", "a", 1), ("a", "h", 0)):
        r = pd.DataFrame({
            "game_id": f.game_id, "season": f.season, "season_type": f.season_type, "home": home,
            "y": f[f"{pre}_reg"] - f[f"{pre}_reg_en"],
            "log_xexp": np.log(f[f"{pre}_xexp"]), "log_gexp": np.log(f[f"{pre}_gexp"]),
            "opp_log_xexp": np.log(f[f"{op}_xexp"]), "opp_log_gexp": np.log(f[f"{op}_gexp"]),
            "opp_gsax": f[f"{op}_g_gsax"].fillna(0) * 30,
            "b2b": (f[f"{pre}_rest"] <= 1).astype(float), "opp_b2b": (f[f"{op}_rest"] <= 1).astype(float),
            "opp_g_new": (f[f"{op}_g_exp"].fillna(0) < np.log1p(1500)).astype(float),
            "playoff": (f.season_type == "P").astype(float),
            "log_league": lg,
            "miss": f[f"{pre}_miss"].fillna(0), "opp_miss": f[f"{op}_miss"].fillna(0),
        })
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


def fit_mask(r: pd.DataFrame) -> np.ndarray:
    bubble = (r.season == 2020) & (r.season_type == "P")
    return (r.season.isin(FIT_SEASONS) & ~bubble).values


def mean_dev(y, mu):
    y = np.asarray(y, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / mu), 0)
    return float(np.mean(2 * (t - (y - mu))))


def loso(r: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Leave-one-season-out predictions for fit seasons; other seasons use a fit on all fit seasons."""
    m = fit_mask(r)
    pred = np.full(len(r), np.nan)
    X, y = r[cols].values, r.y.values
    for s in FIT_SEASONS:
        tr = m & (r.season.values != s)
        te = r.season.values == s
        pred[te] = PoissonRegressor(alpha=1e-6, max_iter=500).fit(X[tr], y[tr]).predict(X[te])
    rest = ~np.isin(r.season.values, FIT_SEASONS)
    model = PoissonRegressor(alpha=1e-6, max_iter=500).fit(X[m], y[m])
    pred[rest] = model.predict(X[rest])
    return pred, model


def select(r: pd.DataFrame):
    m = fit_mask(r)
    cols = list(CORE)
    base, _ = loso(r, cols)
    best = mean_dev(r.y.values[m], base[m])
    steps = [{"step": "core: " + ", ".join(cols), "deviance": round(best, 5)}]
    remaining = list(CANDIDATES)
    while remaining:
        trials = {}
        for c in remaining:
            p, _ = loso(r, cols + [c])
            trials[c] = mean_dev(r.y.values[m], p[m])
        c = min(trials, key=trials.get)
        gain = best - trials[c]
        steps.append({"step": f"try {c}", "deviance": round(trials[c], 5), "gain": round(gain, 5),
                      "kept": bool(gain >= MIN_GAIN)})
        if gain < MIN_GAIN:
            break
        cols.append(c)
        best = trials[c]
        remaining.remove(c)
    pred, model = loso(r, cols)
    return cols, pred, model, steps


# ---------------- matchup calibration ----------------

def split_logs(lh, la, dates):
    """Log-lambdas -> matchup difference d, matchup level c, and the recent league level of c."""
    d = (np.log(lh) - np.log(la)) / 2
    c = (np.log(lh) + np.log(la)) / 2
    daily = pd.DataFrame({"d": pd.to_datetime(dates), "c": c}).groupby("d").c.agg(["sum", "count"])
    roll = daily.rolling(25, min_periods=3).sum().shift(1)
    ref = (roll["sum"] / roll["count"]).reindex(pd.to_datetime(dates)).values
    ref = np.where(np.isfinite(ref), ref, c)
    return d, c, ref


def apply_calib(lh, la, dates, a, b):
    d, c, ref = split_logs(lh, la, dates)
    c2 = ref + b * (c - ref)
    d2 = (1 + a) * d
    return np.exp(c2 + d2), np.exp(c2 - d2)


A_GRID = np.round(np.arange(0.0, 0.61, 0.05), 2)     # margin stretch candidates
B_GRID = np.round(np.arange(0.4, 1.21, 0.1), 2)      # total shrink candidates


def _bll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


def calibrate(f: pd.DataFrame, lam_h, lam_a):
    """Matchup calibration chosen on real outcomes, leave-one-season-out on the fit seasons.

    a stretches the home-away difference (fixes win probabilities that sit too close to 50%),
    b shrinks matchup-specific totals toward the recent league level (fixes totals that swing too much).
    a is chosen on moneyline results, then b on Over 5.5 / Over 6.5 results. Non-fit seasons use
    the values chosen on all fit seasons.
    """
    dates = f.game_date.values
    seasons = f.season.values
    bubble = ((f.season == 2020) & (f.season_type == "P")).values
    fitm = f.season.isin(FIT_SEASONS).values & ~bubble
    win = f.home_win.values
    tot = (f.h_final + f.a_final).values
    structs = {s: structure_for(s, f, lam_h, lam_a) for s in np.unique(seasons)}

    def priced(a, b):
        h2, a2 = apply_calib(lam_h, lam_a, dates, a, b)
        ph, o55, o65 = np.zeros(len(f)), np.zeros(len(f)), np.zeros(len(f))
        for s in np.unique(seasons):
            m = seasons == s
            mg, tt, _, _ = distributions(h2[m], a2[m], structs[s])
            ph[m] = mg[:, MARGINS > 0].sum(1)
            o55[m] = tt[:, TOTALS >= 6].sum(1)
            o65[m] = tt[:, TOTALS >= 7].sum(1)
        return ph, o55, o65

    ll_a = {a: _bll(priced(a, 1.0)[0], win) for a in A_GRID}
    folds = list(FIT_SEASONS) + ["other"]
    pick_a = {}
    for s in folds:
        tr = fitm & ((seasons != s) if s != "other" else True)
        pick_a[s] = max(A_GRID, key=lambda a: ll_a[a][tr].sum())
    ll_b = {}
    for a in set(pick_a.values()):
        for b in B_GRID:
            _, o55, o65 = priced(a, b)
            ll_b[(a, b)] = _bll(o55, (tot >= 6).astype(float)) + _bll(o65, (tot >= 7).astype(float))
    out_h, out_a, params = lam_h.copy(), lam_a.copy(), {}
    for s in folds:
        tr = fitm & ((seasons != s) if s != "other" else True)
        te = (seasons == s) if s != "other" else ~f.season.isin(FIT_SEASONS).values
        a = pick_a[s]
        b = max(B_GRID, key=lambda bb: ll_b[(a, bb)][tr].sum())
        params[str(s)] = [float(a), float(b)]
        h2, a2 = apply_calib(lam_h, lam_a, dates, a, b)
        out_h[te], out_a[te] = h2[te], a2[te]
    return out_h, out_a, params


# ---------------- structural pieces (rolling, previous seasons only) ----------------

def base_probs(lh, la):
    k = np.arange(G)
    return poisson.pmf(k[None, :], lh[:, None]), poisson.pmf(k[None, :], la[:, None])


def fit_kappa(lh, la, yh, ya):
    ph, pa = base_probs(lh, la)
    joint = ph[:, :, None] * pa[:, None, :]
    d = np.abs(np.arange(G)[:, None] - np.arange(G)[None, :])
    P0 = (joint * (d == 0)).sum((1, 2))
    P1 = (joint * (d == 1)).sum((1, 2))
    n0 = np.sum(yh == ya)
    n1 = np.sum(np.abs(yh - ya) == 1)

    def nll(k):
        k0, k1 = np.exp(k)
        Z = 1 + (k0 - 1) * P0 + (k1 - 1) * P1
        return -(n0 * np.log(k0) + n1 * np.log(k1) - np.log(Z).sum())
    res = minimize(nll, [0.2, 0.0], method="Nelder-Mead")
    return [float(x) for x in np.exp(res.x)]


def fit_ot(lh, la, home_win):
    x = np.log(lh / la).reshape(-1, 1)
    m = LogisticRegression(C=1.0).fit(x, home_win)
    return [float(m.intercept_[0]), float(m.coef_[0, 0])]


def fit_eng(f: pd.DataFrame):
    """P(leader scores 0/1/2+ empty-netters | base lead of 1, 2, 3+)."""
    bh = f.h_reg - f.h_reg_en
    ba = f.a_reg - f.a_reg_en
    lead = (bh - ba)
    eng = np.where(lead > 0, f.h_reg_en, np.where(lead < 0, f.a_reg_en, 0))
    out = {}
    for d in (1, 2, 3):
        m = (np.abs(lead) == d) if d < 3 else (np.abs(lead) >= 3)
        k = np.clip(eng[m], 0, 2)
        cnt = np.bincount(k.astype(int), minlength=3) + 0.5
        out[d] = (cnt / cnt.sum()).tolist()
    return out


def structure_for(season: int, f: pd.DataFrame, lam_h, lam_a) -> dict:
    prev = f.season.isin([season - 1, season - 2]).values
    if prev.sum() < 1000:       # first seasons: use the earliest two available
        first = sorted(f.season.unique())[:2]
        prev = f.season.isin(first).values
    yh = (f.h_reg - f.h_reg_en).values[prev]
    ya = (f.a_reg - f.a_reg_en).values[prev]
    k0, k1 = fit_kappa(lam_h[prev], lam_a[prev], yh, ya)
    ot = f.went_ot.values[prev] == 1
    g, b = fit_ot(lam_h[prev][ot], lam_a[prev][ot], f.home_win.values[prev][ot])
    return {"k0": k0, "k1": k1, "ot": [g, b], "eng": fit_eng(f[prev])}


# ---------------- pricing ----------------

def distributions(lh, la, st: dict):
    """Margin (home - away) and total distributions for each game, OT/SO and empty-netters included."""
    n = len(lh)
    ph, pa = base_probs(lh, la)
    i = np.arange(G)[:, None]
    j = np.arange(G)[None, :]
    d = i - j
    kap = np.where(d == 0, st["k0"], np.where(np.abs(d) == 1, st["k1"], 1.0))
    joint = ph[:, :, None] * pa[:, None, :] * kap[None]
    joint /= joint.sum((1, 2), keepdims=True)
    p_ot_home = 1 / (1 + np.exp(-(st["ot"][0] + st["ot"][1] * np.log(lh / la))))
    marg = np.zeros((n, len(MARGINS)))
    tot = np.zeros((n, len(TOTALS)))
    m0 = MARGINS[0]
    for a in range(G):
        for b in range(G):
            p = joint[:, a, b]
            dd = a - b
            if dd == 0:
                marg[:, 1 - m0] += p * p_ot_home
                marg[:, -1 - m0] += p * (1 - p_ot_home)
                tot[:, min(2 * a + 1, TOTALS[-1])] += p
                continue
            kern = st["eng"][min(abs(dd), 3)]
            sgn = 1 if dd > 0 else -1
            for k, pk in enumerate(kern):
                mm = dd + sgn * k
                marg[:, int(np.clip(mm, MARGINS[0], MARGINS[-1])) - m0] += p * pk
                tot[:, min(a + b + k, TOTALS[-1])] += p * pk
    return marg, tot, joint, p_ot_home


def p_margin_over(marg, x):
    """P(home margin > x), P(== x) for a line on the home side: home -1.5 covers if margin > 1.5."""
    gt = marg[:, MARGINS > x].sum(1)
    eq = marg[:, MARGINS == x].sum(1) if float(x).is_integer() else np.zeros(len(marg))
    return gt, eq


def p_total_over(tot, x):
    gt = tot[:, TOTALS > x].sum(1)
    eq = tot[:, TOTALS == x].sum(1) if float(x).is_integer() else np.zeros(len(tot))
    return gt, eq


def run() -> pd.DataFrame:
    f = pd.read_parquet(DATA / "features.parquet").sort_values(["game_date", "game_id"]).reset_index(drop=True)
    f = f[f.h_xexp.notna() & f.a_xexp.notna()].reset_index(drop=True)
    r = fit_rows(f)
    cols, pred, model, steps = select(r)
    log(f"goal model inputs: {cols}")
    n = len(f)
    lam_h, lam_a, calib = calibrate(f, pred[:n], pred[n:])
    log(f"matchup calibration (all fit seasons): stretch {calib['other'][0]:+.2f}, total shrink {calib['other'][1]:.2f}")
    out = f[["game_id", "season", "season_type", "game_date", "home", "away", "h_final", "a_final",
             "h_reg", "a_reg", "h_reg_en", "a_reg_en", "went_ot", "home_win",
             "h_luck20", "a_luck20", "h_rest", "a_rest", "h_backup", "a_backup", "h_miss", "a_miss"]].copy()
    out["lam_h"], out["lam_a"] = lam_h, lam_a
    margs, tots, struct = [], [], {}
    out["p_reg_tie"] = np.nan
    for s in sorted(f.season.unique()):
        m = (f.season == s).values
        st = structure_for(s, f, lam_h, lam_a)
        struct[int(s)] = st
        mg, tt, jt, _ = distributions(lam_h[m], lam_a[m], st)
        out.loc[m, "p_reg_tie"] = np.trace(jt, axis1=1, axis2=2)
        margs.append(pd.DataFrame(mg, index=f.index[m], columns=[f"m{x}" for x in MARGINS]))
        tots.append(pd.DataFrame(tt, index=f.index[m], columns=[f"t{x}" for x in TOTALS]))
    out = pd.concat([out, pd.concat(margs), pd.concat(tots)], axis=1)
    mg = out[[f"m{x}" for x in MARGINS]].values
    out["p_home"] = mg[:, MARGINS > 0].sum(1)
    out.to_parquet(DATA / "predictions.parquet", index=False)
    write_json(DATA / "goal_model.json", {
        "inputs": cols, "coef": dict(zip(cols, model.coef_.tolist())), "intercept": float(model.intercept_),
        "selection": steps, "calibration": calib, "structure_by_season": struct})
    log(f"predictions: {len(out):,} games")
    return out


if __name__ == "__main__":
    run()
