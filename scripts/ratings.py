"""Pre-game team and goalie ratings, rebuilt as of each game date from earlier games only.

Team ratings (weighted ridge least squares, opponent- and home-adjusted, recent games weigh more):
  5v5 xG for / against per 60 (score- and venue-adjusted)
  power-play xG for per 60 / penalty-kill xG against per 60
  power-play minutes drawn / given
  non-empty-net goals for / against per 60 (a goals-based check on the xG view)
Each season starts from a regressed copy of last season's final ratings.

Goalie rating: goals saved above expected per unblocked shot, decayed over ~1.5 seasons and
shrunk toward average by 1,500 shots of "average" play.

Writes data/features.parquet: one row per game with every pre-game input plus the result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import DATA, FIT_SEASONS, HIST, log, parse_seasons

# name: (half-life days, prior weight in games, offseason carry-over, per-obs weight column)
SYSTEMS = {
    "x5": (90, 10.0, 0.60),
    "pp": (90, 1.8, 0.50),
    "pt": (120, 15.0, 0.50),
    "gl": (90, 20.0, 0.50),
}
GOALIE_HL, GOALIE_K = 500.0, 1500.0


# ---------------- per team-game aggregates ----------------

def score_venue_factors(shots: pd.DataFrame) -> dict:
    """xG weights that undo score effects (trailing teams out-shoot leaders) and home bias, 5v5 only."""
    s = shots[(shots.own_sk == 5) & (shots.opp_sk == 5) & (shots.empty_net == 0) & (shots.ot == 0)]
    lead = s["lead"].clip(-2, 2)
    f = {}
    for d in range(-2, 3):
        mine = s.xg[(lead == d)].sum()
        theirs = s.xg[(lead == -d)].sum()
        share = mine / (mine + theirs)
        f[d] = 0.5 / share
    home = s.xg[s.is_home == 1].sum() / s.xg.sum()
    return {"lead": f, "home": 0.5 / home, "away": 0.5 / (1 - home)}


def team_games(games: pd.DataFrame, shots: pd.DataFrame, fac: dict) -> pd.DataFrame:
    s = shots[(shots.empty_net == 0)].copy()
    ev5 = (s.own_sk == 5) & (s.opp_sk == 5) & (s.ot == 0)
    pp = (s.own_sk > s.opp_sk) & (s.opp_sk >= 3) & (s.own_sk <= 5)
    w = s["lead"].clip(-2, 2).map(fac["lead"]) * np.where(s.is_home == 1, fac["home"], fac["away"])
    s["xg5"] = np.where(ev5, s.xg * w, 0)
    s["g5"] = np.where(ev5, s.goal, 0)
    s["xgpp"] = np.where(pp, s.xg, 0)
    s["reg"] = 1 - s.ot
    agg = s.groupby(["game_id", "is_home"]).agg(xg5=("xg5", "sum"), g5=("g5", "sum"), xgpp=("xgpp", "sum"),
                                                xg_all=("xg", "sum"), fen=("xg", "size")).reset_index()
    rows = []
    for side, opp in ((1, 0), (0, 1)):
        pre, op = ("h", "a") if side else ("a", "h")
        t = games[["game_id", "season", "game_date", "season_type"]].copy()
        t["team"] = games["home" if side else "away"]
        t["opp"] = games["away" if side else "home"]
        t["is_home"] = side
        t["toi5"] = games.toi_ev5
        t["toi_pp"] = games["toi_hpp" if side else "toi_app"]
        t["toi_pk"] = games["toi_app" if side else "toi_hpp"]
        t["gf_ne"] = games[f"{pre}_reg"] - games[f"{pre}_reg_en"]
        t["ga_ne"] = games[f"{op}_reg"] - games[f"{op}_reg_en"]
        t["goalie"] = games[f"{pre}_goalie"]
        mine = agg[agg.is_home == side].set_index("game_id")
        theirs = agg[agg.is_home == opp].set_index("game_id")
        for c in ("xg5", "g5", "xgpp", "xg_all", "fen"):
            t[c + "_f"] = t.game_id.map(mine[c]).fillna(0).values
            t[c + "_a"] = t.game_id.map(theirs[c]).fillna(0).values
        rows.append(t)
    tg = pd.concat(rows, ignore_index=True)
    tg["date"] = pd.to_datetime(tg.game_date)
    tg["reg_min"] = (games.set_index("game_id").toi_ev5 + games.set_index("game_id").toi_hpp
                     + games.set_index("game_id").toi_app + games.set_index("game_id").toi_evo
                     ).reindex(tg.game_id).values / 60
    return tg.sort_values(["date", "game_id", "is_home"]).reset_index(drop=True)


# ---------------- ridge rating solver ----------------

def solve(teams, ti, oj, home, y, w, prior_o, prior_d, prior_mu, prior_h, lam):
    T = len(teams)
    n = 2 + 2 * T
    A = np.zeros((n, n))
    b = np.zeros(n)
    # rows: y = mu + h*home + O_i - D_j
    idx = np.column_stack([np.zeros_like(ti), np.ones_like(ti), 2 + ti, 2 + T + oj])
    coef = np.column_stack([np.ones_like(y), home, np.ones_like(y), -np.ones_like(y)])
    for a in range(4):
        for c in range(4):
            np.add.at(A, (idx[:, a], idx[:, c]), w * coef[:, a] * coef[:, c])
        np.add.at(b, idx[:, a], w * coef[:, a] * y)
    # priors
    lam_mu = lam              # league level: weak prior, so scoring trends show up fast
    A[0, 0] += lam_mu; b[0] += lam_mu * prior_mu
    A[1, 1] += lam_mu * 2; b[1] += lam_mu * 2 * prior_h
    for t in range(T):
        A[2 + t, 2 + t] += lam; b[2 + t] += lam * prior_o[t]
        A[2 + T + t, 2 + T + t] += lam; b[2 + T + t] += lam * prior_d[t]
    x = np.linalg.solve(A, b)
    return x[0], x[1], x[2:2 + T], x[2 + T:]


def obs_for(tg: pd.DataFrame, system: str):
    """y (per 60 or per game) and its weight for each team-game row."""
    if system == "x5":
        m = tg.toi5 / 60
        return 3600 * tg.xg5_f / tg.toi5.clip(lower=300), m / 60, m > 5
    if system == "pp":
        m = tg.toi_pp / 60
        return 3600 * tg.xgpp_f / tg.toi_pp.clip(lower=30), m / 60, m > 0.5
    if system == "pt":
        return tg.toi_pp / 60, pd.Series(1.0, index=tg.index), tg.reg_min > 40
    if system == "gl":
        m = tg.reg_min
        return 60 * tg.gf_ne / m.clip(lower=40), m / 60, m > 40
    raise ValueError(system)


def build_team_ratings(tg: pd.DataFrame) -> pd.DataFrame:
    """For each (game, team) row: that team's and its opponent's ratings before the game."""
    teams = sorted(set(tg.team) | set(tg.opp))
    tix = {t: i for i, t in enumerate(teams)}
    T = len(teams)
    out = {f"{s}_{k}": np.full(len(tg), np.nan) for s in SYSTEMS for k in ("mu", "h", "o", "d", "oo", "od")}
    prior = {s: (np.zeros(T), np.zeros(T), None, 0.0) for s in SYSTEMS}
    for season in sorted(tg.season.unique()):
        part = tg[tg.season == season]
        dates = np.sort(part.date.unique())
        ti = part.team.map(tix).values
        oj = part.opp.map(tix).values
        days = ((part.date - part.date.min()).dt.days).values.astype(float)
        for s, (hl, lam, carry) in SYSTEMS.items():
            y, w, ok = obs_for(part, s)
            y, w, ok = y.values, w.values, ok.values
            po, pd_, pmu, ph = prior[s]
            if pmu is None:
                pmu = float(np.average(y[ok], weights=w[ok]))   # first season: league average only
            last = None
            for D in dates:
                dd = (pd.Timestamp(D) - part.date.min()).days
                use = ok & (days < dd)
                dec = 0.5 ** ((dd - days[use]) / hl)
                mu, h, O, Dd = solve(teams, ti[use], oj[use], part.is_home.values[use].astype(float),
                                     y[use], w[use] * dec, po, pd_, pmu, ph, lam)
                rows = np.where(part.date.values == D)[0]
                gi = part.index.values[rows]
                out[f"{s}_mu"][gi] = mu
                out[f"{s}_h"][gi] = h
                out[f"{s}_o"][gi] = O[ti[rows]]
                out[f"{s}_d"][gi] = Dd[ti[rows]]
                out[f"{s}_oo"][gi] = O[oj[rows]]
                out[f"{s}_od"][gi] = Dd[oj[rows]]
                last = (mu, h, O, Dd)
            # end-of-season ratings (all games) become next season's regressed prior
            dec = 0.5 ** ((days.max() + 1 - days[ok]) / hl)
            mu, h, O, Dd = solve(teams, ti[ok], oj[ok], part.is_home.values[ok].astype(float),
                                 y[ok], w[ok] * dec, po, pd_, pmu, ph, lam)
            prior[s] = (carry * O, carry * Dd, mu, h)
        log(f"ratings {season}: done")
    return pd.DataFrame(out, index=tg.index)


# ---------------- goalies ----------------

def goalie_ratings(shots: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Rating of each game's two starting goalies, from shots before that game's date."""
    s = shots[(shots.empty_net == 0) & (shots.own_sk >= 3) & (shots.opp_sk >= 3) & shots.goalie.notna()]
    gg = s.groupby(["game_id", "goalie"]).agg(n=("goal", "size"), ga=("goal", "sum"), xga=("xg", "sum")).reset_index()
    gg["date"] = gg.game_id.map(games.set_index("game_id").game_date).pipe(pd.to_datetime)
    gg = gg.dropna(subset=["date"])
    gdates = pd.to_datetime(games.game_date)
    all_dates = np.sort(gdates.unique())
    S, N, C, last = {}, {}, {}, None          # decayed (xga-ga), decayed shots, career shots
    lg = []                                   # league (xga-ga)/shot by date, for drift correction
    by_date = {d: grp for d, grp in gg.groupby("date")}
    res_h, res_a, exp_h, exp_a = {}, {}, {}, {}
    g_by_date = {d: grp for d, grp in games.assign(d=gdates).groupby("d")}
    for D in all_dates:
        if last is not None:
            f = 0.5 ** ((pd.Timestamp(D) - pd.Timestamp(last)).days / GOALIE_HL)
            for k in S:
                S[k] *= f; N[k] *= f
        # league drift over the last 365 days
        recent = [x for x in lg if (pd.Timestamp(D) - x[0]).days <= 365]
        lg = recent
        tot_n = sum(x[1] for x in recent)
        drift = (sum(x[2] for x in recent) / tot_n) if tot_n > 5000 else 0.0
        for g in g_by_date.get(D, pd.DataFrame()).itertuples():
            for gid, res, ex in ((g.h_goalie, res_h, exp_h), (g.a_goalie, res_a, exp_a)):
                if gid != gid:
                    res[g.game_id] = 0.0; ex[g.game_id] = 0.0
                    continue
                sk, nk = S.get(gid, 0.0), N.get(gid, 0.0)
                res[g.game_id] = (sk - drift * nk) / (nk + GOALIE_K)
                ex[g.game_id] = np.log1p(C.get(gid, 0.0))
        grp = by_date.get(D)
        if grp is not None:
            for r in grp.itertuples():
                S[r.goalie] = S.get(r.goalie, 0.0) + (r.xga - r.ga)
                N[r.goalie] = N.get(r.goalie, 0.0) + r.n
                C[r.goalie] = C.get(r.goalie, 0.0) + r.n
            lg.append((pd.Timestamp(D), grp.n.sum(), (grp.xga - grp.ga).sum()))
        last = D
    out = pd.DataFrame({"game_id": games.game_id})
    out["h_g_gsax"] = out.game_id.map(res_h)
    out["a_g_gsax"] = out.game_id.map(res_a)
    out["h_g_exp"] = out.game_id.map(exp_h)
    out["a_g_exp"] = out.game_id.map(exp_a)
    return out


# ---------------- assemble ----------------

def rest_days(tg: pd.DataFrame) -> pd.Series:
    prev = tg.groupby("team").date.shift(1)
    return (tg.date - prev).dt.days.fillna(7).clip(upper=7)


def rolling_luck(tg: pd.DataFrame, n: int = 20) -> pd.Series:
    """(goals − xG) for minus against at 5v5 over the team's previous n games: the 'PDO luck' signal."""
    luck = (tg.g5_f - tg.xg5_f) - (tg.g5_a - tg.xg5_a)
    return luck.groupby(tg.team).transform(lambda x: x.shift(1).rolling(n, min_periods=8).sum())


def backup_flag(tg: pd.DataFrame, n: int = 20) -> pd.Series:
    """1 if tonight's starter isn't the goalie who started most of this team's last n games."""
    out = np.zeros(len(tg))
    for team, grp in tg.groupby("team"):
        hist = []
        for i, g in zip(grp.index, grp.goalie.values):
            if len(hist) >= 5:
                top = pd.Series(hist[-n:]).mode().iloc[0]
                out[tg.index.get_loc(i)] = float(g != top)
            hist.append(g)
    return pd.Series(out, index=tg.index)


def missing_regulars(tg: pd.DataFrame, seasons, window: int = 10, regular: float = 0.15) -> pd.Series:
    """Ice time lost tonight: sum of the average event share (last `window` games, this season) of
    regular skaters (avg share >= `regular`) who are NOT in tonight's lineup. One top-pair defenseman
    is about 0.40; a third-line forward about 0.20. Long injuries fade out as their average drops."""
    lu = pd.concat([pd.read_parquet(HIST / f"lineups_{y}.parquet") for y in seasons
                    if (HIST / f"lineups_{y}.parquet").exists()], ignore_index=True)
    if lu.empty:
        return pd.Series(0.0, index=tg.index)
    by_game = {k: dict(zip(g.player, g.share)) for k, g in lu.groupby(["game_id", "is_home"])}
    out = np.zeros(len(tg))
    for (team, season), grp in tg.groupby(["team", "season"], sort=False):
        hist = []                                  # list of {player: share} for previous games
        for i, gid, home in zip(grp.index, grp.game_id.values, grp.is_home.values):
            tonight = by_game.get((gid, int(home)))
            if tonight is None:
                continue
            if len(hist) >= 3:
                recent = hist[-window:]
                players = set().union(*recent)
                avg = {p: sum(h.get(p, 0.0) for h in recent) / len(recent) for p in players}
                out[tg.index.get_loc(i)] = sum(a for p, a in avg.items() if a >= regular and p not in tonight)
            hist.append(tonight)
    return pd.Series(out, index=tg.index)


def run(seasons: list[int]) -> pd.DataFrame:
    games = pd.concat([pd.read_parquet(HIST / f"games_{y}.parquet") for y in seasons], ignore_index=True)
    shots = pd.concat([pd.read_parquet(HIST / f"shots_{y}.parquet") for y in seasons], ignore_index=True)
    if "xg" not in shots or shots.xg.isna().all():
        raise SystemExit("STOPPED: shots have no xG yet; run xg.py first")
    games = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    fac = score_venue_factors(shots[shots.season.isin(FIT_SEASONS)])
    tg = team_games(games, shots, fac)
    r = build_team_ratings(tg)
    tg = pd.concat([tg, r], axis=1)
    tg["rest"] = rest_days(tg)
    tg["luck20"] = rolling_luck(tg)
    tg["backup"] = backup_flag(tg)
    tg["miss"] = missing_regulars(tg, seasons)
    # league-average minutes at each strength, from games before this season (structural constants)
    gm = games.assign(other=games.toi_evo / 60)
    lg_min = {y: (gm[gm.season < y].toi_ev5.mean() / 60 if (gm.season < y).any() else 47.5,
                  gm[gm.season < y].other.mean() if (gm.season < y).any() else 1.5) for y in seasons}
    xg_other = shots[(shots.empty_net == 0) & (shots.own_sk == shots.opp_sk) & (shots.own_sk < 5)]
    other_rate = 60 * xg_other.xg.sum() / max(games.toi_evo.sum() * 2 / 60, 1) / 60  # xG per team-minute

    def team_cols(df, pre):
        m5 = df.season.map(lambda y: lg_min[y][0])
        mo = df.season.map(lambda y: lg_min[y][1])
        x5 = (df.x5_mu + df.x5_h * df.is_home + df.x5_o - df.x5_od).clip(lower=0.5)
        ppm = (df.pt_mu + df.pt_h * df.is_home + df.pt_o - df.pt_od).clip(lower=1.0)
        ppr = (df.pp_mu + df.pp_h * df.is_home + df.pp_o - df.pp_od).clip(lower=1.0)
        gl = (df.gl_mu + df.gl_h * df.is_home + df.gl_o - df.gl_od).clip(lower=0.8)
        return pd.DataFrame({
            f"{pre}_x5": x5 * m5 / 60, f"{pre}_xpp": ppr * ppm / 60, f"{pre}_ppmin": ppm,
            f"{pre}_xexp": x5 * m5 / 60 + ppr * ppm / 60 + other_rate * mo,
            f"{pre}_gexp": gl * (m5 + 2 * ppm + mo) / 60,
            f"{pre}_rest": df.rest.values, f"{pre}_luck20": df.luck20.values, f"{pre}_backup": df.backup.values,
            f"{pre}_miss": df.miss.values,
        }).set_index(df.game_id.values)

    H = team_cols(tg[tg.is_home == 1], "h")
    A = team_cols(tg[tg.is_home == 0], "a")
    feat = games.set_index("game_id").join(H).join(A).reset_index()
    feat = feat.merge(goalie_ratings(shots, games), on="game_id", how="left")
    feat.to_parquet(DATA / "features.parquet", index=False)
    log(f"features: {len(feat):,} games")
    return feat


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default=None)
    run(parse_seasons(ap.parse_args().seasons))
