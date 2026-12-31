"""Download one season of NHL play-by-play and boil it down to three small files.

Source: sportsdataverse-data GitHub releases (built from the official NHL API, refreshed daily).
GitHub-hosted, so GitHub Actions can always reach it (no Torvik-style blocking).

Writes:
  data/hist/games_<season>.parquet   one row per game: teams, scores, OT/SO, empty-net goals,
                                     starting goalies, time at each strength
  data/hist/shots_<season>.parquet   one row per unblocked shot attempt with xG features
  data/hist/lineups_<season>.parquet one row per skater per game: share of the team's events on ice
                                     (an ice-time proxy, used to spot missing regulars)
"""
from __future__ import annotations

import argparse
import os
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from common import HIST, PBP_URL, current_season, log, parse_seasons, stop

COLS = ["game_id", "game_date", "season_type", "home_abbr", "away_abbr", "event_idx", "event_type",
        "secondary_type", "period", "period_type", "game_seconds", "event_team_type",
        "home_skaters", "away_skaters", "home_goalie_id", "away_goalie_id", "event_goalie_id",
        "event_player_1_id", "empty_net", "extra_attacker", "x", "y", "shot_distance", "shot_angle",
        "home_score", "away_score"] + [f"{s}_on_{i}_id" for s in ("home", "away") for i in range(1, 8)] \
    + [f"{s}_on_{i}" for s in ("home", "away") for i in range(1, 8)] + ["home_goalie", "away_goalie"]
SHOT_EVENTS = {"SHOT", "MISSED_SHOT", "GOAL"}
PLAY_EVENTS_EXCLUDE = {"CHANGE"}


def download(season: int, dest: Path) -> Path:
    local = os.environ.get("PBP_LOCAL_DIR")          # offline testing: pre-downloaded files
    if local and (Path(local) / f"pbp_{season}.parquet").exists():
        return Path(local) / f"pbp_{season}.parquet"
    url = PBP_URL.format(season=season)
    log(f"downloading {url}")
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, dest)
            return dest
        except Exception as e:  # noqa: BLE001
            log(f"  retry {attempt + 1}: {e}")
    stop(f"could not download play-by-play for {season} from GitHub ({url})")


def lineups(d: pd.DataFrame, keep_games) -> pd.DataFrame:
    """Skaters who played and their share of the team's on-ice events (goalies aren't in these columns)."""
    ev = d[d.period_type != "SHOOTOUT"]
    parts = []
    for side, flag in (("home", 1), ("away", 0)):
        cols = [f"{side}_on_{i}_id" for i in range(1, 8) if f"{side}_on_{i}_id" in ev]
        long = ev[["game_id"] + cols].melt(id_vars="game_id", value_name="player").dropna(subset=["player"])
        cnt = long.groupby(["game_id", "player"]).size().rename("n").reset_index()
        tot = ev.groupby("game_id").size().rename("team_n")
        cnt = cnt.merge(tot, on="game_id")
        cnt["share"] = cnt.n / cnt.team_n
        cnt["is_home"] = flag
        parts.append(cnt[["game_id", "is_home", "player", "share"]])
    out = pd.concat(parts, ignore_index=True)
    out = out[out.game_id.isin(keep_games) & (out.share >= 0.02)]
    out["player"] = out.player.astype("int64")
    return out


def player_names(d: pd.DataFrame) -> pd.DataFrame:
    """NHL player id -> name, from the on-ice and goalie columns (used to match injury reports)."""
    pairs = []
    for s in ("home", "away"):
        for i in range(1, 8):
            a, b = f"{s}_on_{i}_id", f"{s}_on_{i}"
            if a in d and b in d:
                pairs.append(d[[a, b]].dropna().rename(columns={a: "player", b: "name"}))
        a, b = f"{s}_goalie_id", f"{s}_goalie"
        if a in d and b in d:
            pairs.append(d[[a, b]].dropna().rename(columns={a: "player", b: "name"}))
    if not pairs:
        return pd.DataFrame(columns=["player", "name"])
    out = pd.concat(pairs).drop_duplicates("player")
    out["player"] = out.player.astype("int64")
    return out


def build(season: int, src: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(src).schema.names)
    d = pd.read_parquet(src, columns=[c for c in COLS if c in have])
    d = d[d.game_id.notna() & ~d.event_type.isin(PLAY_EVENTS_EXCLUDE)].copy()
    if d.empty:
        stop(f"season {season}: play-by-play file has no events")
    d["game_id"] = d.game_id.astype("int64")
    d = d[d.season_type.isin(["R", "P"])]
    d.sort_values(["game_id", "event_idx"], inplace=True)
    d.reset_index(drop=True, inplace=True)

    # ---- game-level results ----
    goals = d[d.event_type == "GOAL"]
    reg = goals[goals.period_type == "REGULAR"]
    ot = goals[goals.period_type == "OVERTIME"]
    so = goals[goals.period_type == "SHOOTOUT"]

    def count(df, side, en=None):
        m = df.event_team_type == side
        if en is not None:
            m &= df.empty_net.fillna(False).astype(bool) == en
        return df[m].groupby("game_id").size()

    meta = d.groupby("game_id").agg(game_date=("game_date", "first"), season_type=("season_type", "first"),
                                    home=("home_abbr", "first"), away=("away_abbr", "first"),
                                    last_period=("period", "max"))
    g = meta.copy()
    for side, pre in (("home", "h"), ("away", "a")):
        g[f"{pre}_reg"] = count(reg, side)
        g[f"{pre}_reg_en"] = count(reg, side, en=True)
        g[f"{pre}_ot"] = count(ot, side)
        g[f"{pre}_so"] = count(so, side)
    g = g.fillna(0)
    for c in [c for c in g.columns if c[:2] in ("h_", "a_")]:
        g[c] = g[c].astype(int)
    g["went_ot"] = (g.h_reg == g.a_reg).astype(int)
    g["shootout"] = ((g.went_ot == 1) & (g.h_ot == g.a_ot)).astype(int)
    so_home_win = (g.h_so > g.a_so).astype(int)
    g["h_final"] = g.h_reg + g.h_ot + np.where(g.shootout == 1, so_home_win, 0)
    g["a_final"] = g.a_reg + g.a_ot + np.where(g.shootout == 1, 1 - so_home_win, 0)
    g["home_win"] = (g.h_final > g.a_final).astype(int)
    # a game still in progress (or with a broken feed) is dropped
    unfinished = (g.went_ot == 1) & (g.h_ot == g.a_ot) & (g.h_so == g.a_so) & (g.season_type == "R")
    unfinished |= (g.h_final == g.a_final)
    g = g[~unfinished]

    # ---- starting goalies: first goalie on ice in period 1 ----
    p1 = d[(d.period == 1)]
    g["h_goalie"] = p1.dropna(subset=["home_goalie_id"]).groupby("game_id").home_goalie_id.first()
    g["a_goalie"] = p1.dropna(subset=["away_goalie_id"]).groupby("game_id").away_goalie_id.first()

    # ---- time at each strength (seconds), periods 1-3 + OT, no shootout ----
    t = d[d.period_type != "SHOOTOUT"][["game_id", "game_seconds", "home_skaters", "away_skaters",
                                        "home_goalie_id", "away_goalie_id"]].copy()
    nxt = t.groupby("game_id").game_seconds.shift(-1)
    t["dur"] = (nxt - t.game_seconds).clip(lower=0).fillna(0)
    hs, as_ = t.home_skaters, t.away_skaters
    pulled = (hs >= 6) | (as_ >= 6) | t.home_goalie_id.isna() | t.away_goalie_id.isna()
    t["state"] = np.select(
        [pulled, (hs == 5) & (as_ == 5), hs > as_, as_ > hs],
        ["en", "ev5", "hpp", "app"], default="evo")
    toi = t.pivot_table(index="game_id", columns="state", values="dur", aggfunc="sum").fillna(0)
    for c in ["en", "ev5", "hpp", "app", "evo"]:
        g[f"toi_{c}"] = toi.get(c, pd.Series(dtype=float)).reindex(g.index).fillna(0)

    # ---- shots (unblocked attempts) with xG features ----
    d["prev_type"] = d.groupby("game_id").event_type.shift(1)
    d["prev_team"] = d.groupby("game_id").event_team_type.shift(1)
    d["prev_sec"] = d.groupby("game_id").game_seconds.shift(1)
    d["prev_x"] = d.groupby("game_id").x.shift(1)
    d["prev_h"] = d.groupby("game_id").home_score.shift(1).fillna(0)
    d["prev_a"] = d.groupby("game_id").away_score.shift(1).fillna(0)
    s = d[d.event_type.isin(SHOT_EVENTS) & (d.period_type != "SHOOTOUT")].copy()
    s = s[s.event_team_type.isin(["home", "away"]) & s.game_id.isin(g.index)]
    home = s.event_team_type == "home"
    # attacking direction: sign of the median x of this team's shots in this period
    s["att"] = np.sign(s.groupby(["game_id", "period", "event_team_type"]).x.transform("median")).replace(0, 1)
    gap = s.game_seconds - s.prev_sec
    out = pd.DataFrame({
        "game_id": s.game_id.values,
        "period": s.period.values,
        "gsec": s.game_seconds.values,
        "is_home": home.astype(int).values,
        "shooter": s.event_player_1_id.values,
        "goalie": s.event_goalie_id.values,
        "goal": (s.event_type == "GOAL").astype(int).values,
        "dist": s.shot_distance.values,
        "angle": s.shot_angle.abs().values,
        "stype": s.secondary_type.fillna("unknown").values,
        "own_sk": np.where(home, s.home_skaters, s.away_skaters),
        "opp_sk": np.where(home, s.away_skaters, s.home_skaters),
        "empty_net": s.empty_net.fillna(False).astype(int).values,
        "extra_att": s.extra_attacker.fillna(False).astype(int).values,
        "rebound": ((s.prev_type.isin(["SHOT"])) & (s.prev_team == s.event_team_type) & (gap <= 3)).astype(int).values,
        "rush": ((gap <= 4) & (s.prev_x * s.att < 25) & s.prev_x.notna()).astype(int).values,
        "lead": np.where(home, s.prev_h - s.prev_a, s.prev_a - s.prev_h),
        "ot": (s.period_type == "OVERTIME").astype(int).values,
    })
    out = out[out.dist.notna()]
    out["season"] = season
    lu = lineups(d, set(g.index))
    names = player_names(d)
    names.to_parquet(HIST / f"players_{season}.parquet", index=False)
    g = g.reset_index()
    g["season"] = season
    return g, out, lu


def run(season: int, force: bool = False) -> None:
    gpath, spath = HIST / f"games_{season}.parquet", HIST / f"shots_{season}.parquet"
    lpath = HIST / f"lineups_{season}.parquet"
    if gpath.exists() and spath.exists() and lpath.exists() and not force and season != current_season():
        log(f"{season}: already built, skipping")
        return
    with tempfile.TemporaryDirectory() as td:
        src = download(season, Path(td) / "pbp.parquet")
        g, s, lu = build(season, src)
    if len(g) < 50 and season != current_season():
        stop(f"season {season}: only {len(g)} finished games in the play-by-play file")
    g.to_parquet(gpath, index=False)
    s.to_parquet(spath, index=False)
    lu.to_parquet(lpath, index=False)
    log(f"{season}: {len(g):,} games, {len(s):,} unblocked shots "
        f"({(g.went_ot.mean() * 100):.1f}% to OT, {g.h_reg_en.sum() + g.a_reg_en.sum()} empty-net goals)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for yr in parse_seasons(a.seasons):
        run(yr, a.force)
