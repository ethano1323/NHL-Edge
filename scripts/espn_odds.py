"""Historical + current NHL lines from ESPN's public API (free, no Odds API credits).

For every finished game it stores ESPN's featured book: moneyline, puck line and total, each with
prices, plus the opening numbers when ESPN has them. ESPN has used several JSON layouts over the
years, so the parser tries each known layout and the report's *Data health* table shows coverage.

Writes data/hist/odds_<season>.parquet (one row per NHL game id).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from common import HIST, current_season, implied, log, parse_seasons, stop

SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={d}&limit=100"
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/summary?event={e}"
CORE_ODDS = ("https://sports.core.api.espn.com/v2/sports/hockey/leagues/nhl/events/{e}/"
             "competitions/{e}/odds?limit=50")
ET = ZoneInfo("America/New_York")

# ESPN abbreviation -> NHL API abbreviation (only the ones that differ)
ESPN_TO_NHL = {"LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL", "UTAH": "UTA", "WAS": "WSH",
               "MON": "MTL", "CLB": "CBJ", "NAS": "NSH", "WIN": "WPG", "ANH": "ANA", "PHO": "PHX",
               "LV": "VGK", "VEG": "VGK", "ATL": "ATL"}
SAME_TEAM = [{"ARI", "PHX", "UTA"}]          # franchise renames that can mismatch across feeds


def nhl_abbr(espn: str) -> str:
    espn = (espn or "").upper()
    return ESPN_TO_NHL.get(espn, espn)


def http_json(url: str, tries: int = 4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (nhl-edge research)"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001
            if "404" in str(e):
                return None
            time.sleep(1.0 * (i + 1))
    return None


# ---------------- tolerant parsing ----------------

def _get(o, *path):
    for p in path:
        if isinstance(o, dict) and p in o:
            o = o[p]
        else:
            return None
    return o


def to_american(v):
    """ESPN odds come as numbers, '+150', '-150', 'EVEN', or dicts with an 'american' field."""
    if v is None:
        return None
    if isinstance(v, dict):
        for k in ("american", "alternateDisplayValue", "odds", "displayValue"):
            if k in v and v[k] not in (None, ""):
                a = to_american(v[k])
                if a is not None:
                    return a
        if "moneyLine" in v:
            return to_american(v["moneyLine"])
        return None
    if isinstance(v, str):
        s = v.strip().upper()
        if s in ("EVEN", "EV", "PK"):
            return 100.0
        s = s.replace("+", "")
        try:
            v = float(s)
        except ValueError:
            return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if abs(v) >= 100 else None


def to_line(v):
    if v is None:
        return None
    if isinstance(v, dict):
        for k in ("line", "value", "american", "displayValue"):
            if k in v:
                x = to_line(v[k])
                if x is not None:
                    return x
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"[-+]?\d+(\.\d+)?", str(v))
    return float(m.group()) if m else None


def first(*vals):
    for v in vals:
        if v is not None and v == v:
            return v
    return None


def parse_provider(o: dict) -> dict:
    """One ESPN odds object -> flat dict. Missing fields stay None."""
    h, a = o.get("homeTeamOdds") or {}, o.get("awayTeamOdds") or {}
    r = {"provider": _get(o, "provider", "name")}
    r["ml_h"] = to_american(first(_get(o, "moneyline", "home", "close", "odds"), _get(h, "close", "moneyLine"),
                                  _get(h, "current", "moneyLine"), h.get("moneyLine")))
    r["ml_a"] = to_american(first(_get(o, "moneyline", "away", "close", "odds"), _get(a, "close", "moneyLine"),
                                  _get(a, "current", "moneyLine"), a.get("moneyLine")))
    r["ml_h_open"] = to_american(first(_get(o, "moneyline", "home", "open", "odds"), _get(h, "open", "moneyLine")))
    r["ml_a_open"] = to_american(first(_get(o, "moneyline", "away", "open", "odds"), _get(a, "open", "moneyLine")))
    # puck line from the home team's side
    line = to_line(first(_get(o, "pointSpread", "home", "close", "line"), _get(h, "close", "pointSpread"),
                         _get(h, "current", "pointSpread")))
    if line is None and o.get("spread") is not None:
        sp = abs(to_line(o.get("spread")) or 0)
        # the -1.5 goes to the moneyline favorite; ESPN's 'favorite' flag is only a fallback
        fav_home = None
        if r["ml_h"] is not None and r["ml_a"] is not None and r["ml_h"] != r["ml_a"]:
            fav_home = implied(r["ml_h"]) > implied(r["ml_a"])
        if fav_home is None:
            fav_home = h.get("favorite")
        if sp and fav_home is not None:
            line = -sp if fav_home else sp
    r["pl_line_h"] = line
    r["pl_h"] = to_american(first(_get(o, "pointSpread", "home", "close", "odds"), _get(h, "close", "spread"),
                                  _get(h, "current", "spread"), h.get("spreadOdds")))
    r["pl_a"] = to_american(first(_get(o, "pointSpread", "away", "close", "odds"), _get(a, "close", "spread"),
                                  _get(a, "current", "spread"), a.get("spreadOdds")))
    r["tot_line"] = to_line(first(_get(o, "total", "over", "close", "line"), _get(o, "close", "total"),
                                  _get(o, "current", "total"), o.get("overUnder")))
    r["over"] = to_american(first(_get(o, "total", "over", "close", "odds"), _get(o, "close", "over"),
                                  _get(o, "current", "over"), o.get("overOdds")))
    r["under"] = to_american(first(_get(o, "total", "under", "close", "odds"), _get(o, "close", "under"),
                                   _get(o, "current", "under"), o.get("underOdds")))
    r["tot_line_open"] = to_line(first(_get(o, "total", "over", "open", "line"), _get(o, "open", "total")))
    return clean(r)


def clean(r: dict) -> dict:
    """Drop numbers that can't be real (one side missing, or a vig outside 0-15%)."""
    def pair_ok(x, y):
        if x is None or y is None:
            return False
        s = implied(x) + implied(y)
        return 1.0 <= s <= 1.15
    if not pair_ok(r["ml_h"], r["ml_a"]):
        r["ml_h"] = r["ml_a"] = None
    if not pair_ok(r["ml_h_open"], r["ml_a_open"]):
        r["ml_h_open"] = r["ml_a_open"] = None
    if r["pl_line_h"] is None or abs(r["pl_line_h"]) not in (1.5, 2.5) or not pair_ok(r["pl_h"], r["pl_a"]):
        r["pl_line_h"] = r["pl_h"] = r["pl_a"] = None
    if r["tot_line"] is None or not (3.5 <= r["tot_line"] <= 9.5):
        r["tot_line"] = None
    if r["tot_line"] is None or not pair_ok(r["over"], r["under"]):
        r["over"] = r["under"] = None
    if r["tot_line_open"] is not None and not (3.5 <= r["tot_line_open"] <= 9.5):
        r["tot_line_open"] = None
    return r


def best_provider(objs: list) -> dict | None:
    parsed = [parse_provider(o) for o in objs or [] if isinstance(o, dict)]
    parsed = [p for p in parsed if p["ml_h"] is not None or p["tot_line"] is not None]
    if not parsed:
        return None
    score = lambda p: (p["ml_h"] is not None) * 4 + (p["over"] is not None) * 2 + (p["pl_h"] is not None)
    return max(parsed, key=score)


# ---------------- fetching ----------------

def event_rows(date_str: str) -> list[dict]:
    js = http_json(SCOREBOARD.format(d=date_str.replace("-", "")))
    rows = []
    for ev in (js or {}).get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        teams = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        if "home" not in teams or "away" not in teams:
            continue
        try:
            when = dt.datetime.fromisoformat(ev["date"].replace("Z", "+00:00")).astimezone(ET).date().isoformat()
        except Exception:  # noqa: BLE001
            when = date_str
        rows.append({"espn_id": ev.get("id"), "date": when,
                     "home": nhl_abbr(_get(teams["home"], "team", "abbreviation")),
                     "away": nhl_abbr(_get(teams["away"], "team", "abbreviation")),
                     "odds": best_provider(comp.get("odds"))})
    return rows


def fill_from_summary(row: dict) -> dict:
    """Scoreboards often drop odds once a game is final; the summary 'pickcenter' and the core API keep them."""
    if row["odds"] and row["odds"]["ml_h"] is not None and row["odds"]["over"] is not None:
        return row
    js = http_json(SUMMARY.format(e=row["espn_id"]))
    cand = best_provider(((js or {}).get("pickcenter") or []) + ((js or {}).get("odds") or []))
    if cand is None or cand["ml_h"] is None:
        core = http_json(CORE_ODDS.format(e=row["espn_id"]))
        cand2 = best_provider((core or {}).get("items") or [])
        cand = cand2 or cand
    if cand is not None:
        base = row["odds"] or {}
        row["odds"] = {k: first(cand.get(k), base.get(k)) for k in set(cand) | set(base)}
    return row


def match(games: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    key = {}
    for r in rows:
        key.setdefault((r["date"], r["home"]), []).append(r)
    out, unmatched = [], []
    for g in games.itertuples():
        d0 = dt.date.fromisoformat(str(g.game_date)[:10])
        hit = None
        for delta in (0, 1, -1):
            dd = (d0 + dt.timedelta(days=delta)).isoformat()
            homes = [g.home] + [x for s in SAME_TEAM if g.home in s for x in s if x != g.home]
            for hm in homes:
                for r in key.get((dd, hm), []):
                    hit = r
                    break
                if hit:
                    break
            if hit:
                break
        if hit is None or not hit["odds"]:
            unmatched.append(g.home if hit is None else None)
            continue
        out.append({"game_id": g.game_id, "espn_id": hit["espn_id"], **hit["odds"]})
    df = pd.DataFrame(out)
    miss = [u for u in unmatched if u]
    if miss:
        top = pd.Series(miss).value_counts().head(8).to_dict()
        log(f"  no ESPN event found for {len(miss)} games (home teams: {top})")
    return df


def run(season: int, force: bool = False) -> None:
    gpath, opath = HIST / f"games_{season}.parquet", HIST / f"odds_{season}.parquet"
    if not gpath.exists():
        stop(f"odds {season}: games_{season}.parquet missing; run fetch_pbp.py first")
    if opath.exists() and not force and season != current_season():
        log(f"odds {season}: already built, skipping")
        return
    games = pd.read_parquet(gpath)
    have = pd.read_parquet(opath) if opath.exists() and not force else pd.DataFrame(columns=["game_id"])
    todo = games[~games.game_id.isin(have.game_id)]
    if todo.empty:
        log(f"odds {season}: up to date")
        return
    dates = sorted({str(x)[:10] for x in todo.game_date})
    log(f"odds {season}: {len(todo)} games on {len(dates)} dates")
    if http_json(SCOREBOARD.format(d=dates[len(dates) // 2].replace("-", ""))) is None:
        stop("ESPN didn't answer (blocked or down). Re-run the workflow later; finished seasons are kept.")
    with ThreadPoolExecutor(8) as ex:
        rows = [r for rs in ex.map(event_rows, dates) for r in rs]
    if not rows and len(dates) > 5:
        stop(f"ESPN returned no games for {season} (blocked or API changed)")
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(fill_from_summary, rows))
    new = match(todo, rows)
    df = pd.concat([have, new], ignore_index=True) if len(have) else new
    if df.empty:
        log(f"odds {season}: ESPN has no lines for this season")
        df = pd.DataFrame(columns=["game_id"])
    df.to_parquet(opath, index=False)
    n = len(games)
    cov = lambda c: (df[c].notna().sum() / n * 100) if c in df else 0
    log(f"odds {season}: ML {cov('ml_h'):.0f}%  puck line {cov('pl_h'):.0f}%  total {cov('over'):.0f}%  "
        f"opening ML {cov('ml_h_open'):.0f}% of {n} games")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for yr in parse_seasons(a.seasons):
        run(yr, a.force)
