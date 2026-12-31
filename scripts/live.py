"""Phase 2 live job for the S1 moneyline model (v1.1).

  python scripts/live.py signals   # morning: luck20, key players, yesterday's recap
  python scripts/live.py odds      # every 30 min: ESPN lines + injuries -> S1 plays, tracker, alerts, site

Tracker rule (v1.1): every play that is sent to Discord is logged and graded automatically at the
price in the alert, whether or not you bet it. One exception: if a KEY player in that game is
day-to-day / questionable when the play first appears, it goes out as PROVISIONAL. Once every
such player is ruled in or out (or at puck drop at the latest), the play is re-priced:
still EV >= 2% -> CONFIRMED and tracked at that price; otherwise -> REMOVED (never counted).

Key player = a skater averaging >= 30% of his team's on-ice events over its last 10 games
(about the top five by ice time), or the goalie who started 6+ of the last 10.

Files (all in data/):
  team_signals.json  luck20, last game date and key players per team (rebuilt each morning)
  plays_log.json     every S1 play and its state (the tracker)
  alerts_state.json  which Discord messages were already sent
  site.json          everything the website shows
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import unicodedata
import urllib.request
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from common import DATA, HIST, current_season, log, read_json, write_json
from espn_odds import SCOREBOARD, _get, best_provider, http_json, nhl_abbr
from s1 import EV_MIN, betas, fmt_american, price_game

CT, ET = ZoneInfo("America/Chicago"), ZoneInfo("America/New_York")
SIGNALS, PLAYS, ALERTS, SITE = (DATA / "team_signals.json", DATA / "plays_log.json",
                                DATA / "alerts_state.json", DATA / "site.json")
INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"
PROVEN_Z, TRACK_MIN = 2.5, 100
KEY_SHARE, KEY_GOALIE_STARTS = 0.30, 6


def now_ct() -> dt.datetime:
    fake = os.environ.get("NHL_NOW")          # testing: pretend it's this time (ISO, UTC)
    t = dt.datetime.fromisoformat(fake) if fake else dt.datetime.now(dt.timezone.utc)
    return t.astimezone(CT)


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii)\b", " ", s)
    return " ".join(s.split())


# ---------------- morning signals ----------------

def key_players(tg: pd.DataFrame, games: pd.DataFrame, seasons) -> dict:
    """Per team: skaters averaging >= 30% of on-ice events (last 10 games) + the No. 1 goalie."""
    lu = pd.concat([pd.read_parquet(HIST / f"lineups_{s}.parquet") for s in seasons
                    if (HIST / f"lineups_{s}.parquet").exists()], ignore_index=True)
    names = pd.concat([pd.read_parquet(HIST / f"players_{s}.parquet") for s in seasons
                       if (HIST / f"players_{s}.parquet").exists()], ignore_index=True)
    name_of = dict(zip(names.player, names.name)) if len(names) else {}
    out = {}
    for team, g in tg.sort_values("date").groupby("team"):
        last = g.tail(10)
        sub = lu.merge(last[["game_id", "is_home"]], on=["game_id", "is_home"]) if len(lu) else lu
        keys = []
        if len(sub):
            avg = sub.groupby("player").share.sum() / len(last)
            for pid, sh in avg[avg >= KEY_SHARE].sort_values(ascending=False).items():
                keys.append({"name": name_of.get(int(pid), str(pid)), "pos": "S", "share": round(float(sh), 3)})
        starts = last.goalie.dropna().astype("int64").value_counts()
        if len(starts) and starts.iloc[0] >= KEY_GOALIE_STARTS:
            keys.append({"name": name_of.get(int(starts.index[0]), str(starts.index[0])), "pos": "G",
                         "starts": int(starts.iloc[0])})
        out[team] = keys
    return out


def build_signals() -> dict:
    """luck20 for each team from the last two seasons of play-by-play, xG fit on the three before."""
    import fetch_pbp
    from ratings import score_venue_factors, team_games
    from sklearn.linear_model import LogisticRegression
    from xg import design, usable

    cur = current_season()
    seasons = [cur - 3, cur - 2, cur - 1, cur]
    for s in seasons:
        fetch_pbp.run(s)
    shots = pd.concat([pd.read_parquet(HIST / f"shots_{s}.parquet") for s in seasons], ignore_index=True)
    train = shots.season.isin(seasons[:3]).values & usable(shots).values
    X = design(shots)
    m = LogisticRegression(C=10.0, max_iter=400).fit(X[train], shots.goal.values[train])
    shots["xg"] = m.predict_proba(X)[:, 1]
    fac = score_venue_factors(shots[shots.season.isin(seasons[:3])])
    recent = [cur - 1, cur]
    games = pd.concat([pd.read_parquet(HIST / f"games_{s}.parquet") for s in recent], ignore_index=True)
    tg = team_games(games, shots[shots.season.isin(recent)], fac)
    tg["luck"] = (tg.g5_f - tg.xg5_f) - (tg.g5_a - tg.xg5_a)
    keys = key_players(tg, games, recent)
    teams = {}
    for team, g in tg.sort_values("date").groupby("team"):
        last = g.tail(20)
        teams[team] = {"luck20": float(last.luck.sum()) if len(last) >= 8 else 0.0, "games": int(len(last)),
                       "last_game": str(g.date.max().date()), "key": keys.get(team, [])}
    out = {"built": now_ct().isoformat(timespec="minutes"), "date": str(now_ct().date()), "teams": teams}
    write_json(SIGNALS, out)
    log(f"signals: {len(teams)} teams, luck20 {min(t['luck20'] for t in teams.values()):+.1f} to "
        f"{max(t['luck20'] for t in teams.values()):+.1f}, "
        f"{np.mean([len(t['key']) for t in teams.values()]):.1f} key players per team")
    return out


# ---------------- ESPN: scoreboard + injuries ----------------

def _mock(name):
    p = os.path.join(os.environ["ESPN_MOCK_DIR"], name)
    return json.load(open(p)) if os.path.exists(p) else None


def scoreboard(date: dt.date):
    if os.environ.get("ESPN_MOCK_DIR"):
        js = _mock(f"scoreboard_{date:%Y%m%d}.json") or {"events": []}
    else:
        js = http_json(SCOREBOARD.format(d=f"{date:%Y%m%d}"))
        if js is None:
            return None
    games = []
    for ev in js.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        teams = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        if "home" not in teams or "away" not in teams:
            continue
        start = dt.datetime.fromisoformat(ev["date"].replace("Z", "+00:00"))
        st = _get(comp, "status", "type", "state") or _get(ev, "status", "type", "state") or "pre"
        odds = best_provider(comp.get("odds")) or {}
        h, a = teams["home"], teams["away"]

        def score(c):
            try:
                return int(float(c.get("score")))
            except (TypeError, ValueError):
                return None
        games.append({
            "id": str(ev.get("id")), "start": start.isoformat(), "date_et": str(start.astimezone(ET).date()),
            "state": st, "home": nhl_abbr(_get(h, "team", "abbreviation")), "away": nhl_abbr(_get(a, "team", "abbreviation")),
            "h_score": score(h), "a_score": score(a), "h_winner": h.get("winner"), "a_winner": a.get("winner"),
            "ml_h": odds.get("ml_h"), "ml_a": odds.get("ml_a"), "book": odds.get("provider"),
        })
    return games


NICK = {"ducks": "ANA", "bruins": "BOS", "sabres": "BUF", "flames": "CGY", "hurricanes": "CAR", "blackhawks": "CHI",
        "avalanche": "COL", "blue jackets": "CBJ", "stars": "DAL", "red wings": "DET", "oilers": "EDM",
        "panthers": "FLA", "kings": "LAK", "wild": "MIN", "canadiens": "MTL", "predators": "NSH", "devils": "NJD",
        "islanders": "NYI", "rangers": "NYR", "senators": "OTT", "flyers": "PHI", "penguins": "PIT", "sharks": "SJS",
        "kraken": "SEA", "blues": "STL", "lightning": "TBL", "maple leafs": "TOR", "mammoth": "UTA",
        "hockey club": "UTA", "utah": "UTA", "canucks": "VAN", "golden knights": "VGK", "capitals": "WSH", "jets": "WPG"}


def team_from(obj) -> str | None:
    ab = _get(obj, "abbreviation") or _get(obj, "team", "abbreviation")
    if ab:
        return nhl_abbr(ab)
    nm = norm(_get(obj, "displayName") or _get(obj, "name") or _get(obj, "team", "displayName") or "")
    for nick in sorted(NICK, key=len, reverse=True):
        if nick in nm:
            return NICK[nick]
    return None


def classify(status: str) -> str:
    s = norm(status)
    if any(k in s for k in ("day to day", "questionable", "game time", "gtd", "d2d", "probable", "doubtful")):
        return "q"
    if any(k in s for k in ("out", "injured reserve", "ir", "ltir", "suspen", "personal")):
        return "out"
    return "other"


def injuries():
    """{team: {normalized name: ('q' | 'out' | 'other', status text, display name)}}, or None if the feed failed."""
    js = _mock("injuries.json") if os.environ.get("ESPN_MOCK_DIR") else http_json(INJURIES_URL)
    if js is None:
        return None
    out = {}

    def walk(o, team=None):
        if isinstance(o, dict):
            if "athlete" in o and ("status" in o or "type" in o):
                ath = o.get("athlete") or {}
                t = team_from(ath) or team
                st = " ".join(str(x) for x in (o.get("status"), _get(o, "type", "description"),
                                                _get(o, "type", "abbreviation")) if x)
                nm = ath.get("displayName") or ath.get("fullName") or ""
                if t and nm:
                    out.setdefault(t, {})[norm(nm)] = (classify(st), str(o.get("status") or st), nm)
                return
            here = team
            if "injuries" in o:
                here = team_from(o) or team
            for v in o.values():
                walk(v, here)
        elif isinstance(o, list):
            for v in o:
                walk(v, team)
    walk(js)
    return out


def questionable_keys(team: str, sig: dict, inj: dict | None) -> list[dict]:
    if not inj:
        return []
    listed = inj.get(team, {})
    out = []
    for k in sig.get(team, {}).get("key", []):
        n = norm(k["name"])
        hit = listed.get(n)
        if hit is None:                       # fall back to first initial + last name
            parts = n.split()
            for ln, v in listed.items():
                lp = ln.split()
                if parts and lp and parts[-1] == lp[-1] and parts[0][:1] == lp[0][:1]:
                    hit = v
                    break
        if hit and hit[0] == "q":
            out.append({"name": k["name"], "team": team, "pos": k["pos"], "status": hit[1]})
    return out


def player_state(p: dict, inj: dict | None) -> str | None:
    """'q' still questionable, 'out' ruled out, 'in' no longer listed (playing); None if unknown."""
    if inj is None:
        return None
    listed = inj.get(p["team"], {})
    n = norm(p["name"])
    if n in listed:
        return listed[n][0] if listed[n][0] in ("q", "out") else "in"
    return "in"


# ---------------- tracker math ----------------

def pooled(parts: list[dict]) -> dict:
    """Combine period summaries (bets, roi, se) into one ROI, standard error and z."""
    parts = [p for p in parts if p and p.get("bets") and p.get("roi") is not None and p.get("se") is not None]
    n = sum(p["bets"] for p in parts)
    if not n:
        return {"bets": 0, "roi": None, "se": None, "z": None}
    roi = sum(p["roi"] * p["bets"] for p in parts) / n
    se = float(np.sqrt(sum((p["se"] * p["bets"]) ** 2 for p in parts)) / n)
    return {"bets": n, "roi": roi, "se": se, "z": roi / se if se else None}


def summarize(plays: list[dict], field: str = "profit") -> dict:
    pr = np.array([p[field] for p in plays if p.get(field) is not None], float)
    if len(pr) == 0:
        return {"bets": 0, "w": 0, "l": 0, "units": 0.0, "roi": None, "se": None}
    return {"bets": int(len(pr)), "w": int(sum(p["result"] == "W" for p in plays)),
            "l": int(sum(p["result"] == "L" for p in plays)), "units": float(pr.sum()),
            "roi": float(pr.mean()), "se": float(pr.std(ddof=1) / np.sqrt(len(pr))) if len(pr) > 1 else None}


def win_profit(price, won):
    return (price / 100 if price > 0 else 100 / -price) if won else -1.0


def status(log_: dict) -> dict:
    """PROVEN when (1) backtest + everything since, pooled, has z >= 2.5, and (2) the tracker itself
    (every confirmed play, graded at its tracked price) is profitable on 100+ plays. Until then: PAPER."""
    bt = read_json(DATA / "backtest.json", {}) or {}
    cand = next((c for c in bt.get("candidates", []) if c.get("market") == "ml" and c.get("rule") == "S1"), None)
    built = (bt.get("built") or "")[:10]
    graded = [p for p in log_.values() if p.get("state") == "confirmed" and p.get("result") in ("W", "L")]
    tracked = [p for p in graded if not built or p["date"] >= built]
    tr = summarize(tracked)
    tr_close = summarize(tracked, "profit_close")
    parts = [cand["fit"], cand["valid"], cand["live"]] if cand else []
    allp = pooled(parts + [tr])
    z_ok = bool(allp["z"] and allp["z"] >= PROVEN_Z)
    track_ok = tr["bets"] >= TRACK_MIN and (tr["roi"] or -1) > 0
    proven = z_ok and track_ok
    need = None
    if not proven:
        n_z = 0
        if not z_ok and allp["roi"] and allp["roi"] > 0 and allp["z"]:
            n_z = int(round(allp["bets"] * (PROVEN_Z / allp["z"]) ** 2 - allp["bets"]))
        need = max(n_z, TRACK_MIN - tr["bets"], 0)
    removed = [p for p in log_.values() if p.get("state") == "removed"]
    return {"proven": proven, "z_ok": z_ok, "track_ok": track_ok, "track_min": TRACK_MIN, "z_min": PROVEN_Z,
            "pooled": allp, "tracker": tr, "tracker_close": tr_close, "backtest": cand,
            "plays_to_proven": need, "backtest_built": built or None, "removed": len(removed),
            "provisional": sum(1 for p in log_.values() if p.get("state") == "provisional")}


# ---------------- Discord ----------------

def discord(text: str) -> None:
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        log("  (no DISCORD_WEBHOOK_URL; alert not sent)")
        print(text)
        return
    data = json.dumps({"content": text[:1900]}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "User-Agent": "nhl-edge"})
    try:
        urllib.request.urlopen(req, timeout=20).read()
    except Exception as e:  # noqa: BLE001
        log(f"  Discord failed: {e}")


def who(pend):
    return ", ".join(f"{x['name']} ({x['team']}, {x['status'].lower()})" for x in pend)


def msg_new(p: dict) -> str:
    start = dt.datetime.fromisoformat(p["start"]).astimezone(CT)
    why = "; ".join(p.get("why") or []) or "small combined edge"
    site = os.environ.get("SITE_URL", "")
    head = (f"⚠️ PROVISIONAL" if p["state"] == "provisional" else ("📄 PAPER" if p["paper"] else "🟢 LIVE"))
    body = (f"{head} · 1u · **{p['team']} ML {fmt_american(p['alert']['price'])}** ({p.get('book') or 'ESPN'}) · "
            f"{p['game']}, {start:%a %-I:%M %p} CT\n"
            f"   EV {p['alert']['ev'] * 100:+.1f}% · bet at **{fmt_american(p['bet_at'])} or better** · {why}")
    if p["state"] == "provisional":
        body += (f"\n   Waiting on: {who(p['pending'])}. Tracked only if the edge holds once ruled in/out "
                 "(or at puck drop).")
    else:
        body += f"\n   Tracked at {fmt_american(p['grade']['price'])}."
    return body + (f"\n   {site}" if site else "")


def msg_resolved(p: dict) -> str:
    if p["state"] == "confirmed":
        return (f"✅ CONFIRMED · {p['team']} ML {fmt_american(p['grade']['price'])} · {p['game']} · "
                f"{p['grade']['how']} · EV {p['grade']['ev'] * 100:+.1f}% · tracked at {fmt_american(p['grade']['price'])}")
    return (f"❌ REMOVED · {p['team']} ML · {p['game']} · {p['removed']['how']} · edge gone "
            f"(EV {p['removed']['ev'] * 100:+.1f}% at {fmt_american(p['removed']['price'])}). Not tracked.")


# ---------------- main odds job ----------------

def why_text(g, sig):
    out = []
    if g["a_b2b"] != g["h_b2b"]:
        out.append(f"{g['away'] if g['a_b2b'] else g['home']} on a back-to-back")
    for t in (g["home"], g["away"]):
        l = sig.get(t, {}).get("luck20", 0.0)
        if abs(l) >= 5:
            out.append(f"{t} luck {l:+.1f} goals over 20 games")
    return out


def migrate(log_: dict) -> None:
    """v1.0 -> v1.1: every logged play was alerted, so it's tracked at its alert (first-seen) price."""
    for p in log_.values():
        if "state" in p:
            continue
        p["state"] = "confirmed"
        p["alert"] = dict(p["first"])
        p["grade"] = dict(p["first"], how="alert")
        p["pending"] = []
        if p.get("result") in ("W", "L"):
            won = p["result"] == "W"
            p["profit"] = win_profit(p["grade"]["price"], won)
            p["profit_close"] = win_profit(p["last"]["price"], won)


def snap(t, price, ev_):
    return {"ts": t.isoformat(timespec="minutes"), "price": price, "ev": ev_}


def run_odds() -> None:
    t = now_ct()
    today = t.astimezone(ET).date()
    sigs = read_json(SIGNALS, {}) or {}
    if sigs.get("date") != str(t.date()):
        try:
            sigs = build_signals()
        except Exception as e:  # noqa: BLE001
            log(f"signals rebuild failed ({e}); using the last ones")
    team_sig = sigs.get("teams", {})
    b = betas()
    log_ = read_json(PLAYS, {}) or {}
    migrate(log_)
    alerts = read_json(ALERTS, {"sent": [], "recaps": []}) or {"sent": [], "recaps": []}
    st = status(log_)

    games_today = scoreboard(today)
    if games_today is None:
        raise SystemExit("STOPPED: ESPN didn't answer. The next scheduled run will try again.")
    inj = injuries()
    if inj is None:
        log("injury feed unavailable this run: new plays go out without the questionable check")
    yesterday = scoreboard(today - dt.timedelta(days=1)) or []
    played_y = {g["home"] for g in yesterday} | {g["away"] for g in yesterday}
    ystr = str(today - dt.timedelta(days=1))
    for team, s in team_sig.items():
        if s.get("last_game") == ystr:
            played_y.add(team)

    by_id = {g["id"]: g for g in games_today}
    for d in sorted({p["date"] for p in log_.values() if p.get("result") is None and p["date"] < str(today)}):
        for g in scoreboard(dt.date.fromisoformat(d)) or []:
            by_id.setdefault(g["id"], g)

    rows, outbox = [], []
    games_with_play = {p["id"] for p in log_.values()}
    for g in games_today:
        g["h_b2b"], g["a_b2b"] = int(g["home"] in played_y), int(g["away"] in played_y)
        g["h_luck"] = team_sig.get(g["home"], {}).get("luck20", 0.0)
        g["a_luck"] = team_sig.get(g["away"], {}).get("luck20", 0.0)
        qk = questionable_keys(g["home"], team_sig, inj) + questionable_keys(g["away"], team_sig, inj)
        r = {k: g[k] for k in ("id", "start", "state", "home", "away", "h_score", "a_score", "ml_h", "ml_a", "book",
                                "h_b2b", "a_b2b", "h_luck", "a_luck")}
        r["questionable"] = qk
        if g["ml_h"] is None or g["ml_a"] is None:
            rows.append(r)
            continue
        pr = price_game(g["ml_h"], g["ml_a"], g["h_b2b"], g["a_b2b"], g["h_luck"], g["a_luck"], b)
        r.update(pr)
        rows.append(r)
        if g["state"] != "pre":
            continue
        for side in ("home", "away"):
            key = f"{g['id']}:{side}"
            ev_ = pr["ev_h"] if side == "home" else pr["ev_a"]
            price = g["ml_h"] if side == "home" else g["ml_a"]
            qualifies = pr["side"] == side
            p = log_.get(key)
            if p is None:
                if not qualifies or g["id"] in games_with_play:     # one tracked play per game
                    continue
                s0 = snap(t, price, ev_)
                p = log_[key] = {
                    "id": g["id"], "side": side, "team": g[side], "game": f"{g['away']} @ {g['home']}",
                    "date": g["date_et"], "start": g["start"], "paper": not st["proven"],
                    "first": s0, "alert": s0, "result": None,
                    "state": "provisional" if qk else "confirmed",
                    "pending": qk, "grade": None if qk else dict(s0, how="alert")}
                games_with_play.add(g["id"])
                p.update(book=g["book"], bet_at=pr["bet_at_h"] if side == "home" else pr["bet_at_a"],
                         p_s1=pr["p_s1_h"] if side == "home" else 1 - pr["p_s1_h"],
                         p_mkt=pr["p_mkt_h"] if side == "home" else 1 - pr["p_mkt_h"], why=why_text(g, team_sig))
                if key not in alerts["sent"]:
                    outbox.append(msg_new(p))
                    alerts["sent"].append(key)
            p["last"] = snap(t, price, ev_)
            p["status"] = "open" if qualifies else "faded"
            p.update(book=g["book"], bet_at=pr["bet_at_h"] if side == "home" else pr["bet_at_a"],
                     p_s1=pr["p_s1_h"] if side == "home" else 1 - pr["p_s1_h"],
                     p_mkt=pr["p_mkt_h"] if side == "home" else 1 - pr["p_mkt_h"], why=why_text(g, team_sig))
            # provisional: resolve once every questionable key player is ruled in or out
            if p["state"] == "provisional" and inj is not None:
                states = {x["name"]: player_state(x, inj) for x in p["pending"]}
                if all(s in ("in", "out") for s in states.values()):
                    how = ", ".join(f"{n} {'IN' if s == 'in' else 'OUT'}" for n, s in states.items())
                    if qualifies:
                        p["state"], p["grade"] = "confirmed", dict(snap(t, price, ev_), how=how)
                    else:
                        p["state"], p["removed"] = "removed", dict(snap(t, price, ev_), how=how)
                    p["resolved"] = states
                    outbox.append(msg_resolved(p))

    # lock at puck drop, then grade
    for key, p in log_.items():
        g = by_id.get(p["id"])
        if g is None or p.get("result") is not None:
            continue
        if g["state"] != "pre" and p["state"] == "provisional":
            last = p["last"]
            if p.get("status") == "open":
                p["state"], p["grade"] = "confirmed", dict(last, how="still unresolved at puck drop; edge held")
            else:
                p["state"], p["removed"] = "removed", dict(last, how="still unresolved at puck drop")
            outbox.append(msg_resolved(p))
        if g["state"] == "post" and p["state"] in ("confirmed", "removed"):
            won = g["h_winner"] if p["side"] == "home" else g["a_winner"]
            if won is None and g["h_score"] is not None and g["a_score"] is not None:
                won = (g["h_score"] > g["a_score"]) == (p["side"] == "home")
            if won is None:
                continue
            p["result"] = "W" if won else "L"
            p["final"] = f"{g['away']} {g['a_score']} – {g['home']} {g['h_score']}"
            p["profit_close"] = win_profit(p["last"]["price"], won)
            p["profit"] = win_profit(p["grade"]["price"], won) if p["state"] == "confirmed" else None

    for m in outbox:
        discord(m)
    write_json(PLAYS, log_)
    write_json(ALERTS, alerts)
    st = status(log_)
    write_site(rows, log_, st, sigs, b, t, inj is not None)
    log(f"odds: {len(games_today)} games, {sum(1 for r in rows if r.get('side'))} qualifying now, "
        f"{len(outbox)} Discord messages, {st['provisional']} provisional, status {'PROVEN' if st['proven'] else 'PAPER'}")


def run_recap() -> None:
    """Morning: rebuild signals and post yesterday's tracked plays."""
    build_signals()
    run_odds()                                   # also grades last night's games
    log_ = read_json(PLAYS, {}) or {}
    alerts = read_json(ALERTS, {"sent": [], "recaps": []}) or {"sent": [], "recaps": []}
    y = str(now_ct().astimezone(ET).date() - dt.timedelta(days=1))
    if y in alerts["recaps"]:
        return
    day = [p for p in log_.values() if p["date"] == y]
    done = [p for p in day if p.get("state") == "confirmed" and p.get("result")]
    removed = [p for p in day if p.get("state") == "removed"]
    if done or removed:
        s = summarize(done)
        st = status(log_)
        lines = [f"**NHL S1 recap {y}**: {s['w']}-{s['l']}, {s['units']:+.2f}u (every alerted play, at its tracked price)"]
        for p in done:
            lines.append(f"{'✅' if p['result'] == 'W' else '❌'} {p['team']} ML {fmt_american(p['grade']['price'])} · {p.get('final', '')}")
        if removed:
            lines.append(f"Removed (not tracked): {', '.join(p['team'] for p in removed)}")
        tr, pl = st["tracker"], st["pooled"]
        lines.append(f"Tracker: {tr['w']}-{tr['l']}, {tr['units']:+.2f}u"
                     + (f" ({tr['roi'] * 100:+.1f}%)" if tr["roi"] is not None else "")
                     + (f" · pooled z {pl['z']:.2f} of 2.50" if pl["z"] else "")
                     + (" · 🟢 PROVEN" if st["proven"] else " · 📄 paper"))
        discord("\n".join(lines))
    alerts["recaps"].append(y)
    alerts["recaps"] = alerts["recaps"][-60:]
    alerts["sent"] = alerts["sent"][-3000:]
    write_json(ALERTS, alerts)


def write_site(rows, log_, st, sigs, b, t, inj_ok) -> None:
    plays = sorted(log_.values(), key=lambda p: (p["date"], p["start"]), reverse=True)
    graded = [p for p in plays if p.get("state") == "confirmed" and p.get("result")]
    monthly = {}
    for p in graded:
        monthly.setdefault(p["date"][:7], []).append(p)
    write_json(SITE, {
        "updated": t.isoformat(timespec="minutes"), "ev_min": EV_MIN, "betas": b, "status": st,
        "signals_built": sigs.get("built"), "injuries_ok": inj_ok,
        "teams": {k: {"luck20": v.get("luck20"), "key": v.get("key", [])} for k, v in sigs.get("teams", {}).items()},
        "games": sorted(rows, key=lambda r: r["start"]),
        "plays": plays[:500],
        "monthly": {m: summarize(v) for m, v in sorted(monthly.items())},
    })


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "odds"
    {"signals": run_recap, "odds": run_odds}[mode]()
