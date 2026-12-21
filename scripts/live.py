"""Phase 2 live job for the S1 moneyline model.

  python scripts/live.py signals   # morning: luck20 + last game for every team, yesterday's recap
  python scripts/live.py odds      # every 30 min: ESPN lines -> S1 plays, grading, alerts, site data

Files (all in data/):
  team_signals.json  luck20 and last game date per team (rebuilt each morning)
  plays_log.json     every S1 play: first-seen and last-seen price, result (the live tracker)
  alerts_state.json  which Discord messages were already sent
  site.json          everything the website shows
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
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
PROVEN_Z, TRACK_MIN = 2.5, 100


def now_ct() -> dt.datetime:
    fake = os.environ.get("NHL_NOW")          # testing: pretend it's this time (ISO, UTC)
    t = dt.datetime.fromisoformat(fake) if fake else dt.datetime.now(dt.timezone.utc)
    return t.astimezone(CT)


# ---------------- morning signals ----------------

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
    teams = {}
    for team, g in tg.sort_values("date").groupby("team"):
        last = g.tail(20)
        teams[team] = {"luck20": float(last.luck.sum()) if len(last) >= 8 else 0.0, "games": int(len(last)),
                       "last_game": str(g.date.max().date())}
    out = {"built": now_ct().isoformat(timespec="minutes"), "date": str(now_ct().date()), "teams": teams}
    write_json(SIGNALS, out)
    log(f"signals: {len(teams)} teams, luck20 range {min(t['luck20'] for t in teams.values()):+.1f} "
        f"to {max(t['luck20'] for t in teams.values()):+.1f}")
    return out


# ---------------- ESPN ----------------

def scoreboard(date: dt.date) -> list[dict]:
    mock = os.environ.get("ESPN_MOCK_DIR")
    if mock:
        p = os.path.join(mock, f"scoreboard_{date:%Y%m%d}.json")
        js = json.load(open(p)) if os.path.exists(p) else {"events": []}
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


def summarize(plays: list[dict]) -> dict:
    pr = np.array([p["profit"] for p in plays], float)
    if len(pr) == 0:
        return {"bets": 0, "w": 0, "l": 0, "units": 0.0, "roi": None, "se": None}
    return {"bets": int(len(pr)), "w": int(sum(p["result"] == "W" for p in plays)),
            "l": int(sum(p["result"] == "L" for p in plays)), "units": float(pr.sum()),
            "roi": float(pr.mean()), "se": float(pr.std(ddof=1) / np.sqrt(len(pr))) if len(pr) > 1 else None}


def status(log_: dict) -> dict:
    """PROVEN when (1) backtest + everything since, pooled, has z >= 2.5, and (2) the paper tracker
    itself (plays made in real time by this site) is profitable on 100+ plays. Until then: PAPER."""
    bt = read_json(DATA / "backtest.json", {}) or {}
    cand = next((c for c in bt.get("candidates", []) if c.get("market") == "ml" and c.get("rule") == "S1"), None)
    built = (bt.get("built") or "")[:10]
    graded = [p for p in log_.values() if p.get("counted") and p.get("result") in ("W", "L")]
    tracked = [p for p in graded if not built or p["date"] >= built]
    tr = summarize(tracked)
    parts = [cand["fit"], cand["valid"], cand["live"]] if cand else []
    allp = pooled(parts + [tr])
    live_part = pooled(([cand["live"]] if cand else []) + [tr])
    z_ok = bool(allp["z"] and allp["z"] >= PROVEN_Z)
    track_ok = tr["bets"] >= TRACK_MIN and (tr["roi"] or -1) > 0
    proven = z_ok and track_ok
    need = None
    if not proven:
        n_z = 0
        if not z_ok and allp["roi"] and allp["roi"] > 0 and allp["z"]:
            n_z = int(round(allp["bets"] * (PROVEN_Z / allp["z"]) ** 2 - allp["bets"]))
        need = max(n_z, TRACK_MIN - tr["bets"], 0)
    return {"proven": proven, "z_ok": z_ok, "track_ok": track_ok, "track_min": TRACK_MIN, "z_min": PROVEN_Z,
            "pooled": allp, "live": live_part, "tracker": tr, "backtest": cand,
            "plays_to_proven": need, "backtest_built": built or None}


# ---------------- Discord ----------------

def discord(text: str) -> None:
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        log("  (no DISCORD_WEBHOOK_URL; alert not sent)")
        print(text)
        return
    data = json.dumps({"content": text[:1900]}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json",
                                                          "User-Agent": "nhl-edge"})
    try:
        urllib.request.urlopen(req, timeout=20).read()
    except Exception as e:  # noqa: BLE001
        log(f"  Discord failed: {e}")


def play_line(p: dict, paper: bool) -> str:
    tag = "📄 PAPER" if paper else "🟢 LIVE"
    start = dt.datetime.fromisoformat(p["start"]).astimezone(CT)
    why = "; ".join(p.get("why") or []) or "small combined edge"
    site = os.environ.get("SITE_URL", "")
    return (f"{tag} · 1u · **{p['team']} ML {fmt_american(p['last']['price'])}** ({p.get('book') or 'ESPN'}) · "
            f"{p['game']}, {start:%a %-I:%M %p} CT\n"
            f"   EV {p['last']['ev'] * 100:+.1f}% · bet at **{fmt_american(p['bet_at'])} or better** · {why}"
            + (f"\n   {site}" if site else ""))


# ---------------- main odds job ----------------

def why_text(g, pick, sig):
    out = []
    if g["a_b2b"] != g["h_b2b"]:
        tired = g["away"] if g["a_b2b"] else g["home"]
        out.append(f"{tired} on a back-to-back")
    for t in (g["home"], g["away"]):
        l = sig.get(t, {}).get("luck20", 0.0)
        if abs(l) >= 5:
            out.append(f"{t} luck {l:+.1f} goals over 20 games")
    return out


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
    alerts = read_json(ALERTS, {"sent": [], "recaps": []}) or {"sent": [], "recaps": []}
    st = status(log_)

    games_today = scoreboard(today)
    if games_today is None:
        raise SystemExit("STOPPED: ESPN didn't answer. The next scheduled run will try again.")
    yesterday = scoreboard(today - dt.timedelta(days=1)) or []
    played_y = {g["home"] for g in yesterday} | {g["away"] for g in yesterday}
    ystr = str(today - dt.timedelta(days=1))
    for team, s in team_sig.items():
        if s.get("last_game") == ystr:
            played_y.add(team)

    # grade open plays from earlier dates too
    pend_dates = sorted({p["date"] for p in log_.values() if p.get("result") is None and p["date"] < str(today)})
    by_id = {g["id"]: g for g in games_today}
    for d in pend_dates:
        for g in scoreboard(dt.date.fromisoformat(d)) or []:
            by_id.setdefault(g["id"], g)

    rows, new_alerts = [], []
    for g in games_today:
        g["h_b2b"], g["a_b2b"] = int(g["home"] in played_y), int(g["away"] in played_y)
        g["h_luck"] = team_sig.get(g["home"], {}).get("luck20", 0.0)
        g["a_luck"] = team_sig.get(g["away"], {}).get("luck20", 0.0)
        r = {k: g[k] for k in ("id", "start", "state", "home", "away", "h_score", "a_score", "ml_h", "ml_a", "book",
                                "h_b2b", "a_b2b", "h_luck", "a_luck")}
        if g["ml_h"] is not None and g["ml_a"] is not None:
            pr = price_game(g["ml_h"], g["ml_a"], g["h_b2b"], g["a_b2b"], g["h_luck"], g["a_luck"], b)
            r.update(pr)
            if g["state"] == "pre":
                for side in ("home", "away"):
                    key = f"{g['id']}:{side}"
                    ev_ = pr["ev_h"] if side == "home" else pr["ev_a"]
                    price = g["ml_h"] if side == "home" else g["ml_a"]
                    qualifies = pr["side"] == side
                    if not qualifies and key not in log_:
                        continue
                    p = log_.setdefault(key, {
                        "id": g["id"], "side": side, "team": g[side], "game": f"{g['away']} @ {g['home']}",
                        "date": g["date_et"], "start": g["start"], "paper": not st["proven"],
                        "first": {"ts": t.isoformat(timespec="minutes"), "price": price, "ev": ev_},
                        "result": None, "counted": None})
                    p["last"] = {"ts": t.isoformat(timespec="minutes"), "price": price, "ev": ev_}
                    p["status"] = "open" if qualifies else "faded"
                    p["book"] = g["book"]
                    p["bet_at"] = pr["bet_at_h"] if side == "home" else pr["bet_at_a"]
                    p["p_s1"] = pr["p_s1_h"] if side == "home" else 1 - pr["p_s1_h"]
                    p["p_mkt"] = pr["p_mkt_h"] if side == "home" else 1 - pr["p_mkt_h"]
                    p["why"] = why_text(g, side, team_sig)
                    if qualifies and key not in alerts["sent"]:
                        new_alerts.append(p)
                        alerts["sent"].append(key)
        rows.append(r)

    # lock and grade
    for key, p in log_.items():
        g = by_id.get(p["id"])
        if g is None or p.get("result") is not None:
            continue
        if g["state"] != "pre" and p.get("counted") is None:
            p["counted"] = p.get("status") == "open"       # the play stood at the last pre-game price
        if g["state"] == "post":
            won = g["h_winner"] if p["side"] == "home" else g["a_winner"]
            if won is None and g["h_score"] is not None and g["a_score"] is not None:
                won = (g["h_score"] > g["a_score"]) == (p["side"] == "home")
            if won is None:
                continue
            p["result"] = "W" if won else "L"
            price = p["last"]["price"]
            p["profit"] = (price / 100 if price > 0 else 100 / -price) if won else -1.0
            p["final"] = f"{g['away']} {g['a_score']} – {g['home']} {g['h_score']}"

    for p in new_alerts:
        discord(play_line(p, p["paper"]))
    write_json(PLAYS, log_)
    write_json(ALERTS, alerts)
    st = status(log_)
    write_site(rows, log_, st, sigs, b, t)
    log(f"odds: {len(games_today)} games today, {sum(1 for r in rows if r.get('side'))} S1 plays, "
        f"{len(new_alerts)} new alerts, status {'PROVEN' if st['proven'] else 'PAPER'}")


def run_recap() -> None:
    """Morning: rebuild signals and post yesterday's graded plays."""
    build_signals()
    run_odds()                                   # also grades last night's games
    log_ = read_json(PLAYS, {}) or {}
    alerts = read_json(ALERTS, {"sent": [], "recaps": []}) or {"sent": [], "recaps": []}
    y = str(now_ct().astimezone(ET).date() - dt.timedelta(days=1))
    if y in alerts["recaps"]:
        return
    done = [p for p in log_.values() if p["date"] == y and p.get("counted") and p.get("result")]
    if done:
        s = summarize(done)
        st = status(log_)
        lines = [f"**NHL S1 recap {y}**: {s['w']}-{s['l']}, {s['units']:+.2f}u"]
        for p in done:
            lines.append(f"{'✅' if p['result'] == 'W' else '❌'} {p['team']} ML {fmt_american(p['last']['price'])} · {p.get('final', '')}")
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


def write_site(rows, log_, st, sigs, b, t) -> None:
    plays = sorted(log_.values(), key=lambda p: (p["date"], p["start"]), reverse=True)
    graded = [p for p in plays if p.get("counted") and p.get("result")]
    monthly = {}
    for p in graded:
        monthly.setdefault(p["date"][:7], []).append(p)
    write_json(SITE, {
        "updated": t.isoformat(timespec="minutes"), "ev_min": EV_MIN, "betas": b, "status": st,
        "signals_built": sigs.get("built"), "teams": sigs.get("teams", {}),
        "games": sorted(rows, key=lambda r: r["start"]),
        "plays": plays[:400],
        "monthly": {m: summarize(v) for m, v in sorted(monthly.items())},
    })


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "odds"
    {"signals": run_recap, "odds": run_odds}[mode]()
