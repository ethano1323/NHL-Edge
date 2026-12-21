"""Turns data/backtest.json into reports/phase1_report.md (GitHub renders it on the repo page)."""
from __future__ import annotations

import datetime as dt

from common import DATA, REPORTS, read_json

MARKETS = {"ml": "Moneyline", "pl": "Puck line ±1.5", "tot": "Totals"}


def pct(x, d=1, sign=True):
    if x is None:
        return "—"
    return f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%"


def span(ss):
    if not ss:
        return "—"
    return f"{ss[0] - 1}-{str(ss[0])[2:]}" if len(ss) == 1 else f"{ss[0] - 1}-{str(ss[0])[2:]} to {ss[-1] - 1}-{str(ss[-1])[2:]}"


def rec(s):
    if not s or not s["bets"]:
        return "0 bets", "—"
    wl = f"{s['w']}-{s['l']}" + (f"-{s['p']}" if s["p"] else "")
    roi = f"{pct(s['roi'])} ± {s['se'] * 100:.1f}" if s["se"] else pct(s["roi"])
    return f"{s['bets']} ({wl})", roi


def write_report(out: dict) -> None:
    P = out["periods"]
    v = out["verdict"]
    L = []
    L.append("# NHL Edge Model: Phase 1b backtest\n")
    L.append(f"_Built {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC. Every play is a flat **1u**, graded at "
             f"ESPN's closing price (how you bet: in the hours before puck drop)._\n")
    icon = {"PASS": "✅", "BORDERLINE": "🟡", "FAIL": "❌", "NO DATA": "⚠️"}[v["result"]]
    L.append(f"## Verdict: {icon} {v['result']}\n\n{v['why']}\n")
    L.append("| Period | Seasons | Used for |\n|---|---|---|")
    skipped = " (2020-21 skipped)" if P["fit"] and P["fit"][0] < 2021 < P["fit"][-1] and 2021 not in P["fit"] else ""
    L.append(f"| Fit | {span(P['fit'])}{skipped} | fitting the model and choosing one rule per market |")
    L.append(f"| Validation | {span(P['valid'])} | checking only; never used to choose anything |")
    L.append(f"| Live | {span(P['live'])} | this season to date |\n")
    if P.get("note"):
        L.append(f"> ⚠️ {P['note']}\n")
    L.append("**PASS** = at least one rule is **PROVEN**: profitable in fit *and* validation, pooled z ≥ 2.5, and, "
             "for ideas found by looking at earlier results (marked *post-hoc*), also profitable live on 50+ bets. "
             "**BORDERLINE** = only **PROMISING** rules (both periods profitable, pooled z ≥ 1.5). **FAIL** = neither. "
             "Accuracy alone never passes.\n")
    cands = out.get("candidates", [])
    if cands:
        L.append("| Rule | Fit | Validation | Live | Pooled fit + validation | Status |")
        L.append("|---|---|---|---|---|---|")
        icon2 = {"PROVEN": "✅ PROVEN", "PROMISING": "🟡 PROMISING", "NO EDGE": "— no edge"}
        for c in cands:
            fb, fr = rec(c["fit"]); vb, vr = rec(c["valid"]); lb, lr = rec(c["live"])
            pc = c["combined"]
            pooled = "—" if pc["roi"] is None else f"{pct(pc['roi'])} ± {pc['se'] * 100:.1f} (z {pc['z']:.1f})"
            tag = " *(post-hoc)*" if c["posthoc"] else ""
            L.append(f"| {MARKETS[c['market']]} {c['rule']}: {c['label']}{tag} | {fr} on {fb} | {vr} on {vb} | "
                     f"{lr} on {lb} | {pooled} | {icon2[c['status']]} |")
        L.append("")

    # 1. accuracy
    L.append("## 1. Accuracy vs. the closing line\n")
    L.append("Lower log loss = better predictions. **w** is how much weight the best blend puts on the model "
             "(0 = the close already knows everything the model does).\n")
    L.append("| Market | Period | Games | Close | Model | Anchored | Anchored − close (95% CI) | w |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, name in MARKETS.items():
        m = out["markets"].get(k, {})
        if m.get("status") != "ok":
            L.append(f"| {name} | — | — | — | — | — | no lines | — |")
            continue
        for tag in ("fit", "valid", "live"):
            a = m["accuracy"].get(tag)
            if not a:
                continue
            w = f"{m['w']:.2f} ± {m['w_se']:.2f}" if tag == "fit" else (
                f"{m['w_valid']:.2f} ± {m['w_valid_se']:.2f}" if tag == "valid" and m.get("w_valid") is not None else "")
            L.append(f"| {name} | {tag} | {a['n']:,} | {a['ll_market']:.4f} | {a['ll_model']:.4f} | "
                     f"{a['ll_anchored']:.4f} | {a['anchored_minus_market']:+.4f} "
                     f"({a['ci95'][0]:+.4f} to {a['ci95'][1]:+.4f}) | {w} |")
    L.append("")

    # 2. rules
    L.append("## 2. Edge rules (flat 1u, closing price)\n")
    L.append("Six rules were written down before the backtest. EV = expected profit per 1u. "
             "**Pick** = best fit-period ROI with at least 150 bets. A market is **ON** only if its pick is "
             "profitable in both fit and validation. ± is one standard error.\n")
    for k, name in MARKETS.items():
        m = out["markets"].get(k, {})
        if m.get("status") != "ok":
            continue
        from backtest import RULES
        L.append(f"### {name}: {'🟢 ON' if m['on'] else '⚪ OFF'}" + (f" (pick: {m['pick']})" if m["pick"] else "") + "\n")
        L.append("| Rule | Fit bets | Fit ROI | Validation bets | Validation ROI | Live bets | Live ROI |")
        L.append("|---|---|---|---|---|---|---|")
        for rk, r in m["rules"].items():
            fb, fr = rec(r["fit"]); vb, vr = rec(r["valid"]); lb, lr = rec(r["live"])
            star = " ⭐" if rk == m["pick"] else ""
            L.append(f"| {rk}{star} {RULES[rk]['label']} | {fb} | {fr} | {vb} | {vr} | {lb} | {lr} |")
        from backtest import PL_DOG_RULES
        for rk, r in m.get("extra_rules", {}).items():
            fb, fr = rec(r["fit"]); vb, vr = rec(r["valid"]); lb, lr = rec(r["live"])
            L.append(f"| {rk} {PL_DOG_RULES[rk]['label']} *(Phase 1b)* | {fb} | {fr} | {vb} | {vr} | {lb} | {lr} |")
        if m.get("baseline_plus"):
            r = m["baseline_plus"]
            fb, fr = rec(r["fit"]); vb, vr = rec(r["valid"]); lb, lr = rec(r["live"])
            L.append(f"| Baseline: every +1.5 underdog, no model | {fb} | {fr} | {vb} | {vr} | {lb} | {lr} |")
        L.append("")

    # 2b. signals
    sg = out.get("signals")
    if sg:
        L.append("### Moneyline: market + signals model *(Phase 1b)*\n")
        L.append("Starts from the no-vig closing line and adds three signals. Coefficients are fit on the fit "
                 "seasons only, then used unchanged on validation and live. Validation coefficients are shown "
                 "as a check that each effect holds up.\n")
        L.append("| Signal | Fit β ± SE | Validation β ± SE |\n|---|---|---|")
        for s in sg["signals"]:
            vb_ = "—" if s["valid_beta"] != s["valid_beta"] else f"{s['valid_beta']:+.3f} ± {s['valid_se']:.3f}"
            L.append(f"| {s['name']} | {s['fit_beta']:+.3f} ± {s['fit_se']:.3f} | {vb_} |")
        L.append("\n| Rule | Fit bets | Fit ROI | Validation bets | Validation ROI | Live bets | Live ROI |")
        L.append("|---|---|---|---|---|---|---|")
        from backtest import SIGNAL_RULES
        for rk, r in sg["rules"].items():
            fb, fr = rec(r["fit"]); vb, vr = rec(r["valid"]); lb, lr = rec(r["live"])
            L.append(f"| {rk} {SIGNAL_RULES[rk]['label']} | {fb} | {fr} | {vb} | {vr} | {lb} | {lr} |")
        L.append("")

    lt = out.get("live_tracker") or []
    if lt:
        L.append("## Live tracker: this season's bets for each rule in the verdict table\n")
        for x in lt:
            b, r = rec(x["record"])
            L.append(f"**{MARKETS[x['market']]} {x['rule']} ({x['label']})**: {b}, ROI {r}\n")
            L.append("| Date | Game | Bet | Price | Result | Units |\n|---|---|---|---|---|---|")
            for z in x["last"]:
                L.append(f"| {z['date']} | {z['game']} | {z['side']} | {z['price']:+.0f} | {z['result']} | {z['profit']:+.2f} |")
            L.append("")

    # 3. hypotheses
    if out.get("hypotheses"):
        L.append("## 3. Edge ideas (moneyline)\n")
        L.append("Each idea is tested as: does it predict results *after* accounting for the closing line? "
                 "|z| ≥ 2 is a real signal; it has to hold in **both** periods with the same sign.\n")
        L.append("| Idea | What's measured | Fit β (z) | Validation β (z) | Holds? |")
        L.append("|---|---|---|---|---|")
        for h in out["hypotheses"]:
            def bz(t):
                return "—" if t["beta"] is None else f"{t['beta']:+.3f} ({t['z']:+.1f})"
            f, vv = h["fit"], h["valid"]
            holds = (f["z"] is not None and vv["z"] is not None and abs(f["z"]) >= 2 and abs(vv["z"]) >= 1.5
                     and (f["beta"] > 0) == (vv["beta"] > 0))
            L.append(f"| {h['name']} | {h['desc']} | {bz(f)} | {bz(vv)} | {'✅' if holds else '—'} |")
        L.append("\n**Goalie-news lag** can't be backtested (ESPN keeps no timestamps). Phase 2 tracks it live: "
                 "every play logs the price when the starter is confirmed vs. the close.\n")

    # 4. CLV
    L.append("## 4. Model CLV (opening → closing line)\n")
    rows = [(MARKETS[k], m["clv"]) for k, m in out["markets"].items() if m.get("clv")]
    if rows:
        L.append("| Market | Plays with an opening line | Close moved toward the play | Avg move |")
        L.append("|---|---|---|---|")
        for name, c in rows:
            L.append(f"| {name} | {c['bets']:,} | {c['toward'] * 100:.0f}% | {c['avg_move_pts']:+.2f} pts of win prob |")
        L.append("\nAbove 50% means the market moves toward the model during the day: a sign the edge is real. "
                 "It also says whether betting earlier would pay (you currently bet late).\n")
    else:
        L.append("ESPN has no opening lines for these seasons, so this starts in Phase 2 (logged on every pull).\n")

    # 5. calibration
    L.append("## 5. Alt-line calibration (validation seasons)\n")
    L.append("No alt-line prices exist in the backtest, so this checks the probabilities instead. "
             "Good = predicted ≈ actual overall and in the lowest/highest fifth of games.\n")
    L.append("| Event | Predicted | Actual | Lowest fifth (pred → actual) | Highest fifth (pred → actual) |")
    L.append("|---|---|---|---|---|")
    for c in out.get("calibration", []):
        lo, hi = c["lowest_fifth"], c["highest_fifth"]
        L.append(f"| {c['event']} | {c['pred'] * 100:.1f}% | {c['actual'] * 100:.1f}% | "
                 f"{lo[0] * 100:.1f}% → {lo[1] * 100:.1f}% | {hi[0] * 100:.1f}% → {hi[1] * 100:.1f}% |")
    L.append("")

    # 6. model
    gm = read_json(DATA / "goal_model.json", {})
    xr = read_json(DATA / "xg_report.json", {})
    if gm:
        L.append("## 6. The goal model\n")
        L.append("Regulation goals (no empty-netters) for each team ~ Poisson, log link:\n")
        L.append("| Input | Coefficient |\n|---|---|")
        for k, c in gm["coef"].items():
            L.append(f"| `{k}` | {c:+.4f} |")
        L.append("\nForward selection (kept if mean deviance drops ≥ 0.0002, leave-one-season-out on fit seasons):\n")
        for s in gm["selection"]:
            L.append(f"- {s['step']}: deviance {s['deviance']}" + (f", gain {s['gain']:+.5f} → {'kept' if s['kept'] else 'dropped'}" if "gain" in s else ""))
        last = str(max(int(k) for k in gm["structure_by_season"]))
        st = gm["structure_by_season"][last]
        L.append(f"\nThis season's structure (from the two seasons before it): ties ×{st['k0']:.2f}, "
                 f"one-goal games ×{st['k1']:.2f} vs. plain Poisson; leader up 1 adds an empty-netter "
                 f"{(1 - st['eng']['1'][0]) * 100:.0f}% of the time, up 2: {(1 - st['eng']['2'][0]) * 100:.0f}%.\n")
    if xr:
        aucs = [v["auc"] for v in xr.values()]
        L.append(f"xG model: AUC {min(aucs):.3f}–{max(aucs):.3f} by season (public models: ~0.75–0.78).\n")

    # 7. health
    L.append("## 7. Data health\n")
    L.append("| Season | Games | ESPN moneyline | Puck line | Total | Opening ML | Dropped (in-game snapshot) | Puck line side fixed | Book |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for h in out["health"]:
        L.append(f"| {h['season'] - 1}-{str(h['season'])[2:]} | {h['games']:,} | {h['ml'] * 100:.0f}% | "
                 f"{h['pl'] * 100:.0f}% | {h['tot'] * 100:.0f}% | {h['open'] * 100:.0f}% | "
                 f"{h.get('dropped', 0)} | {h.get('pl_fixed', 0)} | {h['provider']} |")
    L.append("\nEvery graded bet is in `reports/backtest_bets.csv.gz` (open it in Excel or Google Sheets).\n")
    L.append("_Data: NHL play-by-play via sportsdataverse-data (from the official NHL API), ESPN lines. "
             "For entertainment and research. Not financial advice._\n")
    (REPORTS / "phase1_report.md").write_text("\n".join(L))
