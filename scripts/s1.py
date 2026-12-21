"""S1: the market + signals moneyline model (the only rule that survived Phase 1).

    P(home) = sigmoid( logit(no-vig closing P(home))
                       + b_b2b  x (away on a back-to-back - home on a back-to-back)
                       + b_luck x (home luck20 - away luck20) / 10 )

luck20 = (goals - xG) for minus against at 5v5 over a team's last 20 games.
Bet the side whose EV at the offered price is >= 2%. Every play is 1u.

Missing regulars was part of S1 in the backtest but did not hold up in validation and needs
tonight's lineup, so it is left at 0 here.
"""
from __future__ import annotations

import math

from common import DATA, american_to_decimal, novig_two_way, read_json

DEFAULT_BETAS = {"b2b": 0.175, "luck": -0.056}
EV_MIN = 0.02


def betas() -> dict:
    """Coefficients from the Phase 1 backtest (fit seasons only); defaults if it hasn't run."""
    bt = read_json(DATA / "backtest.json", {}) or {}
    sig = (bt.get("signals") or {}).get("signals") or []
    out = dict(DEFAULT_BETAS)
    for s in sig:
        n = s.get("name", "").lower()
        if n.startswith("back-to-back") and s.get("fit_beta") is not None:
            out["b2b"] = float(s["fit_beta"])
        elif n.startswith("luck") and s.get("fit_beta") is not None:
            out["luck"] = float(s["fit_beta"])
    return out


def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sig(x):
    return 1 / (1 + math.exp(-x))


def price_game(ml_h, ml_a, h_b2b: int, a_b2b: int, h_luck, a_luck, b: dict | None = None) -> dict:
    b = b or betas()
    pm, _ = novig_two_way(ml_h, ml_a)
    hl = 0.0 if h_luck is None or h_luck != h_luck else float(h_luck)
    al = 0.0 if a_luck is None or a_luck != a_luck else float(a_luck)
    adj = b["b2b"] * (a_b2b - h_b2b) + b["luck"] * (hl - al) / 10
    ps = _sig(_logit(pm) + adj)
    ev_h = ps * american_to_decimal(ml_h) - 1
    ev_a = (1 - ps) * american_to_decimal(ml_a) - 1
    side = None
    if max(ev_h, ev_a) >= EV_MIN:
        side = "home" if ev_h >= ev_a else "away"
    return {"p_mkt_h": pm, "p_s1_h": ps, "adj": adj, "ev_h": ev_h, "ev_a": ev_a, "side": side,
            "bet_at_h": bet_at(ps), "bet_at_a": bet_at(1 - ps)}


def bet_at(p: float) -> float:
    """Worst American price that still gives EV >= 2% at win probability p."""
    dec = (1 + EV_MIN) / max(p, 1e-6)
    if dec >= 2:
        return round((dec - 1) * 100)
    return round(-100 / (dec - 1))


def fmt_american(a) -> str:
    a = float(a)
    return f"+{a:.0f}" if a > 0 else f"{a:.0f}"
