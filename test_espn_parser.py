"""Checks the ESPN odds parser on each JSON layout ESPN has used. Run: python tests/test_espn_parser.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from espn_odds import best_provider, nhl_abbr, parse_provider  # noqa: E402

# 2024+ layout: open/close blocks per market
NEW = {
    "provider": {"name": "ESPN BET"},
    "moneyline": {"home": {"open": {"odds": "-140"}, "close": {"odds": "-155"}},
                  "away": {"open": {"odds": "+120"}, "close": {"odds": "+130"}}},
    "pointSpread": {"home": {"close": {"line": "-1.5", "odds": "+165"}},
                    "away": {"close": {"line": "+1.5", "odds": "-200"}}},
    "total": {"over": {"open": {"line": "o6"}, "close": {"line": "o6.5", "odds": "+100"}},
              "under": {"close": {"line": "u6.5", "odds": "-120"}}},
}
# older pickcenter layout: flat numbers, spread from the favorite flag
OLD = {
    "provider": {"name": "Caesars Sportsbook"}, "details": "TOR -150", "overUnder": 5.5, "spread": 1.5,
    "overOdds": -115, "underOdds": -105,
    "homeTeamOdds": {"favorite": False, "moneyLine": 130, "spreadOdds": -210},
    "awayTeamOdds": {"favorite": True, "moneyLine": -150, "spreadOdds": 175},
}
# core-API layout: open/close dicts with 'american' strings
CORE = {
    "provider": {"name": "DraftKings"}, "overUnder": 6.5,
    "homeTeamOdds": {"favorite": True, "close": {"moneyLine": {"american": "-180"}, "pointSpread": {"american": "-1.5"},
                                                   "spread": {"american": "+140"}},
                     "open": {"moneyLine": {"american": "-170"}}},
    "awayTeamOdds": {"close": {"moneyLine": {"american": "+150"}, "spread": {"american": "-165"}},
                     "open": {"moneyLine": {"american": "+145"}}},
    "close": {"over": {"american": "-110"}, "under": {"american": "-110"}, "total": {"american": "6.5"}},
}
BROKEN = {"provider": {"name": "x"}, "homeTeamOdds": {"moneyLine": 5}, "awayTeamOdds": {}}


def test():
    a = parse_provider(NEW)
    assert (a["ml_h"], a["ml_a"], a["ml_h_open"]) == (-155, 130, -140), a
    assert (a["pl_line_h"], a["pl_h"], a["pl_a"]) == (-1.5, 165, -200), a
    assert (a["tot_line"], a["over"], a["under"], a["tot_line_open"]) == (6.5, 100, -120, 6.0), a
    b = parse_provider(OLD)
    assert (b["ml_h"], b["ml_a"]) == (130, -150), b
    assert (b["pl_line_h"], b["pl_h"], b["pl_a"]) == (1.5, -210, 175), b
    assert (b["tot_line"], b["over"], b["under"]) == (5.5, -115, -105), b
    c = parse_provider(CORE)
    assert (c["ml_h"], c["ml_a"], c["ml_h_open"]) == (-180, 150, -170), c
    assert (c["pl_line_h"], c["pl_h"], c["pl_a"]) == (-1.5, 140, -165), c
    assert (c["tot_line"], c["over"], c["under"]) == (6.5, -110, -110), c
    d = parse_provider(BROKEN)
    assert d["ml_h"] is None and d["tot_line"] is None, d
    assert best_provider([BROKEN, OLD, NEW])["provider"] in ("ESPN BET", "Caesars Sportsbook")
    assert nhl_abbr("TB") == "TBL" and nhl_abbr("UTAH") == "UTA" and nhl_abbr("BOS") == "BOS"
    print("ESPN parser: all layouts OK")


if __name__ == "__main__":
    test()
