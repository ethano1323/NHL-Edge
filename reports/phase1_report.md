# NHL Edge Model: Phase 1 backtest

_Built 2026-12-21 19:05 UTC. Every play is a flat **1u**, graded at ESPN's closing price (how you bet: in the hours before puck drop)._

## Verdict: ✅ PASS

The anchored model beat the closing moneyline on 2022-23 to 2025-26 log loss (but the 95% CI includes zero). Profitable in both periods: Puck line ±1.5.

| Period | Seasons | Used for |
|---|---|---|
| Fit | 2019-20 to 2021-22 (2020-21 skipped) | fitting the model and choosing one rule per market |
| Validation | 2022-23 to 2025-26 | checking only; never used to choose anything |
| Live | 2026-27 | this season to date |

**PASS** = the market-anchored model beats the close on validation log loss **and** at least one market's rule is profitable in both periods. **BORDERLINE** = one of the two. Build Phase 2 on PASS; on BORDERLINE, only the passing part.

## 1. Accuracy vs. the closing line

Lower log loss = better predictions. **w** is how much weight the best blend puts on the model (0 = the close already knows everything the model does).

| Market | Period | Games | Close | Model | Anchored | Anchored − close (95% CI) | w |
|---|---|---|---|---|---|---|---|
| Moneyline | fit | 2,611 | 0.6606 | 0.6655 | 0.6605 | -0.0000 (-0.0002 to +0.0002) | 0.05 ± 0.19 |
| Moneyline | valid | 5,590 | 0.6614 | 0.6645 | 0.6613 | -0.0001 (-0.0002 to +0.0000) | 0.25 ± 0.13 |
| Moneyline | live | 584 | 0.6517 | 0.6586 | 0.6519 | +0.0001 (-0.0003 to +0.0005) |  |
| Puck line ±1.5 | fit | 2,611 | 0.6576 | 0.6607 | 0.6570 | -0.0006 (-0.0021 to +0.0008) | 0.29 ± 0.16 |
| Puck line ±1.5 | valid | 5,587 | 0.6532 | 0.6557 | 0.6526 | -0.0005 (-0.0014 to +0.0003) | 0.29 ± 0.12 |
| Puck line ±1.5 | live | 584 | 0.6499 | 0.6516 | 0.6495 | -0.0004 (-0.0025 to +0.0019) |  |
| Totals | fit | 2,490 | 0.6918 | 0.7001 | 0.6918 | -0.0000 (-0.0000 to +0.0000) | -0.10 ± 0.17 |
| Totals | valid | 5,480 | 0.6913 | 0.6927 | 0.6913 | -0.0000 (-0.0000 to -0.0000) | 0.29 ± 0.16 |
| Totals | live | 584 | 0.6922 | 0.6984 | 0.6922 | +0.0000 (-0.0000 to +0.0000) |  |

## 2. Edge rules (flat 1u, closing price)

Six rules were written down before the backtest. EV = expected profit per 1u. **Pick** = best fit-period ROI with at least 150 bets. A market is **ON** only if its pick is profitable in both fit and validation. ± is one standard error.

### Moneyline: ⚪ OFF (pick: R4)

| Rule | Fit bets | Fit ROI | Validation bets | Validation ROI | Live bets | Live ROI |
|---|---|---|---|---|---|---|
| R1 Anchored EV ≥ 2% | 0 bets | — | 11 (0-11) | -100.0% | 0 bets | — |
| R2 Anchored EV ≥ 4% | 0 bets | — | 11 (0-11) | -100.0% | 0 bets | — |
| R3 Anchored EV ≥ 6% | 0 bets | — | 10 (0-10) | -100.0% | 0 bets | — |
| R4 ⭐ Pure EV ≥ 5% | 1173 (490-683) | -1.9% ± 3.6 | 1710 (770-940) | -3.6% ± 2.7 | 186 (83-103) | -12.6% ± 7.4 |
| R5 Pure EV ≥ 10% | 660 (246-414) | -5.5% ± 5.0 | 728 (318-410) | +1.8% ± 4.5 | 76 (36-40) | +1.0% ± 12.8 |
| R6 Both: anchored ≥ 3% and pure ≥ 6% | 0 bets | — | 11 (0-11) | -100.0% | 0 bets | — |

### Puck line ±1.5: 🟢 ON (pick: R5)

| Rule | Fit bets | Fit ROI | Validation bets | Validation ROI | Live bets | Live ROI |
|---|---|---|---|---|---|---|
| R1 Anchored EV ≥ 2% | 181 (85-96) | +2.1% ± 8.6 | 165 (89-76) | +31.9% ± 10.1 | 16 (8-8) | +20.5% ± 32.2 |
| R2 Anchored EV ≥ 4% | 49 (25-24) | +33.6% ± 19.7 | 53 (25-28) | +31.4% ± 20.0 | 4 (2-2) | +9.5% ± 63.6 |
| R3 Anchored EV ≥ 6% | 23 (13-10) | +64.1% ± 31.1 | 32 (17-15) | +60.4% ± 27.7 | 0 bets | — |
| R4 Pure EV ≥ 5% | 1037 (552-485) | -0.4% ± 3.1 | 1439 (694-745) | +0.4% ± 2.9 | 189 (89-100) | +2.3% ± 8.5 |
| R5 ⭐ Pure EV ≥ 10% | 448 (236-212) | +5.6% ± 5.1 | 562 (250-312) | +2.9% ± 5.1 | 81 (30-51) | -10.2% ± 13.6 |
| R6 Both: anchored ≥ 3% and pure ≥ 6% | 92 (44-48) | +14.9% ± 13.2 | 87 (47-40) | +41.0% ± 14.7 | 7 (4-3) | +36.3% ± 48.9 |

### Totals: ⚪ OFF (pick: R5)

| Rule | Fit bets | Fit ROI | Validation bets | Validation ROI | Live bets | Live ROI |
|---|---|---|---|---|---|---|
| R1 Anchored EV ≥ 2% | 0 bets | — | 0 bets | — | 0 bets | — |
| R2 Anchored EV ≥ 4% | 0 bets | — | 0 bets | — | 0 bets | — |
| R3 Anchored EV ≥ 6% | 0 bets | — | 0 bets | — | 0 bets | — |
| R4 Pure EV ≥ 5% | 1227 (576-596-55) | -4.5% ± 2.7 | 1234 (633-574-27) | +3.8% ± 2.8 | 95 (45-50) | -5.9% ± 10.3 |
| R5 ⭐ Pure EV ≥ 10% | 468 (222-225-21) | -2.1% ± 4.5 | 419 (210-200-9) | +3.4% ± 4.9 | 22 (11-11) | +1.0% ± 22.1 |
| R6 Both: anchored ≥ 3% and pure ≥ 6% | 0 bets | — | 0 bets | — | 0 bets | — |

## 3. Edge ideas (moneyline)

Each idea is tested as: does it predict results *after* accounting for the closing line? |z| ≥ 2 is a real signal; it has to hold in **both** periods with the same sign.

| Idea | What's measured | Fit β (z) | Validation β (z) | Holds? |
|---|---|---|---|---|
| Luck regression | Home minus away (goals − xG) differential, last 20 games, per 10 goals. Negative = the market overrates teams on a lucky run. | -0.057 (-1.7) | -0.052 (-2.4) | — |
| Back-to-backs | Away team on a back-to-back minus home team on one. Positive = the market underrates fatigue. | +0.141 (+1.6) | +0.142 (+2.2) | — |
| Backup goalies | Away backup starting minus home backup starting. Positive = the market underrates the backup drop-off. | -0.026 (-0.4) | -0.049 (-1.2) | — |
| Favorite/underdog pricing | Calibration of the close itself (log-odds). Negative = favorites are overpriced and underdogs are value. | +0.081 (+0.9) | +0.030 (+0.5) | — |
| Model edge (pure) | Model log-odds minus market. Positive = the model adds information. | +0.051 (+0.3) | +0.247 (+1.9) | — |

**Goalie-news lag** can't be backtested (ESPN keeps no timestamps). Phase 2 tracks it live: every play logs the price when the starter is confirmed vs. the close.

## 4. Model CLV (opening → closing line)

| Market | Plays with an opening line | Close moved toward the play | Avg move |
|---|---|---|---|
| Moneyline | 1,475 | 26% | -1.35 pts of win prob |

Above 50% means the market moves toward the model during the day: a sign the edge is real. It also says whether betting earlier would pay (you currently bet late).

## 5. Alt-line calibration (validation seasons)

No alt-line prices exist in the backtest, so this checks the probabilities instead. Good = predicted ≈ actual overall and in the lowest/highest fifth of games.

| Event | Predicted | Actual | Lowest fifth (pred → actual) | Highest fifth (pred → actual) |
|---|---|---|---|---|
| Home wins by 2+ (home −1.5) | 32.5% | 32.5% | 18.9% → 19.7% | 48.2% → 46.0% |
| Home wins by 3+ (home −2.5) | 22.5% | 22.3% | 11.5% → 12.4% | 36.5% → 32.7% |
| Away wins by 2+ (away −1.5) | 27.8% | 27.3% | 15.3% → 15.0% | 42.3% → 40.5% |
| Away wins by 3+ (away −2.5) | 18.6% | 18.0% | 8.9% → 8.8% | 30.9% → 29.0% |
| Goes to OT/SO | 22.5% | 22.4% | 19.6% → 21.2% | 24.8% → 20.5% |
| Total 5 or fewer (Under 5.5) | 44.5% | 43.0% | 37.1% → 36.7% | 52.6% → 48.7% |
| Total 7+ (Over 6.5) | 45.4% | 45.7% | 37.6% → 40.1% | 53.0% → 53.1% |
| Total 8+ (Over 7.5) | 25.5% | 25.2% | 19.0% → 22.4% | 32.2% → 30.7% |
| Total 4 or fewer (Under 4.5) | 22.0% | 21.0% | 17.0% → 17.6% | 27.9% → 25.9% |

## 6. The goal model

Regulation goals (no empty-netters) for each team ~ Poisson, log link:

| Input | Coefficient |
|---|---|
| `log_xexp` | +0.5835 |
| `opp_gsax` | -0.1295 |
| `home` | -0.0083 |
| `log_gexp` | +0.4352 |
| `log_league` | +0.3380 |
| `opp_log_xexp` | -0.2107 |
| `b2b` | -0.0504 |
| `opp_b2b` | +0.0413 |

Forward selection (kept if mean deviance drops ≥ 0.0002, leave-one-season-out on fit seasons):

- core: log_xexp, opp_gsax, home: deviance 1.00962
- try log_gexp: deviance 0.99991, gain +0.00971 → kept
- try log_league: deviance 0.99918, gain +0.00073 → kept
- try opp_log_xexp: deviance 0.99814, gain +0.00104 → kept
- try b2b: deviance 0.99759, gain +0.00055 → kept
- try opp_b2b: deviance 0.99724, gain +0.00035 → kept
- try playoff: deviance 0.99714, gain +0.00010 → dropped

This season's structure (from the two seasons before it): ties ×1.79, one-goal games ×1.39 vs. plain Poisson; leader up 1 adds an empty-netter 50% of the time, up 2: 70%.

xG model: AUC 0.735–0.759 by season (public models: ~0.75–0.78).

## 7. Data health

| Season | Games | ESPN moneyline | Puck line | Total | Opening ML | Book |
|---|---|---|---|---|---|---|
| 2013-14 | 1,323 | 0% | 0% | 0% | 0% | — |
| 2014-15 | 1,319 | 0% | 0% | 0% | 0% | — |
| 2015-16 | 1,321 | 0% | 0% | 0% | 0% | — |
| 2016-17 | 1,317 | 0% | 0% | 0% | 0% | — |
| 2017-18 | 1,355 | 0% | 0% | 0% | 0% | — |
| 2018-19 | 1,358 | 1% | 1% | 1% | 0% | Caesar's |
| 2019-20 | 1,212 | 100% | 100% | 100% | 0% | CG Technology |
| 2020-21 | 952 | 100% | 100% | 100% | 0% | Caesars |
| 2021-22 | 1,401 | 100% | 100% | 100% | 0% | Caesars Sportsbook |
| 2022-23 | 1,400 | 100% | 100% | 100% | 0% | Caesars Sportsbook |
| 2023-24 | 1,400 | 100% | 100% | 100% | 98% | BetfairSportsbook |
| 2024-25 | 1,398 | 100% | 100% | 100% | 100% | ESPN BET |
| 2025-26 | 1,394 | 100% | 100% | 100% | 100% | Draft Kings |
| 2026-27 | 584 | 100% | 100% | 100% | 100% | Draft Kings |

Every graded bet is in `reports/backtest_bets.csv.gz` (open it in Excel or Google Sheets).

_Data: NHL play-by-play via sportsdataverse-data (from the official NHL API), ESPN lines. For entertainment and research. Not financial advice._
