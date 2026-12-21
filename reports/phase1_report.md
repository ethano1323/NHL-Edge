# NHL Edge Model: Phase 1b backtest

_Built 2026-12-21 20:03 UTC. Every play is a flat **1u**, graded at ESPN's closing price (how you bet: in the hours before puck drop)._

## Verdict: 🟡 BORDERLINE

The anchored model is significantly more accurate than the closing moneyline on validation. Promising but not proven: Moneyline S1 (Market + signals EV ≥ 2%), pooled +4.8% (z 2.4); Moneyline S2 (Market + signals EV ≥ 4%), pooled +5.3% (z 2.0). These need more live bets.

| Period | Seasons | Used for |
|---|---|---|
| Fit | 2019-20 to 2021-22 | fitting the model and choosing one rule per market |
| Validation | 2022-23 to 2025-26 | checking only; never used to choose anything |
| Live | 2026-27 | this season to date |

> ⚠️ ESPN lines start in 2019-20, so rules are chosen on 2019-20 to 2021-22, including 2020-21 (the goal model itself still skips 2020-21).

**PASS** = at least one rule is **PROVEN**: profitable in fit *and* validation, pooled z ≥ 2.5, and, for ideas found by looking at earlier results (marked *post-hoc*), also profitable live on 50+ bets. **BORDERLINE** = only **PROMISING** rules (both periods profitable, pooled z ≥ 1.5). **FAIL** = neither. Accuracy alone never passes.

| Rule | Fit | Validation | Live | Pooled fit + validation | Status |
|---|---|---|---|---|---|
| Moneyline R4: Pure EV ≥ 5% | -2.1% ± 3.1 on 1550 (638-912) | +0.1% ± 2.8 on 1613 (760-853) | -15.3% ± 7.6 on 179 (77-102) | -1.0% ± 2.1 (z -0.5) | — no edge |
| Puck line ±1.5 R4: Pure EV ≥ 5% | -0.1% ± 2.6 on 1357 (742-615) | -0.2% ± 3.0 on 1361 (656-705) | +5.1% ± 8.9 on 172 (84-88) | -0.2% ± 2.0 (z -0.1) | — no edge |
| Puck line ±1.5 D4: Underdog +1.5 only, pure EV ≥ 5% *(post-hoc)* | +2.1% ± 2.6 on 1026 (628-398) | +1.8% ± 3.5 on 554 (340-214) | +12.7% ± 10.3 on 48 (35-13) | +2.0% ± 2.1 (z 1.0) | — no edge |
| Puck line ±1.5 D5: Underdog +1.5 only, pure EV ≥ 10% *(post-hoc)* | +3.4% ± 4.8 on 363 (209-154) | +11.8% ± 7.1 on 153 (97-56) | +0.4% ± 24.8 on 14 (8-6) | +5.9% ± 4.0 (z 1.5) | — no edge |
| Totals R4: Pure EV ≥ 5% | -4.4% ± 2.3 on 1755 (824-852-79) | +1.9% ± 2.7 on 1296 (653-612-31) | -15.2% ± 9.6 on 108 (46-62) | -1.7% ± 1.7 (z -1.0) | — no edge |
| Moneyline S1: Market + signals EV ≥ 2% *(post-hoc)* | +4.4% ± 3.1 on 1221 (635-586) | +5.1% ± 2.6 on 1594 (858-736) | +8.0% ± 8.9 on 161 (83-78) | +4.8% ± 2.0 (z 2.4) | 🟡 PROMISING |
| Moneyline S2: Market + signals EV ≥ 4% *(post-hoc)* | +5.0% ± 4.1 on 737 (372-365) | +5.5% ± 3.5 on 932 (486-446) | +5.1% ± 12.0 on 100 (47-53) | +5.3% ± 2.7 (z 2.0) | 🟡 PROMISING |

## 1. Accuracy vs. the closing line

Lower log loss = better predictions. **w** is how much weight the best blend puts on the model (0 = the close already knows everything the model does).

| Market | Period | Games | Close | Model | Anchored | Anchored − close (95% CI) | w |
|---|---|---|---|---|---|---|---|
| Moneyline | fit | 3,562 | 0.6593 | 0.6638 | 0.6593 | -0.0000 (-0.0003 to +0.0002) | 0.08 ± 0.17 |
| Moneyline | valid | 5,510 | 0.6630 | 0.6642 | 0.6628 | -0.0002 (-0.0004 to -0.0000) | 0.36 ± 0.15 |
| Moneyline | live | 584 | 0.6517 | 0.6583 | 0.6519 | +0.0002 (-0.0004 to +0.0007) |  |
| Puck line ±1.5 | fit | 3,466 | 0.6577 | 0.6613 | 0.6575 | -0.0003 (-0.0010 to +0.0005) | 0.21 ± 0.15 |
| Puck line ±1.5 | valid | 5,429 | 0.6540 | 0.6565 | 0.6539 | -0.0001 (-0.0006 to +0.0003) | 0.19 ± 0.15 |
| Puck line ±1.5 | live | 578 | 0.6470 | 0.6472 | 0.6464 | -0.0006 (-0.0021 to +0.0009) |  |
| Totals | fit | 3,392 | 0.6912 | 0.6994 | 0.6912 | -0.0000 (-0.0000 to -0.0000) | -0.05 ± 0.14 |
| Totals | valid | 5,405 | 0.6914 | 0.6933 | 0.6914 | -0.0000 (-0.0000 to -0.0000) | 0.22 ± 0.16 |
| Totals | live | 584 | 0.6922 | 0.6983 | 0.6922 | +0.0000 (+0.0000 to +0.0000) |  |

## 2. Edge rules (flat 1u, closing price)

Six rules were written down before the backtest. EV = expected profit per 1u. **Pick** = best fit-period ROI with at least 150 bets. A market is **ON** only if its pick is profitable in both fit and validation. ± is one standard error.

### Moneyline: ⚪ OFF (pick: R4)

| Rule | Fit bets | Fit ROI | Validation bets | Validation ROI | Live bets | Live ROI |
|---|---|---|---|---|---|---|
| R1 Anchored EV ≥ 2% | 0 bets | — | 0 bets | — | 0 bets | — |
| R2 Anchored EV ≥ 4% | 0 bets | — | 0 bets | — | 0 bets | — |
| R3 Anchored EV ≥ 6% | 0 bets | — | 0 bets | — | 0 bets | — |
| R4 ⭐ Pure EV ≥ 5% | 1550 (638-912) | -2.1% ± 3.1 | 1613 (760-853) | +0.1% ± 2.8 | 179 (77-102) | -15.3% ± 7.6 |
| R5 Pure EV ≥ 10% | 871 (331-540) | -2.1% ± 4.4 | 652 (298-354) | +6.7% ± 4.8 | 63 (31-32) | +7.5% ± 14.5 |
| R6 Both: anchored ≥ 3% and pure ≥ 6% | 0 bets | — | 0 bets | — | 0 bets | — |

### Puck line ±1.5: ⚪ OFF (pick: R4)

| Rule | Fit bets | Fit ROI | Validation bets | Validation ROI | Live bets | Live ROI |
|---|---|---|---|---|---|---|
| R1 Anchored EV ≥ 2% | 43 (18-25) | -4.5% ± 18.0 | 14 (5-9) | -6.0% ± 35.9 | 2 (2-0) | +136.0% |
| R2 Anchored EV ≥ 4% | 5 (0-5) | -100.0% | 4 (1-3) | -18.8% ± 81.2 | 0 bets | — |
| R3 Anchored EV ≥ 6% | 0 bets | — | 1 (0-1) | -100.0% | 0 bets | — |
| R4 ⭐ Pure EV ≥ 5% | 1357 (742-615) | -0.1% ± 2.6 | 1361 (656-705) | -0.2% ± 3.0 | 172 (84-88) | +5.1% ± 8.9 |
| R5 Pure EV ≥ 10% | 520 (260-260) | -0.4% ± 4.6 | 523 (241-282) | +4.3% ± 5.2 | 84 (29-55) | -18.0% ± 12.9 |
| R6 Both: anchored ≥ 3% and pure ≥ 6% | 19 (7-12) | -10.0% ± 28.0 | 7 (2-5) | -9.3% ± 58.6 | 0 bets | — |
| D4 Underdog +1.5 only, pure EV ≥ 5% *(Phase 1b)* | 1026 (628-398) | +2.1% ± 2.6 | 554 (340-214) | +1.8% ± 3.5 | 48 (35-13) | +12.7% ± 10.3 |
| D5 Underdog +1.5 only, pure EV ≥ 10% *(Phase 1b)* | 363 (209-154) | +3.4% ± 4.8 | 153 (97-56) | +11.8% ± 7.1 | 14 (8-6) | +0.4% ± 24.8 |
| Baseline: every +1.5 underdog, no model | 3466 (2139-1327) | -2.9% ± 1.3 | 5411 (3365-2046) | -3.1% ± 1.0 | 577 (357-220) | -5.5% ± 3.1 |

### Totals: ⚪ OFF (pick: R4)

| Rule | Fit bets | Fit ROI | Validation bets | Validation ROI | Live bets | Live ROI |
|---|---|---|---|---|---|---|
| R1 Anchored EV ≥ 2% | 0 bets | — | 0 bets | — | 0 bets | — |
| R2 Anchored EV ≥ 4% | 0 bets | — | 0 bets | — | 0 bets | — |
| R3 Anchored EV ≥ 6% | 0 bets | — | 0 bets | — | 0 bets | — |
| R4 ⭐ Pure EV ≥ 5% | 1755 (824-852-79) | -4.4% ± 2.3 | 1296 (653-612-31) | +1.9% ± 2.7 | 108 (46-62) | -15.2% ± 9.6 |
| R5 Pure EV ≥ 10% | 708 (326-346-36) | -4.4% ± 3.6 | 431 (224-198-9) | +6.7% ± 4.8 | 30 (13-17) | -12.8% ± 18.6 |
| R6 Both: anchored ≥ 3% and pure ≥ 6% | 0 bets | — | 0 bets | — | 0 bets | — |

### Moneyline: market + signals model *(Phase 1b)*

Starts from the no-vig closing line and adds three signals. Coefficients are fit on the fit seasons only, then used unchanged on validation and live. Validation coefficients are shown as a check that each effect holds up.

| Signal | Fit β ± SE | Validation β ± SE |
|---|---|---|
| Back-to-back (away minus home) | +0.175 ± 0.084 | +0.148 ± 0.064 |
| Luck, last 20 (home minus away, per 10 goals) | -0.056 ± 0.028 | -0.051 ± 0.022 |
| Missing regulars (away minus home, ice-time share) | +0.256 ± 0.094 | +0.072 ± 0.081 |

| Rule | Fit bets | Fit ROI | Validation bets | Validation ROI | Live bets | Live ROI |
|---|---|---|---|---|---|---|
| S1 Market + signals EV ≥ 2% | 1221 (635-586) | +4.4% ± 3.1 | 1594 (858-736) | +5.1% ± 2.6 | 161 (83-78) | +8.0% ± 8.9 |
| S2 Market + signals EV ≥ 4% | 737 (372-365) | +5.0% ± 4.1 | 932 (486-446) | +5.5% ± 3.5 | 100 (47-53) | +5.1% ± 12.0 |

## Live tracker: this season's bets for each rule in the verdict table

**Moneyline R4 (Pure EV ≥ 5%)**: 179 (77-102), ROI -15.3% ± 7.6

| Date | Game | Bet | Price | Result | Units |
|---|---|---|---|---|---|
| 2026-12-17 | SEA @ CBJ | SEA | +160 | L | -1.00 |
| 2026-12-17 | STL @ BOS | STL | +120 | W | +1.20 |
| 2026-12-17 | CAR @ UTA | CAR | -185 | L | -1.00 |
| 2026-12-19 | STL @ WSH | STL | +170 | W | +1.70 |
| 2026-12-19 | TBL @ TOR | TBL | -135 | W | +0.74 |
| 2026-12-19 | UTA @ EDM | UTA | +110 | L | -1.00 |
| 2026-12-19 | SJS @ VAN | VAN | +136 | L | -1.00 |
| 2026-12-20 | SEA @ COL | SEA | +310 | L | -1.00 |
| 2026-12-20 | PHI @ BOS | PHI | -102 | W | +0.98 |
| 2026-12-20 | TBL @ DET | TBL | -105 | L | -1.00 |

**Puck line ±1.5 R4 (Pure EV ≥ 5%)**: 172 (84-88), ROI +5.1% ± 8.9

| Date | Game | Bet | Price | Result | Units |
|---|---|---|---|---|---|
| 2026-12-15 | TOR @ MIN | MIN -1.5 | +145 | L | -1.00 |
| 2026-12-15 | CAR @ CBJ | CAR -1.5 | -112 | W | +0.89 |
| 2026-12-15 | WPG @ STL | STL -1.5 | +210 | L | -1.00 |
| 2026-12-17 | CAR @ UTA | CAR -1.5 | +130 | L | -1.00 |
| 2026-12-17 | SEA @ CBJ | SEA +1.5 | -148 | W | +0.68 |
| 2026-12-17 | STL @ BOS | STL +1.5 | -205 | W | +0.49 |
| 2026-12-18 | CAR @ COL | CAR -1.5 | +195 | L | -1.00 |
| 2026-12-19 | TBL @ TOR | TBL -1.5 | +185 | W | +1.85 |
| 2026-12-20 | SEA @ COL | SEA +1.5 | +130 | W | +1.30 |
| 2026-12-20 | PHI @ BOS | PHI +1.5 | -250 | W | +0.40 |

**Puck line ±1.5 D4 (Underdog +1.5 only, pure EV ≥ 5%)**: 48 (35-13), ROI +12.7% ± 10.3

| Date | Game | Bet | Price | Result | Units |
|---|---|---|---|---|---|
| 2026-12-05 | TBL @ OTT | TBL +1.5 | -192 | L | -1.00 |
| 2026-12-06 | OTT @ MTL | OTT +1.5 | -245 | W | +0.41 |
| 2026-12-08 | SEA @ SJS | SEA +1.5 | -198 | W | +0.51 |
| 2026-12-10 | PIT @ FLA | PIT +1.5 | -142 | L | -1.00 |
| 2026-12-10 | ANA @ MTL | ANA +1.5 | -135 | W | +0.74 |
| 2026-12-14 | VAN @ SJS | VAN +1.5 | -135 | L | -1.00 |
| 2026-12-17 | SEA @ CBJ | SEA +1.5 | -148 | W | +0.68 |
| 2026-12-17 | STL @ BOS | STL +1.5 | -205 | W | +0.49 |
| 2026-12-20 | SEA @ COL | SEA +1.5 | +130 | W | +1.30 |
| 2026-12-20 | PHI @ BOS | PHI +1.5 | -250 | W | +0.40 |

**Puck line ±1.5 D5 (Underdog +1.5 only, pure EV ≥ 10%)**: 14 (8-6), ROI +0.4% ± 24.8

| Date | Game | Bet | Price | Result | Units |
|---|---|---|---|---|---|
| 2026-10-07 | PIT @ WSH | PIT +1.5 | -185 | L | -1.00 |
| 2026-10-11 | SEA @ WSH | SEA +1.5 | -142 | W | +0.70 |
| 2026-10-15 | SEA @ TBL | SEA +1.5 | -112 | W | +0.89 |
| 2026-10-31 | CGY @ COL | CGY +1.5 | +140 | L | -1.00 |
| 2026-11-27 | SEA @ EDM | SEA +1.5 | -135 | W | +0.74 |
| 2026-11-28 | UTA @ DAL | UTA +1.5 | -198 | L | -1.00 |
| 2026-12-02 | TBL @ MTL | TBL +1.5 | -225 | W | +0.44 |
| 2026-12-08 | SEA @ SJS | SEA +1.5 | -198 | W | +0.51 |
| 2026-12-14 | VAN @ SJS | VAN +1.5 | -135 | L | -1.00 |
| 2026-12-20 | SEA @ COL | SEA +1.5 | +130 | W | +1.30 |

**Totals R4 (Pure EV ≥ 5%)**: 108 (46-62), ROI -15.2% ± 9.6

| Date | Game | Bet | Price | Result | Units |
|---|---|---|---|---|---|
| 2026-12-10 | NSH @ VAN | Over 6.5 | -108 | L | -1.00 |
| 2026-12-12 | EDM @ OTT | Over 5.5 | -102 | L | -1.00 |
| 2026-12-13 | TBL @ STL | Over 5.5 | -125 | W | +0.80 |
| 2026-12-13 | BOS @ CAR | Over 6.5 | -108 | L | -1.00 |
| 2026-12-14 | FLA @ PHI | Over 5.5 | -122 | W | +0.82 |
| 2026-12-15 | FLA @ BOS | Over 6.5 | +110 | W | +1.10 |
| 2026-12-15 | WSH @ DAL | Over 5.5 | -115 | L | -1.00 |
| 2026-12-17 | CAR @ UTA | Over 6.5 | -110 | L | -1.00 |
| 2026-12-18 | SEA @ PIT | Under 6.5 | +100 | L | -1.00 |
| 2026-12-19 | BOS @ NJD | Under 6.5 | +110 | L | -1.00 |

**Moneyline S1 (Market + signals EV ≥ 2%)**: 161 (83-78), ROI +8.0% ± 8.9

| Date | Game | Bet | Price | Result | Units |
|---|---|---|---|---|---|
| 2026-12-17 | TOR @ NJD | TOR | +164 | L | -1.00 |
| 2026-12-18 | CAR @ COL | COL | +105 | L | -1.00 |
| 2026-12-18 | ANA @ MIN | ANA | +150 | L | -1.00 |
| 2026-12-18 | CHI @ OTT | CHI | +280 | W | +2.80 |
| 2026-12-20 | NSH @ NJD | NSH | +130 | W | +1.30 |
| 2026-12-20 | PHI @ BOS | PHI | -102 | W | +0.98 |
| 2026-12-20 | ANA @ EDM | ANA | +114 | L | -1.00 |
| 2026-12-20 | OTT @ CHI | CHI | +245 | L | -1.00 |
| 2026-12-20 | TBL @ DET | DET | -115 | W | +0.87 |
| 2026-12-20 | NYR @ NYI | NYR | -108 | L | -1.00 |

**Moneyline S2 (Market + signals EV ≥ 4%)**: 100 (47-53), ROI +5.1% ± 12.0

| Date | Game | Bet | Price | Result | Units |
|---|---|---|---|---|---|
| 2026-12-15 | FLA @ BOS | BOS | +105 | W | +1.05 |
| 2026-12-17 | TOR @ NJD | TOR | +164 | L | -1.00 |
| 2026-12-18 | CAR @ COL | COL | +105 | L | -1.00 |
| 2026-12-18 | ANA @ MIN | ANA | +150 | L | -1.00 |
| 2026-12-18 | CHI @ OTT | CHI | +280 | W | +2.80 |
| 2026-12-20 | NSH @ NJD | NSH | +130 | W | +1.30 |
| 2026-12-20 | PHI @ BOS | PHI | -102 | W | +0.98 |
| 2026-12-20 | ANA @ EDM | ANA | +114 | L | -1.00 |
| 2026-12-20 | OTT @ CHI | CHI | +245 | L | -1.00 |
| 2026-12-20 | TBL @ DET | DET | -115 | W | +0.87 |

## 3. Edge ideas (moneyline)

Each idea is tested as: does it predict results *after* accounting for the closing line? |z| ≥ 2 is a real signal; it has to hold in **both** periods with the same sign.

| Idea | What's measured | Fit β (z) | Validation β (z) | Holds? |
|---|---|---|---|---|
| Luck regression | Home minus away (goals − xG) differential, last 20 games, per 10 goals. Negative = the market overrates teams on a lucky run. | -0.047 (-1.7) | -0.048 (-2.2) | — |
| Back-to-backs | Away team on a back-to-back minus home team on one. Positive = the market underrates fatigue. | +0.183 (+2.2) | +0.147 (+2.3) | ✅ |
| Backup goalies | Away backup starting minus home backup starting. Positive = the market underrates the backup drop-off. | +0.003 (+0.1) | -0.044 (-1.1) | — |
| Missing regulars | Away minus home ice-time share of regulars out tonight (1.0 ≈ two to three regulars). Positive = the market underrates missing players. | +0.240 (+2.6) | +0.061 (+0.8) | — |
| Favorite/underdog pricing | Calibration of the close itself (log-odds). Negative = favorites are overpriced and underdogs are value. | +0.111 (+1.5) | +0.024 (+0.4) | — |
| Model edge (pure) | Model log-odds minus market. Positive = the model adds information. | +0.075 (+0.5) | +0.358 (+2.5) | — |

**Goalie-news lag** can't be backtested (ESPN keeps no timestamps). Phase 2 tracks it live: every play logs the price when the starter is confirmed vs. the close.

## 4. Model CLV (opening → closing line)

| Market | Plays with an opening line | Close moved toward the play | Avg move |
|---|---|---|---|
| Moneyline | 1,398 | 31% | -1.02 pts of win prob |

Above 50% means the market moves toward the model during the day: a sign the edge is real. It also says whether betting earlier would pay (you currently bet late).

## 5. Alt-line calibration (validation seasons)

No alt-line prices exist in the backtest, so this checks the probabilities instead. Good = predicted ≈ actual overall and in the lowest/highest fifth of games.

| Event | Predicted | Actual | Lowest fifth (pred → actual) | Highest fifth (pred → actual) |
|---|---|---|---|---|
| Home wins by 2+ (home −1.5) | 32.6% | 32.5% | 18.8% → 20.0% | 48.4% → 46.4% |
| Home wins by 3+ (home −2.5) | 22.6% | 22.3% | 11.4% → 12.1% | 36.7% → 32.6% |
| Away wins by 2+ (away −1.5) | 27.7% | 27.3% | 15.2% → 14.9% | 42.5% → 40.8% |
| Away wins by 3+ (away −2.5) | 18.6% | 18.0% | 8.8% → 8.6% | 31.1% → 29.1% |
| Goes to OT/SO | 22.5% | 22.4% | 19.6% → 22.1% | 24.8% → 21.4% |
| Total 5 or fewer (Under 5.5) | 44.4% | 43.0% | 36.8% → 36.8% | 52.5% → 48.2% |
| Total 7+ (Over 6.5) | 45.6% | 45.7% | 37.6% → 40.8% | 53.3% → 52.6% |
| Total 8+ (Over 7.5) | 25.6% | 25.2% | 19.0% → 22.7% | 32.4% → 29.6% |
| Total 4 or fewer (Under 4.5) | 21.9% | 21.0% | 16.8% → 16.9% | 27.8% → 25.1% |

## 6. The goal model

Regulation goals (no empty-netters) for each team ~ Poisson, log link:

| Input | Coefficient |
|---|---|
| `log_xexp` | +0.5821 |
| `opp_gsax` | -0.1410 |
| `home` | -0.0063 |
| `log_gexp` | +0.4175 |
| `log_league` | +0.3688 |
| `opp_log_xexp` | -0.2109 |
| `b2b` | -0.0478 |
| `miss` | -0.0636 |
| `opp_b2b` | +0.0409 |

Forward selection (kept if mean deviance drops ≥ 0.0002, leave-one-season-out on fit seasons):

- core: log_xexp, opp_gsax, home: deviance 1.00962
- try log_gexp: deviance 0.99991, gain +0.00971 → kept
- try log_league: deviance 0.99918, gain +0.00073 → kept
- try opp_log_xexp: deviance 0.99814, gain +0.00104 → kept
- try b2b: deviance 0.99759, gain +0.00055 → kept
- try miss: deviance 0.99717, gain +0.00042 → kept
- try opp_b2b: deviance 0.99681, gain +0.00036 → kept
- try playoff: deviance 0.99666, gain +0.00015 → dropped

This season's structure (from the two seasons before it): ties ×1.79, one-goal games ×1.39 vs. plain Poisson; leader up 1 adds an empty-netter 50% of the time, up 2: 70%.

xG model: AUC 0.735–0.759 by season (public models: ~0.75–0.78).

## 7. Data health

| Season | Games | ESPN moneyline | Puck line | Total | Opening ML | Dropped (in-game snapshot) | Puck line side fixed | Book |
|---|---|---|---|---|---|---|---|---|
| 2013-14 | 1,323 | 0% | 0% | 0% | 0% | 0 | 0 | — |
| 2014-15 | 1,319 | 0% | 0% | 0% | 0% | 0 | 0 | — |
| 2015-16 | 1,321 | 0% | 0% | 0% | 0% | 0 | 0 | — |
| 2016-17 | 1,317 | 0% | 0% | 0% | 0% | 0 | 0 | — |
| 2017-18 | 1,355 | 0% | 0% | 0% | 0% | 0 | 0 | — |
| 2018-19 | 1,358 | 1% | 1% | 1% | 0% | 0 | 0 | Caesar's |
| 2019-20 | 1,212 | 100% | 98% | 100% | 0% | 0 | 25 | CG Technology |
| 2020-21 | 952 | 100% | 97% | 100% | 0% | 0 | 29 | Caesars |
| 2021-22 | 1,401 | 100% | 97% | 100% | 0% | 0 | 43 | Caesars Sportsbook |
| 2022-23 | 1,400 | 100% | 97% | 100% | 0% | 0 | 43 | Caesars Sportsbook |
| 2023-24 | 1,400 | 94% | 93% | 94% | 93% | 80 | 11 | BetfairSportsbook |
| 2024-25 | 1,398 | 100% | 99% | 100% | 100% | 0 | 9 | ESPN BET |
| 2025-26 | 1,394 | 100% | 98% | 100% | 100% | 0 | 21 | Draft Kings |
| 2026-27 | 584 | 100% | 99% | 100% | 100% | 0 | 6 | Draft Kings |

Every graded bet is in `reports/backtest_bets.csv.gz` (open it in Excel or Google Sheets).

_Data: NHL play-by-play via sportsdataverse-data (from the official NHL API), ESPN lines. For entertainment and research. Not financial advice._
