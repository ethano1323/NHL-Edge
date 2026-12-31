# NHL Edge Model, v1.1

**Phase 2 (this release): a live site for S1**, the only rule that survived the backtest. Phase 1, the research backtest, is further down and still runs on its own.

## Phase 2: the S1 live site

### New in v1.1: every alerted play is tracked
| Change | Details |
|---|---|
| **Auto-tracked** | Every play sent to Discord is logged and graded at the **alert price**, whether or not you bet it. The tracker tests the model; your own bets stay under *My bets* |
| **No more "faded = not counted"** | A play whose edge disappears later is still tracked at its alert price. The site shows "edge gone" so you know not to bet it late |
| **⚠ Provisional plays** | If a **key player** in either team is day-to-day/questionable when the play appears, it goes out as ⚠ PROVISIONAL. Once every such player is ruled in or out (or at puck drop), it's re-priced: still EV ≥ 2% → ✅ CONFIRMED and tracked at that price, otherwise ❌ REMOVED and never counted. Both outcomes post to Discord |
| **Key player** | A skater averaging ≥ 30% of his team's on-ice events over the last 10 games (about the top five by ice time), or the goalie who started 6+ of the last 10. About 5–6 per team |
| **Injury source** | ESPN's NHL injury report, checked on every 30-minute pull. If it fails to load, plays go out without the check and the site says so |
| **One tracked play per game** | The opposite side of a game that already has a play is never added |
| **Second record** | The tracker also shows the same plays graded at the last pre-game price (≈ close), so you can see how much the alert timing matters |
| **Upgrade** | Plays logged by v1.0 are moved over automatically: each one counts at its first alert price, including ones v1.0 had marked faded |

**Upload for v1.1:** `index.html`, `scripts/live.py` and `scripts/fetch_pbp.py` (replace the old ones), and add the line `data/hist/players_*.parquet` to `.gitignore`. The next scheduled run picks it up; or use Actions → **NHL live** → Run workflow → mode **signals** to rebuild key players right away.

### What it does
- **Every morning (~8:17 AM CT):** rebuilds each team's **luck** (goals − xG at 5v5, last 20 games) from NHL play-by-play, grades last night's plays, and posts a recap to Discord.
- **Every 30 minutes (~9 AM–10:30 PM CT):** pulls ESPN's moneylines, marks teams on a **back-to-back**, and prices every game with S1. A play is posted when EV ≥ 2%, and new plays go to Discord.
- **Every play is 1u** and shows a **"bet at X or better"** price, so you can shop your books.
- **Paper trading until PROVEN.** Plays are tagged 📄 PAPER until **both** of these hold:
  1. Pooled z (backtest + every graded play since) ≥ 2.5.
  2. The site's own paper tracker is profitable over 100+ plays.

  Then plays switch to 🟢 LIVE automatically.
- **Tracking (v1.1):** every alerted play is tracked at its alert price. Provisional plays (key player questionable) are tracked at the price when the player is ruled in or out, or removed if the edge is gone. See *New in v1.1*.

```
S1:  P(home) = sigmoid( logit(no-vig ESPN P(home))
                        + 0.175 × (away on back-to-back − home on back-to-back)
                        − 0.056 × (home luck20 − away luck20) / 10 )
Bet the side with EV ≥ 2% at ESPN's price. 1u. Coefficients come from the Phase 1 fit seasons (data/backtest.json).
```

Backtest at ESPN closing prices: **+4.4%** (2019-22, 1,221 bets), **+5.1%** (2022-26, 1,594), **+8.0%** (2026-27, 161). At about 400 plays a season, the expected profit is ~+20u, with a normal swing of ±22u. A losing season is possible even if the edge is real.

### Setup (about 10 minutes)

**1. Upload the new files** into your `NHL-Edge` repo (Add file → Upload files, keeping folders):
```
index.html
scripts/s1.py
scripts/live.py
scripts/check_layout.py      (replaces the old one)
scripts/backtest.py          (replaces the old one: adds a build date so the tracker doesn't double-count)
tests/mock_espn.py           (optional, offline test)
```
`.github` won't drag in, so: **Add file → Create new file** → name it `.github/workflows/live.yml` → paste the contents of `live.yml` → **Commit**.

**2. Turn on the site:** Settings → Pages → *Deploy from a branch* → `main` / `(root)` → Save. The site will be at `https://<your-username>.github.io/NHL-Edge/`.

**3. Discord alerts:** in your existing Discord server, click **+** next to *Text Channels* → name it `nhl-edges` → ⚙ *Edit Channel* → **Integrations → Webhooks → New Webhook → Copy Webhook URL**. Then in the repo go to **Settings → Secrets and variables → Actions → New repository secret** → name `DISCORD_WEBHOOK_URL` → paste.
- Optional: add a **Variable** named `SITE_URL` with your site link, so alerts link to it.

**4. First run:** Actions → **NHL live** → Run workflow → mode **signals** → Run (about 3 minutes). After that it runs on its own.

**5. Optional, on the site's Settings tab:**
- **Unit size** in dollars.
- **Cross-device sync:** a token with *Gists: Read and write*.
- **↻ Refresh now:** the same token, also with *Actions: Read and write* on this repo. Your NFL/CBB token works if you add this repo to it.

### What an alert looks like
```
📄 PAPER · 1u · TOR ML +131 (Draft Kings) · TOR @ BUF, Mon 6:00 PM CT
   EV +6.2% · bet at +118 or better · BUF on a back-to-back; TOR luck -13.0 goals over 20 games
```

### Your nightly routine
1. In the hours before puck drop, open **Plays** or check Discord.
2. Find **the bet-at price or better** at your books. If you can't, skip it.
3. Tap **Save bet** (with your price and book) or **Skip…** with a reason.
4. Nothing else. Grading, the tracker and the PROVEN switch are all automatic.

### Site tabs
| Tab | Shows |
|---|---|
| Plays | Today's S1 plays: price, bet-at, EV, why (back-to-back / luck), Save / Skip, and PAPER/LIVE progress bars |
| All games | Every game: moneyline, market % vs. S1 %, EV both sides, back-to-backs, luck |
| Tracker | Paper record, units, ROI, monthly results, every graded play, and where S1 stands vs. PROVEN |
| My bets | Your saved bets graded at your price, plus how skipped plays would have done |
| Settings | Unit size, sync, refresh |

### Troubleshooting (Phase 2)
| Problem | Fix |
|---|---|
| Site says *data/site.json not found* | Run step 4 (NHL live → signals) once, and make sure Pages is on. |
| **STOPPED: ESPN didn't answer** | The next run (30 min later) tries again. |
| No Discord messages | Check the `DISCORD_WEBHOOK_URL` secret. Alerts go out only for new plays. |
| ↻ Refresh says 403/404 | The token needs this repo selected with *Actions: Read and write*. Check the repository name in Settings. |
| Fails at **Save** (403) | Settings → Actions → General → Workflow permissions → Read and write. |

Offline test: `python tests/mock_espn.py`, then `ESPN_MOCK_DIR=tests/fixtures NHL_NOW=2026-12-21T22:00:00+00:00 python scripts/live.py signals`.

---

# Phase 1: research backtest, v0.2

## New in v0.2 (Phase 1b)

| Change | Why |
|---|---|
| **In-game snapshots removed.** Any date with a line no pre-game NHL market would post (e.g. +700 or longer, −1000 or shorter, a total outside 4.5–7.5) is dropped, along with the dates between bad dates less than a week apart | ESPN stored live odds for April 9–21, 2024 (LAK +9000). That caused the 0-11 moneyline bets |
| **Underdog puck-line rules D4 / D5** (+1.5 only, pure EV ≥ 5% / ≥ 10%), plus a no-model baseline (every +1.5 dog) | The first run's puck-line profit came entirely from +1.5 underdogs |
| **Market + signals model (S1 / S2).** The no-vig close plus back-to-backs, luck (goals − xG, last 20) and missing regulars, with coefficients fit on the fit seasons only | Back-to-backs and luck were near-significant in both periods |
| **Missing-regulars input:** ice-time share of regular skaters (average ≥ 15% of team events, last 10 games) who aren't in tonight's lineup. Also offered to the goal model | The model's picks moved *away* from the line during the day, which suggests missing injury news |
| **Rule choice now includes 2020-21** when ESPN lines start late. The goal model still skips it | The fit period was only 2,611 games |
| **Stricter verdict**, shown in a table for every candidate rule | v0.1 called a tie with the close a PASS |
| **Live tracker:** this season's bets for every candidate rule | Post-hoc ideas have to prove themselves on new games |

**Verdict rules:** a rule is **PROVEN** if it's profitable in fit *and* validation with a pooled z ≥ 2.5. Rules marked *post-hoc* (D4, D5, S1, S2: ideas found by looking at the first run) also need 50+ profitable live bets. **PROMISING** = both periods profitable with pooled z ≥ 1.5. **PASS** = any PROVEN rule; **BORDERLINE** = only PROMISING ones; **FAIL** = none. Accuracy alone never passes.

**Upgrading from v0.1:** upload the changed files (`scripts/fetch_pbp.py`, `scripts/ratings.py`, `scripts/goalmodel.py`, `scripts/backtest.py`, `scripts/report.py`), add the line `data/hist/lineups_*.parquet` to `.gitignore`, then run **Actions → Phase 1 backtest** again. ESPN lines already saved are reused, so it takes about 10 minutes.

## Phase 1 in brief

Phase 1 answers one question before any website gets built: **does this model know something ESPN's closing line doesn't?** One GitHub Actions run does all of the following:

1. Downloads 13 seasons of NHL play-by-play (2013-14 to today, about 17,700 games).
2. Builds its own **xG model** and **opponent-adjusted team ratings** from that data, plus **goalie ratings** (goals saved above expected).
3. Turns those into a full final-score distribution for every game. That one distribution prices the moneyline, the puck line, totals and alt lines.
4. Pulls ESPN's closing lines and backtests six pre-registered rules per market. Every play is a **flat 1u**, graded at the closing price.
5. Writes a report with a **PASS / BORDERLINE / FAIL** verdict.

No API keys or secrets are needed, and nothing costs money.

## Decisions baked in

| Area | Decision |
|---|---|
| Odds | ESPN only (free). One book's price; no Odds API credits |
| Markets | Moneyline, puck line ±1.5, totals. Alt lines are priced by the model; the backtest checks their calibration |
| Sizing | **Every play 1u** |
| Success test | A rule must be **PROVEN**: profitable in both test periods with a pooled z ≥ 2.5 (post-hoc rules also need 50+ profitable live bets). See *Verdict rules* above |
| Overfitting guard | 6 rules written down before the backtest. Rules are chosen on 2014-15 to 2021-22 and checked on 2022-23 to 2025-26, which is never used to choose anything |

## Setup (about 10 minutes, then one long run)

### 1. Create the repo and upload the files
GitHub → **New repository** → name it `nhl-edge` → **Public** → **Add file → Upload files** → drag in everything from the zip, keeping the folders:

```
README.md
requirements.txt
.gitignore
scripts/common.py
scripts/check_layout.py
scripts/fetch_pbp.py
scripts/xg.py
scripts/ratings.py
scripts/goalmodel.py
scripts/espn_odds.py
scripts/backtest.py
scripts/report.py
tests/mock_odds.py
tests/test_espn_parser.py
.github/workflows/phase1.yml
```

If `.github` doesn't upload: **Add file → Create new file** → name it `.github/workflows/phase1.yml` → paste the contents.

### 2. Permissions
**Settings → Actions → General → Workflow permissions → Read and write → Save.**

### 3. Run it
**Actions → Phase 1 backtest → Run workflow** → leave *seasons* as `all` → **Run**.

| Step | Typical time |
|---|---|
| 1. Play-by-play download | 2–4 min |
| 2. xG, ratings, goal model | 3–5 min |
| 3. ESPN lines (saved after every season) | 15–45 min |
| 4. Backtest + report | under 1 min |

If it times out or ESPN hiccups, just run it again. Finished seasons are kept.

### 4. Read the result
Open **`reports/phase1_report.md`** in the repo. GitHub shows it formatted.

**Then send Claude two things:** the **Verdict** section and the **Data health** table (a screenshot is fine). If the run failed, send the last ~15 lines of the red step's log instead.

## What's in the report

| Section | What it tells you |
|---|---|
| Verdict | PASS → build Phase 2. BORDERLINE → build only the part that passed. FAIL → rethink before building anything |
| 1. Accuracy vs. the close | Log loss of the close, the pure model and the anchored blend. **w** = weight the best blend puts on the model; w > 0 means the model adds information |
| 2. Edge rules | All 6 rules × 3 markets: bets, W-L, ROI ± 1 standard error, in fit / validation / this season |
| 3. Edge ideas | Luck regression, back-to-backs, backup goalies, favorite/underdog pricing. Each is tested *after* accounting for the close |
| 4. Model CLV | Whether ESPN's line moves from open to close toward the model's side (only if ESPN has opening lines) |
| 5. Alt-line calibration | Predicted vs. actual for −2.5, Over 7.5, OT and more |
| 6. Goal model | Inputs, coefficients, the feature-selection steps, this season's OT and empty-net settings |
| 7. Data health | ESPN line coverage by season and market |

Every graded backtest bet is in `reports/backtest_bets.csv.gz`, which opens in Excel or Google Sheets.

## How the model works

```
xG (each unblocked shot): logistic regression on distance, angle, shot type, strength, rebound,
    rush, extra attacker. Each season is scored by a model fit on the OTHER seasons.

Team ratings, rebuilt before every game date from earlier games only
(weighted ridge, opponent- and home-adjusted; recent games count more, half-life about 90 days):
    5v5 xG for/against per 60 (score- and venue-adjusted) · PP xG per 60 / PK xG against
    PP minutes drawn/given · non-empty-net goals for/against per 60
    Each season starts from 50–60% of last season's rating.
Goalie rating = goals saved above expected per unblocked shot, about 1.5-season decay,
    shrunk toward average by 1,500 shots.

Expected xG for a team = 5v5 xG rate × 5v5 minutes + PP xG rate × expected PP minutes + other strengths

Goals (regulation, no empty-netters) ~ Poisson:
    log λ = b0 + b1·log(expected xG) + b2·log(goals-based expectation) + b3·opp goalie GSAx
          + b4·log(league scoring level) + b5·opponent's expected xG + b6·back-to-back + b7·opp back-to-back
          + b8·missing regulars
    Inputs beyond the core are kept only if they improve leave-one-season-out accuracy.
Matchup calibration: win-probability stretch and totals shrink, chosen on real results.
Score distribution: two Poissons, reshaped so ties (×1.5–1.8) and one-goal games (×1.2–1.4) happen as
    often as they really do. OT/SO goes slightly to the stronger team. Empty-netters come from the
    last two seasons (a team up 1 now adds one about half the time).
→ P(win incl. OT), P(win by 2+, 3+…), P(total over any line), all from one distribution.

Anchored = close + w × (model − close) on the log-odds scale, w fitted on the fit seasons (0–1).
```

## Pre-registered rules (identical for each market; 1u, at the closing price)

| Rule | Bet when… |
|---|---|
| R1 | Anchored EV ≥ 2% |
| R2 | Anchored EV ≥ 4% |
| R3 | Anchored EV ≥ 6% |
| R4 | Pure EV ≥ 5% |
| R5 | Pure EV ≥ 10% |
| R6 | Anchored EV ≥ 3% **and** pure EV ≥ 6% |

For every rule, the pure model must lean the same way, and there's at most one side per game per market. Each market's **pick** is the rule with the best fit-period ROI and at least 150 bets. A market is **ON** only if its pick is profitable in fit **and** validation.

## What Phase 1 can't test (Phase 2 tracks these live)

- **Goalie-news lag:** ESPN keeps no timestamps.
- **Injuries:** the history only knows who actually dressed (the missing-regulars input), not the injury news markets react to during the day.
- **Alt-line and puck-line prices beyond ±1.5:** ESPN shows one number. Alt lines get a calibration check instead.
- **Line shopping:** the backtest only has ESPN's one book. In Phase 2 every play shows a "bet at −X or better" price so you can shop by hand.

## Troubleshooting

| Problem | Fix |
|---|---|
| Fails at **Check repo layout** | The message names the missing file. Upload it into that folder. |
| **STOPPED: could not download play-by-play** | GitHub release hiccup. Run again. |
| **STOPPED: ESPN didn't answer** | ESPN is down or blocking. Run again later; finished seasons are kept. |
| Data health shows **0% for older seasons** | ESPN doesn't keep lines that far back. The backtest then splits the seasons it has and says so at the top. Send Claude the table. |
| Data health shows **low puck line or total %** | Those markets get fewer bets or switch off. Send Claude the table, since the parser may need a new ESPN layout. |
| Fails at **Save results** (403) | Settings → Actions → General → Workflow permissions → Read and write. |

## Offline test (how this version was tested)

```
python tests/test_espn_parser.py          # ESPN parser on each known JSON layout
PBP_LOCAL_DIR=<folder with pbp_YYYY.parquet> python scripts/fetch_pbp.py
python scripts/xg.py && python scripts/ratings.py && python scripts/goalmodel.py
python tests/mock_odds.py                 # FAKE lines (model + noise); results are meaningless
python scripts/backtest.py
```

The model steps were run on the real 2013-14 to 2026-27 play-by-play. Only the lines were simulated, because ESPN can't be reached from the build environment. **Delete `data/hist/odds_*.parquet` before a real run if you ever run the mock.**

## Files the workflow writes

`reports/phase1_report.md`, `reports/backtest_bets.csv.gz`, `data/backtest.json`, `data/goal_model.json`, `data/xg_report.json`, `data/hist/games_YYYY.parquet`, `data/hist/odds_YYYY.parquet`. Shots, features and predictions are rebuilt each run and not kept in git.

Data: NHL play-by-play via [sportsdataverse-data](https://github.com/sportsdataverse/sportsdataverse-data) (built from the official NHL API, refreshed daily), ESPN lines. For entertainment and research. Not financial advice.
