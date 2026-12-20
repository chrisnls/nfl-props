# Prop Edge — NFL · Handoff

**Live site:** <https://chrisnls.github.io/nfl-props/>
**Repo:** `chrisnls/nfl-props` (public; GitHub Pages deploys from the "Build props" workflow)

A personal NFL player-prop board. It costs nothing to run: nflverse stats, The-Odds-API free tier, GitHub Actions and GitHub Pages. `pipeline/build.py` writes `site/data/props.json`, and `site/index.html` is a single static page that reads it.

## How the model works

For each player × market that has a line this week:

1. **Projection.** A recency-weighted average of the game log: `0.45·L5 + 0.30·L10 + 0.25·season`. That is multiplied by a **defense factor**: how much the opponent allows to that position for that stat in a *typical game* (median), relative to the league's typical game. Pass TDs use averages instead. The factor is half-weighted and clamped to ±20%, so the projection moves by at most ±10%.
2. **σ.** The player's game-to-game standard deviation, with a floor (counts: max(1.2, 35% of avg); yards: max(8, 35% of avg)), then inflated 15% for small samples and model error.
3. **P(over).** A normal curve from projection and σ, with a half-point continuity correction on count markets (TDs, attempts, receptions).
4. **Consensus line.** The median line across books (DK, FD, MGM, CZR, ESPN, Fanatics).
5. **EV.** Taken at the **best available price** at the consensus line. The board also shows the book's no-vig implied probability next to the model's for comparison.
6. **Edge.** `projection − line`. The board shows it in plain words ("1.6 under the line") plus a strength label from `edge ÷ σ`, the gap measured against the player's normal game-to-game swing: Strong ≥ 1×, Solid ≥ 0.6×, Lean ≥ 0.3×, Thin below. Hover shows the exact ratio. The board sorts by that ratio by default.
7. **Role-change flag.** If the line is ≥2 historical σ from the season average, or ≥1.5σ and outside every game in the log, the prop gets a *Role ↑/↓* tag and drops to a separate section at the bottom of the board.
8. **Hit rates.** The share of L5 / L10 / season games that cleared the *current* line.
9. **Parlay slip.** Multiplies leg probabilities as if they were independent, and warns when legs share a game.

## Schedule and credit budget

`.github/workflows/build.yml` ("Build props"); all times Central:

| When (CT) | What |
|---|---|
| Wed 9:07am | first look once player props are posted |
| Thu 9:07am | full refresh |
| Thu 5:37pm | TNF, right before kickoff |
| Sat 8:07am | after Friday's final injury reports |
| Sun 7:07am, 10:07am | morning lines and line moves |
| Sun 11:17am | after noon-game inactives |
| Sun 2:37pm | after late-game inactives |
| Sun 6:37pm | SNF |
| Mon 5:37pm | MNF |
| Tue 9:07am | stats + grading only, cached lines, **no credits** |

A full-slate pull of 6 markets costs **~6 credits per game (~84)**; live pulls skip games that have already started, so later pulls cost less. About **520 credits/week (~2,200/month)** on the **20K/month** paid plan. The site header shows credits remaining after each build. **Free updates:** Actions → Build props → Run workflow → lines = **cached** (the default) re-runs everything against this week's last pull, using **0 credits**. Each live pull is saved to `pipeline/lines_cache.json` for this purpose. **Credit guard:** a live pull first checks credits remaining (the events list call is free); if they can't cover the slate, it uses cached lines instead of half-pulling. If the Odds API fails or there's no cache for the week, the build falls back to sample lines so the site stays up, and the site shows a banner.

`ODDS_API_KEY` is stored as a repo secret and never appears in code or output.

## Changes this session (2026-11-08)

- **σ-edge on the board.** Each row now reads `proj (edge · ±Nσ)`, not just the raw edge. The pipeline writes `edge_sd` per prop; the front-end falls back to `edge / sd` for older data files.
- **Role-change flag + demotion.** New `role_change()` in `pipeline/build.py`, tuned by `ROLE_Z = 2.0` and `ROLE_Z_OUTSIDE = 1.5`. Measures how far the line is from the season average in units of the player's own raw σ (floor: counts 1.0 / 25% of avg; yards 6.0 / 25% of avg). Flagged props:
  - carry `role_change: {dir, z, lo, hi}` in `props.json`;
  - sort last in the pipeline and in every board sort except alphabetical;
  - render dimmed, with a *Role ↑/↓* tag, in their own "Possible role change" section that always shows (it isn't cut by the 300-row cap);
  - get an explanation note in the detail drawer.
- Tested against the week-9 live data: 5 of 472 props flagged. Devin Singletary rush att 15.5 vs 4.5 avg, and his rush yds; Alvin Kamara rush att and rush yds; Breece Hall rush att 10.5 vs 17 avg. Before this change Singletary's rush-attempts prop was #1 on the board.
- README "How the numbers work" updated.
- Follow-up: replaced the `(−1.6 · −1.1σ)` notation on the board with plain language: "1.6 under the line" + **Strong / Solid / Lean / Thin** label (tooltip has the details). Detail drawer says "Strong · 1.1× normal swing".

### Follow-up: role shifts, "why" analysis, free updates

- **Role-change flag, snap-share trigger.** Also flags a prop when snap share moved ≥20 points (and ≥40%) over the last 2 games *and* that contradicts the model's lean, i.e. |edge ÷ σ| ≥ 0.3. Prompted by J.K. Dobbins, week 9: his snaps fell from 44% to 22% as rookie Jonah Coleman took over, the book's line dropped to 24.5, and the model still said 41.5 (over). The line-based rule missed him because rushing yards are noisy. Week 9 result: 31 flags (7 line, 24 snap share).
- **Pipeline:** each game in a player's log now carries volume (car/tgt/att), team share, snap %, the final score and the teammate with the most volume. A new top-level `defense` map in `props.json` holds opponent profiles: rank, average, median, league comparisons, per-carry/target, last 3, and game-by-game with the top player and score.
- **Detail panel:** "Why the last 2 games went over/under" and "<team> defense vs <position>" sections; the game log table gained volume, snap % and score columns.
- **Credit-free runs:** `--lines cached` plus the workflow input (default cached), the credit guard, and the header now says when the lines were pulled and whether they were reused.

- **Median-based matchup factor** (approved follow-up). The defense factor now uses the median game allowed vs the league median game; pass TDs keep the mean. Before, two blowouts made CAR look like 124% of league vs RBs; on medians it's 98%, so Dobbins' rush-yds projection went from 41.5 to 37.4. Across week 9, 111 of 485 projections moved more than 5% and the top of the board barely changed. Props now carry `def_basis`.

## Grading loop and saved parlays (2026-11-09)

- **Snapshots:** every live build merges its pre-game props into `site/data/history/week_NN.json`. In-game lines are excluded, and live pulls now skip games that have already started. Week 9 was backfilled with the current model: the 11:08 CT pull for the noon games and the 12:16 CT pull for the later games, 454 props. (That 12:16 pull ran after the noon kickoffs, so those games' lines were in-game and are excluded.)
- **`build.py --grade` → `pipeline/grade.py`:** runs on every workflow run (free). A week grades once all its games are final *and* in nflverse stats. `results.json` has the record/ROI of the model's side at -110 by market, edge buckets, P(over) calibration deciles, Brier per market, flagged vs unflagged, by week, and suggested per-market corrections (projection ×, σ ×, from 30+ unflagged props, measured against the raw model). Corrections learn from a **backtest** too: the model is replayed on weeks 5+ using only earlier games (cached in `pipeline/backtest_cache.json`, recomputed when `build.py` changes). They're shrunk by n/(n+100) and apply per market at **100+ projections** (`CORRECTIONS_MIN_N`). As of 11/9 they're active for rush yds (σ ×1.26), rush att (σ ×1.28), rec yds (proj ×0.93, σ ×1.17) and receptions (proj ×0.94); pass yds (97) and pass TDs (56) aren't there yet. The board's payload records which are active.
- **Saved parlays:** a slip **Save parlay** button POSTs to `PARLAY_WEBHOOK_URL` (Apps Script web app, `docs/parlay-sheet.gs`) → "Parlays" sheet. The grader reads the rows back from the same web app (`<exec>?format=csv`, set as the `PARLAY_SHEET_CSV_URL` default in the workflow, so the sheet isn't shared or published), grades each leg (hit/miss/push/void/pending), and writes `parlays.json` with record and units at the saved odds. Setup: README → Saved parlays. Live as of 11/9: the web app is deployed from the "Saved Parlays" sheet and its URL is wired into the site and the workflow.
- **UI:** Board / Results / Parlays tabs (deep-linkable as `#results`, `#parlays`). Results has record tiles, tables, a calibration chart with a diagonal reference line, and the corrections table. Parlays shows each slip with per-leg results.
- **Odds credits:** a live pull at 12:16 CT on 11/8 used 78 credits, so **2 remain** until the monthly reset. Until then the scheduled live runs fall back to cached lines, or to sample lines once the week changes.

### Follow-up (11/9): thin history, name aliases, instant saved parlays

- **Thin history:** players with 1–2 games this season (e.g. Carson Wentz starting MNF for the injured Kyler Murray) used to be dropped. They now show in the demoted section tagged *Thin history · N g*: average and games only, no projection, rating, EV or suggested side (`MIN_GAMES = 3`). Graded separately as `flagged_thin`.
- **Name aliases:** `NAME_ALIASES` in `build.py` maps sportsbook names to nflverse names (e.g. *Hollywood Brown* → *Marquise Brown*, who was silently missing). Add to it when the build log lists an unmatched player who does have stats.
- **Saved parlays show instantly:** after a successful save, the slip appears on the Parlays tab (this browser) as *Saved · grades after next build* until the build's graded copy replaces it.

- **Shared names (11/10):** nflverse has a few players with the same name (Justin Jefferson MIN WR / CLE LB, Michael Carter…). Name lookup now picks the player whose team plays this week and whose position fits the market; injuries and snap counts are keyed by name + team. This restored Justin Jefferson (and others) on the board. The week-9 snapshot was rebuilt: +32 props, including Jefferson, Josh Jacobs, Zach Charbonnet and Tank Dell.

### Paid odds plan + denser schedule (11/12)

- Odds API upgraded to the **20K/month** plan (the `ODDS_API_KEY` secret was updated; the first paid pull left 19,916). The schedule is now 10 live pulls a week: Wed and Thu mornings, TNF pre-kickoff, Saturday morning, four Sunday pulls (7:07, 10:07, 11:17 after noon inactives, 2:37 after late inactives), SNF and MNF pre-kickoff. Tuesday is cached + grading. ~520 credits/week. Each pre-game pull overwrites that game's props in the week snapshot, so grading uses the line closest to kickoff.

## NBA module (11/12)

- `pipeline/nba.py` + `.github/workflows/nba.yml` (daily 10:07am / 5:07pm CT, ~100 credits/day). Data from sportsdataverse ESPN box scores and schedule (`player_box_2027.csv`, `nba_schedule_2027.csv`). Markets: points, rebounds, assists, threes, PRA.
- Model: minutes × per-minute rate × per-minute opponent factor by G/F/C (per-minute because ESPN's position labels make per-game group totals swing 20–150 minutes). Role flags on minutes shifts; thin history under 3 games. Backtest of 10/20–11/11 = 6,000+ projections; corrections active for all 5 markets (projection ×0.96–0.98, σ ×1.10–1.14).
- Site: NFL | NBA switch (`?sport=nba`); per-sport data folder (`data/nba/`), slip and saved-parlay keys. NBA parlays share the sheet (`nba:` prop ids, YYYYMMDD in the week column); the NFL grader skips them.
- Both workflows deploy Pages, so they share a `pages` concurrency group that queues instead of cancelling.
- **Continuity fix (both sports):** P(over) for count markets used to add +0.5 even to half-point lines, double-correcting (over 1.5 already means 2+). The +0.5 now applies only to whole-number lines. This raises P(over) on NFL pass TDs, rush attempts and receptions.
- **Implied-minutes flag:** points/PRA line ÷ per-minute rate = the minutes the book prices. ≥1.35× or ≤0.70× the model's projected minutes flags all of that player's props (e.g. Coby White 11/12: 4 starts at 16–20 min, a PRA line of 21 implies ~29 min).
- **Injury feed (11/12):** `fetch_injuries()` reads ESPN's public NBA injuries JSON each build: tags on rows, team/opponent injury lists in the panel, and players listed out/doubtful flagged `injury` and demoted (graded separately as `flagged_injury`).
- **Teammate-out redistribution: built, tested, left off (11/12).** `redistribution()` shares an out player's projected minutes and production among the rotation (weighted by role and position, scaled by recent presence, alpha 0.8–0.9). `pipeline/eval_redistribution.py` replays 15 slates with real absences (who actually sat): without a boost, teammates' errors were already ~unbiased (points +0.3–0.7, rebounds ~0). With a boost, every variant was worse: full share (PRA bias −2.6, MAE 6.90→7.42), 10–30% (flat to worse), fresh absences only (worse), same-position backups only (much worse). So `REDIST_ON = False`. Shipped instead: a *Teammate out* tag (fresh absence of a 15+ min player), `tm_out` in snapshots, and a Results split `teammate_out.with/without` to test whether books overreact on those lines. Re-run the eval as the season grows.
- Next: back-to-back/rest adjustments, pace / game total.

### NFL pass attempts + strength sort/filter (11/12)

- New NFL market `player_pass_attempts` (stat `attempts`, QB, count). +1 credit per game per pull (~98 per full slate). Backtest: 121 QB games, correction active (proj ×0.968, σ ×0.85).
- Board: sorts *Strong over → Strong under* / reverse, a strength filter (single rating, Strong+Solid overs/unders/either), and sort/filter remembered per browser. Both sports.

### Anytime TD (11/13)

- `player_anytime_td` (yes/no; Yes→over / No→under 0.5; odds parser maps Yes/No outcomes, point 0.5). Model: λ = w·own TD rate + (1−w)·usage xTD (w = n/(n+8)), × half-weighted implied team points, then λ′ = 0.12 + 0.75·λ (fit on wks 5–7, out-of-sample on 8–9: Brier .2057 → .2045), P = 1 − e^(−λ′). edge = P − fair; edge_sd = edge/0.10. The generic projection/σ correction is disabled for this market (it scales counts, not P). Backtest Brier .2066 vs base-rate .2189. First live pull (11/12, 367 props, 4 books, Yes-only) exposed: (1) stale logs, e.g. Emanuel Wilson last played wk 7 but projected off his old starter usage → new all-market flag `absent` (missed the team's last 2 games); (2) best-price outliers → the book probability is now the median Yes price; (3) unbettable No leans → `no_bet_side`, edge_sd 0; (4) fringe players at +2000 got an 11% floor → `lowuse` (<4 touches L5) not rated; (5) TEs overpredicted → `TD_CAL_C_POS = {"TE": 0.02}` (out-of-sample Brier .1831 → .1807; RB/WR/QB per-position fits didn't hold up).

### Parlay conflict checks (11/13)

- `parlayConflicts()` in index.html, prompted by two lost slips: Kalshi (Skattebo 60+ rush+rec **and** Singletary 40+, both NYG RBs) and an SGP (Maluach, PHX's ~20-min backup C, over 6.5 points). Rules: (1) two overs on the same team + position → "compete", with joint-hit history (Skattebo/Singletary: both hit 0 of 3 shared games); (2) last game's share ≥1.4× his median while a position-mate missed it and that mate is on tonight's board → "inflated role"; (3) backup over (NFL <45% snaps vs a ≥55% mate; NBA <22 vs ≥26 min), else part-time (<40% / <22 min). Red warnings need a confirm to save.

### Parlay builder (11/13)

- Builder tab: `STYLES`, `legPool()`, `buildOne()`, `generateParlays()` in index.html. Weighted random sampling per style, one leg per player, per-game cap, conflict checker veto, 400 attempts to land in the style's odds window (closest kept otherwise), no duplicate parlays per run. Settings saved per sport.
- **Blended probabilities**: `fit_blend()` in grade.py (used by nba.py too) fits w in P = book + w·(model − book) on graded props with both sides priced. NFL week 9 (416 props): Brier model .2599, market .2464, blend (w = .15) .2459. The model adds a little to the market and is badly overconfident alone; the builder uses the blend, so parlay EVs land around +3–8% instead of +70–330%.

### NBA double-double / triple-double (11/14)

- `player_double_double`, `player_triple_double` in nba.py `MARKETS`/`BINARY`; derived `dd`/`td3` box columns (10+ in 2/3 of pts/reb/ast/stl/blk). `sim_multi_double()`: minutes ~ N(proj, max(3, sd)), each category Poisson(rate × min × Gamma(8, 1/8)), 4,000 sims, seeded per player. Matchup half-weight on pts/reb/ast. Sample/backtest lines only for 20+ min players with 6+ reb or 5+ ast (L5).
- Backtest: DD n=625, Brier .1318 vs base .1561, a bit high in 10–25% (16.7% → 10.7%); a Platt recalibration didn't hold up out of sample in both directions → raw. TD3: no skill → role `uncal` (shown, not rated, excluded from the builder). Corrections skip these markets.
- UI: generic yes/no handling (`BIN`, `isBin`) shared with anytime TD; DD panel shows projected minutes. Conflict checker treats two DD yeses on same-position teammates as competing.

### Reliable scheduling (11/14)

- GitHub cron for this repo: week 10 had 3 of 11 scheduled NFL runs start, each 4–6h late (Sun 7:07 → 12:16 PM, which explains the 78-credit in-game pull on 11/8; Tue 9:07 → 3:10 PM; Thu 5:37 → 9:32 PM, after kickoff); Wed/Thu/Sat mornings never ran. NBA's Sat 10:07 never ran either.
- Fix: hourly crons (NFL `7 13-23,0-3`, NBA `17 14-23,0-3` UTC) + `--lines auto` in build.py/nba.py (`auto_mode()`): live if no cache for the week/slate, cache ≥24h (NFL) / ≥8h (NBA), or next kickoff/tip ≤2h and cache ≥1.5h; else cached. props.json is only committed on live runs (Pages deploys the working tree, so free rebuilds still publish).
- If GitHub keeps dropping runs, the next step is an external trigger (an Apps Script time trigger or cron-job.org calling workflow_dispatch with a fine-grained token).

### Kalshi prices (11/14)
- `pipeline/kalshi.py` reads Kalshi's **public** market data (no key, nothing traded) on every build, cached ones included, so the prices refresh hourly for free. Series map: NFL KXNFLPASSYDS/PASSTDS/PASSATT/RSHYDS/RSHATT/RECYDS/REC/ANYTD, NBA KXNBAPTS/REB/AST/3PT/PRA/2D/3D.
- Kalshi's "25+" contract has strike 24.5 (`strike_type` greater), the same as a book's Over 24.5: Yes = Over, No = Under. Props match on (market, normalized name, line, game date). First run matched 157 NBA and 254 NFL props.
- Each matched prop gets `kalshi: {over_c, under_c (ask ¢), over, under (American odds after the 0.07·P·(1−P) taker fee), ev_over, ev_under, vol, oi, ticker}`. props.json gets `kalshi: {ok, matched, ...}`. Never fails the build; `KALSHI=0` skips it.
- Site: **Prices** select (Best book price / Kalshi prices) re-prices the board, the EV sort, slip legs and the Builder at Kalshi. Book mode shows a blue `K Yes 45¢` tag. The drawer has Kalshi Yes/No/volume tiles. The slip has **Copy for Kalshi** (Over 24.5 → "Player: 25+ Points — Yes").
- Not done (needs the user's go-ahead): placing orders. That needs a private backend that holds a Kalshi API key, plus a confirmation for every order. Never put the key in this public repo or site.
- Kalshi links (`p.kalshi.url` = kalshi.com/markets/<series>/<title-slug>/<event>) appear in the slip, Builder legs, pending saved legs, the drawer and the Copy for Kalshi text. kalshi.com blocks bots (Vercel checkpoint), so the URL format is unverified from CI.
- Every leg shows its team (`DAL @ CLE`) in the slip, Builder and Parlays tab. New saves store team/opp; older saved legs get them from the slate's history snapshot at grading (`grade.fill_teams`), or from the current board in the browser.
- `kalshi-probe.yml` (manual) writes `pipeline/kalshi_probe/match_{nba,nfl}.txt` to check the mapping.

### Slip sidebar (11/14)
- On screens 1100px+ the parlay slip is a left sidebar (380px open, 48px rail closed) that pushes the board over instead of covering it; the player drawer stays on the right, so both fit. Open/closed is remembered (`localStorage.slipOpen`). Below 1100px it stays a bottom sheet, capped at 80% height and scrollable.

### News-driven role changes (11/14)
Prompted by Anthony Gould (IND): his line jumped from his backup history to 1.5 receptions after the Colts traded Downs and Allen, and the board showed a fake 92% EV on the under.
- **Market flag** (`role_change.why = "market"`, `build.MARKET_GAP = 0.20`, NFL and NBA): model P(over) vs the books' no-vig P differ by 20+ points, so the prop is demoted as not rated. Evidence from graded live props: at gaps of 0.20 or more, the model's side won 45% (NFL, n=108) and 33% (NBA, n=52); Brier was 0.33–0.58 for the model vs ~0.245 for the books. Skipped for yes-only markets and sample lines. The Results tab tracks it as `flagged_market`.
- **Vacated volume** (NFL): weekly rosters are now a source (`rosters`). `vacated_volume()` finds teammates traded, put on IR (RES) or released (off the roster) who played for the team in its last 2 games, and their share of team targets and carries over the last 4. QBs are excluded. Teams on a bye have no current-week rows, so "off roster" is measured against each team's latest roster week. Teammates in receiving markets (targets) or rushing markets (carries) get `p.vacated` when the share is at least 15%; TD markets use targets for WR/TE and both for RB. If the model leans under (edge ≤ −0.3σ), the prop is demoted as `why = "vacated"`. No projection boost yet: the NBA redistribution backtest said boosts hurt. Grade first.
- **New team** (`why = "newteam"`): roster team ≠ the team in his last game, so the log is from another offense. This also fixed a bug: traded players' props were placed in their old team's game (team came from the last stat line), and now use the roster team.
- **News** (`pipeline/news.py`): ESPN's public fantasy news feed per player (`/apis/fantasy/v2/games/{ffl|fba}/news/players?playerId=`), up to 3 items from the last 10 days, 8 threads. NFL maps gsis to espn ids via rosters; NBA pids are ESPN ids. Shown in the drawer, plus a "News" tag on rows with an item from the last 48h. The model doesn't use it. `NEWS=0` skips it.

- **Deploy fix (11/14):** each workflow deploys the whole site, but the other sport's props.json in the checkout is only committed on live pulls. Before deploying, `pipeline/keep_live.py` keeps the live Pages copy when it's newer, so the last build no longer rolls the other board back (that's what hid news/Kalshi on the NFL board).

### Per-game grading + typical-game shift (11/16)
- Grading is per game now: `Outcomes.game_complete()` grades a game once it's final and its stats are in, so Sunday no longer waits for Monday night. `results.partial_weeks` shows e.g. "13 of 14 games". Parlay legs void (DNP) once *their* game is final (`team_game_complete`).
- Week 10 (13 games): unflagged 276–277 (49.9%), −26u. Season to date: 495–474 (51.1%), −24u at −110. The blend refit to w = 0.00 (model Brier .264 vs market .248), so the Builder now prices legs purely off the books' no-vig odds plus line shopping.
- Findings: (1) where the model disagrees with the books by 10+ pts, games finish where the books said; (2) over picks won 49%, under picks 55.7%; (3) Rec Yds averaged 56% P(over) vs 50% actual. Cause: projections are averages, but lines sit at the typical game, and yardage is right-skewed. Backtest: only 37% of games beat the Rec Yds projection.
- Fix: `MEDIAN_SHIFT = 0.15` σ subtracted from non-TD projections (after corrections; `proj_raw` unchanged, so the corrections fit is unaffected). A pooled shift improved the other week out of sample in both directions; per-market fits and a full lognormal were worse. NBA checked (11/16, 4 slates, n=1,315): no over tilt (model 48.9% P(over) vs 49.8% actual; over and under picks both ~49%). The NBA corrections already absorb the raw-projection skew, and the fitted shift is ≈0 leave-one-slate-out, so the NBA is unchanged.
- Open: the model still trails the books (Brier .263 vs .248 out of sample), and "Strong" edges have hit 25% (n=12). Ratings are research leads, not bets.

### Build timer + Diamonds + consensus-line fix (11/19)
- **Build timer** (`docs/build-timer.gs`): GitHub's schedule dropped most runs (NBA: 3 of ~14 on 11/17, none from 07:40 to 21:11 UTC on 11/18, so parlays went ungraded). An Apps Script hourly time trigger dispatches `nba.yml` and `build.yml` with `lines=auto`, 6am–11pm CT. It uses a fine-grained PAT (this repo only, Actions read/write) stored in Script Properties as `GITHUB_TOKEN`; the token never goes in the repo. GitHub crons stay as a backup. `parlay-sheet.gs` now also keeps each leg's team and opponent (redeploy needed).
- **Signal research** (graded props with real snapshot lines, rebuilt with every feature: NFL n=907, NBA n=2,152; scratch scripts not committed). None of these beat the books' no-vig odds by 2 SE: hot streaks (L5/L10/season hit rate vs implied), median vs line, L5 trend, defense factor, home/away, career vs opponent (3 prior NFL seasons, 1 NBA), teammates gone (NFL overs 38% vs 51%), the model's moderate edges, or stacks of 3–4 agreeing signals. Many lost 10–30%. The one consistent result is the NBA minutes trend (last 3 vs season ±15%): overs 53.7% vs 49.6% (n=188), unders 58.8% vs 49.6% (n=97).
- **Diamonds** (`pipeline/diamonds.py`, 💎 tab, 💎 tag on the board): estimate = the median no-vig P across books at the main line (3+ books pricing both sides) + an NBA minutes-trend nudge of ±3 pts. A diamond needs EV ≥ 3% at the best price (books or Kalshi after the fee), a price between −250 and +400, and a raw price gap ≤ 15% (bigger gaps are stale or mismatched quotes). Yes-only markets are excluded (can't be de-vigged). Max 12 per slate, 2 per game. Context (L10, defense, career vs opponent, vacated, model, news) is shown but not used. Each diamond is logged at its first pre-game price to `site/data/[nba/]diamonds/<slate>.json` and graded into `results.diamonds`.
- **Consensus-line bug fixed:** `consensus()` used the median of the books' lines, which could land on a line nobody offers (69.5/70.5/71.5 → 70) and mix prices from different lines. About 8% of NFL and 5% of NBA props were affected, and those phantom whole-number lines also caused fake pushes in grading (e.g., the 11/17 parlay legs at "2"). It now uses the line the most books post (ties: closest to the median, then the lower).

### Model leans demoted from "picks" (11/19)
- Test: logistic fit of outcome on logit(book no-vig) + logit(model), leave-one-slate-out. The model's weight was ~0 in the NFL (+0.15 / −0.31) and negative in all 7 NBA folds (−0.16 to −0.31). Held-out Brier: book .2491 vs book+model .2538 (NFL), .2484 vs .2483 (NBA). Calibrated edges of 3+ pts: NFL 44.8% hit, −12% ROI. The NBA fade (5+ pts) went +9% on n=106, too small to trust; track it.
- The board now shows strengths as the model's *lean*, not a pick: Strong → "Big lean", Solid → "Model lean", Lean → "Slight lean", Thin → "No lean". Each label carries its graded season record (`results.by_edge`). Internal keys (filters, `RANK`, results buckets) are unchanged.
- The default sort is "best value (price vs market)": diamonds first, then the best price's EV vs the median no-vig (`valueOf()` in index.html, books + Kalshi). It migrates once from the old default via `localStorage.sortv2`.
- Row side and add button: a diamond's side, else a value side (EV ≥ 2%), else the model's lean (`bestSide`). The Builder pool follows the same side.
- New tags: NBA minutes trend "Min ↑/↓ L3 vs season" (±15%, the one signal that beat the line); "Value over/under +x%" (best price ≥ 2% over the market, non-diamond).

### Honest scoreboard + line-movement tracking; diamonds paused (11/25)
- Real-price check (graded, unflagged, the model's side at the best posted price vs the books' no-vig): NFL n=1,282 hit 50.8% vs books 51.2%, ROI −4.8%. NBA n=4,898 hit 49.8% vs 51.1%, ROI −8.0%. No market/side/strength split beat the books reliably. The −110 grading had flattered things: NBA "52%" came from unders priced around −130, and double-double "+140u" is −23% at real prices.
- **Diamonds paused**: 68–123 vs ~94 expected at the market's own odds (NBA). Adverse selection: after logging, the market moved against the diamond side ~75% of the time (Kalshi 65 of 74 moves; books 66 of 77). Hidden from the board, with no 💎 or Value tags. Still logged and graded (tab says paused). `bestSide` is back to the model lean; the default sort is "game time" (`valueOf` kept for CLV). The Builder carries a caveat, since with w=0 it's the same price-gap logic.
- **Results at real prices**: `grade.record()` adds `units_real`, `roi_real`, `book_hit` (the books' no-vig expectation for the picked side), `hit_priced`, `n_priced` and `vs_book`. The UI shows Units/ROI at real prices plus "Books said" and "vs books" columns; grids are colored by vs_book ±3.
- **Line movement (CLV)**: `pipeline/clv.py`. History snapshots now store `fair_med`/`n_fair` and keep the FIRST pre-game pull as `open_*` (line, prices, fair, and `open_signals`: model lean ≥0.3σ, NBA minutes trend, value ≥2%, diamond, plus a baseline Over). `summarize()` compares against the last pre-game pull (line moves count toward/against; same line uses the change in no-vig fair). Results → "Line movement": ✅ at ≥55% toward with 150+ props, ❌ at ≤45%. Started 11/25; it only counts props with 2+ pulls before their game.

### Kalshi high-probability legs / projection-only parlays (11/27)
- Probe `pipeline/kalshi_history_probe.py` (via kalshi-probe.yml; the raw JSON is gitignored): 3,200 settled NBA prop rungs (PTS/REB/AST/3PT/PRA, 16 days), with the last hourly candle before tip from the schedule. That's 5,006 bets (both sides) at the ask, after the taker fee.
- No favorite-longshot edge for favorites. 85–90¢: 87.6% won vs 87.0% (−0.5% ROI). 90–95¢: 89.4 vs 92.1 (−4%). 95–99¢: 93.2 vs 96.5 (−4.4%). Longshots 5–20¢: 9.5 vs 12.0 (−30%).
- Our projection on the same rungs added nothing. At 75–90¢ with model ≥ price + 5 pts: +0.2% (n=92). At 60–75¢ with model ≥ price + 5: 57.8% vs 66.6% (−16%).
- Parlays compound the leg ROI: 6 legs at 75–90¢ ≈ −12%; at 90–99¢ ≈ −23%.
- Only opening: as a maker (limit order at the bid; maker fee assumed 0.0175·p(1−p)), 75–99¢ single legs were +0.1% to +2.9%. That's an upper bound: fills are adversely selected and it doesn't apply to combos. A next step would be a paper-trade fill simulation against `/markets/trades`.
- **Paper trade set up** (`pipeline/paper.py`, NBA only, nothing is placed). Each build calls `settle()` and then `post()`, using the Kalshi index from that build (`kalshi.LAST_INDEX`, which now carries bids). It posts 1-contract bids at the current bid on every rung with a side bid of 0.80–0.95, spread ≤ 6¢, and tip 0.5–12 h away. Settle reads `/markets/trades` from post to tip: a fill is "strict" if a trade printed better than our bid, "loose" if at it. Results come from `/markets/{ticker}` 3 h+ after tip, including unfilled orders (to show adverse selection). Grading assumes a 0.0175·p(1−p) maker fee. Data: `site/data/nba/paper.json` (45-day window, committed). Shown on the Results tab. `PAPER=0` skips it.

### Gradient-boosted NBA model beats the books at opening lines (12/18, research only)
- Scripts: `pipeline/research/nba_gbm_feats.py` (leak-free features for every player-game, 2024–2027 seasons: EWMA/season/last per stat and per minute, rest, starter rate, own pace, opponent allowed overall and by position group; plus `*_oracle` = rotation teammates sitting tonight), `nba_gbm_gbm.py` (LightGBM Poisson per stat, negative-binomial P(over), walk-forward by week vs the saved real lines; pass `oracle` to include lineup info), `nba_gbm_check.py` (leak checks). Needs `pip install lightgbm scikit-learn scipy` and box CSVs in `$RESEARCH_DIR/hist/`.
- First run, no tuning. 13,618 graded props, 33 slates. Brier: books .2468, GBM .2520, old model .2586. Walk-forward blend weight on the GBM +0.06 to +0.15 (old model was negative).
- At CLOSING prices: gap ≥ 6 pts: 51.3% vs books 50.1%, ROI −2.1% (old model −5.1%). Not profitable.
- At OPENING prices (first pull, since 11/25, n=8,456): gap ≥ 3: +2.9 pts, ROI +0.4%; ≥ 6: 53.7% vs 49.9%, ROI +2.0% (n=3,474; ±1.1 pts clustered by game); ≥ 10: 54.5% vs 49.9%, ROI +3.8%. The line later moved toward the GBM side 65%.
- Leak check: same on teams that didn't play the day before (rest ≥ 2: +3.8 pts, +2.1%). Edge is in pulls made the night before/overnight (+4.2 pts, +2.9%, n=2,884); game-day pulls +1.7 ±2.5, −2.2% (n=590). Unders carry it (+4.6 pts, +3.4%); overs +1.8, −1.5%. By week: +2.4, +2.1, +5.7 pts. The model runs low (says over 46%, actual 49%); uncorrected.
- With oracle lineup info: closing gap ≥ 10: +2.8 pts, ROI +1.1%; opening gap ≥ 10: +6.0 pts, ROI +6.5%. So fast injury/lineup news is worth roughly 1–3% more.
- Caveats: 3 weeks of opening lines; one backtest; early lines have lower limits; best-price across books assumed. Next: productionize as model v2, pull lines the evening before, log v2 picks at open prices live.

### Model v2 live on both sports (12/18)
- **NBA** `pipeline/v2_nba.py`: the research GBM productionized (production predictions match research, corr 0.9998). `nba.py` main: after `build_props`, downloads the 3 prior seasons' box files (cached 30 days), adds placeholder rows for tonight's prop players, trains 5 LightGBM models on every completed game (~30–90 s), and `apply()` swaps in `proj`, `sd`, `p_over`, EVs. `edge` = probability gap vs the books' no-vig; `edge_sd` = gap / 0.10, so the existing tiers mean 3 / 6 / 10 points. v1 values are kept as `proj_v1` / `p_over_v1`; `mv: 2` marks v2 rows; payload `model: "v2"`. Double/triple-double stay v1. The "market" flag is cleared for v2 (big gaps were its best tier); other flags stay. `V2=0` disables; any failure falls back to v1.
- **NFL** `pipeline/v2_nfl.py`: same design on nflverse weekly stats 2021+ with snaps, target/carry share, air yards, opponent-allowed by position, and the game's spread/total (implied points). Passing models train on real starter games (15+ attempts). Research `pipeline/research/nfl_gbm.py`, weeks 9–14, 3,340 graded props: Brier books .2473, v2 .2619, v1 .2736. Closing gap ≥ 3: +1.6 pts, ROI −1.5% (v1 −7.8%); gap ≥ 10: +2.5 pts, +0.6%. Opening (weeks 12–14, n=1,827) gap ≥ 10: 53.7% vs 49.6%, +2.6% (±1.9 pts by game); smaller gaps −0.6 to −1.5%. By market at gap ≥ 10: Rec Yds strong (+4 to +10 pts), receptions +2.9, pass attempts +6.4 (n=32), rush attempts −0.5, pass yds −2.4 (n=61). Guards from the backtest: rush-yds lines < 6 → `lowline` (39% vs 49%); gap ≥ 25 pts → `market` flag (49.0% vs 49.5%, n=210). Anytime TD stays v1. Thin evidence: 3 weeks of opening lines.
- **Playoffs**: `load_frames` now keeps WC/DIV/CON/SB games (weeks 19–22), so the NFL board continues past week 18. Untested until those games exist in the schedule with lines.
- **Live tracker** `pipeline/v2_track.py` → `results.v2` (both sports): v2 leans by tier (3–6, 6–10, 10+, and 6+) graded at the first pull (`open_p`, `open_mv` added to snapshots by `clv.with_open`) and at the last pre-game pull; flagged rows excluded. Results tab → "Model v2 — live record". Board lean labels show the v2 live record at opening prices.
- UI: header shows "Model v2"; v2 rows show "X% over · books Y%"; default sort is biggest model lean again, v2 rows first (`sortv3` migration).
- Requirements: `lightgbm` added.
- **Builder on v2 (12/18)**: when `DATA.model === 'v2'`, `legPool` uses only v2 props with |gap| ≥ 6 pts (`V2_MIN_GAP`), side = the model's lean, and leg probability = books' no-vig + 0.33 × gap (`V2_TRUST`; the backtest's 10+ pt leans beat the books by ~4–5 pts, about a third of the stated gap). Old-model markets (TDs, double-doubles) are excluded. Revisit `V2_TRUST` once `results.v2` has a live record.
- Kalshi paper trade is off by default (`PAPER=1` re-enables): settled, and its backlog check added ~14 min per NBA build.

### FanDuel NFL lineup builder (12/20)
- `pipeline/fanduel.py --players <FanDuel players-list.csv> [--n 10] [--mode gpp|cash] [--allow-questionable]`. Classic roster (QB, RB×2, WR×3, TE, FLEX, DEF), $60,000 cap, max 4 per team. Slate files live in `pipeline/fanduel_slates/`; output `site/data/fanduel/latest.json` + `lineups.csv` (FanDuel upload format: slot header, player Ids), shown at `site/fantasy.html` (linked as "Fantasy" in the header).
- Projections: LightGBM mean + 85th-percentile ("ceiling") of FanDuel points per position on `v2_nfl.features` plus fantasy-point history. Then (a) RB/WR/TE averaged 50/50 with season FPPG, (b) one QB per team = the highest-priced healthy QB, (c) every projection pulled 30% toward the slate's salary trend at its position (`SALARY_WEIGHT`). Defense: linear model on opponent implied points + both teams' recent defensive scoring (resid sd 5.3).
- Held-out weeks 9–14 (players averaging 5+): QB MAE 5.92 vs 6.79 for the season average (corr .33 vs .17); RB 5.79 vs 5.87; WR 5.05 vs 5.22; TE 4.32 vs 4.10 (worse, hence the FPPG blend). The modeled ceiling was exceeded 13–19% of the time (target 15%).
- Optimizer: `scipy.optimize.milp`. GPP score = 0.5·mean + 0.5·ceiling, ×N(1, 0.07) noise after lineup 1; QB stacked with 1 (odd lineups: 2) of his WR/TE; every third lineup adds an opposing skill player; no QB/RB against your DEF; TE not in FLEX; ≤ 6 shared players between lineups; exposure caps 50% (QB 30%, DEF 40%). FLEX slot gets the latest-kickoff player. Q-tagged players are excluded by default.
- **Ownership (estimated)**: `estimate_ownership()` simulates 400 public-style lineups (0.5·FPPG + 0.5·our projection, +15% per 10 implied points above 22, ×N(1, 0.30) noise, QB stack in 60%) and uses appearance rates as ownership. GPP score is multiplied by (1 − 0.35·own) and each lineup's summed ownership is capped at 0.75× the field's expected lineup total (Σ own²). Not validated against real ownership; tune `FIELD_NOISE` / `OWN_PENALTY` once the user reports real numbers.
- `--grade` scores saved lineups vs actuals (`graded.json`: per-lineup scores, accuracy vs FPPG, top scorers, perfect lineup).
- **Per-slate storage (12/20)**: `site/data/fanduel/slates/<id>.json|.csv|.graded.json` + `index.json` (id = the contest-group number in the players-list filename). The Fantasy page has a slate picker (`?slate=<id>`). `--grade` grades every slate in the index that isn't final.
- **Single-game contests** (`pipeline/fanduel_single.py`, auto-detected by the `MVP 1.5x Salary` column): MVP (1.5× points, 1.5× salary) + 5 AnyFLEX, $60k, both teams represented, MVP limited to QB/RB/WR/TE, no DEF with the opposing QB, ≤ 4 shared players, MVP exposure ≤ 30%, player exposure ≤ 70%. Kickers: 0.5·FPPG + 0.5·(8.5 × implied/22), ceiling +4.5; graded with `kicker_points`. Ownership simulated separately for the MVP slot (penalty 0.5 × MVP ownership). Upload header assumed to be `MVP - 1.5X Points,AnyFLEX×5` (unverified against FanDuel's template).
- **Self-serve builder (12/20)**: `site/fantasy.html` → "Build lineups" tab. The user uploads a FanDuel players list; the page detects classic vs single-game, lists the games (click to drop one; games without projections are greyed), and takes lineup count (1–50), tournament/cash, include-questionable, exclude and must-include lists. It joins the file to `site/data/fanduel/proj_nfl.json` (published by `fanduel.py --publish` in the NFL workflow: raw model mean/ceiling for every skill player with a game in the next 8 days, defenses, kicker ids, team implied points), then repeats the Python steps in JS (FPPG blend, starter QB, salary shrink, simulated ownership with 150 field lineups, same constraints) and solves each lineup exactly with HiGHS compiled to WebAssembly (`site/vendor/highs/`, MIT, vendored from npm `highs` 1.16.1). Nothing is uploaded; lineups built in the browser are not saved or graded. Tested in Chromium with both sample files: 4–6 s for 10 lineups; single-game lineup 1 matched the Python build exactly.
- NFL workflow now runs `fanduel.py --grade` and `--publish` every build and commits `site/data/fanduel/slates` + `index.json`. `proj_nfl.json` isn't committed hourly; the NBA workflow keeps the live copy via `keep_live.py … players`.
- **NBA builder (12/20)**: `pipeline/fanduel_nba.py --publish` (NBA workflow, every build) writes `proj_nba.json`: LightGBM mean + 85th percentile of FanDuel points (1/pt, 1.2/reb, 1.5/ast, 3/stl, 3/blk, −1/TO) on `v2_nba.features` + fantasy-point history, for every rotation player with a game in the next 40 hours. `--check`: held out since 11/12 (n=3,941, 12+ FP averages) model MAE 7.69 vs season average 7.84 (corr .695 vs .681); the ceiling was beaten 16% (target 15%); a 50/50 blend with the season average was no better, so the page uses the model alone, pulled 30% toward the salary trend. The page detects NBA files by position (PG/SG/SF/PF/C), handles dual-position players with per-position assignment variables (`optNBA`), roster **PG, SG, SF, PF, C, G/F, F/C, UTIL, UTIL** (confirmed from the user's contest screenshot and the file's `Roster Position` column, 12/20; G/F = any guard or forward, F/C = any forward or center), $60k, max 4 per team, same ownership simulation and variety limits. Tested on the real file `pipeline/fanduel_slates/FanDuel-NBA-2026-12-20-138263-players-list.csv`: columns and team codes as assumed, 190 of 210 healthy players matched. NBA single-game isn't supported. **Injury news (12/20)**: `fanduel_nba.absences()` adds `miss_min`, `miss_pts` (rotation players, 10+ min lately and active in the team's last 3 games, who sit) and `back_min` (returning players); trained on who actually sat, predicted from ESPN's injury report (`nba.fetch_injuries`, Out/Doubtful are dropped from the rows to predict). Held-out MAE 7.69 → 7.61; in games missing 25+ rotation minutes the model averaged 25.4 vs 25.7 actual (season average said 24.5). `proj_nba.json` carries `out`, `missing`, `injuries_ok` and each player's `boost` (projection minus the same with nobody missing). The page lists the outs it used and warns when the FanDuel file tags someone out that the projections didn't know about. `--assume-out "names"` overrides for testing (ESPN is blocked in the dev sandbox).
- Not done: a live inactives check, upload of the salary file from the browser (needs a backend or in-browser optimizer), single-game contests, NBA. No lineup-level backtest (no historical salaries).

## Open ideas

- **Closing-line value.** Grading is in place (above). Next: snapshot the last pre-kickoff line separately from the first pull, to measure whether the model beats the closing line, the best early signal of a real edge.
- **Usage-trend weighting.** Weight by target share, carry share and snap % trends, not just raw output.
- **Pace and game-total adjustments.** Scale volume by the implied team total and the spread (already in the schedule data).
- **Teammate-out redistribution.** When a starter is Out, redistribute their volume to teammates. This is the proper fix for what the role-change flag currently only detects.
- **MLB / NHL modules.** NBA is done (above); same pipeline shape.
