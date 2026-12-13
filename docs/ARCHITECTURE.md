# Architecture

```
open datasets -> predictor/ (Python, TensorFlow) -> data/predictor.db (SQLite) -> server/ (Node.js) -> web/ (React)
```

Python does all the computing and writes one SQLite file. The server only reads it. The web app only talks to the server.

## Rules

1. **No leakage.** A game's features use only games from earlier dates. Games on the same date never inform each other.
2. **Splits follow time.** Per league, the two most recent completed seasons plus the current one are the test split, the season before them is validation, and everything older is training. Choices such as Elo settings, network size and temperature use training and validation only.
3. **Report what was measured.** Metrics come from the test split and sit next to two baselines: Elo alone, and the training split's base rates ("home"). No accuracy figure is written by hand.
4. **No betting odds.** They aren't covered by the datasets' open licenses.

## Python (`predictor/`)

| Module | Interface |
|---|---|
| `leagues.py` | `LEAGUES: dict[str, League]` |
| `sources.py` | `download(raw_dir: Path, leagues: list[str], refresh: bool = False) -> None`; the NBA also gets one `player_box_YYYY.parquet` per season from 2002 (ESPN player box scores via SportsDataverse, CC BY 4.0) |
| `ingest.py` | `load_games(raw_dir: Path, league_id: str) -> tuple[DataFrame, DataFrame]` returns (teams, games) with exactly the columns of those tables in `schema.sql`, sorted by date then id. For the NBA, when player files are present, it also carries `home_absent_share` and `away_absent_share` (see `players.py`); `build` drops them before storing games |
| `players.py` | `load_minutes(folder)` reads the NBA player box files; `absent_shares(games, box, league_id)` gives, per game, each side's share of its last 10 same-season games' minutes held by players with no minutes in its previous game that has player data. A scheduled game after another scheduled game of the same team gets 0, as training never sees that case. Only games on earlier dates are read (a date's games are all read before any is added), a new season or no earlier data gives 0, and scheduled games are valued from the games before them. A proxy for availability, not an injury report: a traded or retired player counts as missing once |
| `elo.py` | `run_elo(games, has_draws, params) -> EloResult` with pre-game ratings per game and post-game ratings per team |
| `features.py` | `build_features(games, has_draws) -> DataFrame` with one row per game, indexed by game id; the absent-share columns are added when `games` has them |
| `split.py` | `assign_splits(games) -> Series` of `train`, `validation`, `test` or `upcoming`, indexed by game id |
| `model.py` | `train(..., params, weights)` and `predict(...)`, a small Keras network per league with a softmax over home/away or home/draw/away. `NetworkParams` holds hidden layer sizes, L2 strength and a recency half-life in seasons (older training games count less; none by default). |
| `evaluate.py` | `score(probs, outcomes) -> dict` with accuracy, log_loss and brier, plus `calibration(...)` |
| `explain.py` | `effects(predict, inputs, typical) -> ndarray` gives, per game and input, the network's home-win probability minus the probability with that one input reset to its mean in the training games (`typical`, never from test games). `top_reasons(game_ids, shifts, names)` keeps the three largest by size, ignoring shifts under half a point, as rows of `game_id, rank, feature, effect` for the `explanations` table. Inputs are correlated, so effects do not add up and say what the network responds to, not what causes wins. Computed for the test and upcoming games `build` predicts; it changes no prediction or metric. |
| `intervals.py` | `bootstrap(probabilities, outcomes, gap=("neural", "elo"), resamples=1000, seed) -> (intervals, gaps)` resamples the test games with replacement, the same resample for every model. `intervals` has a 95% percentile interval per model and measure; `gaps` has the first model's score minus the second's with its interval. Games are resampled one by one, so intervals ignore dependence between games and are somewhat narrow. The seed is fixed so a build is repeatable given the same predictions. |
| `store.py` | `write_database(path, ...)` (tables include `explanations(game_id, rank, feature, effect)`), which builds a new file from `schema.sql` and swaps it into place; `read_leagues(path, keep)`, which returns the stored rows of the leagues a partial build keeps |
| `__main__.py` | `predictor download`, `predictor build [--league nba ...]` (leagues not named are copied from the existing database; no `--league` builds all and starts fresh), `predictor validate [--league nba ...] [--folds 3]`, `predictor tune [--league nba ...]`, `predictor report` |
| `tuning.py` | `predictor tune` picks each league's `NetworkParams` by the mean rolling-validation log loss: starting from the defaults it tries alternatives for one field at a time and keeps a change only if it lowers the loss by at least 0.0005. The choices are saved in `predictor/tuned_params.json` with the evidence, and `build` reads them, so a build does not search. The test split is never scored while tuning. |
| `rolling.py` | `rolling_validation(league, games, folds, today) -> DataFrame` scores the network, Elo and the base rates on each of the last seasons of the training and validation splits. For a season scored, Elo settings and training use only seasons before the previous one, and early stopping and temperature use the previous season. `summarise(...)` gives the mean and spread over seasons, and neural minus Elo log loss per season. |
| `scores.py` | `predictor scores [--folds 3] [--league epl nhl mlb]` (default epl): a Dixon-Coles model, Poisson goals from per-team attack and defence, home advantage, the low-score correction `rho` and exponential time decay of older matches, fitted by maximum likelihood in numpy (`fit(games, cutoff, half_life, correction=True)` uses only games dated before the cutoff; `predict` gives a score grid and home/draw/away probabilities, unseen teams get average strength, and the grid is truncated at 10 goals, 12 for the NHL and 25 for the MLB, and renormalised). For leagues without draws (NHL, MLB) final scores never tie, so `fit(..., correction=False)` keeps `rho` at 0 and `predict(..., draws=False)` gives home and away only, sending the probability of a tie after regulation to the home side in proportion to `lam_h / (lam_h + lam_a)`, a race-to-the-next-goal assumption that is not fitted. The NBA and NFL are refused, since their scores are too large for Poisson. The half-life choice leaves out the rare tied final, as `rolling` does. It uses the folds of `rolling.make_folds`, fits on seasons before each scored season, picks the half-life from a short list on the previous season only, and prints the result next to Elo and the base rate. A report only: not used by `build` or the app. |
| `ensemble.py` | `predictor ensemble [--folds 4]` is a report: for each season of the `rolling.make_folds` folds after the first, it blends the network and Elo by a linear pool whose weight `fit_weight` picks from a 0.05 grid by log loss over the earlier folds' scored games only (each fitted on seasons before itself), and prints the mean measures of network, Elo and blend next to the weights. The first fold only supplies learning data. Uses the tuned network settings, never the test split. Gaps under 0.001 log loss are called level. Not used by `build` or the app. |
| `bayes.py` | `predictor bayes [--folds 3]` is a report on Bayesian ratings: `run_bayes(games, has_draws, params) -> BayesResult` keeps a Gaussian strength (mean, variance) per team in probit units. Between games on a date it adds `process` variance per day within a season; at a season change the mean is multiplied by `carry` and the variance moves towards `prior_variance`. A game is an ordered probit on home minus away plus home advantage (not at neutral sites), with a draw band of half-width `draw_margin` in leagues with draws (an ordered probit rather than a draw-rate model, so draws follow rating closeness), and `P(home) = Phi((d - margin) / sqrt(1 + v))` integrates over both variances. Results update teams by moment matching (the TrueSkill update). Games on one date are predicted from the state before it and updated together (precision gains added), so they never inform each other. Ties in leagues without a draw class update nothing. `tune_bayes` picks settings from `GRID` one at a time by log loss on the last five training and validation seasons. The report uses the folds of `rolling.make_folds` with settings tuned on seasons before each fold, prints bayes, bayes with the variance ignored, Elo and the base rate, log loss for low and high combined variance, a calibration table, and the top and bottom teams' mean and sd. Test split never read, not used by `build` or the app. |
| `backtest.py` | `predictor backtest` is a walk-forward report: for each of the last N completed seasons, including test-split ones, it fits everything on earlier seasons only (the `rolling.py` folds, with `include_test`) using the tuned network settings (chosen by `predictor tune` on rolling-validation folds, which can include the seasons scored here, though never test seasons), and prints accuracy, log loss and Brier for the network, Elo and the base rate, with neural minus Elo log loss. It reads test seasons, so it is never used to choose settings. |
| `drift.py` | `predictor drift [--league nba ...] [--window 100] [--db path]` reads the `test` predictions of final games from the database (ties are skipped in leagues without a draw class), orders them by date and cuts each season into windows of `window` games (a last window of at least half that size is kept, a shorter one joins the one before). `window_z` is `sum(home_won - p_home) / sqrt(sum(p_home * (1 - p_home)))`; a window is flagged when `abs(z)` exceeds `threshold_for(windows)`, the normal quantile that gives a 5% chance of any flag in a league with that many windows if the probabilities were exact (Bonferroni). It sees a lasting shift in the home-win level only: not over- or under-confidence, not a drift shorter than a window, and games are not fully independent, so flags are somewhat more likely than nominal. A report on test games: never used to choose settings, not used by `build` or the app. |
| `simulate.py` | `predictor simulate --league nba --season 2024 --cutoff 2024-01-01 [--simulations 2000] [--seed 0] [--top N]` plays out the regular-season games from the cut-off (included) on with Elo probabilities and prints, per team, points so far, expected final points, the chance of finishing first and of finishing in the top N of the overall table (default: a quarter of the teams, rounded up; not a conference or division berth). Ratings come from `run_elo` on games before the cut-off only: results from the cut-off on are removed before rating, later seasons are dropped, Elo settings are chosen on earlier seasons by `tune_elo`, and the Premier League's draw model is fitted on games before the cut-off. Ratings stay fixed during the simulation (no updating between simulated games). Premier League games can draw (3/1/0 points); elsewhere simulated games never tie, a real tie counts half a win, and the NHL is ranked by wins as the data has no overtime-loss points. Ties in points are broken at random per simulation. `predictor simulate --check [--league nba ...] [--seasons 3]` compares, for the last completed seasons of the training and validation splits only, the chances from cut-offs 50% and 75% of the way through the season with what happened (equal points share the places evenly), by Brier score per team and a calibration table, against a baseline of the current standings with equal future strength. A report: not used by `build` or the app. |

Scoring details:
- NFL and MLB games can end tied although those leagues have no draw outcome. Ties count in the ratings but aren't trained on or scored.
- The Brier score is summed over outcomes, then averaged over games.
- Calibration covers the neural model's home-win probability.

`date` is a `YYYY-MM-DD` string in DataFrames too. Scores are nullable `Int64`. `neutral_site` is a bool.

## API (`server/`, port 4000)

JSON with camelCase keys. Errors are `{"error": "message"}` with a 4xx or 5xx status. The database path comes from `DATABASE_PATH`, default `../data/predictor.db`.

```ts
type Team = { id: string; name: string; abbreviation: string };
type Probabilities = { home: number; draw: number; away: number };
type Game = {
  id: string; leagueId: string; season: number; seasonType: "regular" | "postseason";
  date: string; neutralSite: boolean; status: "final" | "scheduled";
  home: Team; away: Team; homeScore: number | null; awayScore: number | null;
  prediction: Probabilities | null;
  reasons: Reason[];  // largest effect first; empty if none were stored
};
type Reason = { feature: string; effect: number };  // effect: change in home-win probability, positive favours home
type Interval = { low: number; high: number };
type Metrics = {
  model: "neural" | "elo" | "home"; games: number; accuracy: number; logLoss: number; brier: number;
  interval: { accuracy: Interval; logLoss: Interval; brier: Interval };  // 95% bootstrap, test games
};
type Gap = { difference: number; low: number; high: number };  // neural minus Elo, same resampled games
type Gaps = { accuracy: Gap; logLoss: Gap; brier: Gap };
type League = { id: string; name: string; sport: string; hasDraws: boolean; games: number; latestResult: string | null; metrics: Metrics[] };
type CalibrationBucket = { low: number; high: number; meanPredicted: number; observed: number; games: number };
```

| Endpoint | Response |
|---|---|
| `GET /api/health` | `{ status: "ok", builtAt: string }`, or 503 when the database is missing |
| `GET /api/leagues` | `{ leagues: League[] }`. `latestResult` is the date of the league's latest final game, or null. The performance page shows its age and flags it after 14 days. |
| `GET /api/leagues/:id/games?view=upcoming\|recent&limit=20&offset=0` | `{ games: Game[], total: number }`. Upcoming is soonest first, from today on. Recent is final games with a test prediction, newest first. `limit` is 1-100. |
| `GET /api/leagues/:id/teams` | `{ teams: (Team & { elo: number; lastPlayed: string })[] }` for teams that played in the latest season, highest Elo first |
| `GET /api/leagues/:id/performance` | `{ testFrom: string, testTo: string, metrics: Metrics[], gaps: Gaps \| null, calibration: CalibrationBucket[] }`. `gaps` is null if the database lacks any of the three measures for the league. |
| `GET /api/leagues/:id/season?simulations=2000&fix=<game id>:<home\|draw\|away>` | `SeasonResponse`: `{ leagueId, season, simulations, top, hasDraws, gamesLeft, unpredictedGames, fixed, teams: { team, points, gamesLeft, expectedPoints, pTitle, pTop }[] }`. Plays out the latest regular season's unplayed games `simulations` times (100-5000) from the stored upcoming predictions, the probabilities the app shows, so unlike `predictor simulate` it uses the network and not Elo. `fix` (repeated, at most 50) pins an unplayed predicted regular-season game to a result; `draw` only in leagues with draws; any other game id is a 400. Points as in `simulate.py` (3/1/0 with draws; otherwise a win is 1 and a real tie half). `pTitle` is first place and `pTop` the top quarter of the table (`top` places), equal points broken at random. The random draws are seeded and used in the same order for every request, so a request is repeatable and fixing a game changes other teams' expected points only through that game. Unplayed games without a stored prediction are left out and counted in `unpredictedGames`. `season` is null and `teams` empty for a league with no regular season. Predictions are probabilities fixed in advance, not updated by a fixed result, so the table is conditional on the pinned games only. |
| `GET /api/teams/:id` | `{ team: Team & { leagueId: string; elo: number | null }, history: { date: string; elo: number }[], games: Game[] }` with the last 2 years of ratings and last 10 final games; `elo` is null, and history and games are empty, for a team with no finished games; 404 only for an unknown team |

## Web app (`web/`)

Routes: `/:league` games, `/:league/ratings`, `/:league/teams/:team`, `/:league/season` and `/:league/performance`. The season page reads `GET /api/leagues/:id/season` twice: once with no results chosen (the baseline) and once with the chosen ones, and shows the difference in percentage points. Chosen results live in page state only, are not saved, and reset on leaving the page.

## Container

`Dockerfile` has three stages: the web build (Node 24), the server build with production dependencies only, and a `python:3.12-slim` image that holds the `predictor` package, the Node binary, `server/dist` and `web/dist` under `/app`, so the default paths (`data/predictor.db`, `../web/dist`) work unchanged. `docker/entrypoint.sh` runs `serve` by default: if `/app/data/predictor.db` is missing it runs `predictor download` and `predictor build`, then starts the server. `build` re-downloads and rebuilds; anything else is run as given. Data and models live in the `/app/data` volume, never in the image, and the build context excludes `data/`, `models/` and `.git`. The process runs as a non-root user with `HOST=0.0.0.0` so the published port reaches it. `tests/test_container.py` checks the files statically (copied paths exist, paths line up, shell syntax); building the image is not part of CI.
