# Roadmap

Planned work, most useful first. Each item ships with tests and any documentation it needs.

Model changes are chosen on training and validation seasons. The test split is only for the final report, never for picking between options.

## Next

Nothing is queued; take the first item under Later.

## Later

- [ ] **Starting pitchers.** Add them to the MLB features, if an openly licensed source has them before game time.
- [ ] **Player statistics.** Add openly licensed player availability and form for the NBA.
- [ ] **Container image.** One image that builds the data and serves the app, checked in CI.

## Deeper work

- [ ] **Score model, rest.** Dixon-Coles exists for the Premier League as a report; it is not yet used in `build` or the app, and there is no score model for other sports.
- [ ] **Simulator page.** Show those chances in the app, and let people fix a result to see what changes.
- [ ] **Drift monitoring.** Detect when a league's predictions lose calibration during a season.

## Done

- [x] Bayesian ratings: `predictor bayes` fits a state-space model with a Gaussian strength per team (mean and variance), a random walk within a season, shrinkage towards 0 between seasons, a home advantage and an ordered probit for home/draw/away, updated game by game by moment matching. Its settings are chosen per fold on earlier seasons only. On the rolling-validation folds (three seasons per league, December 10 data) Elo won on mean log loss in every league: NBA 0.6353 against 0.6339, NFL 0.6656 against 0.6527, MLB 0.6776 against 0.6767, NHL 0.6605 against 0.6595, Premier League 0.9609 against 0.9569. Using the variance in the probability helped in the NFL (0.0047) and slightly in the NBA (0.0007) and did not in the Premier League (it hurt by 0.0015). High-uncertainty games were scored worse than low-uncertainty ones in the NBA, NFL, MLB and NHL and better in the Premier League, but those games are mostly early-season and new-team games, which are harder to predict anyway, so this does not show that the variance says when to trust a prediction. A report only: not used by `build` or the app
- [x] Season simulator: `predictor simulate` plays out the rest of a past regular season 2000 times from a cut-off date with Elo probabilities (ratings fixed at their cut-off values, draws for the Premier League) and reports expected points, title chance and top-quarter-of-the-table chance per team. `predictor simulate --check` scores it from cut-offs 50% and 75% through each of the last three training and validation seasons against a baseline of current standings with equal future strength. Brier score per team over those six season-cutoffs, Elo against baseline, on the December 10 data. Title: NBA 0.0100 against 0.0134, NFL 0.0194 against 0.0177, MLB 0.0171 against 0.0171, NHL 0.0222 against 0.0204, Premier League 0.0208 against 0.0393. Top quarter: NBA 0.0921 against 0.0893, NFL 0.0623 against 0.0732, MLB 0.0669 against 0.0710, NHL 0.0556 against 0.0623, Premier League 0.0243 against 0.0403. Elo clearly helps in the Premier League only, where the table is most predictable, and helps the top-quarter chance in four leagues; it is worse than the baseline for the NFL and NHL title and the NBA top quarter. Each league has only three seasons, so these gaps are small samples. A report only, not used in `build` or the app
- [x] Ensemble: `predictor ensemble` blends the network and Elo as `w * network + (1 - w) * elo`, with `w` chosen on a 0.05 grid to minimise log loss on the earlier seasons' out-of-sample predictions only, and scores it on the next season (three scored seasons per league, training and validation splits only). Mean log loss over those seasons on the December 10 data: NBA 0.6308 against 0.6309 for the network and 0.6339 for Elo; NFL 0.6518 (network 0.6517); MLB 0.6763 (0.6765); NHL 0.6591 (network 0.6585); Premier League 0.9539 against 0.9569 for the network and 0.9571 for Elo. Everywhere but the Premier League the gap to the better single model is under 0.001, so it is not used in `build` or the app; the Premier League gain of 0.003 comes from three seasons and is not established
- [x] Explanations: `build` stores, for every test and upcoming game, the three inputs that moved the network's home-win probability most, found by resetting each input to its training mean in turn. The API returns them as `reasons` on each game and the app shows them under "Why this prediction". Inputs overlap, so the shifts are a description of the network, not causes, and the app says so. No prediction or metric changed
- [x] Dixon-Coles score model (Premier League): `predictor scores` fits Poisson attack and defence strengths with a low-score correction and time decay, derives home/draw/away probabilities, and scores it on rolling-validation seasons against Elo and the base rate. On those folds it lost to Elo in all three seasons on every measure, so it is not used in the app
- [x] Walk-forward backtest: `predictor backtest` retrains on earlier seasons only for each of the last N completed seasons, test-split ones included, and prints each model's accuracy, log loss and Brier score per season. It is a report that reads test seasons, never used to choose settings
- [x] Partial builds: `predictor build --league nba` rebuilds only the named leagues and copies the others from the existing database. The database records `built_at_<league>` for each league; the API and app still show only the latest `built_at`, so they do not yet show a kept league's own age. If the old file cannot be read, the build stops and leaves it alone; building all leagues replaces it
- [x] Teams without games: `/api/teams/:id` returns a team that has no finished games with `elo: null` and empty history and results, and the team page says "Not rated yet". Only an unknown team is a 404
- [x] Confidence intervals: `predictor build` stores 95% bootstrap intervals for every test metric, and for the neural-minus-Elo gap on the same resampled games. `predictor report`, the API and the performance page show them. On the December 8 data, no league's accuracy gap to Elo excludes zero; log loss separates the models only in the NBA (network ahead) and the Premier League (Elo ahead)
- [x] Model tuning: `predictor tune` chooses network size, L2 and recency weighting per league by rolling validation and saves them in `predictor/tuned_params.json`. Mean rolling-validation log loss, on the same folds the settings were chosen on and so optimistic, improved by 0.0008 (NBA, MLB), 0.0013 (NHL), 0.0076 (NFL) and 0.0097 (Premier League), but on the test split the changes were mixed and small
- [x] Rolling validation: `predictor validate` scores the models on each of the last 3 seasons before the test split and reports the mean and spread. It is a report; build still uses one validation season until model tuning uses it
- [x] Pipeline, model, API and web app for five leagues
- [x] Current NHL season: the master file is merged with the yearly `nhl_schedule_YYYY.parquet` files (2014-15 and 2026-27); a finished game is never replaced by an unfinished copy
- [x] Fresher Premier League results, app side: each league's page shows the age of its latest result and flags it after 14 days. A more current openly licensed Premier League source was not found or searched for, so the source can still lag
- [x] Test period end date: the performance endpoint returns `testTo` and the app shows the full test period
