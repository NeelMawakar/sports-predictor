# Roadmap

Planned work, most useful first. Each item ships with tests and any documentation it needs.

Model changes are chosen on training and validation seasons. The test split is only for the final report, never for picking between options.

## Next

Nothing is queued; take the first item under Later.

## Later

- [ ] **Starting pitchers.** Add them to the MLB features, if an openly licensed source has them before game time.
- [ ] **Player statistics.** Add openly licensed player availability and form for the NBA.
- [ ] **Explanations.** Show which features moved a prediction most.
- [ ] **Container image.** One image that builds the data and serves the app, checked in CI.

## Deeper work

- [ ] **Bayesian ratings.** A state-space rating model that tracks uncertainty about each team, compared with Elo.
- [ ] **Score model.** Predict score distributions, such as a Dixon-Coles model for soccer, and derive outcome probabilities from them.
- [ ] **Ensemble.** Combine the models with weights learned only from earlier seasons, and show whether it beats the best single one.
- [ ] **Season simulator.** Play out the rest of a season thousands of times for playoff and title chances, checked against past seasons.
- [ ] **Simulator page.** Show those chances in the app, and let people fix a result to see what changes.
- [ ] **Drift monitoring.** Detect when a league's predictions lose calibration during a season.

## Done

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
