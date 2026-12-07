# Roadmap

Planned work, most useful first. Each item ships with tests and any documentation it needs.

Model changes are chosen on training and validation seasons. The test split is only for the final report, never for picking between options.

## Next

- [ ] **Rolling validation.** One validation season is noisy, especially for the NFL. Validate across several past seasons and report the spread.
- [ ] **Model tuning.** Use rolling validation to choose network size, regularization and recency weighting per league.
- [ ] **Confidence intervals.** Show the uncertainty of each metric, and of the gap between the network and Elo, so small differences aren't over-read.
- [ ] **Test period end date.** Add `testTo` to the performance endpoint and show it in the app.

## Later

- [ ] **Teams without games.** A newly promoted team has no rating, so its page returns 404. Show the page with no rating instead.
- [ ] **Partial builds.** `predictor build --league nba` replaces the whole database. Keep the other leagues.
- [ ] **Starting pitchers.** Add them to the MLB features, if an openly licensed source has them before game time.
- [ ] **Player statistics.** Add openly licensed player availability and form for the NBA.
- [ ] **Explanations.** Show which features moved a prediction most.
- [ ] **Container image.** One image that builds the data and serves the app, checked in CI.

## Done

- [x] Pipeline, model, API and web app for five leagues
- [x] Current NHL season: the master file is merged with the yearly `nhl_schedule_YYYY.parquet` files (2014-15 and 2026-27); a finished game is never replaced by an unfinished copy
- [x] Fresher Premier League results, app side: each league's page shows the age of its latest result and flags it after 14 days. A more current openly licensed Premier League source was not found or searched for, so the source can still lag
