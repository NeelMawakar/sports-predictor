# Roadmap

Planned work, most useful first. Each item ships with tests and any documentation it needs.

Model changes are chosen on training and validation seasons. The test split is only for the final report, never for picking between options.

## Next

- [ ] **Current NHL season.** The combined NHL file stops at June 2026. Also read the yearly `nhl_schedule_YYYY.parquet` files from the same release for seasons it lacks, including 2014-15 if it is there.
- [ ] **Fresher Premier League results.** The source can lag by weeks. Find an openly licensed source that is more current, or show in the app how old each league's latest result is.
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
