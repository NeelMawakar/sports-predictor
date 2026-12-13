# Sports Predictor

Predicts game outcomes in the NBA, NFL, MLB, NHL and Premier League from historical results, and shows how good those predictions really are.

- **Pipeline (Python):** downloads and cleans about 148,000 completed games from open datasets.
- **Model (TensorFlow):** a small neural network per league, trained on pre-game features such as Elo ratings, recent form and rest.
- **API (Node.js, TypeScript):** serves games, ratings and model performance from SQLite.
- **Web app (React, TypeScript):** upcoming predictions, past picks, team ratings and calibration charts.

## Results

Accuracy on games the models never trained on: the two most recent completed seasons plus the current one. "Base rate" always picks the most common result, which is a home win.

| League | Test games | Neural network | Elo alone | Base rate |
|---|---|---|---|---|
| NBA | 3,007 | **67.1%** | 66.2% | 54.5% |
| NFL | 762 | 64.2% | **66.5%** | 53.7% |
| MLB | 7,418 | **55.9%** | 55.9% | 53.1% |
| NHL | 3,318 | **57.3%** | 56.7% | 53.8% |
| Premier League (three outcomes) | 810 | 49.1% | **49.3%** | 41.4% |

Measured on December 13, 2026 with `predictor report`, which also gives log loss, Brier scores and the 95% intervals described below, from a fresh `predictor download` and `predictor build`. Since the December 8 table the NBA network also sees which regular players missed a team's previous game (see below), and the data gained games (NBA 3,007 test games, NHL 3,318), so the changes in the table mix that feature, new games and training randomness; only the validation comparison below isolates the feature.

**NBA player availability.** The NBA inputs now include, for each side, the share of the team's recent minutes (its last 10 games this season) that belong to players who did not play in its previous game (anyone with minutes in those 10 games counts, weighted by minutes), from ESPN player box scores in the SportsDataverse data. It uses only earlier games. The lineup of the game itself is not known before tip-off, so this is a guess from the last game, not the injury report. A traded player counts as missing for one game too. It was kept because rolling validation (`predictor validate --league nba`, the three seasons before the test split, test games never used) improved the network's mean log loss from 0.6317 to 0.6294 (Elo 0.6339); the gap to Elo changed in 2022 by -0.0008 to -0.0055, in 2023 by -0.0055 to -0.0028 (worse) and in 2024 by -0.0003 to -0.0051. Two of three seasons improved and the mean gain of 0.0023 is within the season-to-season spread (±0.016), so it is small and not established.

**How sure are these figures?** Each metric has a 95% bootstrap interval: the test games are resampled with replacement 1,000 times and the middle 95% of the results is shown. The gap between the network and Elo is resampled on the same games, which is tighter than comparing two intervals. The intervals are wide. For accuracy, the NBA network is 67.1% (65.5% to 68.7%) against Elo's 66.2% (64.5% to 67.8%), and the gap, +1.0 points (-0.1 to +2.0), includes zero. On accuracy only the NFL has a gap that excludes zero (Elo ahead, -4.7 to -0.1 points, which only just clears it, so a rebuild could tip it either way); no other accuracy ranking above is established. On log loss the NBA network is ahead of Elo (-0.0082, interval -0.0127 to -0.0036) and Elo is ahead in the Premier League (+0.0152 for the network, +0.0025 to +0.0286). On the Brier score the NBA network is ahead, and Elo is ahead in the NFL and the Premier League. For MLB and the NHL no measure separates the network from Elo, and the NFL's log loss gap is also unclear. The intervals treat games as independent, which they are not fully, so they are somewhat too narrow, and they do not cover training randomness or the choice of seasons.

Network settings per league were chosen by rolling validation on earlier seasons (`predictor tune`). The network beats the base rate everywhere, but plain Elo is a strong baseline. Rolling validation (`predictor validate`) (run with the untuned defaults) shows the network-versus-Elo log loss gap changing sign between seasons for MLB and the NHL, which agrees with the intervals above.

## Running it

You need Python 3.12 or later and Node.js 24.16 or later.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"      # on Windows: .venv\Scripts\pip
.venv/bin/predictor download           # about 8 MB of game results
.venv/bin/predictor build              # trains all five leagues, about 4 minutes; add --league nba to rebuild one and keep the rest
.venv/bin/predictor report
.venv/bin/predictor validate        # scores 3 past seasons separately, never the test split, about 4 minutes
.venv/bin/predictor ensemble        # network and Elo blend, weights from earlier seasons only, about 8 minutes
.venv/bin/predictor bayes           # Bayesian team ratings with uncertainty against Elo, validation seasons only, about 2 minutes
.venv/bin/predictor scores          # Poisson score model against Elo on the same validation seasons; --league epl nhl mlb, under a minute
.venv/bin/predictor drift           # flags windows of test games where home-win calibration drifts, reads the built database, seconds
.venv/bin/predictor backtest       # walk-forward report over the last 3 seasons, test ones included: never use it to choose settings
.venv/bin/predictor simulate --check  # season simulator against 3 past seasons, never the test split, about 1 minute; a single simulation of a test-split season is allowed but is a report only
.venv/bin/predictor simulate --league epl --season 2024 --cutoff 2024-01-01   # playoff and title chances from a past date, seconds
.venv/bin/predictor tune            # re-chooses network settings by rolling validation, about 30 minutes

(cd web && npm ci && npm run build)
(cd server && npm ci && npm run build && npm start)
```

Then open http://localhost:4000.

To try the app without training anything, run `npm run seed -- ../data/predictor.db` in `server/`. It creates a small database of made-up sample data.

## Running it in a container

```bash
docker build -t sports-predictor .
docker run -p 4000:4000 -v sports-predictor-data:/app/data sports-predictor
```

Then open http://localhost:4000. The first start finds no database in the volume, downloads the open datasets and trains the models (several minutes, about 3 on one test machine, and the port is not open until it finishes); later starts reuse the volume. `docker run ... sports-predictor build` re-downloads and rebuilds everything, and any other command runs as given, for example `docker run --rm -v sports-predictor-data:/app/data sports-predictor predictor report`. The image runs as a non-root user (a bind-mounted data folder must be writable by it, or use `--user`) and holds no data or trained models. It is about 4 GB, mostly TensorFlow. Nothing in CI builds it yet.

## Tests

```bash
ruff check . && pytest
(cd server && npm run typecheck && npm test)
(cd web && npm run typecheck && npm test)
```

## How it avoids fooling itself

- A game's features use only games from earlier dates. A test changes every result in turn and checks that no earlier features move.
- Splits follow time, and all tuning uses training and validation seasons only.
- Every figure sits next to two baselines, including where a baseline wins.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the design, database schema and API. [ROADMAP.md](ROADMAP.md) has known gaps and planned work.

## Data

- NBA, NHL and MLB: [SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data), CC BY 4.0
- NFL: [nflverse](https://github.com/nflverse/nflverse-data), CC BY 4.0
- Premier League: [openfootball](https://github.com/openfootball/football.json), public domain

The data is cleaned and normalized before use. This project isn't affiliated with any league, and its predictions aren't betting advice.
