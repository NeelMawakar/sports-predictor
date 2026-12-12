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
| NBA | 2,983 | **67.0%** | 66.3% | 54.6% |
| NFL | 761 | 64.3% | **66.5%** | 53.7% |
| MLB | 7,418 | **55.9%** | 55.9% | 53.1% |
| NHL | 3,277 | **57.2%** | 56.8% | 53.8% |
| Premier League (three outcomes) | 810 | 49.1% | **49.3%** | 41.4% |

Measured on December 8, 2026 with `predictor report`, which also gives log loss, Brier scores and the 95% intervals described below. These figures come from a fresh `predictor download` and `predictor build`: the NBA has 4 more test games than the earlier table, and the NHL network figure moved from 57.3% to 57.2% with unchanged settings, which is training randomness or the new data, not a change in method.

**How sure are these figures?** Each metric has a 95% bootstrap interval: the test games are resampled with replacement 1,000 times and the middle 95% of the results is shown. The gap between the network and Elo is resampled on the same games, which is tighter than comparing two intervals. The intervals are wide. For accuracy, the NBA network is 67.0% (65.5% to 68.6%) against Elo's 66.3% (64.8% to 68.0%), and the gap, +0.7 points (-0.3 to +1.6), includes zero. On accuracy no league has a gap that excludes zero, so no accuracy ranking above is established (the NFL's interval, -4.6 to +0.0 points, only just reaches zero, so a rebuild could tip it either way). On log loss the NBA network is ahead of Elo (-0.0051, interval -0.0088 to -0.0012) and Elo is ahead in the Premier League (+0.0152 for the network, +0.0025 to +0.0286). On the Brier score the NBA network is ahead, and Elo is ahead in the NFL and the Premier League. For MLB and the NHL no measure separates the network from Elo, and the NFL's log loss gap is also unclear. The intervals treat games as independent, which they are not fully, so they are somewhat too narrow, and they do not cover training randomness or the choice of seasons.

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
