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
| NBA | 2,972 | **67.3%** | 66.4% | 54.6% |
| NFL | 760 | 64.6% | **66.4%** | 53.7% |
| MLB | 7,418 | **56.1%** | 55.9% | 53.1% |
| NHL | 3,273 | **56.9%** | 56.7% | 53.9% |
| Premier League (three outcomes) | 810 | **50.0%** | 49.3% | 41.4% |

Measured on December 7, 2026 with `predictor report`, which also gives log loss and Brier scores. The network beats the base rate everywhere, but plain Elo is a strong baseline: it is still better for the NFL, and on log loss for the Premier League. The NHL file now includes the 2026-27 season, which grew its test split and moved the NHL result from Elo ahead to the network narrowly ahead. Several of the other gaps are small enough to be noise.

## Running it

You need Python 3.12 or later and Node.js 24.16 or later.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"      # on Windows: .venv\Scripts\pip
.venv/bin/predictor download           # about 8 MB of game results
.venv/bin/predictor build              # trains all five leagues, about 4 minutes
.venv/bin/predictor report
.venv/bin/predictor validate        # scores 3 past seasons separately, never the test split, about 4 minutes

(cd web && npm ci && npm run build)
(cd server && npm ci && npm run build && npm start)
```

Then open http://localhost:4000.

To try the app without training anything, run `npm run seed -- ../data/predictor.db` in `server/`. It creates a small database of made-up sample data.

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
