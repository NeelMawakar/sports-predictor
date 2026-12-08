"""Builds the database: ingest, split, features, training, scoring."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import ingest, intervals, model, store, tuning
from predictor.elo import elo_probabilities, run_elo, tune_elo
from predictor.evaluate import NO_OUTCOME, base_rates, calibration, outcome_classes, score
from predictor.features import build_features
from predictor.leagues import LEAGUES, League
from predictor.split import assign_splits

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LeagueResult:
    """One league's rows for the tables of the same names."""

    predictions: pd.DataFrame
    ratings: pd.DataFrame
    metrics: pd.DataFrame
    gaps: pd.DataFrame
    calibration: pd.DataFrame
    test_from: str


def build_league(league: League, games: pd.DataFrame, today: date | None = None) -> LeagueResult:
    """Train on a league's older seasons, then score and predict the newer ones."""
    splits = assign_splits(games, today)
    split = splits.to_numpy(dtype=object)
    outcomes = outcome_classes(games, league.has_draws)
    has_outcome = outcomes != NO_OUTCOME
    training = (split == "train") & has_outcome
    validation = (split == "validation") & has_outcome
    scored = (split == "test") & has_outcome
    classes = 3 if league.has_draws else 2

    params = tune_elo(games, league.has_draws, splits)
    log.info("%s: %s", league.id, params)
    elo = run_elo(games, league.has_draws, params)
    inputs = build_features(games, league.has_draws, params).to_numpy()

    network = tuning.load_params(league.id)
    log.info("%s: %s", league.id, network)
    trained = model.train(
        inputs[training],
        outcomes[training],
        inputs[validation],
        outcomes[validation],
        classes,
        params=network,
        weights=model.recency_weights(games["season"].to_numpy()[training], network.half_life),
    )
    predicted = (split == "test") | (split == "upcoming")
    neural = np.full((len(games), classes), np.nan)
    neural[predicted] = model.predict(trained, inputs[predicted])
    probabilities = {
        "neural": neural,
        "elo": elo_probabilities(elo, outcomes, training),
        "home": np.tile(base_rates(outcomes[training], classes), (len(games), 1)),
    }
    metrics = pd.DataFrame(
        [
            {
                "league_id": league.id,
                "model": name,
                "games": int(scored.sum()),
                **score(probs[scored], outcomes[scored]),
            }
            for name, probs in probabilities.items()
        ]
    )
    scored_probabilities = {name: probs[scored] for name, probs in probabilities.items()}
    bounds, gaps = intervals.bootstrap(scored_probabilities, outcomes[scored])
    metrics = metrics.merge(bounds, on="model")
    gaps.insert(0, "league_id", league.id)
    buckets = calibration(neural[scored, 0], outcomes[scored] == 0)
    buckets.insert(0, "league_id", league.id)
    predictions = pd.DataFrame(
        {
            "game_id": games["id"].to_numpy()[predicted],
            "split": split[predicted],
            "p_home": neural[predicted, 0],
            "p_draw": neural[predicted, 1] if league.has_draws else 0.0,
            "p_away": neural[predicted, -1],
        }
    )
    test_from = str(games["date"].to_numpy()[split == "test"].min())
    return LeagueResult(predictions, elo.history, metrics, gaps, buckets, test_from)


def build(raw_dir: Path, db_path: Path, leagues: list[str], today: date | None = None) -> None:
    """Build every league given and write them to a new database at `db_path`."""
    if not leagues:
        raise ValueError("no leagues to build")
    teams, games, results = [], [], []
    meta = {}
    for league_id in leagues:
        log.info("%s: building", league_id)
        league_teams, league_games = ingest.load_games(raw_dir, league_id)
        result = build_league(LEAGUES[league_id], league_games, today)
        teams.append(league_teams)
        games.append(league_games)
        results.append(result)
        meta[f"test_from_{league_id}"] = result.test_from
    meta["built_at"] = datetime.now(UTC).isoformat(timespec="seconds")

    def combined(frames: list[pd.DataFrame]) -> pd.DataFrame:
        return pd.concat(frames, ignore_index=True)

    store.write_database(
        db_path,
        leagues=pd.DataFrame([asdict(LEAGUES[league_id]) for league_id in leagues]),
        teams=combined(teams),
        games=combined(games),
        predictions=combined([result.predictions for result in results]),
        ratings=combined([result.ratings for result in results]),
        metrics=combined([result.metrics for result in results]),
        gaps=combined([result.gaps for result in results]),
        calibration=combined([result.calibration for result in results]),
        meta=meta,
    )
    log.info("wrote %s", db_path)
