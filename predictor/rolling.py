"""Rolling validation: how the models do on several past seasons, never on the test split.

One validation season is a small, noisy sample. Here the pipeline is run again once per recent
season of the training and validation splits. For the season being scored, everything is fitted on
earlier seasons only: the network's weights on the seasons before the previous one, Elo settings
on those and the previous season, and the early stopping point and temperature on the previous
season.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import ingest, model
from predictor.elo import elo_probabilities, run_elo, tune_elo
from predictor.evaluate import NO_OUTCOME, base_rates, outcome_classes, score
from predictor.features import build_features
from predictor.leagues import LEAGUES, League
from predictor.model import DEFAULT_PARAMS, NetworkParams
from predictor.split import assign_splits, completed_seasons

log = logging.getLogger(__name__)

FOLDS = 3
MODELS = ("neural", "elo", "home")
MEASURES = ("accuracy", "log_loss", "brier")
COLUMNS = ["league_id", "season", "model", "games", *MEASURES]


def fold_seasons(
    games: pd.DataFrame,
    folds: int,
    today: date | None = None,
    has_draws: bool = False,
    include_test: bool = False,
) -> list[int]:
    """The latest seasons that can be scored, oldest first.

    Each needs a season before it to stop training on and at least one before that to train on.
    By default only the training and validation splits are used and the test split's seasons never
    appear. With `include_test` (for the backtest, a report only) the completed test seasons count
    too; a season still in progress never does.
    """
    split = assign_splits(games, today).loc[games["id"]].to_numpy()
    outcomes = outcome_classes(games, has_draws)
    allowed = ["train", "validation"]
    if include_test:
        done = completed_seasons(games, today)
        allowed.append("test")
        split = np.where((split == "test") & ~games["season"].isin(done), "upcoming", split)
    older = games[np.isin(split, allowed) & (outcomes != NO_OUTCOME)]
    seasons = sorted(int(season) for season in older["season"].unique())
    return seasons[max(len(seasons) - folds, 2) :] if len(seasons) > 2 else []


@dataclass(frozen=True)
class Fold:
    """One season to score, with everything fitted before it."""

    season: int
    inputs: np.ndarray
    outcomes: np.ndarray
    seasons: np.ndarray
    training: np.ndarray
    stopping: np.ndarray
    scored: np.ndarray
    elo: np.ndarray  # Elo's probabilities for every game


def make_folds(
    league: League,
    games: pd.DataFrame,
    folds: int = FOLDS,
    today: date | None = None,
    include_test: bool = False,
) -> list[Fold]:
    """The folds for the last `folds` seasons before the test split, oldest first.

    `include_test` lets the folds reach into the completed test seasons; see `fold_seasons`.
    """
    if folds < 1:
        raise ValueError("folds must be at least 1")
    seasons = fold_seasons(games, folds, today, league.has_draws, include_test)
    if not seasons:
        raise ValueError(f"{league.id}: too few seasons for rolling validation")
    result = []
    for season in seasons:
        known = games[games["season"] <= season].reset_index(drop=True)
        stop = sorted(known["season"].unique())[-2]
        split = np.where(
            known["season"] == season,
            "test",
            np.where(known["season"] == stop, "validation", "train"),
        )
        splits = pd.Series(split, index=pd.Index(known["id"], name="id"))
        outcomes = outcome_classes(known, league.has_draws)
        has_outcome = outcomes != NO_OUTCOME
        training = (split == "train") & has_outcome
        stopping = (split == "validation") & has_outcome
        scored = (split == "test") & has_outcome
        if not (training.any() and stopping.any() and scored.any()):
            raise ValueError(f"{league.id} {season}: no decided games to train, stop or score on")
        params = tune_elo(known, league.has_draws, splits)
        elo = run_elo(known, league.has_draws, params)
        result.append(
            Fold(
                season=season,
                inputs=build_features(known, league.has_draws, params).to_numpy(),
                outcomes=outcomes,
                seasons=known["season"].to_numpy(),
                training=training,
                stopping=stopping,
                scored=scored,
                elo=elo_probabilities(elo, outcomes, training),
            )
        )
    return result


def neural_probabilities(fold: Fold, classes: int, params: NetworkParams) -> np.ndarray:
    """The network's probabilities for the fold's scored games."""
    weights = model.recency_weights(fold.seasons[fold.training], params.half_life)
    trained = model.train(
        fold.inputs[fold.training],
        fold.outcomes[fold.training],
        fold.inputs[fold.stopping],
        fold.outcomes[fold.stopping],
        classes,
        params=params,
        weights=weights,
    )
    return model.predict(trained, fold.inputs[fold.scored])


def rolling_validation(
    league: League,
    games: pd.DataFrame,
    folds: int = FOLDS,
    today: date | None = None,
    params: NetworkParams = DEFAULT_PARAMS,
) -> pd.DataFrame:
    """Scores of the neural network, Elo and the base rates on each of the last `folds` seasons."""
    classes = 3 if league.has_draws else 2
    rows = []
    for fold in make_folds(league, games, folds, today):
        count = int(fold.scored.sum())
        probabilities = {
            "neural": neural_probabilities(fold, classes, params),
            "elo": fold.elo[fold.scored],
            "home": np.tile(base_rates(fold.outcomes[fold.training], classes), (count, 1)),
        }
        log.info("%s %s: scored %d games", league.id, fold.season, count)
        for name, probs in probabilities.items():
            rows.append(
                {
                    "league_id": league.id,
                    "season": fold.season,
                    "model": name,
                    "games": count,
                    **score(probs, fold.outcomes[fold.scored]),
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)


def summarise(folds: pd.DataFrame) -> str:
    """Per league and model: the mean and spread of each measure over the seasons.

    The spread is the sample standard deviation across seasons, and the last line of each league
    gives the neural network's log loss minus Elo's for every season, so a gap that changes sign
    shows up as such.
    """
    lines = [
        f"{'league':<8}{'model':<8}{'seasons':>8}{'accuracy':>16}{'log loss':>16}{'brier':>16}"
    ]
    for league, rows in folds.groupby("league_id", sort=False):
        lines.append("")
        for name in MODELS:
            part = rows[rows["model"] == name]
            if part.empty:
                continue
            cells = "".join(
                f"{part[m].mean():>10.4f} ±{part[m].std(ddof=1) if len(part) > 1 else 0:.4f}"
                for m in MEASURES
            )
            lines.append(f"{league:<8}{name:<8}{len(part):>8}{cells}")
        neural = rows[rows["model"] == "neural"].set_index("season")["log_loss"]
        elo = rows[rows["model"] == "elo"].set_index("season")["log_loss"]
        if not neural.empty and not elo.empty:
            gap = ", ".join(f"{s} {g:+.4f}" for s, g in (neural - elo).items())
            lines.append(f"  log loss, neural minus Elo (negative: neural better): {gap}")
    lines += ["", "± is the standard deviation across seasons; each season is scored on its own."]
    return "\n".join(lines)


def validate(raw_dir: Path, leagues: list[str], folds: int = FOLDS) -> str:
    """Rolling validation of the given leagues as a table."""
    results = []
    for league_id in leagues:
        _, games = ingest.load_games(raw_dir, league_id)
        results.append(rolling_validation(LEAGUES[league_id], games, folds))
    return summarise(pd.concat(results, ignore_index=True))
