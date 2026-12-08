"""Per-league choice of network size, regularisation and recency weighting.

The choice is made by rolling validation: the mean log loss over the last seasons of the training
and validation splits. The test split is never scored here. The result is saved in
`tuned_params.json` next to this file, so `predictor build` stays fast and repeatable. Run
`predictor tune` to redo it, for example after new seasons have been added.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import ingest
from predictor.evaluate import log_loss
from predictor.leagues import LEAGUES, League
from predictor.model import DEFAULT_PARAMS, NetworkParams
from predictor.rolling import FOLDS, Fold, make_folds, neural_probabilities

log = logging.getLogger(__name__)

PARAMS_FILE = Path(__file__).with_name("tuned_params.json")
# The default is tried first, then each field's alternatives in turn.
GRID: dict[str, tuple] = {
    "hidden": ((16,), (64, 32)),
    "l2": (1e-5, 1e-3),
    "half_life": (2.0, 5.0),
}
# A change must lower the mean log loss by at least this much. Differences smaller than the
# season-to-season noise are not worth a more complicated model.
MARGIN = 0.0005


def mean_log_loss(folds: list[Fold], classes: int, params: NetworkParams) -> float:
    """The network's log loss on each fold's scored games, averaged over folds."""
    return float(
        np.mean(
            [
                log_loss(neural_probabilities(fold, classes, params), fold.outcomes[fold.scored])
                for fold in folds
            ]
        )
    )


def choose_params(folds: list[Fold], classes: int) -> tuple[NetworkParams, float, float]:
    """Greedy search from the defaults, one field at a time, keeping changes that clear MARGIN.

    Returns the chosen parameters, their mean log loss and the defaults' mean log loss.
    """
    cache: dict[NetworkParams, float] = {}

    def loss(params: NetworkParams) -> float:
        if params not in cache:
            cache[params] = mean_log_loss(folds, classes, params)
        return cache[params]

    best = DEFAULT_PARAMS
    for name, values in GRID.items():
        for value in values:
            candidate = replace(best, **{name: value})
            if loss(candidate) < loss(best) - MARGIN:
                best = candidate
    return best, loss(best), loss(DEFAULT_PARAMS)


def tune(league: League, games: pd.DataFrame, folds: int = FOLDS) -> dict:
    """The chosen parameters for one league, with the evidence for them."""
    classes = 3 if league.has_draws else 2
    best, chosen_loss, default_loss = choose_params(make_folds(league, games, folds), classes)
    return {
        **{key: list(v) if isinstance(v, tuple) else v for key, v in asdict(best).items()},
        "folds": folds,
        "log_loss": round(chosen_loss, 5),
        "default_log_loss": round(default_loss, 5),
    }


def load_params(league_id: str, path: Path = PARAMS_FILE) -> NetworkParams:
    """The saved parameters of a league, or the defaults when none are saved."""
    if not path.is_file():
        return DEFAULT_PARAMS
    saved = json.loads(path.read_text()).get(league_id)
    if saved is None:
        return DEFAULT_PARAMS
    try:
        return NetworkParams(
            hidden=tuple(saved["hidden"]), l2=float(saved["l2"]), half_life=saved["half_life"]
        )
    except KeyError as error:
        raise ValueError(f"{path} has no {error} for {league_id}; run `predictor tune`") from error


def tune_leagues(
    raw_dir: Path, leagues: list[str], folds: int = FOLDS, path: Path = PARAMS_FILE
) -> dict:
    """Tune the leagues given and save them, keeping the saved choices of the others."""
    saved = json.loads(path.read_text()) if path.is_file() else {}
    for league_id in leagues:
        _, games = ingest.load_games(raw_dir, league_id)
        saved[league_id] = tune(LEAGUES[league_id], games, folds)
        log.info("%s: %s", league_id, saved[league_id])
        # Saved after every league, so an interrupted run keeps what it finished.
        path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    return saved
