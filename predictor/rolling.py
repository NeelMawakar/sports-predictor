"""Rolling validation: how the models do on several past seasons, never on the test split.

One validation season is a small, noisy sample. Here the pipeline is run again once per recent
season of the training and validation splits. For the season being scored, everything is fitted on
earlier seasons only: the network's weights on the seasons before the previous one, Elo settings
on those and the previous season, and the early stopping point and temperature on the previous
season.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import ingest, model
from predictor.elo import elo_probabilities, run_elo, tune_elo
from predictor.evaluate import NO_OUTCOME, base_rates, outcome_classes, score
from predictor.features import build_features
from predictor.leagues import LEAGUES, League
from predictor.split import assign_splits

log = logging.getLogger(__name__)

FOLDS = 3
MODELS = ("neural", "elo", "home")
MEASURES = ("accuracy", "log_loss", "brier")
COLUMNS = ["league_id", "season", "model", "games", *MEASURES]


def fold_seasons(
    games: pd.DataFrame, folds: int, today: date | None = None, has_draws: bool = False
) -> list[int]:
    """The latest seasons of the training and validation splits that can be scored, oldest first.

    Each needs a season before it to stop training on and at least one before that to train on.
    The test split's seasons never appear.
    """
    split = assign_splits(games, today).loc[games["id"]].to_numpy()
    outcomes = outcome_classes(games, has_draws)
    older = games[np.isin(split, ["train", "validation"]) & (outcomes != NO_OUTCOME)]
    seasons = sorted(int(season) for season in older["season"].unique())
    return seasons[max(len(seasons) - folds, 2) :] if len(seasons) > 2 else []


def rolling_validation(
    league: League, games: pd.DataFrame, folds: int = FOLDS, today: date | None = None
) -> pd.DataFrame:
    """Scores of the neural network, Elo and the base rates on each of the last `folds` seasons."""
    if folds < 1:
        raise ValueError("folds must be at least 1")
    seasons = fold_seasons(games, folds, today, league.has_draws)
    if not seasons:
        raise ValueError(f"{league.id}: too few seasons for rolling validation")
    classes = 3 if league.has_draws else 2
    rows = []
    for season in seasons:
        known = games[games["season"] <= season].reset_index(drop=True)
        earlier = sorted(known["season"].unique())
        stop = earlier[-2]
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
        inputs = build_features(known, league.has_draws, params).to_numpy()
        trained = model.train(
            inputs[training], outcomes[training], inputs[stopping], outcomes[stopping], classes
        )
        probabilities = {
            "neural": model.predict(trained, inputs[scored]),
            "elo": elo_probabilities(elo, outcomes, training)[scored],
            "home": np.tile(base_rates(outcomes[training], classes), (int(scored.sum()), 1)),
        }
        log.info("%s %s: scored %d games", league.id, season, scored.sum())
        for name, probs in probabilities.items():
            rows.append(
                {
                    "league_id": league.id,
                    "season": season,
                    "model": name,
                    "games": int(scored.sum()),
                    **score(probs, outcomes[scored]),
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
