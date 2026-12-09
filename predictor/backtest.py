"""Walk-forward backtest: retrain season by season, as a live system would.

For each of the last few completed seasons, including the test split's, everything is fitted on
earlier seasons only (see `rolling`), with the network settings saved by `predictor tune`. This is
a report. It reads test seasons, so it must never be used to choose between options.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import ingest, tuning
from predictor.evaluate import base_rates, score
from predictor.leagues import LEAGUES, League
from predictor.model import NetworkParams
from predictor.rolling import COLUMNS, MEASURES, MODELS, make_folds, neural_probabilities

log = logging.getLogger(__name__)

SEASONS = 3
WARNING = (
    "Note: this reads the test seasons, so it is a report only. Do not use it to choose between "
    "options (settings, features, models); choose on training and validation seasons."
)


def backtest(
    league: League,
    games: pd.DataFrame,
    seasons: int = SEASONS,
    today: date | None = None,
    params: NetworkParams | None = None,
) -> pd.DataFrame:
    """Scores of the network, Elo and the base rates on each of the last `seasons` seasons.

    Seasons still in progress are left out. Each season is scored by models fitted on the seasons
    before it, with early stopping and temperature on the season just before it.
    """
    if seasons < 1:
        raise ValueError("seasons must be at least 1")
    params = params or tuning.load_params(league.id)
    classes = 3 if league.has_draws else 2
    rows = []
    for fold in make_folds(league, games, seasons, today, include_test=True):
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


def format_backtest(results: pd.DataFrame) -> str:
    """One table per league: a row per season and model, then neural minus Elo log loss."""
    lines = [WARNING]
    for league, rows in results.groupby("league_id", sort=False):
        header = f"{'season':<8}{'model':<8}{'games':>7}"
        header += "".join(f"{m.replace('_', ' '):>11}" for m in MEASURES)
        lines += ["", league, header]
        for season, part in rows.groupby("season"):
            for name in MODELS:
                row = part[part["model"] == name]
                if row.empty:
                    continue
                row = row.iloc[0]
                cells = "".join(f"{row[m]:>11.4f}" for m in MEASURES)
                lines.append(f"{season:<8}{name:<8}{row['games']:>7}{cells}")
        neural = rows[rows["model"] == "neural"].set_index("season")["log_loss"]
        elo = rows[rows["model"] == "elo"].set_index("season")["log_loss"]
        gap = ", ".join(f"{s} {g:+.4f}" for s, g in (neural - elo).items())
        lines.append(f"neural minus Elo log loss (negative: neural better): {gap}")
    lines += ["", WARNING]
    return "\n".join(lines)


def run(raw_dir: Path, leagues: list[str], seasons: int = SEASONS) -> str:
    """The backtest of the given leagues as text."""
    results = []
    for league_id in leagues:
        _, games = ingest.load_games(raw_dir, league_id)
        results.append(backtest(LEAGUES[league_id], games, seasons))
    return format_backtest(pd.concat(results, ignore_index=True))
