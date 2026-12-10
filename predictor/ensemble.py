"""Ensemble: a weighted blend of the network and Elo, with the weight learned from earlier seasons.

The blend is a linear pool, `w * network + (1 - w) * elo`. The weight `w` is the one on a grid
from 0 to 1 that gives the lowest log loss over all games of the seasons before the one scored,
using those seasons' out-of-sample predictions (each fitted only on seasons before itself, see
`rolling`). So the first season of the folds only supplies data to learn from and is not scored
as an ensemble. This is a report on training and validation seasons; the test split is never read.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import ingest, tuning
from predictor.evaluate import log_loss, score
from predictor.leagues import LEAGUES, League
from predictor.model import NetworkParams
from predictor.rolling import MEASURES, make_folds, neural_probabilities

log = logging.getLogger(__name__)

FOLDS = 4  # one season to learn from first, then three scored
WEIGHT_STEP = 0.05
LEVEL = 0.001  # log loss differences smaller than this are called level
DEFAULT_WEIGHT = 0.5  # used if there is nothing to learn from


def blend(weight: float, network: np.ndarray, elo: np.ndarray) -> np.ndarray:
    """`weight` on the network and the rest on Elo. Rows still sum to 1."""
    if not 0 <= weight <= 1:
        raise ValueError("weight must be between 0 and 1")
    return weight * network + (1 - weight) * elo


def fit_weight(network: np.ndarray, elo: np.ndarray, outcomes: np.ndarray) -> float:
    """The grid weight on the network with the lowest log loss on these games (ties: nearer 0.5)."""
    if len(outcomes) == 0:
        return DEFAULT_WEIGHT
    grid = np.linspace(0, 1, round(1 / WEIGHT_STEP) + 1)
    losses = [log_loss(blend(w, network, elo), outcomes) for w in grid]
    best = min(losses)
    # Compare with a tolerance so floating point noise does not decide a tie.
    tied = [w for w, loss in zip(grid, losses, strict=True) if loss <= best + 1e-12]
    return float(min(tied, key=lambda w: abs(w - DEFAULT_WEIGHT)))


def ensemble_scores(
    league: League,
    games: pd.DataFrame,
    folds: int = FOLDS,
    today: date | None = None,
    params: NetworkParams | None = None,
) -> pd.DataFrame:
    """Per scored season: the weight learned and each model's measures.

    Columns: league_id, season, model (neural, elo, ensemble), games, weight (the ensemble's
    only) and the measures. Seasons before the last `folds - 1` supply learning data only.
    """
    if folds < 2:
        raise ValueError("folds must be at least 2: one to learn from and one to score")
    params = params or tuning.load_params(league.id)
    classes = 3 if league.has_draws else 2
    seen_network: list[np.ndarray] = []
    seen_elo: list[np.ndarray] = []
    seen_outcomes: list[np.ndarray] = []
    rows = []
    for fold in make_folds(league, games, folds, today):
        network = neural_probabilities(fold, classes, params)
        elo = fold.elo[fold.scored]
        outcomes = fold.outcomes[fold.scored]
        if seen_outcomes:
            # Only seasons before this one: their games are appended after scoring this fold.
            weight = fit_weight(
                np.concatenate(seen_network),
                np.concatenate(seen_elo),
                np.concatenate(seen_outcomes),
            )
            probabilities = {
                "neural": network,
                "elo": elo,
                "ensemble": blend(weight, network, elo),
            }
            log.info("%s %s: weight on network %.2f", league.id, fold.season, weight)
            for name, probs in probabilities.items():
                rows.append(
                    {
                        "league_id": league.id,
                        "season": fold.season,
                        "model": name,
                        "games": len(outcomes),
                        "weight": weight if name == "ensemble" else np.nan,
                        **score(probs, outcomes),
                    }
                )
        seen_network.append(network)
        seen_elo.append(elo)
        seen_outcomes.append(outcomes)
    return pd.DataFrame(
        rows, columns=["league_id", "season", "model", "games", "weight", *MEASURES]
    )


def format_ensemble(results: pd.DataFrame) -> str:
    """Per league: mean measures over the scored seasons, the weights, and a plain verdict."""
    lines = [f"{'league':<8}{'model':<10}{'seasons':>8}" + "".join(f"{m:>11}" for m in MEASURES)]
    for league, rows in results.groupby("league_id", sort=False):
        lines.append("")
        means = {}
        for name in ("neural", "elo", "ensemble"):
            part = rows[rows["model"] == name]
            means[name] = part["log_loss"].mean()
            cells = "".join(f"{part[m].mean():>11.4f}" for m in MEASURES)
            lines.append(f"{league:<8}{name:<10}{len(part):>8}{cells}")
        ensemble = rows[rows["model"] == "ensemble"].sort_values("season")
        weights = ", ".join(
            f"{s} {w:.2f}" for s, w in zip(ensemble["season"], ensemble["weight"], strict=True)
        )
        lines.append(f"  weight on network by season: {weights}")
        best_single = min(("neural", "elo"), key=means.__getitem__)
        gap = means["ensemble"] - means[best_single]
        if abs(gap) < LEVEL:
            verdict = "is level with"
        else:
            verdict = "beats" if gap < 0 else "does not beat"
        lines.append(
            f"  ensemble {verdict} the better single model ({best_single}) "
            f"on mean log loss: {gap:+.4f}"
        )
    lines += [
        "",
        "Weights are learned only from earlier seasons; the test split is not used.",
        "Few seasons, so differences are within noise unless they repeat in every season.",
    ]
    return "\n".join(lines)


def run(raw_dir: Path, leagues: list[str], folds: int = FOLDS) -> str:
    results = []
    for league_id in leagues:
        _, games = ingest.load_games(raw_dir, league_id)
        results.append(ensemble_scores(LEAGUES[league_id], games, folds))
    return format_ensemble(pd.concat(results, ignore_index=True))
