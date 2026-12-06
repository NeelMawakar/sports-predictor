"""Outcome classes, scores and calibration.

Classes are ordered home, draw, away, or home, away in leagues without draws, so the first column
of a probability array is always a home win and the last an away win.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NO_OUTCOME = -1


def outcome_classes(games: pd.DataFrame, has_draws: bool) -> np.ndarray:
    """The class index of each game, or NO_OUTCOME if it is unplayed or a tie without a class."""
    home = games["home_score"].to_numpy(dtype=float, na_value=np.nan)
    away = games["away_score"].to_numpy(dtype=float, na_value=np.nan)
    played = (games["status"] == "final").to_numpy(dtype=bool)
    classes = np.full(len(games), NO_OUTCOME)
    classes[played & (home > away)] = 0
    classes[played & (home < away)] = 2 if has_draws else 1
    if has_draws:
        classes[played & (home == away)] = 1
    return classes


def base_rates(outcomes: np.ndarray, classes: int) -> np.ndarray:
    """The share of each class."""
    if len(outcomes) == 0:
        raise ValueError("no games to take base rates from")
    return np.bincount(outcomes, minlength=classes) / len(outcomes)


def log_loss(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Mean negative log probability given to the actual outcome."""
    actual = probs[np.arange(len(outcomes)), outcomes]
    return float(-np.log(np.clip(actual, 1e-15, 1.0)).mean())


def score(probs: np.ndarray, outcomes: np.ndarray) -> dict[str, float]:
    """Accuracy, log loss and Brier score.

    The Brier score sums the squared error over all classes and averages it over games. It runs
    from 0 to 2, so with two classes it is twice the single-probability Brier score.
    """
    if len(outcomes) == 0:
        raise ValueError("no games to score")
    actual = np.eye(probs.shape[1])[outcomes]
    return {
        "accuracy": float((probs.argmax(axis=1) == outcomes).mean()),
        "log_loss": log_loss(probs, outcomes),
        "brier": float(((probs - actual) ** 2).sum(axis=1).mean()),
    }


def calibration(p_home: np.ndarray, home_won: np.ndarray, buckets: int = 10) -> pd.DataFrame:
    """Predicted against observed home-win rates in equal-width buckets, without empty ones."""
    # A probability of exactly 1 belongs to the last bucket.
    bucket = np.minimum((p_home * buckets).astype(int), buckets - 1)
    rows = []
    for index in np.unique(bucket):
        inside = bucket == index
        rows.append(
            {
                "bucket_low": float(index / buckets),
                "bucket_high": float((index + 1) / buckets),
                "mean_predicted": float(p_home[inside].mean()),
                "observed": float(home_won[inside].mean()),
                "games": int(inside.sum()),
            }
        )
    return pd.DataFrame(
        rows, columns=["bucket_low", "bucket_high", "mean_predicted", "observed", "games"]
    )
