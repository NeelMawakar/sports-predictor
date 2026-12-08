"""Bootstrap confidence intervals for test metrics and for the gap between two models.

The test games are resampled with replacement, the same resample for every model, so the gap
between two models is a paired comparison: it asks whether the difference survives a different
draw of games, which is a much tighter question than whether the two intervals overlap.

Games are resampled one by one. Games in a season are not fully independent (teams recur and
form carries over), so the intervals are somewhat narrower than the truth. They cover the
luck of which games were played, not the luck of which seasons were chosen or of the training run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MEASURES = ("accuracy", "log_loss", "brier")
LEVEL = 0.95
RESAMPLES = 1000
SEED = 20260101
_CHUNK = 100


def per_game(probs: np.ndarray, outcomes: np.ndarray) -> dict[str, np.ndarray]:
    """Each measure for every game, whose mean is the score from `evaluate.score`."""
    actual = np.eye(probs.shape[1])[outcomes]
    return {
        "accuracy": (probs.argmax(axis=1) == outcomes).astype(float),
        "log_loss": -np.log(np.clip(probs[np.arange(len(outcomes)), outcomes], 1e-15, 1.0)),
        "brier": ((probs - actual) ** 2).sum(axis=1),
    }


def bootstrap(
    probabilities: dict[str, np.ndarray],
    outcomes: np.ndarray,
    gap: tuple[str, str] = ("neural", "elo"),
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (intervals, gaps).

    `intervals` has one row per model with `<measure>_low` and `<measure>_high` columns. `gaps` has
    one row per measure with the first model's score minus the second's, and its interval.
    """
    count = len(outcomes)
    if count == 0:
        raise ValueError("no games to resample")
    if resamples < 1:
        raise ValueError("need at least one resample")
    stats = {name: per_game(probs, outcomes) for name, probs in probabilities.items()}
    for name in gap:
        if name not in stats:
            raise ValueError(f"no probabilities for {name}")
    rng = np.random.default_rng(seed)
    means: dict[tuple[str, str], list[np.ndarray]] = {
        (name, measure): [] for name in stats for measure in MEASURES
    }
    for start in range(0, resamples, _CHUNK):
        picks = rng.integers(0, count, size=(min(_CHUNK, resamples - start), count))
        for (name, measure), parts in means.items():
            parts.append(stats[name][measure][picks].mean(axis=1))
    draws = {key: np.concatenate(parts) for key, parts in means.items()}
    tail = (1 - LEVEL) / 2 * 100

    def bounds(values: np.ndarray) -> tuple[float, float]:
        low, high = np.percentile(values, [tail, 100 - tail])
        return float(low), float(high)

    rows = []
    for name in probabilities:
        row: dict[str, object] = {"model": name}
        for measure in MEASURES:
            row[f"{measure}_low"], row[f"{measure}_high"] = bounds(draws[(name, measure)])
        rows.append(row)
    first, second = gap
    gap_rows = []
    for measure in MEASURES:
        difference = float(stats[first][measure].mean() - stats[second][measure].mean())
        low, high = bounds(draws[(first, measure)] - draws[(second, measure)])
        gap_rows.append({"measure": measure, "difference": difference, "low": low, "high": high})
    return pd.DataFrame(rows), pd.DataFrame(gap_rows)
