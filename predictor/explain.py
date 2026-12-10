"""Which inputs moved a prediction most, by setting each input to its typical value in turn.

For a game and an input, the effect is the network's home-win probability with the input as it
was, minus the probability with that input set to its mean in the training games. A positive
effect means the input pushed the prediction towards the home side. Inputs are correlated (Elo
and season record, for example), so effects do not add up to the gap from an average game; they
describe this network's response, not causes in the sport.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

TOP_REASONS = 3
MIN_EFFECT = 0.005  # smaller shifts than half a percentage point are not worth showing


def effects(
    predict: Callable[[np.ndarray], np.ndarray], inputs: np.ndarray, typical: np.ndarray
) -> np.ndarray:
    """Home-win probability shift per game and input, shape (games, inputs).

    `predict` maps inputs to probabilities with the home win in column 0. `typical` holds the
    value each input is reset to, and must come from training games only.
    """
    if inputs.ndim != 2 or typical.shape != (inputs.shape[1],):
        raise ValueError("typical must have one value per input column")
    if len(inputs) == 0:
        return np.empty((0, inputs.shape[1]))
    actual = predict(inputs)[:, 0]
    result = np.empty(inputs.shape)
    for column in range(inputs.shape[1]):
        reset = inputs.copy()
        reset[:, column] = typical[column]
        result[:, column] = actual - predict(reset)[:, 0]
    return result


def top_reasons(
    game_ids: Sequence[str],
    shifts: np.ndarray,
    names: Sequence[str],
    top: int = TOP_REASONS,
    minimum: float = MIN_EFFECT,
) -> pd.DataFrame:
    """The `top` largest effects per game by size, ignoring those below `minimum`.

    Columns: game_id, rank (1 is the largest), feature, effect.
    """
    if shifts.shape != (len(game_ids), len(names)):
        raise ValueError("shifts must have one row per game and one column per name")
    rows = []
    for game_id, row in zip(game_ids, shifts, strict=True):
        order = np.argsort(-np.abs(row), kind="stable")[:top]
        rows.extend(
            (game_id, rank, names[column], float(row[column]))
            for rank, column in enumerate((c for c in order if abs(row[c]) >= minimum), start=1)
        )
    return pd.DataFrame(rows, columns=["game_id", "rank", "feature", "effect"])
