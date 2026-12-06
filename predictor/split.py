"""Time-based splits."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

TEST_SEASONS = 2
# Longer than any break within a season, apart from the 2020 pandemic's.
SETTLED_AFTER = timedelta(days=60)


def completed_seasons(games: pd.DataFrame, today: date | None = None) -> list[int]:
    """Seasons that are over, oldest first.

    A season is over when it has no scheduled games left, and a newer season exists or its last
    game is well in the past. A scheduled game whose own date is well in the past was never played
    (cancelled, for example), so it doesn't keep its season open.
    """
    settled = ((today or datetime.now(UTC).date()) - SETTLED_AFTER).isoformat()
    newest = games["season"].max()
    completed = []
    for season, group in games.groupby("season"):
        final = group["status"] == "final"
        dates = group["date"]
        pending = (~final & (dates >= settled)).any()
        if final.any() and not pending and (season < newest or dates[final].max() < settled):
            completed.append(int(season))
    return completed


def assign_splits(games: pd.DataFrame, today: date | None = None) -> pd.Series:
    """`train`, `validation`, `test` or `upcoming` per game, indexed by game id.

    The test split starts with the second most recent completed season and includes the current one.
    """
    completed = completed_seasons(games, today)
    if len(completed) < TEST_SEASONS + 2:
        raise ValueError(
            f"need at least {TEST_SEASONS + 2} completed seasons to split, found {len(completed)}"
        )
    test_from = completed[-TEST_SEASONS]
    validation = completed[-TEST_SEASONS - 1]
    season = games["season"].to_numpy(dtype=int)
    split = np.select(
        [
            (games["status"] == "scheduled").to_numpy(dtype=bool),
            season >= test_from,
            season >= validation,
        ],
        ["upcoming", "test", "validation"],
        default="train",
    )
    return pd.Series(split, index=pd.Index(games["id"], name="id"), name="split")
