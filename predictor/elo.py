"""Elo ratings, their outcome probabilities and the choice of their parameters."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import groupby

import numpy as np
import pandas as pd

from predictor.evaluate import NO_OUTCOME, log_loss, outcome_classes

MEAN_RATING = 1500.0
TUNING_SEASONS = 5
GRID: dict[str, tuple[float, ...]] = {
    "k": (2, 4, 6, 10, 15, 20, 30),
    "home_advantage": (0, 15, 30, 45, 60, 80, 100),
    "margin_weight": (0, 0.3, 0.6, 1),
    "season_regression": (0.1, 0.25, 0.4, 0.55),
}


@dataclass(frozen=True)
class EloParams:
    k: float = 10.0
    home_advantage: float = 45.0  # rating points, not applied at neutral sites
    margin_weight: float = 0.3  # 0 ignores the margin of victory
    season_regression: float = 0.25  # share of the distance to the mean lost between seasons


DEFAULT_PARAMS = EloParams()


@dataclass(frozen=True)
class EloResult:
    """`pregame` is indexed by game id, in the order of the games given, with home_elo, away_elo and
    diff (home minus away, including home advantage). `history` has the ratings table's columns.
    """

    pregame: pd.DataFrame
    history: pd.DataFrame
    has_draws: bool


def expected_score(diff: float | np.ndarray) -> float | np.ndarray:
    """The expected score, from 0 to 1, of a side that is `diff` points stronger."""
    return 1 / (1 + 10 ** (-diff / 400))


def rating_change(diff: float, margin: float, params: EloParams) -> float:
    """What the home team gains, and the away team loses, for winning by `margin`."""
    if margin == 0:
        return params.k * (0.5 - expected_score(diff))
    won = margin > 0
    # Favourites win by more, so without the second factor their ratings would inflate.
    winner_diff = diff if won else -diff
    multiplier = (1 + params.margin_weight * math.log(abs(margin))) * (
        2.2 / (2.2 + 0.001 * winner_diff)
    )
    return params.k * multiplier * (won - expected_score(diff))


def run_elo(games: pd.DataFrame, has_draws: bool, params: EloParams = DEFAULT_PARAMS) -> EloResult:
    """Rate every game from the results of earlier dates.

    Games on one date are rated together, so both games of a doubleheader start from the same
    ratings, and both rows in `history` hold the rating after the whole date.
    """
    ordered = games.sort_values(["date", "id"])
    ids, dates = ordered["id"].tolist(), ordered["date"].tolist()
    home, away = ordered["home_team_id"].tolist(), ordered["away_team_id"].tolist()
    seasons = ordered["season"].tolist()
    advantage = np.where(ordered["neutral_site"].astype(bool), 0.0, params.home_advantage).tolist()
    final = (ordered["status"] == "final").tolist()
    margins = (
        (ordered["home_score"] - ordered["away_score"]).to_numpy(float, na_value=np.nan).tolist()
    )

    ratings: dict[str, float] = {}
    last_season: dict[str, int] = {}

    def enter(team: str, season: int) -> float:
        """The team's rating, pulled towards the mean if this is its first game of the season."""
        rating = ratings.get(team, MEAN_RATING)
        if season > last_season.get(team, season):
            rating = MEAN_RATING + (1 - params.season_regression) * (rating - MEAN_RATING)
        ratings[team] = rating
        last_season[team] = season
        return rating

    pregame: list[tuple[float, float, float]] = []
    history: list[tuple[str, str, str, float]] = []
    for date, group in groupby(range(len(ids)), key=dates.__getitem__):
        day = list(group)
        changes: list[tuple[str, float]] = []
        for i in day:
            home_elo, away_elo = enter(home[i], seasons[i]), enter(away[i], seasons[i])
            diff = home_elo - away_elo + advantage[i]
            pregame.append((home_elo, away_elo, diff))
            if final[i]:
                change = rating_change(diff, margins[i], params)
                changes += [(home[i], change), (away[i], -change)]
        for team, change in changes:
            ratings[team] += change
        for i in day:
            if final[i]:
                history += [(team, ids[i], date, ratings[team]) for team in (home[i], away[i])]

    return EloResult(
        pregame=pd.DataFrame(
            pregame, columns=["home_elo", "away_elo", "diff"], index=pd.Index(ids, name="id")
        ).loc[games["id"]],
        history=pd.DataFrame(history, columns=["team_id", "game_id", "date", "elo"]),
        has_draws=has_draws,
    )


def elo_probabilities(result: EloResult, outcomes: np.ndarray, training: np.ndarray) -> np.ndarray:
    """Outcome probabilities of every game, with one column per class.

    Elo's expected score is the home-win probability in leagues without draws. With draws it isn't,
    so a multinomial logistic regression on the rating difference is fitted to the `training` games.
    """
    diff = result.pregame["diff"].to_numpy()
    if not result.has_draws:
        p_home = expected_score(diff)
        return np.column_stack([p_home, 1 - p_home])
    fit = training & (outcomes != NO_OUTCOME)
    if not fit.any():
        raise ValueError("no training games to fit the draw probabilities to")
    return _apply_logistic(_fit_logistic(diff[fit], outcomes[fit]), diff)


def _apply_logistic(weights: np.ndarray, diff: np.ndarray) -> np.ndarray:
    logits = np.column_stack([np.ones(len(diff)), diff / 400]) @ weights
    logits = np.column_stack([np.zeros(len(diff)), logits])
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def _fit_logistic(diff: np.ndarray, outcomes: np.ndarray, ridge: float = 1e-5) -> np.ndarray:
    """Weights (intercept and slope) of the draw and away classes relative to home."""
    inputs = np.column_stack([np.ones(len(diff)), diff / 400])
    actual = np.eye(3)[outcomes][:, 1:]
    # Newton steps with a fixed upper bound on the Hessian (Boehning 1992) always converge.
    inverse_inputs = np.linalg.inv(inputs.T @ inputs / len(diff) + ridge * np.eye(2))
    inverse_classes = np.linalg.inv(0.5 * (np.eye(2) - 1 / 3))
    weights = np.zeros((2, 2))
    for _ in range(500):
        error = _apply_logistic(weights, diff)[:, 1:] - actual
        gradient = inputs.T @ error / len(diff) + ridge * weights
        step = inverse_inputs @ gradient @ inverse_classes
        weights -= step
        if np.abs(step).max() < 1e-7:
            break
    return weights


def tune_elo(games: pd.DataFrame, has_draws: bool, splits: pd.Series) -> EloParams:
    """Choose parameters by log loss, using games up to the end of validation only.

    Improves one parameter at a time over GRID. The log loss covers the last few seasons, because
    early ratings have not settled and home advantage changes over the decades.
    """
    split = splits.loc[games["id"]].to_numpy()
    known = games[np.isin(split, ["train", "validation"])]
    training = split[np.isin(split, ["train", "validation"])] == "train"
    outcomes = outcome_classes(known, has_draws)
    recent = sorted(known["season"].unique())[-TUNING_SEASONS:]
    scored = known["season"].isin(recent).to_numpy() & (outcomes != NO_OUTCOME)
    losses: dict[EloParams, float] = {}

    def loss(params: EloParams) -> float:
        if params not in losses:
            probs = elo_probabilities(run_elo(known, has_draws, params), outcomes, training)
            losses[params] = log_loss(probs[scored], outcomes[scored])
        return losses[params]

    best = DEFAULT_PARAMS
    for _ in range(3):
        before = best
        for name, values in GRID.items():
            best = min([best, *(replace(best, **{name: value}) for value in values)], key=loss)
        if best == before:
            break
    return best
