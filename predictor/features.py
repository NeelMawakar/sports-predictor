"""Model inputs, built only from games on earlier dates."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import groupby, islice

import numpy as np
import pandas as pd

from predictor import players
from predictor.elo import DEFAULT_PARAMS, EloParams, run_elo

MAX_REST_DAYS = 14  # long enough to show an NFL bye week
HEAD_TO_HEAD_GAMES = 10
# Averages include this many imaginary even games, so short histories stay close to neutral.
PRIOR_GAMES = 3


@dataclass
class _Team:
    """What is known about a team before a date. Results are 0.5 for a win and -0.5 for a loss."""

    season: int | None = None
    games: int = 0
    results: float = 0.0
    margins: float = 0.0
    last_day: int | None = None
    # Newest first.
    recent_results: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    recent_margins: deque[float] = field(default_factory=lambda: deque(maxlen=10))

    def enter_season(self, season: int) -> None:
        if season != self.season:
            self.season, self.games, self.results, self.margins = season, 0, 0.0, 0.0

    def form(self) -> tuple[float, ...]:
        """Win rate and margin over the last 5 games, the last 10 and the season so far."""
        return (
            _mean(islice(self.recent_results, 5), min(len(self.recent_results), 5)),
            _mean(islice(self.recent_margins, 5), min(len(self.recent_margins), 5)),
            _mean(self.recent_results, len(self.recent_results)),
            _mean(self.recent_margins, len(self.recent_margins)),
            self.results / (self.games + PRIOR_GAMES),
            self.margins / (self.games + PRIOR_GAMES),
        )

    def rest(self, day: int) -> int:
        if self.last_day is None:
            return MAX_REST_DAYS
        return min(day - self.last_day, MAX_REST_DAYS)

    def add(self, result: float, margin: float) -> None:
        self.games += 1
        self.results += result
        self.margins += margin
        self.recent_results.appendleft(result)
        self.recent_margins.appendleft(margin)


def _mean(values: Iterable[float], count: int) -> float:
    return sum(values) / (count + PRIOR_GAMES)


FORM_COLUMNS = [
    "win_rate_5_diff",
    "margin_5_diff",
    "win_rate_10_diff",
    "margin_10_diff",
    "season_win_rate_diff",
    "season_margin_diff",
]
COLUMNS = [
    *FORM_COLUMNS,
    "home_rest_days",
    "away_rest_days",
    "home_back_to_back",
    "away_back_to_back",
    "home_games_played",
    "away_games_played",
    "head_to_head",
    "draw_rate_10",
]


def build_features(
    games: pd.DataFrame, has_draws: bool, elo_params: EloParams = DEFAULT_PARAMS
) -> pd.DataFrame:
    """One row of floats per game, scheduled ones included, indexed by game id in the given order.

    Differences are home minus away. `draw_rate_10` is only there in leagues with draws, and the
    absent-share columns only when the games carry them (see `predictor.players`).
    """
    ordered = games.sort_values(["date", "id"])
    home_ids, away_ids = ordered["home_team_id"].tolist(), ordered["away_team_id"].tolist()
    seasons = ordered["season"].tolist()
    final = (ordered["status"] == "final").tolist()
    margins = (
        (ordered["home_score"] - ordered["away_score"]).to_numpy(float, na_value=np.nan).tolist()
    )
    days = np.array(ordered["date"].tolist(), dtype="datetime64[D]").astype(int).tolist()

    teams: defaultdict[str, _Team] = defaultdict(_Team)
    # Results of past meetings, for the team whose id sorts first.
    meetings: defaultdict[tuple[str, str], deque[float]] = defaultdict(
        lambda: deque(maxlen=HEAD_TO_HEAD_GAMES)
    )
    rows: list[tuple[float, ...]] = []
    for day, group in groupby(range(len(ordered)), key=days.__getitem__):
        indexes = list(group)
        # All of a date's rows are read before any of its results are added.
        for i in indexes:
            home, away = teams[home_ids[i]], teams[away_ids[i]]
            home.enter_season(seasons[i])
            away.enter_season(seasons[i])
            first, second = sorted((home_ids[i], away_ids[i]))
            met = meetings[first, second]
            head_to_head = _mean(met, len(met))
            draws = home.recent_results.count(0.0) + away.recent_results.count(0.0)
            played = len(home.recent_results) + len(away.recent_results)
            home_rest, away_rest = home.rest(day), away.rest(day)
            rows.append(
                (
                    *(h - a for h, a in zip(home.form(), away.form(), strict=True)),
                    home_rest,
                    away_rest,
                    home_rest == 1,
                    away_rest == 1,
                    home.games,
                    away.games,
                    head_to_head if first == home_ids[i] else -head_to_head,
                    draws / (played + PRIOR_GAMES),
                )
            )
        for i in indexes:
            home, away = teams[home_ids[i]], teams[away_ids[i]]
            # Fixture dates are known in advance, so scheduled games count towards rest.
            home.last_day = away.last_day = day
            if final[i]:
                margin = margins[i]
                result = 0.5 * ((margin > 0) - (margin < 0))
                home.add(result, margin)
                away.add(-result, -margin)
                first, second = sorted((home_ids[i], away_ids[i]))
                meetings[first, second].append(result if first == home_ids[i] else -result)

    features = pd.DataFrame(rows, columns=COLUMNS, index=pd.Index(ordered["id"], name="id"))
    features = features.loc[games["id"]].astype(float)
    features.insert(0, "elo_diff", run_elo(games, has_draws, elo_params).pregame["diff"])
    features["neutral_site"] = games["neutral_site"].to_numpy(dtype=float)
    features["postseason"] = (games["season_type"] == "postseason").to_numpy(dtype=float)
    # Only the NBA has them, and only when its player files were downloaded.
    for column in players.COLUMNS:
        if column in games:
            features[column] = games[column].to_numpy(dtype=float)
    return features if has_draws else features.drop(columns="draw_rate_10")
