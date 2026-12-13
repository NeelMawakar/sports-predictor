"""Who was missing from a team's last game, built only from games on earlier dates.

The NBA player box scores (ESPN, via SportsDataverse) list who played in each finished game.
Before a game the lineup is not known, but the last game is. A rotation player who sat out the
team's previous game is more likely to be out again (injury, rest or a trade), so the feature is
the share of the team's recent minutes that belong to players absent from that previous game.
"""

from __future__ import annotations

from collections import defaultdict, deque
from itertools import groupby
from pathlib import Path

import pandas as pd

RECENT_GAMES = 10
COLUMNS = ["home_absent_share", "away_absent_share"]


def load_minutes(folder: Path) -> pd.DataFrame | None:
    """Minutes per player and finished game from the `player_box_*.parquet` files, if any."""
    files = sorted(Path(folder).glob("player_box_*.parquet"))
    if not files:
        return None
    frames = [
        pd.read_parquet(file, columns=["game_id", "athlete_id", "home_away", "minutes"])
        for file in files
    ]
    box = pd.concat(frames, ignore_index=True)
    box["minutes"] = box["minutes"].fillna(0.0).astype(float)
    box["game_id"] = box["game_id"].astype(str)
    return box.drop_duplicates(["game_id", "athlete_id"])


def absent_shares(games: pd.DataFrame, box: pd.DataFrame, league_id: str) -> pd.DataFrame:
    """Per game, the home and away share of recent minutes held by players who missed the last game.

    A team's recent minutes are its players' averages over its last `RECENT_GAMES` games of the
    same season that have player data; a player counts as absent from the last such game if they
    had no minutes in it. Only games on earlier dates are used, so a game's value cannot depend
    on its own result or lineup, and scheduled games get a value from the games before them.
    A team with no earlier game this season, or none with player data, gets 0, and so does a
    scheduled game whose team has an earlier scheduled game (only the next game has a known
    last game).
    """
    ordered = games.sort_values(["date", "id"])
    source = ordered["id"].str.removeprefix(f"{league_id}-")
    sides = pd.DataFrame(
        {
            "game_id": source,
            "home": ordered["home_team_id"],
            "away": ordered["away_team_id"],
        }
    )
    played = box.loc[box["minutes"] > 0].merge(sides, on="game_id", how="inner")
    played["team"] = played["home"].where(played["home_away"] == "home", played["away"])
    # game id -> team -> {player: minutes}
    lineups: dict[str, dict[str, dict[object, float]]] = defaultdict(lambda: defaultdict(dict))
    for game_id, team, athlete, minutes in zip(
        played["game_id"], played["team"], played["athlete_id"], played["minutes"], strict=True
    ):
        lineups[game_id][team][athlete] = minutes

    history: dict[str, deque[dict[object, float]]] = defaultdict(lambda: deque(maxlen=RECENT_GAMES))
    seasons: dict[str, int] = {}
    # Teams whose latest game so far is a scheduled one: the next game's last game is unknown.
    unplayed: set[str] = set()
    scheduled = (
        (ordered["status"] == "scheduled").tolist()
        if "status" in ordered
        else [False] * len(ordered)
    )
    ids = ordered["id"].tolist()
    rows: dict[str, tuple[float, float]] = {}
    keys = list(
        zip(
            source,
            ordered["home_team_id"],
            ordered["away_team_id"],
            ordered["season"],
            strict=True,
        )
    )
    dates = ordered["date"].tolist()
    for _, group in groupby(range(len(ordered)), key=dates.__getitem__):
        indexes = list(group)
        # All of a date's rows are read before any of its games are added.
        for i in indexes:
            _, home, away, season = keys[i]
            # Training only ever sees a team's actual previous game, so a game after an unplayed
            # one gets the neutral 0 rather than a lineup from several games back.
            rows[ids[i]] = (
                0.0 if home in unplayed else _share(history[home], seasons.get(home), season),
                0.0 if away in unplayed else _share(history[away], seasons.get(away), season),
            )
        for i in indexes:
            game_id, home, away, season = keys[i]
            for team in (home, away):
                if scheduled[i]:
                    unplayed.add(team)
                    continue
                unplayed.discard(team)
                lineup = lineups.get(game_id, {}).get(team)
                if lineup:
                    if seasons.get(team) != season:
                        history[team].clear()
                    seasons[team] = season
                    history[team].append(lineup)
    return pd.DataFrame(rows, index=COLUMNS).T.loc[games["id"]].rename_axis("id").astype(float)


def _share(recent: deque[dict[object, float]], last_season: int | None, season: int) -> float:
    if not recent or last_season != season:
        return 0.0
    total: dict[object, float] = defaultdict(float)
    for lineup in recent:
        for athlete, minutes in lineup.items():
            total[athlete] += minutes
    everything = sum(total.values())
    last = recent[-1]
    return sum(m for athlete, m in total.items() if athlete not in last) / everything
