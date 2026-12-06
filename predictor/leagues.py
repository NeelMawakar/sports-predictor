"""The leagues the project covers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class League:
    id: str
    name: str
    sport: str
    has_draws: bool = False


LEAGUES: dict[str, League] = {
    league.id: league
    for league in (
        League("nba", "NBA", "Basketball"),
        League("nfl", "NFL", "American football"),
        League("mlb", "MLB", "Baseball"),
        League("nhl", "NHL", "Ice hockey"),
        League("epl", "Premier League", "Soccer", has_draws=True),
    )
}
