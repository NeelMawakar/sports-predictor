"""Downloads the raw open datasets."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import requests

SPORTSDATAVERSE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
OPENFOOTBALL = "https://raw.githubusercontent.com/openfootball/football.json/master"

FIRST_MLB_SEASON = 1997
FIRST_EPL_SEASON = 2010  # start year
FIRST_NBA_PLAYER_SEASON = 2002  # seasons are named by the year they end
# NHL seasons are named by the year they end. The combined file has every season but 2014-15
# and stops after 2025-26, so yearly files fill in those gaps.
NHL_SEASON_MISSING_FROM_MASTER = 2015
NHL_LAST_MASTER_SEASON = 2026

TIMEOUT = (10, 60)  # seconds to connect, and between bytes
ATTEMPTS = 4
CHUNK_BYTES = 1 << 20


class SourceError(RuntimeError):
    """A dataset could not be downloaded."""


@dataclass(frozen=True)
class SourceFile:
    path: str  # relative to the raw data directory
    url: str
    may_be_missing: bool = False  # the newest season may not be published yet


def source_files(league_id: str, today: date) -> list[SourceFile]:
    """List the files a league is built from."""
    if league_id == "nba":
        name = "nba_schedule_master.parquet"
        newest = today.year + 1 if today.month >= 7 else today.year
        return [
            SourceFile(f"nba/{name}", f"{SPORTSDATAVERSE}/espn_nba_schedules/{name}"),
            *(
                SourceFile(
                    f"nba/player_box_{year}.parquet",
                    f"{SPORTSDATAVERSE}/espn_nba_player_boxscores/player_box_{year}.parquet",
                    may_be_missing=year == newest,
                )
                for year in range(FIRST_NBA_PLAYER_SEASON, newest + 1)
            ),
        ]
    if league_id == "nhl":
        name = "nhl_schedule_master.parquet"
        newest = today.year + 1 if today.month >= 7 else today.year
        years = [NHL_SEASON_MISSING_FROM_MASTER, *range(NHL_LAST_MASTER_SEASON + 1, newest + 1)]
        return [SourceFile(f"nhl/{name}", f"{SPORTSDATAVERSE}/nhl_schedules/{name}")] + [
            SourceFile(
                f"nhl/nhl_schedule_{year}.parquet",
                f"{SPORTSDATAVERSE}/nhl_schedules/nhl_schedule_{year}.parquet",
                may_be_missing=year == newest,
            )
            for year in years
        ]
    if league_id == "nfl":
        return [SourceFile("nfl/games.parquet", f"{NFLVERSE}/schedules/games.parquet")]
    if league_id == "mlb":
        return [
            SourceFile(
                f"mlb/mlb_schedule_{year}.parquet",
                f"{SPORTSDATAVERSE}/mlb_schedules/mlb_schedule_{year}.parquet",
                may_be_missing=year == today.year,
            )
            for year in range(FIRST_MLB_SEASON, today.year + 1)
        ]
    if league_id == "epl":
        newest = today.year if today.month >= 7 else today.year - 1
        files = []
        for year in range(FIRST_EPL_SEASON, newest + 1):
            season = f"{year}-{(year + 1) % 100:02d}"
            url = f"{OPENFOOTBALL}/{season}/en.1.json"
            files.append(SourceFile(f"epl/{season}.json", url, may_be_missing=year == newest))
        return files
    raise SourceError(f"No data source for league {league_id!r}")


def download(
    raw_dir: Path, leagues: list[str], refresh: bool = False, today: date | None = None
) -> None:
    """Download the leagues' files, skipping those already present unless `refresh`."""
    files = [file for league in leagues for file in source_files(league, today or date.today())]
    with requests.Session() as session:
        for file in files:
            target = Path(raw_dir) / file.path
            if refresh or not target.exists():
                _fetch(session, file, target)


def _fetch(session: requests.Session, file: SourceFile, target: Path) -> None:
    """Download one file, retrying network errors and 5xx responses."""
    problem = ""
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(2 ** (attempt - 1))
        try:
            with session.get(file.url, stream=True, timeout=TIMEOUT) as response:
                if response.status_code == 404 and file.may_be_missing:
                    return
                if response.status_code >= 500:
                    problem = f"HTTP {response.status_code}"
                    continue
                if response.status_code != 200:
                    raise SourceError(f"{file.url}: HTTP {response.status_code}")
                _save(response, target)
                return
        except requests.RequestException as error:
            problem = str(error)
    raise SourceError(f"{file.url}: {problem} (after {ATTEMPTS} attempts)")


def _save(response: requests.Response, target: Path) -> None:
    """Write the body next to the target, then move it into place once complete."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        with partial.open("wb") as file:
            for chunk in response.iter_content(CHUNK_BYTES):
                file.write(chunk)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
