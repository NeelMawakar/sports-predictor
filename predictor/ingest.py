"""Turns the raw datasets into one clean table of teams and one of games per league."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd

from predictor import players

TEAM_COLUMNS = ["id", "league_id", "name", "abbreviation"]


class IngestError(RuntimeError):
    """The raw data is missing or not what this module understands."""


# Franchises by the key their source uses, with their current abbreviation and name. The
# lowercase abbreviation is the team id.

NBA_TEAMS = {  # ESPN team ids, which follow a franchise when it moves
    1: ("ATL", "Atlanta Hawks"),
    2: ("BOS", "Boston Celtics"),
    3: ("NOP", "New Orleans Pelicans"),  # the Charlotte Hornets until 2002
    4: ("CHI", "Chicago Bulls"),
    5: ("CLE", "Cleveland Cavaliers"),
    6: ("DAL", "Dallas Mavericks"),
    7: ("DEN", "Denver Nuggets"),
    8: ("DET", "Detroit Pistons"),
    9: ("GSW", "Golden State Warriors"),
    10: ("HOU", "Houston Rockets"),
    11: ("IND", "Indiana Pacers"),
    12: ("LAC", "LA Clippers"),
    13: ("LAL", "Los Angeles Lakers"),
    14: ("MIA", "Miami Heat"),
    15: ("MIL", "Milwaukee Bucks"),
    16: ("MIN", "Minnesota Timberwolves"),
    17: ("BKN", "Brooklyn Nets"),
    18: ("NYK", "New York Knicks"),
    19: ("ORL", "Orlando Magic"),
    20: ("PHI", "Philadelphia 76ers"),
    21: ("PHX", "Phoenix Suns"),
    22: ("POR", "Portland Trail Blazers"),
    23: ("SAC", "Sacramento Kings"),
    24: ("SAS", "San Antonio Spurs"),
    25: ("OKC", "Oklahoma City Thunder"),
    26: ("UTA", "Utah Jazz"),
    27: ("WAS", "Washington Wizards"),
    28: ("TOR", "Toronto Raptors"),
    29: ("MEM", "Memphis Grizzlies"),
    30: ("CHA", "Charlotte Hornets"),  # the Bobcats, a new team in 2004
}
# To be decided (-2, -1), defunct teams that ESPN attached to second copies of real games (75,
# 83, 100), and all-star and Rising Stars sides from before ESPN marked those games as ALLSTAR.
NBA_NOT_FRANCHISES = {-2, -1, 75, 83, 100, 31, 32, 111353, 111386, 111387, 112151}
NBA_SEASON_TYPES = {2: "regular", 3: "postseason", 5: "postseason"}  # 5 is the play-in
NBA_BUBBLE = "ESPN Wide World of Sports Complex"  # the 2020 restart, not flagged as neutral

NFL_TEAMS = {
    "ARI": ("ARI", "Arizona Cardinals"),
    "ATL": ("ATL", "Atlanta Falcons"),
    "BAL": ("BAL", "Baltimore Ravens"),
    "BUF": ("BUF", "Buffalo Bills"),
    "CAR": ("CAR", "Carolina Panthers"),
    "CHI": ("CHI", "Chicago Bears"),
    "CIN": ("CIN", "Cincinnati Bengals"),
    "CLE": ("CLE", "Cleveland Browns"),
    "DAL": ("DAL", "Dallas Cowboys"),
    "DEN": ("DEN", "Denver Broncos"),
    "DET": ("DET", "Detroit Lions"),
    "GB": ("GB", "Green Bay Packers"),
    "HOU": ("HOU", "Houston Texans"),
    "IND": ("IND", "Indianapolis Colts"),
    "JAX": ("JAX", "Jacksonville Jaguars"),
    "KC": ("KC", "Kansas City Chiefs"),
    "LA": ("LAR", "Los Angeles Rams"),
    "LAC": ("LAC", "Los Angeles Chargers"),
    "LV": ("LV", "Las Vegas Raiders"),
    "MIA": ("MIA", "Miami Dolphins"),
    "MIN": ("MIN", "Minnesota Vikings"),
    "NE": ("NE", "New England Patriots"),
    "NO": ("NO", "New Orleans Saints"),
    "NYG": ("NYG", "New York Giants"),
    "NYJ": ("NYJ", "New York Jets"),
    "PHI": ("PHI", "Philadelphia Eagles"),
    "PIT": ("PIT", "Pittsburgh Steelers"),
    "SEA": ("SEA", "Seattle Seahawks"),
    "SF": ("SF", "San Francisco 49ers"),
    "TB": ("TB", "Tampa Bay Buccaneers"),
    "TEN": ("TEN", "Tennessee Titans"),
    "WAS": ("WAS", "Washington Commanders"),
}
NFL_TEAMS |= {"OAK": NFL_TEAMS["LV"], "SD": NFL_TEAMS["LAC"], "STL": NFL_TEAMS["LA"]}
NFL_GAME_TYPES = {
    "REG": "regular",
    "WC": "postseason",
    "DIV": "postseason",
    "CON": "postseason",
    "SB": "postseason",
}

MLB_TEAMS = {  # MLB team ids, which follow a franchise when it moves
    108: ("LAA", "Los Angeles Angels"),
    109: ("ARI", "Arizona Diamondbacks"),
    110: ("BAL", "Baltimore Orioles"),
    111: ("BOS", "Boston Red Sox"),
    112: ("CHC", "Chicago Cubs"),
    113: ("CIN", "Cincinnati Reds"),
    114: ("CLE", "Cleveland Guardians"),
    115: ("COL", "Colorado Rockies"),
    116: ("DET", "Detroit Tigers"),
    117: ("HOU", "Houston Astros"),
    118: ("KC", "Kansas City Royals"),
    119: ("LAD", "Los Angeles Dodgers"),
    120: ("WSH", "Washington Nationals"),  # the Montreal Expos until 2004
    121: ("NYM", "New York Mets"),
    133: ("ATH", "Athletics"),
    134: ("PIT", "Pittsburgh Pirates"),
    135: ("SD", "San Diego Padres"),
    136: ("SEA", "Seattle Mariners"),
    137: ("SF", "San Francisco Giants"),
    138: ("STL", "St. Louis Cardinals"),
    139: ("TB", "Tampa Bay Rays"),
    140: ("TEX", "Texas Rangers"),
    141: ("TOR", "Toronto Blue Jays"),
    142: ("MIN", "Minnesota Twins"),
    143: ("PHI", "Philadelphia Phillies"),
    144: ("ATL", "Atlanta Braves"),
    145: ("CWS", "Chicago White Sox"),
    146: ("MIA", "Miami Marlins"),
    147: ("NYY", "New York Yankees"),
    158: ("MIL", "Milwaukee Brewers"),
}
MLB_GAME_TYPES = {
    "R": "regular",
    "F": "postseason",  # wild card
    "D": "postseason",  # division series
    "L": "postseason",  # league championship series
    "W": "postseason",  # World Series
}
MLB_NOT_COMPETITIVE = {"S", "E", "A"}  # spring training, exhibition, all-star
MLB_HOME_VENUE_SHARE = 0.15

NHL_TEAMS = {
    "ANA": ("ANA", "Anaheim Ducks"),
    "BOS": ("BOS", "Boston Bruins"),
    "BUF": ("BUF", "Buffalo Sabres"),
    "CAR": ("CAR", "Carolina Hurricanes"),
    "CBJ": ("CBJ", "Columbus Blue Jackets"),
    "CGY": ("CGY", "Calgary Flames"),
    "CHI": ("CHI", "Chicago Blackhawks"),
    "COL": ("COL", "Colorado Avalanche"),
    "DAL": ("DAL", "Dallas Stars"),
    "DET": ("DET", "Detroit Red Wings"),
    "EDM": ("EDM", "Edmonton Oilers"),
    "FLA": ("FLA", "Florida Panthers"),
    "LAK": ("LAK", "Los Angeles Kings"),
    "MIN": ("MIN", "Minnesota Wild"),
    "MTL": ("MTL", "Montréal Canadiens"),
    "NJD": ("NJD", "New Jersey Devils"),
    "NSH": ("NSH", "Nashville Predators"),
    "NYI": ("NYI", "New York Islanders"),
    "NYR": ("NYR", "New York Rangers"),
    "OTT": ("OTT", "Ottawa Senators"),
    "PHI": ("PHI", "Philadelphia Flyers"),
    "PIT": ("PIT", "Pittsburgh Penguins"),
    "SEA": ("SEA", "Seattle Kraken"),
    "SJS": ("SJS", "San Jose Sharks"),
    "STL": ("STL", "St. Louis Blues"),
    "TBL": ("TBL", "Tampa Bay Lightning"),
    "TOR": ("TOR", "Toronto Maple Leafs"),
    "UTA": ("UTA", "Utah Mammoth"),
    "VAN": ("VAN", "Vancouver Canucks"),
    "VGK": ("VGK", "Vegas Golden Knights"),
    "WPG": ("WPG", "Winnipeg Jets"),
    "WSH": ("WSH", "Washington Capitals"),
}
# Utah is formally a new franchise, but it took over Arizona's players and hockey staff.
NHL_TEAMS |= {"ATL": NHL_TEAMS["WPG"], "PHX": NHL_TEAMS["UTA"], "ARI": NHL_TEAMS["UTA"]}
NHL_GAME_TYPES = {"R": "regular", "P": "postseason"}
NHL_STATE_IS_FINAL = {
    "OFF": True,
    "FINAL": True,
    "FUT": False,
    "PRE": False,
    "LIVE": False,
    "CRIT": False,
}
# Games abroad and at Lake Tahoe. Stadium games in the home team's own area are home games.
NHL_NEUTRAL_VENUES = {
    "Avicii Arena",
    "Edgewood Tahoe Resort",
    "Ericsson Globe",
    "Globe Arena",
    "Hartwall Areena",
    "Hartwall Arena",
    "Nokia Arena",
    "O2 Arena Berlin",
    "O2 Czech Republic",
    "Scandinavium",
}

EPL_TEAMS = {  # by name without "FC" or "AFC"
    name: (abbreviation, name)
    for abbreviation, name in (
        ("ARS", "Arsenal"),
        ("AVL", "Aston Villa"),
        ("BHA", "Brighton & Hove Albion"),
        ("BIR", "Birmingham City"),
        ("BLB", "Blackburn Rovers"),
        ("BOL", "Bolton Wanderers"),
        ("BOU", "Bournemouth"),
        ("BPL", "Blackpool"),
        ("BRE", "Brentford"),
        ("BUR", "Burnley"),
        ("CAR", "Cardiff City"),
        ("CHE", "Chelsea"),
        ("COV", "Coventry City"),
        ("CRY", "Crystal Palace"),
        ("EVE", "Everton"),
        ("FUL", "Fulham"),
        ("HUD", "Huddersfield Town"),
        ("HUL", "Hull City"),
        ("IPS", "Ipswich Town"),
        ("LEE", "Leeds United"),
        ("LEI", "Leicester City"),
        ("LIV", "Liverpool"),
        ("LUT", "Luton Town"),
        ("MCI", "Manchester City"),
        ("MID", "Middlesbrough"),
        ("MUN", "Manchester United"),
        ("NEW", "Newcastle United"),
        ("NFO", "Nottingham Forest"),
        ("NOR", "Norwich City"),
        ("QPR", "Queens Park Rangers"),
        ("REA", "Reading"),
        ("SHU", "Sheffield United"),
        ("SOU", "Southampton"),
        ("STK", "Stoke City"),
        ("SUN", "Sunderland"),
        ("SWA", "Swansea City"),
        ("TOT", "Tottenham Hotspur"),
        ("WAT", "Watford"),
        ("WBA", "West Bromwich Albion"),
        ("WHU", "West Ham United"),
        ("WIG", "Wigan Athletic"),
        ("WOL", "Wolverhampton Wanderers"),
    )
}


def load_games(
    raw_dir: Path, league_id: str, today: date | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a league's (teams, games) with the columns of those tables in schema.sql.

    Games dated before `today` (by default the current date) that have no result are left out:
    they were postponed or cancelled, or the source is behind.
    """
    if league_id not in _LOADERS:
        raise IngestError(f"Unknown league {league_id!r}")
    load, franchises = _LOADERS[league_id]
    folder = Path(raw_dir) / league_id
    teams, games = _finish(load(folder), league_id, franchises, today or date.today())
    if league_id == "nba":
        box = players.load_minutes(folder)
        if box is not None:
            games = games.join(players.absent_shares(games, box, league_id), on="id")
    return teams, games


# Each loader returns one row per game with the columns source_id, season, season_type, date,
# home and away (franchise keys), home_score, away_score, neutral_site and final. The scores of
# games that aren't final are ignored.


def _load_nba(folder: Path) -> pd.DataFrame:
    raw = _read_parquet(
        folder / "nba_schedule_master.parquet",
        ["game_id", "game_date", "time_valid", "season", "season_type", "type_abbreviation"]
        + ["status_type_name", "status_type_completed", "neutral_site", "venue_full_name"]
        + ["home_id", "away_id", "home_score", "away_score"],
    )
    raw = raw[
        (raw["type_abbreviation"] != "ALLSTAR")
        & ~raw["home_id"].isin(NBA_NOT_FRANCHISES)
        & ~raw["away_id"].isin(NBA_NOT_FRANCHISES)
        & ~raw["status_type_name"].isin(["STATUS_POSTPONED", "STATUS_CANCELED"])
    ]
    # Two games in 2000 are "final" at 0-0.
    final = raw["status_type_completed"].astype(bool)
    raw = raw[~final | (raw["home_score"] + raw["away_score"] > 0)]

    # Some rows without a start time are second copies of a game under another date or home
    # team; others are the only record of one. A copy repeats the away team and the score.
    key = ["season", "season_type", "away_id", "home_score", "away_score"]
    final = raw["status_type_completed"].astype(bool)
    has_time = raw["time_valid"].astype(bool)
    timed = pd.MultiIndex.from_frame(raw.loc[final & has_time, key])
    copies = final & ~has_time & pd.MultiIndex.from_frame(raw[key]).isin(timed)
    raw = raw[~copies]

    return pd.DataFrame(
        {
            "source_id": raw["game_id"],
            "season": raw["season"],
            "season_type": _translate(raw["season_type"], NBA_SEASON_TYPES, "NBA season type"),
            # Already the date in New York, unlike the UTC `date` column.
            "date": raw["game_date"].astype(str),
            "home": raw["home_id"],
            "away": raw["away_id"],
            "home_score": raw["home_score"],
            "away_score": raw["away_score"],
            "neutral_site": raw["neutral_site"] | (raw["venue_full_name"] == NBA_BUBBLE),
            "final": raw["status_type_completed"],
        }
    )


def _load_nfl(folder: Path) -> pd.DataFrame:
    raw = _read_parquet(
        folder / "games.parquet",
        ["game_id", "season", "game_type", "gameday", "location"]
        + ["home_team", "away_team", "home_score", "away_score"],
    )
    return pd.DataFrame(
        {
            "source_id": raw["game_id"],
            "season": raw["season"] + 1,  # the source uses the year a season starts in
            "season_type": _translate(raw["game_type"], NFL_GAME_TYPES, "NFL game type"),
            "date": raw["gameday"],
            "home": raw["home_team"],
            "away": raw["away_team"],
            "home_score": raw["home_score"],
            "away_score": raw["away_score"],
            "neutral_site": _translate(
                raw["location"], {"Home": False, "Neutral": True}, "NFL location"
            ),
            "final": raw["home_score"].notna() & raw["away_score"].notna(),
        }
    )


def _load_mlb(folder: Path) -> pd.DataFrame:
    columns = ["game_pk", "game_date", "season", "game_type", "detailed_state", "abstract_state"]
    columns += ["home_team_id", "away_team_id", "home_score", "away_score", "venue_id"]
    files = sorted(folder.glob("mlb_schedule_*.parquet"))
    if not files:
        raise IngestError(f"No MLB schedules in {folder}; run `predictor download` first")
    raw = pd.concat([_read_parquet(file, columns) for file in files], ignore_index=True)
    raw = raw[~raw["game_type"].isin(MLB_NOT_COMPETITIVE)]

    # A postponed game keeps its "Postponed" row and gets another for the new date. In 2000
    # such rows say "Final" but have no score.
    raw = raw[~raw["detailed_state"].str.startswith(("Postponed", "Cancelled"))]
    over = raw["abstract_state"] == "Final"
    scored = raw["home_score"].notna() & raw["away_score"].notna()
    raw = raw[~over | scored].assign(final=over)

    # A suspended game has a row for the day it began and one for the day it was completed,
    # both with the final score. Keep the later date, because the result wasn't known before
    # it, but the first venue: a few games were completed in the other team's ballpark.
    raw = raw.sort_values(["final", "game_date"], kind="stable")
    raw["venue_id"] = raw.groupby("game_pk")["venue_id"].transform("first")
    raw = raw.drop_duplicates("game_pk", keep="last")

    return pd.DataFrame(
        {
            "source_id": raw["game_pk"],
            "season": raw["season"],
            "season_type": _translate(raw["game_type"], MLB_GAME_TYPES, "MLB game type"),
            "date": raw["game_date"],
            "home": raw["home_team_id"],
            "away": raw["away_team_id"],
            "home_score": raw["home_score"],
            "away_score": raw["away_score"],
            "neutral_site": ~_at_home_venue(raw),
            "final": raw["final"],
        }
    )


def _at_home_venue(raw: pd.DataFrame) -> pd.Series:
    """Whether the home team regularly hosts at the game's venue in that season.

    MLB data doesn't mark neutral sites. Second homes, such as Montreal's in San Juan, hold far
    more of a team's regular-season home games than a series abroad does.
    """
    team = [raw["season"], raw["home_team_id"]]
    regular = raw["game_type"] == "R"
    here = regular.groupby([*team, raw["venue_id"]]).transform("sum")
    return here >= MLB_HOME_VENUE_SHARE * regular.groupby(team).transform("sum")


def _load_nhl(folder: Path) -> pd.DataFrame:
    columns = ["game_id", "season_full", "season", "game_type", "game_time", "game_state", "venue"]
    columns += ["home_team_abbr", "away_team_abbr", "home_score", "away_score"]
    # The combined file lacks 2014-15 and the newest season; yearly files supply them.
    yearly = sorted(folder.glob("nhl_schedule_[0-9]*.parquet"))
    paths = [folder / "nhl_schedule_master.parquet", *yearly]
    raw = pd.concat([_read_parquet(path, columns) for path in paths], ignore_index=True)
    # Rows labelled 2015 repeat the 2015-16 season with every result overwritten by one 5-4
    # game. PR is preseason.
    end_year = raw["season_full"].str[4:].astype(int)
    raw = raw[(raw["season"] == end_year) & (raw["game_type"] != "PR")]
    # On a repeated game the yearly file's data wins, except that a finished game is never
    # replaced by an unfinished copy (a stale yearly file must not undo a result).
    finished = raw["game_state"].map(NHL_STATE_IS_FINAL).fillna(False).astype(bool)
    raw = raw.assign(_finished=finished).sort_values("_finished", kind="stable")
    raw = raw.drop_duplicates("game_id", keep="last").drop(columns="_finished")
    raw = raw.sort_index()

    season_type = _translate(raw["game_type"], NHL_GAME_TYPES, "NHL game type")
    # The 2020 playoffs were played in two closed arenas.
    bubble = (raw["season"] == 2020) & (season_type == "postseason")
    start = pd.to_datetime(raw["game_time"], utc=True).dt.tz_convert("America/New_York")
    return pd.DataFrame(
        {
            "source_id": raw["game_id"],
            "season": raw["season"],
            "season_type": season_type,
            # In the playoffs `game_date` is the UTC date, a day late for evening games.
            "date": start.dt.strftime("%Y-%m-%d"),
            "home": raw["home_team_abbr"],
            "away": raw["away_team_abbr"],
            "home_score": raw["home_score"],
            "away_score": raw["away_score"],
            "neutral_site": raw["venue"].isin(NHL_NEUTRAL_VENUES) | bubble,
            "final": _translate(raw["game_state"], NHL_STATE_IS_FINAL, "NHL game state"),
        }
    )


def _load_epl(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.json"))
    if not files:
        raise IngestError(f"No Premier League seasons in {folder}; run `predictor download` first")
    rows = []
    for file in files:
        try:
            start_year = int(file.stem[:4])
            matches = json.loads(file.read_text(encoding="utf-8"))["matches"]
            rows += [_epl_match(match, start_year) for match in matches]
        except (KeyError, TypeError, ValueError) as error:
            raise IngestError(f"{file}: unexpected format ({error!r})") from error
    return pd.DataFrame(rows)


def _epl_match(match: dict, start_year: int) -> dict:
    home, away = (re.sub(r"^A?FC | A?FC$", "", match[side]) for side in ("team1", "team2"))
    for name in (home, away):
        if name not in EPL_TEAMS:
            raise IngestError(f"Unknown epl team: {name!r}")
    # Goalless draws in recent seasons are a bare [0, 0] instead of {"ft": [0, 0]}.
    score = match.get("score")
    full_time = score.get("ft") if isinstance(score, dict) else score
    home_score, away_score = full_time or (None, None)
    pair = f"{EPL_TEAMS[home][0]}-{EPL_TEAMS[away][0]}".lower()
    return {
        # The source has no ids. A pair meets once per season at each ground, so this stays the
        # same when a match is moved.
        "source_id": f"{start_year + 1}-{pair}",
        "season": start_year + 1,
        "season_type": "regular",
        "date": _epl_date(match["date"], start_year),
        "home": home,
        "away": away,
        "home_score": home_score,
        "away_score": away_score,
        "neutral_site": False,
        "final": bool(full_time),
    }


def _epl_date(text: str, start_year: int) -> str:
    """Check a match date, and correct the July 2020 matches, which are dated July 2019."""
    day = date.fromisoformat(text)
    if (day.year, day.month) == (2019, 7) and start_year == 2019:
        day = day.replace(year=2020)
    if not date(start_year, 8, 1) <= day < date(start_year + 1, 8, 1):
        raise ValueError(f"{text} is outside the season")
    return day.isoformat()


_LOADERS: dict[str, tuple[Callable[[Path], pd.DataFrame], dict]] = {
    "nba": (_load_nba, NBA_TEAMS),
    "nfl": (_load_nfl, NFL_TEAMS),
    "mlb": (_load_mlb, MLB_TEAMS),
    "nhl": (_load_nhl, NHL_TEAMS),
    "epl": (_load_epl, EPL_TEAMS),
}


def _read_parquet(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise IngestError(f"{path} is missing; run `predictor download` first")
    frame = pd.read_parquet(path)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise IngestError(f"{path}: missing columns {missing}")
    return frame[columns]


def _translate(values: pd.Series, meanings: dict, what: str) -> pd.Series:
    """Map source codes, refusing any that aren't known."""
    unknown = set(values.unique()) - set(meanings)
    if unknown:
        raise IngestError(f"Unknown {what}: {sorted(unknown, key=str)}")
    return values.map(meanings)


def _finish(
    rows: pd.DataFrame, league_id: str, franchises: dict, today: date
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve teams, drop stale unplayed games and check the result."""
    ids = {key: f"{league_id}-{abbr.lower()}" for key, (abbr, _) in franchises.items()}
    final = rows["final"].astype(bool)
    games = pd.DataFrame(
        {
            "id": f"{league_id}-" + rows["source_id"].astype(str),
            "league_id": league_id,
            "season": rows["season"].astype("int64"),
            "season_type": rows["season_type"],
            "date": rows["date"],
            "home_team_id": _translate(rows["home"], ids, f"{league_id} team"),
            "away_team_id": _translate(rows["away"], ids, f"{league_id} team"),
            "home_score": rows["home_score"].astype("Int64").where(final),
            "away_score": rows["away_score"].astype("Int64").where(final),
            "neutral_site": rows["neutral_site"].astype(bool),
            "status": final.map({True: "final", False: "scheduled"}),
        }
    )
    games = games[final | (games["date"] >= today.isoformat())]
    games = games.sort_values(["date", "id"], ignore_index=True)
    _check(games, league_id)

    playing = set(games["home_team_id"]) | set(games["away_team_id"])
    teams = pd.DataFrame(
        [
            (f"{league_id}-{abbr.lower()}", league_id, name, abbr)
            for abbr, name in sorted(set(franchises.values()))
        ],
        columns=TEAM_COLUMNS,
    )
    return teams[teams["id"].isin(playing)].reset_index(drop=True), games


def _check(games: pd.DataFrame, league_id: str) -> None:
    """Refuse data that breaks what the rest of the pipeline relies on."""
    unscored = games["home_score"].isna() | games["away_score"].isna()
    problems = {
        "duplicate ids": games["id"].duplicated(),
        "teams playing themselves": games["home_team_id"] == games["away_team_id"],
        "invalid dates": ~games["date"].astype(str).str.fullmatch(r"\d{4}-\d\d-\d\d"),
        "final games without a score": (games["status"] == "final") & unscored,
    }
    if league_id != "mlb":  # only baseball has doubleheaders
        problems["repeated games"] = games.duplicated(["date", "home_team_id", "away_team_id"])
    for problem, rows in problems.items():
        if rows.any():
            raise IngestError(f"{league_id}: {problem}: {games.loc[rows, 'id'].head().tolist()}")
