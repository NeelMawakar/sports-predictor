import json
from datetime import date

import pandas as pd
import pytest

from predictor.ingest import IngestError, load_games

TODAY = date(2026, 12, 6)
GAME_COLUMNS = [
    "id",
    "league_id",
    "season",
    "season_type",
    "date",
    "home_team_id",
    "away_team_id",
    "home_score",
    "away_score",
    "neutral_site",
    "status",
]


def load(tmp_path, league, rows, name):
    path = tmp_path / league / name
    path.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(path)
    return load_games(tmp_path, league, TODAY)


def nba(game_id, **changes):
    return {
        "game_id": game_id,
        "game_date": date(2026, 11, 1),
        "time_valid": True,
        "season": 2027,
        "season_type": 2,
        "type_abbreviation": "STD",
        "status_type_name": "STATUS_FINAL",
        "status_type_completed": True,
        "neutral_site": False,
        "venue_full_name": "TD Garden",
        "home_id": 2,
        "away_id": 4,
        "home_score": 110,
        "away_score": 100,
    } | changes


def load_nba(tmp_path, *rows):
    return load(tmp_path, "nba", rows, "nba_schedule_master.parquet")


def nba_scheduled(game_id, day, **changes):
    state = {"status_type_name": "STATUS_SCHEDULED", "status_type_completed": False}
    return nba(game_id, game_date=day, home_score=0, away_score=0, **state, **changes)


def test_output_has_the_schema_columns_types_and_order(tmp_path):
    teams, games = load_nba(
        tmp_path, nba_scheduled(1, date(2026, 12, 6)), nba(3), nba(2, home_id=5, away_id=6)
    )
    assert list(teams) == ["id", "league_id", "name", "abbreviation"]
    assert list(games) == GAME_COLUMNS
    assert games["id"].tolist() == ["nba-2", "nba-3", "nba-1"]
    assert games["date"].tolist() == ["2026-11-01", "2026-11-01", "2026-12-06"]
    assert games["home_score"].dtype == "Int64"
    assert games["neutral_site"].dtype == bool
    assert teams["id"].tolist() == ["nba-bos", "nba-chi", "nba-cle", "nba-dal"]


def test_nba_unplayed_games(tmp_path):
    _, games = load_nba(
        tmp_path,
        nba_scheduled(1, date(2026, 12, 5)),
        nba_scheduled(2, date(2026, 12, 6)),
        nba_scheduled(3, date(2026, 12, 11), home_id=-1, away_id=-2),
        nba_scheduled(4, date(2026, 12, 9)) | {"status_type_name": "STATUS_POSTPONED"},
        nba(5, home_score=0, away_score=0),
    )
    assert games["id"].tolist() == ["nba-2"]
    assert games["status"].tolist() == ["scheduled"]
    assert games[["home_score", "away_score"]].isna().all(axis=None)


def test_nba_excludes_all_star_games(tmp_path):
    _, games = load_nba(
        tmp_path,
        nba(1, home_id=31, away_id=32),
        nba(2, home_id=999001, away_id=999002, type_abbreviation="ALLSTAR"),
        nba(3),
    )
    assert games["id"].tolist() == ["nba-3"]


def test_nba_season_types_and_neutral_sites(tmp_path):
    _, games = load_nba(
        tmp_path,
        nba(1, season_type=2, neutral_site=True),
        nba(2, season_type=3, game_date=date(2026, 11, 2)),
        nba(
            3,
            season_type=5,
            game_date=date(2026, 11, 3),
            venue_full_name="ESPN Wide World of Sports Complex",
        ),
    )
    assert games["season_type"].tolist() == ["regular", "postseason", "postseason"]
    assert games["neutral_site"].tolist() == [True, False, True]
    assert games["season"].tolist() == [2027] * 3


def test_nba_drops_untimed_copies_but_keeps_untimed_originals(tmp_path):
    _, games = load_nba(
        tmp_path,
        nba(1, game_date=date(1999, 5, 12), season=1999),
        nba(2, game_date=date(1999, 6, 12), season=1999, time_valid=False),
        nba(3, game_date=date(1999, 6, 14), season=1999, time_valid=False, home_score=90),
        nba(4, game_date=date(1999, 5, 12), season=1999, time_valid=False, home_id=83),
    )
    assert games["id"].tolist() == ["nba-1", "nba-3"]


def test_unknown_teams_and_codes_are_errors(tmp_path):
    with pytest.raises(IngestError, match="Unknown nba team.*77"):
        load_nba(tmp_path, nba(1, home_id=77))
    with pytest.raises(IngestError, match="Unknown NBA season type.*9"):
        load_nba(tmp_path, nba(1, season_type=9))


def test_inconsistent_games_are_errors(tmp_path):
    with pytest.raises(IngestError, match="duplicate ids"):
        load_nba(tmp_path, nba(1), nba(1, game_date=date(2026, 11, 2)))
    with pytest.raises(IngestError, match="repeated games"):
        load_nba(tmp_path, nba(1), nba(2))
    with pytest.raises(IngestError, match="playing themselves"):
        load_nba(tmp_path, nba(1, away_id=2))


def test_missing_files_and_columns_are_errors(tmp_path):
    for league in ("nba", "nfl", "mlb", "nhl", "epl"):
        with pytest.raises(IngestError, match="predictor download"):
            load_games(tmp_path, league)
    row = nba(1)
    del row["home_score"]
    with pytest.raises(IngestError, match="missing columns.*home_score"):
        load_nba(tmp_path, row)
    with pytest.raises(IngestError, match="Unknown league"):
        load_games(tmp_path, "xfl")


def nfl(game_id, home, away, **changes):
    return {
        "game_id": game_id,
        "season": 2015,
        "game_type": "REG",
        "gameday": "2015-10-04",
        "location": "Home",
        "home_team": home,
        "away_team": away,
        "home_score": 20.0,
        "away_score": 17.0,
    } | changes


def test_nfl(tmp_path):
    unplayed = {"home_score": None, "away_score": None, "season": 2026}
    teams, games = load(
        tmp_path,
        "nfl",
        [
            nfl("a", "OAK", "SD", home_score=20.0, away_score=20.0),
            nfl("b", "STL", "GB", location="Neutral"),
            nfl("c", "LA", "LV", season=2025, gameday="2026-02-08", game_type="SB"),
            nfl("d", "LAC", "LV", gameday="2026-12-05", **unplayed),
            nfl("e", "LAC", "LV", gameday="2026-12-06", **unplayed),
        ],
        "games.parquet",
    )
    assert games["id"].tolist() == ["nfl-a", "nfl-b", "nfl-c", "nfl-e"]
    assert games["season"].tolist() == [2016, 2016, 2026, 2027]
    assert games["season_type"].tolist() == ["regular", "regular", "postseason", "regular"]
    assert games["neutral_site"].tolist() == [False, True, False, False]
    assert games["home_team_id"].tolist() == ["nfl-lv", "nfl-lar", "nfl-lar", "nfl-lac"]
    assert games.loc[0, "home_score"] == games.loc[0, "away_score"] == 20
    assert teams["name"].tolist() == [
        "Green Bay Packers",
        "Los Angeles Chargers",
        "Los Angeles Rams",
        "Las Vegas Raiders",
    ]


def mlb(game_pk, **changes):
    return {
        "game_pk": game_pk,
        "game_date": "2024-05-01",
        "season": 2024,
        "game_type": "R",
        "detailed_state": "Final",
        "abstract_state": "Final",
        "home_team_id": 133,
        "away_team_id": 120,
        "home_score": 5.0,
        "away_score": 3.0,
        "venue_id": 10,
    } | changes


def load_mlb(tmp_path, *rows):
    return load(tmp_path, "mlb", rows, "mlb_schedule_2024.parquet")


def test_mlb_game_types(tmp_path):
    _, games = load_mlb(tmp_path, *(mlb(i, game_type=kind) for i, kind in enumerate("RFDLWSEA")))
    assert games["id"].tolist() == [f"mlb-{i}" for i in range(5)]
    assert games["season_type"].tolist() == ["regular"] + ["postseason"] * 4
    with pytest.raises(IngestError, match="Unknown MLB game type.*Q"):
        load_mlb(tmp_path, mlb(1, game_type="Q"))


def test_mlb_postponed_games_appear_once(tmp_path):
    no_score = {"home_score": None, "away_score": None}
    _, games = load_mlb(
        tmp_path,
        mlb(1, detailed_state="Postponed", **no_score),
        mlb(1, game_date="2024-06-01"),
        mlb(2, **no_score),  # "Final" without a score
        mlb(3, detailed_state="Cancelled", **no_score),
        mlb(4, game_date="2024-06-02", detailed_state="Completed Early"),
    )
    assert games["id"].tolist() == ["mlb-1", "mlb-4"]
    assert games["date"].tolist() == ["2024-06-01", "2024-06-02"]


def test_mlb_suspended_game_counts_on_the_day_it_was_completed(tmp_path):
    _, games = load_mlb(
        tmp_path,
        mlb(1, game_date="2024-05-01"),
        mlb(1, game_date="2024-08-01", venue_id=99),
    )
    assert games["date"].tolist() == ["2024-08-01"]
    assert games["neutral_site"].tolist() == [False]


def test_mlb_keeps_doubleheaders_and_ties(tmp_path):
    _, games = load_mlb(tmp_path, mlb(1), mlb(2, home_score=1.0, away_score=1.0))
    assert games["date"].tolist() == ["2024-05-01"] * 2
    assert games.loc[1, "home_score"] == games.loc[1, "away_score"] == 1


def test_mlb_neutral_site_is_a_venue_the_home_team_rarely_uses(tmp_path):
    _, games = load_mlb(
        tmp_path,
        *(mlb(i, venue_id=10) for i in range(10, 17)),
        *(mlb(i, venue_id=20) for i in range(17, 20)),  # a second home
        mlb(20, venue_id=30),
        mlb(21, venue_id=40, game_type="W"),
    )
    assert games.loc[games["neutral_site"], "id"].tolist() == ["mlb-20", "mlb-21"]


def test_mlb_unplayed_games(tmp_path):
    unplayed = {
        "detailed_state": "Scheduled",
        "abstract_state": "Preview",
        "home_score": None,
        "away_score": None,
        "season": 2026,
    }
    teams, games = load_mlb(
        tmp_path,
        mlb(1, game_date="2026-12-05", **unplayed),
        mlb(2, game_date="2026-12-07", **unplayed),
    )
    assert games["id"].tolist() == ["mlb-2"]
    assert games["status"].tolist() == ["scheduled"]
    assert teams["name"].tolist() == ["Athletics", "Washington Nationals"]


def nhl(game_id, **changes):
    return {
        "game_id": game_id,
        "season_full": "20152016",
        "season": 2016,
        "game_type": "R",
        "game_time": "2015-10-08T02:30:00Z",
        "game_state": "OFF",
        "venue": "STAPLES Center",
        "home_team_abbr": "LAK",
        "away_team_abbr": "SJS",
        "home_score": 1,
        "away_score": 5,
    } | changes


def load_nhl(tmp_path, *rows):
    return load(tmp_path, "nhl", rows, "nhl_schedule_master.parquet")


def test_nhl_merges_yearly_files(tmp_path):
    (tmp_path / "nhl").mkdir()
    old = nhl(1, game_state="LIVE", home_score=0, away_score=0)
    frames = {
        "nhl_schedule_master.parquet": [old, nhl(2, game_time="2015-10-09T02:30:00Z")],
        # Game 1 is repeated with a newer result; 3 is a season the master lacks.
        "nhl_schedule_2027.parquet": [
            nhl(1),
            nhl(3, season_full="20262027", season=2027, game_time="2026-10-08T02:30:00Z"),
        ],
    }
    for name, rows in frames.items():
        pd.DataFrame(rows).to_parquet(tmp_path / "nhl" / name)
    _, games = load_games(tmp_path, "nhl", TODAY)
    assert games["id"].tolist() == ["nhl-1", "nhl-2", "nhl-3"]
    assert games["home_score"].tolist()[0] == 1  # the yearly file wins
    assert games["season"].tolist() == [2016, 2016, 2027]


def test_nhl_stale_yearly_copy_does_not_undo_a_result(tmp_path):
    (tmp_path / "nhl").mkdir()
    frames = {
        "nhl_schedule_master.parquet": [nhl(1)],
        "nhl_schedule_2016.parquet": [nhl(1, game_state="FUT", home_score=None, away_score=None)],
    }
    for name, rows in frames.items():
        pd.DataFrame(rows).to_parquet(tmp_path / "nhl" / name)
    _, games = load_games(tmp_path, "nhl", TODAY)
    assert games["status"].tolist() == ["final"]
    assert games["home_score"].tolist() == [1]


def test_nhl_drops_corrupt_copies_and_preseason(tmp_path):
    _, games = load_nhl(
        tmp_path,
        nhl(2015020004, season=2015, home_score=5, away_score=4),
        nhl(2015020004),
        nhl(2015010001, game_type="PR", game_state="FINAL"),
    )
    assert games["id"].tolist() == ["nhl-2015020004"]
    assert games["season"].tolist() == [2016]
    assert (games.loc[0, "home_score"], games.loc[0, "away_score"]) == (1, 5)


def test_nhl_dates_are_local(tmp_path):
    _, games = load_nhl(
        tmp_path,
        nhl(1),
        nhl(2, game_type="P", game_time="2016-06-13T00:00:00Z"),
    )
    assert games["date"].tolist() == ["2015-10-07", "2016-06-12"]
    assert games["season_type"].tolist() == ["regular", "postseason"]


def test_nhl_franchises_and_neutral_sites(tmp_path):
    later = "2015-10-10T23:00:00Z"
    bubble = {"season_full": "20192020", "season": 2020, "game_time": "2020-08-16T22:30:00Z"}
    teams, games = load_nhl(
        tmp_path,
        nhl(1, home_team_abbr="PHX", away_team_abbr="ATL", venue="O2 Czech Republic"),
        nhl(2, home_team_abbr="ARI", away_team_abbr="WPG", venue="Arena", game_time=later),
        nhl(3, home_team_abbr="UTA", away_team_abbr="WPG", game_type="P", **bubble),
    )
    assert teams["name"].tolist() == ["Utah Mammoth", "Winnipeg Jets"]
    assert games["neutral_site"].tolist() == [True, False, True]


def test_nhl_unplayed_games_and_unknown_states(tmp_path):
    future = {"season_full": "20262027", "season": 2027, "home_score": 0, "away_score": 0}
    _, games = load_nhl(
        tmp_path,
        nhl(1, game_state="FUT", game_time="2026-12-06T00:00:00Z", **future),  # December 5
        nhl(2, game_state="FUT", game_time="2026-12-07T00:00:00Z", **future),
    )
    assert games["id"].tolist() == ["nhl-2"]
    assert games["home_score"].isna().all()
    with pytest.raises(IngestError, match="Unknown NHL game state.*PPD"):
        load_nhl(tmp_path, nhl(1, game_state="PPD"))


def load_epl(tmp_path, **seasons):
    (tmp_path / "epl").mkdir(exist_ok=True)
    for start_year, matches in seasons.items():
        year = int(start_year.removeprefix("y"))
        content = {
            "matches": [
                {"date": day, "team1": home, "team2": away} | ({"score": score} if score else {})
                for day, home, away, score in matches
            ]
        }
        path = tmp_path / "epl" / f"{year}-{(year + 1) % 100:02d}.json"
        path.write_text(json.dumps(content), encoding="utf-8")
    return load_games(tmp_path, "epl", TODAY)


def test_epl_names_resolve_to_one_team(tmp_path):
    full_time = {"ht": [0, 1], "ft": [2, 1]}
    teams, games = load_epl(
        tmp_path,
        y2015=[("2015-08-08", "Liverpool", "AFC Bournemouth", full_time)],
        y2024=[
            ("2024-08-17", "Liverpool FC", "Bournemouth", full_time),
            ("2024-08-18", "Sunderland AFC", "Brighton & Hove Albion FC", full_time),
        ],
    )
    assert teams["abbreviation"].tolist() == ["BHA", "BOU", "LIV", "SUN"]
    assert teams["name"].tolist()[1:3] == ["Bournemouth", "Liverpool"]
    assert games["id"].tolist() == ["epl-2016-liv-bou", "epl-2025-liv-bou", "epl-2025-sun-bha"]
    assert games["season"].tolist() == [2016, 2025, 2025]
    assert games["home_score"].tolist() == [2, 2, 2]


def test_epl_scores_and_unplayed_matches(tmp_path):
    _, games = load_epl(
        tmp_path,
        y2026=[
            ("2026-09-05", "Arsenal FC", "Chelsea FC", [0, 0]),
            ("2026-10-10", "Arsenal FC", "Everton FC", None),
            ("2026-12-06", "Chelsea FC", "Arsenal FC", None),
        ],
    )
    assert games["status"].tolist() == ["final", "scheduled"]
    assert games.loc[0, "home_score"] == games.loc[0, "away_score"] == 0
    assert games["date"].tolist() == ["2026-09-05", "2026-12-06"]


def test_epl_dates(tmp_path):
    score = {"ft": [1, 0]}
    _, games = load_epl(tmp_path, y2019=[("2019-07-01", "Arsenal FC", "Norwich City", score)])
    assert games["date"].tolist() == ["2020-07-01"]
    with pytest.raises(IngestError, match="outside the season"):
        load_epl(tmp_path, y2020=[("2020-07-01", "Arsenal FC", "Chelsea FC", score)])


def test_epl_unknown_team_and_format_are_errors(tmp_path):
    with pytest.raises(IngestError, match="Unknown epl team: 'Real Madrid'"):
        load_epl(tmp_path, y2020=[("2020-09-12", "Real Madrid", "Chelsea FC", None)])
    (tmp_path / "epl" / "2020-21.json").write_text("{}", encoding="utf-8")
    with pytest.raises(IngestError, match="unexpected format"):
        load_games(tmp_path, "epl")


def test_nba_games_carry_absent_shares_only_with_player_files(tmp_path):
    rows = [
        nba(1, game_date=date(2026, 11, 1)),
        nba(2, game_date=date(2026, 11, 3)),
        nba_scheduled(3, date(2026, 12, 8)),
    ]
    _, games = load_nba(tmp_path, *rows)
    assert "home_absent_share" not in games.columns

    def line(game, side, player, minutes):
        return {"game_id": game, "home_away": side, "athlete_id": player, "minutes": minutes}

    box = [line(1, "home", 7, 30.0), line(1, "home", 8, 10.0), line(2, "home", 8, 20.0)]
    pd.DataFrame(box).to_parquet(tmp_path / "nba" / "player_box_2027.parquet")
    _, games = load_games(tmp_path, "nba", TODAY)
    shares = games.set_index("id")["home_absent_share"]
    # Player 7 played game 1 but not game 2, so the scheduled game sees 30 of 60 minutes missing.
    assert shares.to_dict() == {"nba-1": 0.0, "nba-2": 0.0, "nba-3": 0.5}
    assert games["away_absent_share"].eq(0.0).all()
