import numpy as np
import pandas as pd
import pytest

from predictor import players
from predictor.features import build_features


def make(rows):
    """Games from (date, home, away) with season 2020; ids are `nba-<n>`."""
    games = pd.DataFrame(rows, columns=["date", "home_team_id", "away_team_id"])
    games.insert(0, "id", [f"nba-{i + 1}" for i in range(len(games))])
    games["season"] = 2020
    return games


def box(*rows):
    """Box rows from (game number, side, player, minutes)."""
    frame = pd.DataFrame(rows, columns=["game_id", "home_away", "athlete_id", "minutes"])
    frame["game_id"] = frame["game_id"].astype(str)
    return frame


GAMES = make([("2020-01-01", "a", "b"), ("2020-01-03", "a", "c"), ("2020-01-05", "b", "a")])
# Team a: player 1 plays 30 and player 2 plays 10 in game 1; player 1 sits out game 2.
BOX = box(
    (1, "home", 1, 30.0), (1, "home", 2, 10.0), (1, "away", 9, 20.0),
    (2, "home", 2, 25.0), (2, "home", 3, 5.0), (2, "away", 8, 20.0),
)  # fmt: skip


def shares(games=GAMES, rows=BOX):
    return players.absent_shares(games, rows, "nba")


def test_first_game_has_nothing_to_go_on():
    assert shares().loc["nba-1"].tolist() == [0.0, 0.0]


def test_share_of_minutes_held_by_players_who_missed_the_last_game():
    # Before game 2, team a's last game had players 1 and 2: nobody is missing.
    assert shares().loc["nba-2"].tolist() == [0.0, 0.0]
    # Before game 3, a's recent minutes: player 1 30, player 2 35, player 3 5. Game 2 had 2 and
    # 3, so player 1's 30 of 70 is missing. Team b's last game was game 1, so nobody is.
    row = shares().loc["nba-3"]
    assert row["home_absent_share"] == 0.0
    assert row["away_absent_share"] == pytest.approx(30 / 70)


def test_players_without_minutes_do_not_count_as_playing():
    rows = pd.concat([BOX, box((2, "home", 1, 0.0))], ignore_index=True)
    assert shares(rows=rows).loc["nba-3", "away_absent_share"] == pytest.approx(30 / 70)


def test_a_new_season_starts_clean():
    games = GAMES.copy()
    games.loc[2, ["date", "season"]] = ["2020-12-01", 2021]
    assert shares(games).loc["nba-3"].tolist() == [0.0, 0.0]


def test_games_without_player_data_are_skipped_not_zeroed():
    # Game 2 has no rows: team a's last known game is game 1, with nobody missing.
    rows = BOX[BOX["game_id"] == "1"]
    assert shares(rows=rows).loc["nba-3"].tolist() == [0.0, 0.0]


def test_only_the_last_ten_games_count():
    rows = [(f"2020-01-{i + 1:02}", "a", "b") for i in range(12)]
    games = make(rows)
    # Player 1 plays only game 1; games 2 to 12 have player 2 alone.
    parts = [(1, "home", 1, 40.0), (1, "home", 2, 40.0)]
    parts += [(g, "home", 2, 40.0) for g in range(2, 13)]
    last = shares(games, box(*parts))
    # Before game 12 the last ten games are 2 to 11, so player 1 is out of the window.
    assert last.loc["nba-12", "home_absent_share"] == 0.0


def test_no_leakage_from_the_game_itself_or_later_ones():
    base = shares()
    changed = BOX.copy()
    changed.loc[changed["game_id"] == "2", "minutes"] = 1.0
    after = shares(rows=changed)
    # Games 1 and 2 never see game 2's lineup.
    pd.testing.assert_frame_equal(base.loc[["nba-1", "nba-2"]], after.loc[["nba-1", "nba-2"]])
    # Game 3 does use game 2, which is the point of the feature.
    assert not base.loc["nba-3"].equals(after.loc["nba-3"])


def test_same_date_games_do_not_see_each_other():
    games = make([("2020-01-01", "a", "b"), ("2020-01-02", "a", "c"), ("2020-01-02", "b", "a")])
    rows = box((1, "home", 1, 30.0), (1, "home", 2, 10.0), (1, "away", 9, 20.0))
    row = players.absent_shares(games, rows, "nba")
    assert row.loc[["nba-2", "nba-3"]].to_numpy().sum() == 0.0


def test_load_minutes(tmp_path):
    assert players.load_minutes(tmp_path) is None
    frame = pd.DataFrame(
        {
            "game_id": [5, 5, 5],
            "athlete_id": [1, 2, 2],
            "home_away": ["home", "home", "home"],
            "minutes": [10.0, np.nan, 3.0],
        }
    )
    frame.to_parquet(tmp_path / "player_box_2020.parquet")
    loaded = players.load_minutes(tmp_path)
    assert loaded["game_id"].tolist() == ["5", "5"]
    assert loaded["minutes"].tolist() == [10.0, 0.0]


def test_features_carry_the_shares_when_present():
    games = GAMES.assign(home_score=1, away_score=0, status="final", season_type="regular")
    games["neutral_site"] = False
    plain = build_features(games, False)
    assert not set(players.COLUMNS) & set(plain.columns)
    both = build_features(games.join(shares(), on="id"), False)
    assert both[players.COLUMNS].equals(shares().loc[games["id"]])


def test_only_a_teams_next_scheduled_game_gets_a_value():
    games = make([(f"2020-01-0{d}", "a", "b") for d in (1, 2, 3, 4)])
    games["status"] = ["final", "final", "scheduled", "scheduled"]
    rows = box((1, "home", 1, 30.0), (1, "home", 2, 10.0), (2, "home", 2, 10.0))
    out = players.absent_shares(games, rows, "nba")
    # Player 1's 30 of 50 recent minutes are missing from the last game; the game after next
    # has no known last game, as in training where every game follows a played one.
    assert out.loc["nba-3", "home_absent_share"] == pytest.approx(30 / 50)
    assert out.loc["nba-4", "home_absent_share"] == 0.0
