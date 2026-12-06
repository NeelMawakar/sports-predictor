from datetime import date

import pandas as pd
import pytest

from predictor.split import assign_splits, completed_seasons

TODAY = date(2026, 12, 1)
PAST = [(season, f"{season}-03-01", "final") for season in range(2021, 2027)]


def make_games(rows):
    """Games from (season, date, status) tuples."""
    games = pd.DataFrame(rows, columns=["season", "date", "status"])
    games.insert(0, "id", [f"g{i}" for i in range(len(games))])
    return games


def test_current_season_joins_the_two_latest_completed_ones():
    games = make_games([*PAST, (2027, "2026-11-01", "final"), (2027, "2026-12-25", "scheduled")])
    splits = assign_splits(games, TODAY)
    assert splits.index.tolist() == games["id"].tolist()
    assert splits.tolist() == ["train"] * 3 + ["validation"] + ["test"] * 3 + ["upcoming"]


def test_latest_season_is_completed_once_its_last_game_is_well_in_the_past():
    assert completed_seasons(make_games(PAST), TODAY)[-1] == 2026
    assert completed_seasons(make_games(PAST), date(2026, 3, 20))[-1] == 2025


def test_season_with_games_left_is_not_completed():
    games = make_games([*PAST, (2026, "2026-12-05", "scheduled"), (2027, "2026-11-30", "final")])
    assert completed_seasons(games, TODAY)[-1] == 2025


def test_season_with_only_fixtures_is_not_completed():
    games = make_games([*PAST, (2027, "2027-01-05", "scheduled")])
    assert completed_seasons(games, TODAY)[-1] == 2026


def test_cancelled_game_does_not_keep_its_season_open():
    games = make_games([*PAST, (2023, "2023-01-02", "scheduled")])
    assert 2023 in completed_seasons(games, TODAY)
    assert assign_splits(games, TODAY).iloc[-1] == "upcoming"


def test_splits_do_not_overlap_in_time():
    games = make_games(PAST)
    dates = games["date"].groupby(assign_splits(games, TODAY).to_numpy()).agg(["min", "max"])
    assert dates.loc["train", "max"] < dates.loc["validation", "min"]
    assert dates.loc["validation", "max"] < dates.loc["test", "min"]


def test_too_few_seasons():
    with pytest.raises(ValueError, match="at least 4 completed seasons"):
        assign_splits(make_games(PAST[:3]), TODAY)


def test_missing_season_and_no_current_one():
    games = make_games([game for game in PAST if game[0] != 2024])
    assert assign_splits(games, TODAY).tolist() == ["train", "train", "validation", "test", "test"]
