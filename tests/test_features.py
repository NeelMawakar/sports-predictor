import numpy as np
import pandas as pd
import pytest

from predictor.elo import DEFAULT_PARAMS, run_elo
from predictor.features import MAX_REST_DAYS, build_features


def make_games(rows):
    """Games from (date, home, away, home score, away score) tuples, all in season 2020."""
    games = pd.DataFrame(
        rows, columns=["date", "home_team_id", "away_team_id", "home_score", "away_score"]
    )
    games = games.astype({"home_score": "Int64", "away_score": "Int64"})
    games["status"] = np.where(games["home_score"].isna(), "scheduled", "final")
    games["season"] = 2020
    games["season_type"] = "regular"
    games["neutral_site"] = False
    games.insert(0, "id", [f"g{i:04}" for i in range(len(games))])
    return games


def random_games(count=240):
    """Four games per date between six teams over two seasons, the last eight scheduled."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(count):
        home, away = rng.choice(list("abcdef"), 2, replace=False)
        date = str(np.datetime64("2019-08-01") + np.timedelta64(i // 4 * 5, "D"))
        scores = rng.integers(0, 4, 2).tolist() if i < count - 8 else (None, None)
        rows.append((date, home, away, *scores))
    games = make_games(rows)
    games["season"] = games["date"].str[:4].astype(int)
    return games


@pytest.mark.parametrize("has_draws", [True, False])
def test_no_leakage(has_draws):
    """A result must not change any feature of games on the same or earlier dates."""
    games = random_games()
    before = build_features(games, has_draws)
    played = np.flatnonzero(games["status"] == "final")
    for i in played:
        changed = games.copy()
        home_won = games.at[i, "home_score"] > games.at[i, "away_score"]
        changed.loc[i, ["home_score", "away_score"]] = [0, 9] if home_won else [9, 0]
        after = build_features(changed, has_draws)
        known = (games["date"] <= games.at[i, "date"]).to_numpy()
        pd.testing.assert_frame_equal(before[known], after[known], check_exact=True)
        # Otherwise features that ignore results altogether would pass.
        assert not before[~known].equals(after[~known])


def test_removing_later_games_changes_nothing():
    games = random_games()
    cut = games[games["date"] <= games.at[120, "date"]]
    full = build_features(games, True).loc[cut["id"]]
    pd.testing.assert_frame_equal(full, build_features(cut, True), check_exact=True)


def test_row_order_of_the_input_does_not_matter():
    games = random_games()
    shuffled = games.sample(frac=1, random_state=0)
    features = build_features(shuffled, True)
    assert features.index.tolist() == shuffled["id"].tolist()
    pd.testing.assert_frame_equal(features.loc[games["id"]], build_features(games, True))


def test_teams_without_history_are_neutral():
    row = build_features(make_games([("2020-01-01", "a", "b", None, None)]), False).iloc[0]
    assert row["elo_diff"] == DEFAULT_PARAMS.home_advantage
    assert row["home_rest_days"] == row["away_rest_days"] == MAX_REST_DAYS
    assert (row.drop(["elo_diff", "home_rest_days", "away_rest_days"]) == 0).all()


def test_form_rest_and_head_to_head():
    games = make_games(
        [
            ("2020-01-01", "a", "b", 5, 1),
            ("2020-01-02", "c", "a", 3, 1),
            ("2020-01-03", "b", "a", None, None),
        ]
    )
    row = build_features(games, False).loc["g0002"]
    # b: one loss by 4. a: a win by 4 and a loss by 2. Three even games are added to each average.
    assert row["win_rate_5_diff"] == pytest.approx(-0.5 / 4)
    assert row["margin_5_diff"] == pytest.approx(-4 / 4 - 2 / 5)
    assert row["season_margin_diff"] == pytest.approx(-4 / 4 - 2 / 5)
    assert row["head_to_head"] == pytest.approx(-0.5 / 4)
    assert (row["home_rest_days"], row["away_rest_days"]) == (2, 1)
    assert (row["home_back_to_back"], row["away_back_to_back"]) == (0, 1)
    assert (row["home_games_played"], row["away_games_played"]) == (1, 2)


def test_rolling_windows_drop_old_games_and_season_form_resets():
    rows = [(f"2020-01-{day:02}", "a", "b", 2, 1) for day in range(1, 6)]
    rows += [(f"2020-01-{day:02}", "a", "b", 1, 2) for day in range(6, 11)]
    games = make_games([*rows, ("2020-10-01", "a", "b", None, None)])
    games.loc[10, "season"] = 2021
    row = build_features(games, False).iloc[-1]
    assert row["margin_5_diff"] == pytest.approx(-2 * 5 / 8)
    assert row["margin_10_diff"] == 0
    assert row["season_win_rate_diff"] == 0
    assert row["home_games_played"] == 0


def test_doubleheader_games_share_features():
    games = make_games(
        [
            ("2020-01-01", "a", "b", 2, 1),
            ("2020-01-02", "a", "b", 4, 1),
            ("2020-01-02", "a", "b", 1, 2),
        ]
    )
    features = build_features(games, False)
    assert features.loc["g0001"].equals(features.loc["g0002"])


def test_scheduled_games_count_towards_rest_only():
    games = make_games(
        [
            ("2020-01-01", "a", "b", 2, 1),
            ("2020-01-05", "a", "c", None, None),
            ("2020-01-06", "a", "b", None, None),
        ]
    )
    row = build_features(games, False).loc["g0002"]
    assert (row["home_back_to_back"], row["away_rest_days"]) == (1, 5)
    assert row["home_games_played"] == 1


def test_context_columns_and_draw_rate():
    games = make_games([("2020-01-01", "a", "b", 1, 1), ("2020-01-04", "a", "b", 2, 1)])
    games["neutral_site"] = [False, True]
    games["season_type"] = ["regular", "postseason"]
    features = build_features(games, True)
    assert features["neutral_site"].tolist() == [0, 1]
    assert features["postseason"].tolist() == [0, 1]
    # Both teams drew their only game, and three imaginary games without a draw are added.
    assert features["draw_rate_10"].tolist() == [0, 2 / 5]
    assert "draw_rate_10" not in build_features(games, False)
    assert features["elo_diff"].tolist() == run_elo(games, True).pregame["diff"].tolist()
