import numpy as np
import pandas as pd
import pytest
from test_pipeline import TODAY, league_data

from predictor import __main__ as cli
from predictor import ingest, model, rolling
from predictor.evaluate import base_rates
from predictor.leagues import LEAGUES


@pytest.fixture
def calls(monkeypatch):
    """Replaces the network with training base rates, and records what it was trained on."""
    seen = []

    def train(train_inputs, train_outcomes, validation_inputs, validation_outcomes, classes, **kw):
        seen.append((len(train_outcomes), len(validation_outcomes)))
        return base_rates(train_outcomes, classes)

    monkeypatch.setattr(model, "train", train)
    monkeypatch.setattr(model, "predict", lambda rates, inputs: np.tile(rates, (len(inputs), 1)))
    return seen


def games_of(league_id="nfl"):
    return league_data(None, league_id)[1]


def test_folds_are_the_latest_seasons_before_the_test_split():
    # Seasons 2021 to 2027; 2025 and later are the test split, 2024 is the validation season.
    assert rolling.fold_seasons(games_of(), 3, TODAY) == [2023, 2024]
    assert rolling.fold_seasons(games_of(), 1, TODAY) == [2024]


def test_every_fold_scores_one_season_and_trains_on_older_ones(calls):
    games = games_of()
    result = rolling.rolling_validation(LEAGUES["nfl"], games, 3, TODAY)
    assert sorted(result["season"].unique()) == [2023, 2024]
    assert set(result["model"]) == set(rolling.MODELS)
    ties = games["home_score"] == games["away_score"]
    played = games[(games["status"] == "final") & ~ties]
    per_season = played.groupby("season").size()
    # 2023 trains on 2021 and stops on 2022; 2024 trains on 2021-22 and stops on 2023.
    assert calls == [
        (per_season[2021], per_season[2022]),
        (per_season[[2021, 2022]].sum(), per_season[2023]),
    ]
    for season, rows in result.groupby("season"):
        assert (rows["games"] == per_season[season]).all()


def test_later_results_never_reach_a_fold(calls):
    games = games_of()
    changed = games.copy()
    later = (games["season"] > 2023) & (games["status"] == "final")
    changed.loc[later, "home_score"] = 0
    changed.loc[later, "away_score"] = 9
    league = LEAGUES["nfl"]
    first = rolling.rolling_validation(league, games, 3, TODAY)
    second = rolling.rolling_validation(league, changed, 3, TODAY)
    # Season 2023 is scored without any game from 2024 or later, whatever those say.
    pd.testing.assert_frame_equal(
        first[first["season"] == 2023].reset_index(drop=True),
        second[second["season"] == 2023].reset_index(drop=True),
    )
    assert not first[first["season"] == 2024].equals(second[second["season"] == 2024])


def test_a_league_with_draws_is_scored_on_three_classes(calls):
    result = rolling.rolling_validation(LEAGUES["epl"], games_of("epl"), 1, TODAY)
    assert result["season"].unique().tolist() == [2024]
    assert (result["games"] > 0).all()


def test_too_few_seasons_or_folds_are_rejected():
    games = games_of()
    with pytest.raises(ValueError, match="folds"):
        rolling.rolling_validation(LEAGUES["nfl"], games, 0, TODAY)
    with pytest.raises(ValueError, match="completed seasons"):
        rolling.rolling_validation(LEAGUES["nfl"], games[games["season"] >= 2024], 3, TODAY)


def test_summary_shows_mean_spread_and_the_gap_by_season():
    rows = []
    for season, neural, elo in ((2023, 0.70, 0.68), (2024, 0.66, 0.68)):
        for name, loss in (("neural", neural), ("elo", elo), ("home", 0.69)):
            rows.append(("nba", season, name, 100, 0.6, loss, 0.45))
    text = rolling.summarise(pd.DataFrame(rows, columns=rolling.COLUMNS))
    neural = next(line for line in text.splitlines() if line.startswith("nba     neural"))
    assert neural.split()[:3] == ["nba", "neural", "2"]
    assert "0.6800" in neural and "±0.0283" in neural
    assert "2023 +0.0200, 2024 -0.0200" in text


def test_validate_command_prints_the_table(monkeypatch, calls, capsys):
    monkeypatch.setattr(ingest, "load_games", league_data)
    # The data's seasons end in 2027, so the real clock would call them all completed or not.
    monkeypatch.setattr(rolling, "assign_splits", lambda g, t=None: rolling_splits(g))
    assert cli.main(["validate", "--league", "nfl", "--folds", "1"]) == 0
    assert "neural" in capsys.readouterr().out


def rolling_splits(games):
    from predictor.split import assign_splits

    return assign_splits(games, TODAY)


def test_a_season_without_decided_games_is_skipped_not_scored(calls):
    games = games_of()
    games.loc[games["season"] == 2022, ["home_score", "away_score"]] = pd.NA
    games.loc[games["season"] == 2022, "status"] = "scheduled"
    result = rolling.rolling_validation(LEAGUES["nfl"], games, 3, TODAY)
    assert result["season"].unique().tolist() == [2024]


def test_include_test_adds_completed_test_seasons_but_not_the_current_one():
    games = games_of()
    # 2027 is in progress; 2025 and 2026 are completed test seasons.
    assert rolling.fold_seasons(games, 3, TODAY, include_test=True) == [2024, 2025, 2026]
    assert rolling.fold_seasons(games, 3, TODAY) == [2023, 2024]
    folds = rolling.make_folds(LEAGUES["nfl"], games, 2, TODAY, include_test=True)
    assert [fold.season for fold in folds] == [2025, 2026]
