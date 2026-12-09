import numpy as np
import pandas as pd
import pytest
from test_pipeline import TODAY, league_data

from predictor import __main__ as cli
from predictor import backtest, ingest, model, rolling
from predictor.evaluate import base_rates
from predictor.leagues import LEAGUES
from predictor.model import DEFAULT_PARAMS


@pytest.fixture(autouse=True)
def base_rate_network(monkeypatch):
    """Replaces the network with training base rates, and records what it was trained on."""
    seen = []

    def train(train_inputs, train_outcomes, validation_inputs, validation_outcomes, classes, **kw):
        seen.append(len(train_outcomes))
        return base_rates(train_outcomes, classes)

    monkeypatch.setattr(model, "train", train)
    monkeypatch.setattr(model, "predict", lambda rates, inputs: np.tile(rates, (len(inputs), 1)))
    monkeypatch.setattr(backtest.tuning, "load_params", lambda league_id: DEFAULT_PARAMS)
    return seen


def games_of(league_id="nfl"):
    return league_data(None, league_id)[1]


def test_scores_each_completed_season_including_test_ones(base_rate_network):
    result = backtest.backtest(LEAGUES["nfl"], games_of(), 3, TODAY)
    assert sorted(result["season"].unique()) == [2024, 2025, 2026]
    assert set(result["model"]) == set(rolling.MODELS)
    assert len(result) == 9
    # Training grows by one season each time: only earlier seasons are fitted on.
    assert base_rate_network[0] < base_rate_network[1] < base_rate_network[2]


def test_later_seasons_never_change_an_earlier_row():
    games = games_of()
    changed = games.copy()
    later = (games["season"] > 2025) & (games["status"] == "final")
    changed.loc[later, "home_score"] = 0
    changed.loc[later, "away_score"] = 9
    league = LEAGUES["nfl"]
    first = backtest.backtest(league, games, 3, TODAY)
    second = backtest.backtest(league, changed, 3, TODAY)
    early = first["season"] <= 2025
    pd.testing.assert_frame_equal(
        first[early].reset_index(drop=True), second[early].reset_index(drop=True)
    )
    assert not first[~early].equals(second[~early])


def test_a_league_with_draws_is_scored_on_three_classes():
    result = backtest.backtest(LEAGUES["epl"], games_of("epl"), 1, TODAY)
    assert result["season"].unique().tolist() == [2026]


def test_too_few_seasons_are_rejected():
    games = games_of()
    with pytest.raises(ValueError, match="seasons"):
        backtest.backtest(LEAGUES["nfl"], games, 0, TODAY)
    with pytest.raises(ValueError, match="completed seasons"):
        backtest.backtest(LEAGUES["nfl"], games[games["season"] >= 2024], 3, TODAY)


def test_a_season_without_decided_games_is_skipped_not_scored():
    games = games_of()
    games.loc[games["season"] == 2026, ["home_score", "away_score"]] = pd.NA
    games.loc[games["season"] == 2026, "status"] = "scheduled"
    games.loc[games["season"] == 2026, "date"] = "2020-01-01"
    result = backtest.backtest(LEAGUES["nfl"], games, 3, TODAY)
    assert 2026 not in result["season"].unique()


def test_the_report_has_a_table_the_gap_and_the_warning():
    rows = []
    for season, neural, elo in ((2025, 0.70, 0.68), (2026, 0.66, 0.68)):
        for name, loss in (("neural", neural), ("elo", elo), ("home", 0.69)):
            rows.append(("nba", season, name, 100, 0.6, loss, 0.45))
    text = backtest.format_backtest(pd.DataFrame(rows, columns=rolling.COLUMNS))
    assert "2025 +0.0200, 2026 -0.0200" in text
    assert "0.6600" in text
    assert text.count("report only") == 2


def test_backtest_command_prints_the_report(monkeypatch, capsys):
    monkeypatch.setattr(ingest, "load_games", league_data)
    # The data's seasons end in 2027, so the real clock would call them all completed or not.
    real = rolling.assign_splits
    monkeypatch.setattr(rolling, "assign_splits", lambda g, t=None: real(g, TODAY))
    monkeypatch.setattr(
        rolling, "completed_seasons", lambda g, t=None: [2021, 2022, 2023, 2024, 2025, 2026]
    )
    assert cli.main(["backtest", "--league", "nfl", "--seasons", "1"]) == 0
    out = capsys.readouterr().out
    assert "neural minus Elo" in out and "2026" in out
