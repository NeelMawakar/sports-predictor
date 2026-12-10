import numpy as np
import pandas as pd
import pytest
from test_pipeline import TODAY, league_data

from predictor import __main__ as cli
from predictor import ensemble, ingest, model
from predictor.evaluate import base_rates
from predictor.leagues import LEAGUES
from predictor.model import DEFAULT_PARAMS
from predictor.rolling import make_folds


def test_blend_is_a_weighted_average_that_still_sums_to_one():
    a, b = np.array([[0.8, 0.2]]), np.array([[0.4, 0.6]])
    np.testing.assert_allclose(ensemble.blend(0.25, a, b), [[0.5, 0.5]])
    assert ensemble.blend(1, a, b).tolist() == a.tolist()
    with pytest.raises(ValueError):
        ensemble.blend(1.1, a, b)


def test_the_weight_goes_to_the_model_that_is_right():
    outcomes = np.array([0, 1, 0, 1])
    good = np.array([[0.9, 0.1], [0.1, 0.9], [0.9, 0.1], [0.1, 0.9]])
    bad = 1 - good
    assert ensemble.fit_weight(good, bad, outcomes) == 1.0
    assert ensemble.fit_weight(bad, good, outcomes) == 0.0


def test_identical_models_tie_and_get_the_middle_weight():
    probs = np.array([[0.6, 0.4], [0.3, 0.7]])
    assert ensemble.fit_weight(probs, probs, np.array([0, 1])) == 0.5
    assert ensemble.fit_weight(probs[:0], probs[:0], np.array([], dtype=int)) == 0.5


@pytest.fixture
def stand_ins(monkeypatch):
    seen = []

    def train(train_inputs, train_outcomes, validation_inputs, validation_outcomes, classes, **kw):
        return base_rates(train_outcomes, classes)

    monkeypatch.setattr(model, "train", train)
    monkeypatch.setattr(model, "predict", lambda rates, inputs: np.tile(rates, (len(inputs), 1)))
    monkeypatch.setattr(ensemble.tuning, "load_params", lambda league_id: DEFAULT_PARAMS)
    return seen


def games_of(league_id="nfl"):
    return league_data(None, league_id)[1]


def test_the_first_season_only_supplies_data_to_learn_from(stand_ins):
    result = ensemble.ensemble_scores(LEAGUES["nfl"], games_of(), 4, TODAY)
    folds = [fold.season for fold in make_folds(LEAGUES["nfl"], games_of(), 4, TODAY)]
    assert len(folds) >= 2
    assert sorted(result["season"].unique()) == folds[1:]
    assert set(result["model"]) == {"neural", "elo", "ensemble"}
    weights = result[result["model"] == "ensemble"]["weight"]
    assert weights.between(0, 1).all()
    assert result[result["model"] != "ensemble"]["weight"].isna().all()


def test_a_weight_uses_only_earlier_seasons(stand_ins, monkeypatch):
    """Changing a later season's outcomes must not move an earlier season's weight."""
    games = games_of()
    before = ensemble.ensemble_scores(LEAGUES["nfl"], games, 4, TODAY)
    last = int(before["season"].max())
    changed = games.copy()
    later = changed["season"] == last
    changed.loc[later, ["home_score", "away_score"]] = changed.loc[
        later, ["away_score", "home_score"]
    ].to_numpy()
    after = ensemble.ensemble_scores(LEAGUES["nfl"], changed, 4, TODAY)
    weights = lambda frame: frame[frame["model"] == "ensemble"].set_index("season")["weight"]  # noqa: E731
    earlier = weights(before).index[:-1]
    pd.testing.assert_series_equal(weights(before)[earlier], weights(after)[earlier])


def test_one_fold_is_not_enough():
    with pytest.raises(ValueError, match="at least 2"):
        ensemble.ensemble_scores(LEAGUES["nfl"], games_of(), 1, TODAY)


def test_report_gives_a_verdict_and_the_caveat(stand_ins):
    result = ensemble.ensemble_scores(LEAGUES["epl"], games_of("epl"), 4, TODAY)
    text = ensemble.format_ensemble(result)
    assert "weight on network by season" in text
    assert "better single model" in text and "test split is not used" in text


def test_command_runs_the_chosen_leagues(stand_ins, monkeypatch, capsys):
    monkeypatch.setattr(ingest, "load_games", league_data)
    assert cli.main(["ensemble", "--league", "nfl"]) == 0
    assert "nfl" in capsys.readouterr().out


def test_a_tiny_gap_is_called_level_not_a_win():
    rows = []
    for model_name, loss in (("neural", 0.6310), ("elo", 0.6340), ("ensemble", 0.6305)):
        rows.append(
            {
                "league_id": "nba",
                "season": 2024,
                "model": model_name,
                "games": 10,
                "weight": 0.5 if model_name == "ensemble" else np.nan,
                "accuracy": 0.6,
                "log_loss": loss,
                "brier": 0.4,
            }
        )
    assert "is level with the better single model (neural)" in ensemble.format_ensemble(
        pd.DataFrame(rows)
    )
