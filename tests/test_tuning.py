import json
from dataclasses import replace

import numpy as np
import pytest
from test_pipeline import TODAY, league_data

from predictor import __main__ as cli
from predictor import ingest, model, pipeline, tuning
from predictor.model import DEFAULT_PARAMS, NetworkParams


def test_recency_weights_halve_every_half_life():
    seasons = np.array([2020, 2022, 2024])
    np.testing.assert_allclose(model.recency_weights(seasons, 2.0), [0.25, 0.5, 1.0])
    assert model.recency_weights(seasons, None) is None
    with pytest.raises(ValueError, match="half_life"):
        model.recency_weights(seasons, 0)


def test_weights_must_match_the_training_games():
    inputs = np.ones((2, 1))
    with pytest.raises(ValueError, match="one value per training game"):
        model.train(inputs, np.array([0, 1]), inputs, np.array([0, 1]), 2, weights=np.ones(3))


def test_network_follows_its_parameters_and_trains_with_weights():
    pytest.importorskip("tensorflow")
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(300, 3))
    outcomes = (inputs[:, 0] + rng.normal(size=300) > 0).astype(int)
    params = NetworkParams(hidden=(8,), l2=1e-3, half_life=2.0)
    weights = model.recency_weights(np.repeat([2020, 2022], 100), params.half_life)
    trained = model.train(
        inputs[:200],
        outcomes[:200],
        inputs[200:],
        outcomes[200:],
        2,
        params=params,
        weights=weights,
    )
    dense = [layer for layer in trained.network.layers if layer.__class__.__name__ == "Dense"]
    assert [layer.units for layer in dense] == [8, 2]
    assert model.predict(trained, inputs[:5]).shape == (5, 2)


@pytest.fixture
def losses(monkeypatch):
    """Replaces training with a table of mean log losses by parameters."""
    table = {}
    monkeypatch.setattr(tuning, "mean_log_loss", lambda folds, classes, p: table.get(p, 0.70))
    return table


def test_a_change_must_clear_the_margin(losses):
    losses[DEFAULT_PARAMS] = 0.6600
    losses[replace(DEFAULT_PARAMS, hidden=(16,))] = 0.6600 - tuning.MARGIN / 2
    losses[replace(DEFAULT_PARAMS, l2=1e-3)] = 0.6500
    best, chosen, default = tuning.choose_params([], 2)
    assert best == replace(DEFAULT_PARAMS, l2=1e-3)
    assert (chosen, default) == (0.65, 0.66)


def test_changes_build_on_each_other(losses):
    first = replace(DEFAULT_PARAMS, hidden=(64, 32))
    second = replace(first, half_life=5.0)
    losses[DEFAULT_PARAMS] = 0.66
    losses[first] = 0.65
    losses[second] = 0.64
    assert tuning.choose_params([], 2)[0] == second


def test_defaults_are_kept_when_nothing_helps(losses):
    losses[DEFAULT_PARAMS] = 0.60
    assert tuning.choose_params([], 2)[0] == DEFAULT_PARAMS


def test_saved_parameters_are_read_back(tmp_path):
    path = tmp_path / "params.json"
    assert tuning.load_params("nba", path) == DEFAULT_PARAMS
    path.write_text(json.dumps({"nba": {"hidden": [16], "l2": 0.001, "half_life": 3}}))
    assert tuning.load_params("nba", path) == NetworkParams((16,), 0.001, 3)
    assert tuning.load_params("nfl", path) == DEFAULT_PARAMS


def test_a_saved_entry_missing_a_field_is_a_clear_error(tmp_path):
    path = tmp_path / "params.json"
    path.write_text(json.dumps({"nba": {"hidden": [16]}}))
    with pytest.raises(ValueError, match="predictor tune"):
        tuning.load_params("nba", path)


def test_a_single_training_season_gets_equal_weights():
    np.testing.assert_array_equal(model.recency_weights(np.array([2020, 2020]), 2.0), [1, 1])


def test_the_saved_file_loads_for_every_league():
    for league in pipeline.LEAGUES:
        tuning.load_params(league)


def test_tuning_one_league_keeps_the_others(tmp_path, monkeypatch, losses):
    monkeypatch.setattr(ingest, "load_games", league_data)
    monkeypatch.setattr(tuning, "make_folds", lambda league, games, folds: [])
    path = tmp_path / "params.json"
    path.write_text(json.dumps({"nba": {"hidden": [16], "l2": 0.1, "half_life": None}}))
    losses[replace(DEFAULT_PARAMS, half_life=2.0)] = 0.5
    saved = tuning.tune_leagues(tmp_path, ["nfl"], 3, path)
    assert json.loads(path.read_text()) == saved
    assert saved["nba"]["l2"] == 0.1
    assert saved["nfl"]["half_life"] == 2.0
    assert saved["nfl"]["folds"] == 3
    assert saved["nfl"]["log_loss"] < saved["nfl"]["default_log_loss"]


def test_build_trains_with_the_saved_parameters_and_recency_weights(monkeypatch):
    seen = []
    chosen = NetworkParams((16,), 1e-3, 2.0)
    monkeypatch.setattr(tuning, "load_params", lambda league_id: chosen)

    def train(train_inputs, train_outcomes, val_inputs, val_outcomes, classes, **kw):
        seen.append(kw)
        return model.fit_temperature  # unused stand-in

    monkeypatch.setattr(model, "train", train)
    monkeypatch.setattr(model, "predict", lambda _, inputs: np.full((len(inputs), 2), 0.5))
    _, games = league_data(None, "nfl")
    pipeline.build_league(pipeline.LEAGUES["nfl"], games, TODAY)
    (call,) = seen
    assert call["params"] == chosen
    # Training is 2021-2023: the oldest is two seasons behind, so with a half-life of 2 it halves.
    assert call["weights"].max() == 1.0
    assert call["weights"].min() == pytest.approx(0.5)


def test_tune_command_passes_the_chosen_leagues(monkeypatch):
    calls = []
    monkeypatch.setattr(tuning, "tune_leagues", lambda *args: calls.append(args))
    cli.main(["tune", "--league", "nba", "--folds", "2"])
    assert calls[0][1:] == (["nba"], 2)
