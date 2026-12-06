import numpy as np
import pytest

from predictor import model
from predictor.evaluate import base_rates, log_loss


@pytest.fixture(scope="module")
def tensorflow():
    try:
        import tensorflow
    except ImportError as error:
        pytest.skip(f"TensorFlow can't be loaded here: {error}")
    return tensorflow


def sample(classes, count=3000):
    """Inputs whose first column decides the odds. The last column is constant."""
    rng = np.random.default_rng(0)
    inputs = np.column_stack([rng.normal(100, 50, count), rng.normal(size=count), np.ones(count)])
    logits = np.outer((inputs[:, 0] - 100) / 50, np.linspace(1.5, -1.5, classes))
    above = rng.random(count)[:, None] > model.softmax(logits).cumsum(axis=1)
    return inputs, above[:, :-1].sum(axis=1)


def test_normalisation_leaves_constant_columns_finite():
    mean, scale = model.fit_normalisation(np.array([[1.0, 5.0], [3.0, 5.0]]))
    assert mean.tolist() == [2, 5]
    assert scale.tolist() == [1, 1]


def test_softmax_survives_large_logits():
    np.testing.assert_allclose(model.softmax(np.array([[1000.0, 1000.0]])), [[0.5, 0.5]])


@pytest.mark.parametrize("factor", [0.5, 1.0, 3.0])
def test_temperature_undoes_scaled_logits(factor):
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(20000, 2))
    outcomes = (rng.random(20000) > model.softmax(logits)[:, 0]).astype(int)
    assert model.fit_temperature(logits * factor, outcomes) == pytest.approx(factor, rel=0.08)


def test_games_without_an_outcome_are_rejected():
    inputs = np.ones((2, 1))
    with pytest.raises(ValueError, match="outcomes must be between 0 and 1"):
        model.train(inputs, np.array([0, -1]), inputs, np.array([0, 1]), 2)
    with pytest.raises(ValueError, match="no validation games"):
        model.train(inputs, np.array([0, 1]), inputs[:0], np.array([], dtype=int), 2)


@pytest.mark.parametrize("classes", [2, 3])
def test_network_beats_base_rates_on_unseen_games(tensorflow, classes):
    inputs, outcomes = sample(classes)
    trained = model.train(
        inputs[:2000], outcomes[:2000], inputs[2000:2500], outcomes[2000:2500], classes
    )
    probs = model.predict(trained, inputs[2500:])
    assert probs.shape == (500, classes)
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    rates = np.tile(base_rates(outcomes[:2000], classes), (500, 1))
    assert log_loss(probs, outcomes[2500:]) < log_loss(rates, outcomes[2500:]) - 0.1
    assert model.predict(trained, inputs[:0]).shape == (0, classes)


def test_training_is_reproducible_and_normalises_on_training_games_only(tensorflow):
    inputs, outcomes = sample(2, count=600)
    data = (inputs[:400], outcomes[:400], inputs[400:], outcomes[400:], 2)
    first, second = model.train(*data), model.train(*data)
    np.testing.assert_array_equal(model.predict(first, inputs), model.predict(second, inputs))
    np.testing.assert_allclose(first.mean, inputs[:400].mean(axis=0))
