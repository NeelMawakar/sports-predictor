import numpy as np
import pytest

from predictor.explain import effects, top_reasons


def logistic(weights):
    """A stand-in network: home-win probability is a logistic function of a weighted sum."""

    def predict(rows):
        home = 1 / (1 + np.exp(-(rows @ weights)))
        return np.column_stack([home, 1 - home])

    return predict


def test_an_input_at_its_typical_value_has_no_effect():
    inputs = np.array([[0.0, 5.0], [1.0, 5.0]])
    shifts = effects(logistic(np.array([1.0, 0.5])), inputs, typical=np.array([0.0, 5.0]))
    assert shifts[0].tolist() == [0.0, 0.0]
    assert shifts[1, 0] > 0 and shifts[1, 1] == 0.0


def test_the_sign_follows_the_side_the_input_favours():
    inputs = np.array([[2.0, -2.0]])
    shifts = effects(logistic(np.array([1.0, 1.0])), inputs, typical=np.zeros(2))
    assert shifts[0, 0] > 0 > shifts[0, 1]
    assert shifts[0, 0] == pytest.approx(-shifts[0, 1])


def test_the_inputs_given_are_not_changed():
    inputs = np.array([[1.0, 2.0]])
    effects(logistic(np.ones(2)), inputs, typical=np.zeros(2))
    assert inputs.tolist() == [[1.0, 2.0]]


def test_no_games_give_no_effects():
    assert effects(logistic(np.ones(2)), np.empty((0, 2)), np.zeros(2)).shape == (0, 2)


def test_typical_values_must_match_the_columns():
    with pytest.raises(ValueError):
        effects(logistic(np.ones(2)), np.ones((1, 2)), np.zeros(3))


def test_top_reasons_keep_the_largest_by_size_in_order():
    shifts = np.array([[0.02, -0.30, 0.10, 0.0]])
    reasons = top_reasons(["g1"], shifts, ["a", "b", "c", "d"], top=2)
    assert reasons[["rank", "feature", "effect"]].values.tolist() == [
        [1, "b", -0.30],
        [2, "c", 0.10],
    ]


def test_top_reasons_skip_tiny_effects_and_keep_ranks_consecutive():
    shifts = np.array([[0.001, 0.2, -0.0001], [0.0, 0.0, 0.0]])
    reasons = top_reasons(["g1", "g2"], shifts, ["a", "b", "c"])
    assert reasons[["game_id", "rank", "feature"]].values.tolist() == [["g1", 1, "b"]]


def test_top_reasons_check_shapes():
    with pytest.raises(ValueError):
        top_reasons(["g1"], np.zeros((2, 2)), ["a", "b"])
