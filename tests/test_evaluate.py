import math

import numpy as np
import pandas as pd
import pytest

from predictor.evaluate import base_rates, calibration, outcome_classes, score


def test_outcome_classes():
    games = pd.DataFrame(
        {
            "home_score": pd.array([2, 1, 1, None], dtype="Int64"),
            "away_score": pd.array([1, 2, 1, None], dtype="Int64"),
            "status": ["final", "final", "final", "scheduled"],
        }
    )
    assert outcome_classes(games, has_draws=True).tolist() == [0, 2, 1, -1]
    assert outcome_classes(games, has_draws=False).tolist() == [0, 1, -1, -1]


def test_score_matches_hand_computed_values():
    probs = np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6], [0.1, 0.8, 0.1]])
    result = score(probs, np.array([0, 2, 0]))
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["log_loss"] == pytest.approx(-math.log(0.5 * 0.6 * 0.1) / 3)
    # (.25+.09+.04) + (.04+.04+.16) + (.81+.64+.01)
    assert result["brier"] == pytest.approx((0.38 + 0.24 + 1.46) / 3)


def test_two_class_brier_counts_both_classes():
    assert score(np.array([[0.7, 0.3]]), np.array([0]))["brier"] == pytest.approx(0.18)


def test_certain_and_wrong_has_finite_log_loss():
    assert math.isfinite(score(np.array([[0.0, 1.0]]), np.array([0]))["log_loss"])


def test_scoring_nothing_is_an_error():
    with pytest.raises(ValueError):
        score(np.empty((0, 2)), np.array([], dtype=int))


def test_base_rates_include_classes_that_never_happened():
    assert base_rates(np.array([0, 0, 2, 0]), 3).tolist() == [0.75, 0, 0.25]


def test_calibration_omits_empty_buckets():
    result = calibration(np.array([0.61, 0.69, 0.05, 1.0]), np.array([True, False, False, True]))
    assert result["bucket_low"].tolist() == [0.0, 0.6, 0.9]
    assert result["bucket_high"].tolist() == [0.1, 0.7, 1.0]
    assert result["mean_predicted"].tolist() == pytest.approx([0.05, 0.65, 1.0])
    assert result["observed"].tolist() == [0, 0.5, 1]
    assert result["games"].tolist() == [1, 2, 1]
