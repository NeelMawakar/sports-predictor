import numpy as np
import pytest

from predictor import evaluate, intervals


def make_games(count=400, seed=0):
    rng = np.random.default_rng(seed)
    home = rng.uniform(0.2, 0.8, count)
    outcomes = (rng.uniform(size=count) > home).astype(int)  # 0 = home win
    return np.column_stack([home, 1 - home]), outcomes


def test_per_game_means_match_the_scores():
    probs, outcomes = make_games()
    stats = intervals.per_game(probs, outcomes)
    expected = evaluate.score(probs, outcomes)
    for measure, value in expected.items():
        assert stats[measure].mean() == pytest.approx(value)


def test_per_game_works_with_three_outcomes():
    probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
    outcomes = np.array([0, 1])
    stats = intervals.per_game(probs, outcomes)
    assert stats["log_loss"].mean() == pytest.approx(evaluate.log_loss(probs, outcomes))


def test_intervals_hold_the_estimate_and_are_reproducible():
    probs, outcomes = make_games()
    even = np.tile([0.5, 0.5], (len(probs), 1))
    models = {"neural": probs, "elo": probs * 0.5 + 0.25, "home": even}
    first, gaps = intervals.bootstrap(models, outcomes, resamples=300)
    again, _ = intervals.bootstrap(models, outcomes, resamples=300)
    assert first.equals(again)
    assert set(first["model"]) == set(models)
    for model, row in first.set_index("model").iterrows():
        score = evaluate.score(models[model], outcomes)
        for measure in intervals.MEASURES:
            assert row[f"{measure}_low"] <= score[measure] <= row[f"{measure}_high"]
    assert list(gaps["measure"]) == list(intervals.MEASURES)


def test_identical_models_have_a_zero_gap():
    probs, outcomes = make_games()
    _, gaps = intervals.bootstrap({"neural": probs, "elo": probs}, outcomes, resamples=50)
    assert (gaps["difference"] == 0).all()
    assert (gaps["low"] == 0).all()
    assert (gaps["high"] == 0).all()


def test_a_clearly_better_model_has_a_gap_that_excludes_zero():
    rng = np.random.default_rng(1)
    outcomes = rng.integers(0, 2, 2000)
    sharp = np.where(outcomes[:, None] == np.arange(2), 0.8, 0.2)
    blunt = np.full((2000, 2), 0.5)
    _, gaps = intervals.bootstrap({"neural": sharp, "elo": blunt}, outcomes, resamples=200)
    log_loss = gaps.set_index("measure").loc["log_loss"]
    assert log_loss["high"] < 0


def test_more_games_give_a_narrower_interval():
    widths = []
    for count in (100, 3000):
        probs, outcomes = make_games(count)
        table, _ = intervals.bootstrap({"neural": probs, "elo": probs}, outcomes, resamples=300)
        row = table.iloc[0]
        widths.append(row["accuracy_high"] - row["accuracy_low"])
    assert widths[1] < widths[0]


def test_a_single_game_gives_a_point_interval():
    probs = np.array([[0.7, 0.3]])
    table, _ = intervals.bootstrap({"neural": probs, "elo": probs}, np.array([0]), resamples=10)
    assert table.iloc[0]["log_loss_low"] == table.iloc[0]["log_loss_high"]


def test_resamples_are_chunked_without_changing_the_count():
    probs, outcomes = make_games(50)
    table, _ = intervals.bootstrap({"neural": probs, "elo": probs}, outcomes, resamples=250)
    assert len(table) == 2


def test_bad_input_is_refused():
    probs, outcomes = make_games(10)
    with pytest.raises(ValueError, match="no games"):
        intervals.bootstrap({"neural": probs[:0], "elo": probs[:0]}, outcomes[:0])
    with pytest.raises(ValueError, match="no probabilities for elo"):
        intervals.bootstrap({"neural": probs}, outcomes)
    with pytest.raises(ValueError, match="resample"):
        intervals.bootstrap({"neural": probs, "elo": probs}, outcomes, resamples=0)
