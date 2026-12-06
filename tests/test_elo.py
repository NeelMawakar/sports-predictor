import math

import numpy as np
import pandas as pd
import pytest

from predictor import elo
from predictor.elo import EloParams, elo_probabilities, run_elo, tune_elo
from predictor.evaluate import outcome_classes

PLAIN = EloParams(k=20, home_advantage=0, margin_weight=0, season_regression=0.5)
COLUMNS = [
    "date", "home_team_id", "away_team_id", "home_score", "away_score", "season", "neutral_site",
]  # fmt: skip


def make_games(rows):
    """Games from tuples of COLUMNS. Games without scores are scheduled."""
    games = pd.DataFrame(rows, columns=COLUMNS)
    games = games.astype({"home_score": "Int64", "away_score": "Int64"})
    games["status"] = np.where(games["home_score"].isna(), "scheduled", "final")
    games.insert(0, "id", [f"g{i}" for i in range(len(games))])
    return games


def latest(result):
    return result.history.groupby("team_id")["elo"].last().to_dict()


def test_even_win_moves_half_of_k():
    result = run_elo(make_games([("2020-01-01", "a", "b", 2, 1, 2020, False)]), False, PLAIN)
    assert result.pregame.loc["g0"].tolist() == [1500, 1500, 0]
    assert latest(result) == {"a": 1510, "b": 1490}


def test_home_advantage_applies_unless_neutral():
    params = EloParams(k=20, home_advantage=100, margin_weight=0)
    games = make_games(
        [("2020-01-01", "a", "b", 1, 1, 2020, False), ("2020-01-01", "c", "d", 1, 1, 2020, True)]
    )
    result = run_elo(games, True, params)
    assert result.pregame["diff"].tolist() == [100, 0]
    # A 100-point favourite is expected to score 0.640065, so a draw costs 20 * 0.140065.
    assert latest(result)["a"] == pytest.approx(1500 - 2.8013, abs=1e-4)
    assert latest(result)["c"] == 1500


def test_margin_multiplier():
    params = EloParams(k=20, home_advantage=0, margin_weight=0.5)
    result = run_elo(make_games([("2020-01-01", "a", "b", 10, 0, 2020, False)]), False, params)
    assert latest(result)["a"] == pytest.approx(1500 + 10 * (1 + 0.5 * math.log(10)))


def test_margin_multiplier_is_smaller_for_favourites():
    params = EloParams(k=20, margin_weight=0)
    # Expected scores are 10/11 and 1/11, and the multipliers 2.2 / 2.6 and 2.2 / 1.8.
    assert elo.rating_change(400, 3, params) == pytest.approx(20 * 2.2 / 2.6 / 11)
    assert elo.rating_change(-400, 3, params) == pytest.approx(20 * 2.2 / 1.8 * 10 / 11)


def test_ratings_regress_between_seasons_once():
    games = make_games(
        [
            ("2020-01-01", "a", "b", 2, 1, 2020, False),
            ("2020-01-05", "a", "b", None, None, 2020, False),
            ("2020-10-01", "a", "b", None, None, 2021, False),
            ("2020-10-02", "a", "b", None, None, 2021, False),
        ]
    )
    pregame = run_elo(games, False, PLAIN).pregame
    assert pregame["home_elo"].tolist() == [1500, 1510, 1505, 1505]
    assert pregame["away_elo"].tolist() == [1500, 1490, 1495, 1495]


def test_doubleheader_games_start_from_the_same_ratings():
    games = make_games(
        [
            ("2020-01-01", "a", "b", 2, 1, 2020, False),
            ("2020-01-01", "a", "b", 5, 1, 2020, False),
            ("2020-01-02", "a", "b", None, None, 2020, False),
        ]
    )
    result = run_elo(games, False, PLAIN)
    assert result.pregame["home_elo"].tolist() == [1500, 1500, 1520]
    ratings = result.history.set_index(["team_id", "game_id"])["elo"].to_dict()
    assert ratings == {("a", "g0"): 1520, ("a", "g1"): 1520, ("b", "g0"): 1480, ("b", "g1"): 1480}


def test_result_keeps_the_input_order():
    games = make_games(
        [("2020-01-02", "a", "b", 2, 1, 2020, False), ("2020-01-01", "a", "b", 2, 1, 2020, False)]
    )
    pregame = run_elo(games, False, PLAIN).pregame
    assert pregame.index.tolist() == ["g0", "g1"]
    assert pregame["home_elo"].tolist() == [1510, 1500]


def test_two_way_probability_is_the_expected_score():
    games = make_games([("2020-01-01", "a", "b", 2, 1, 2020, False)])
    result = run_elo(games, False, EloParams(home_advantage=400))
    probs = elo_probabilities(result, np.array([0]), np.array([False]))
    assert probs[0] == pytest.approx([10 / 11, 1 / 11])


def draw_league(count):
    """An Elo result with random differences, and outcomes drawn from known probabilities."""
    rng = np.random.default_rng(0)
    diff = rng.normal(0, 150, count)
    logits = np.column_stack([np.zeros(count), -0.4 - 1.0 * diff / 400, -0.2 - 2.5 * diff / 400])
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    uniform = rng.random(count)
    outcomes = (uniform > probs[:, 0]).astype(int) + (uniform > probs[:, :2].sum(axis=1))
    return elo.EloResult(pd.DataFrame({"diff": diff}), pd.DataFrame(), True), outcomes, probs


def test_draw_mapping_recovers_known_probabilities():
    result, outcomes, probs = draw_league(6000)
    fitted = elo_probabilities(result, outcomes, np.ones(len(outcomes), dtype=bool))
    assert fitted.sum(axis=1) == pytest.approx(1)
    assert np.abs(fitted - probs).mean() < 0.02


def test_draw_mapping_ignores_games_outside_training():
    result, outcomes, _ = draw_league(1000)
    training = np.arange(1000) < 600
    changed = np.where(training, outcomes, 2 - outcomes)
    np.testing.assert_array_equal(
        elo_probabilities(result, outcomes, training), elo_probabilities(result, changed, training)
    )


def test_tuning_lowers_log_loss_and_never_sees_the_test_split():
    rng = np.random.default_rng(1)
    rows = []
    for season in (2019, 2020, 2021):
        for day in range(90):
            home, away = rng.choice(list("abcdef"), 2, replace=False)
            date = str(np.datetime64(f"{season}-01-01") + np.timedelta64(day, "D"))
            rows.append((date, home, away, 3 if rng.random() < 0.7 else 1, 2, season, False))
    games = make_games(rows)
    names = {2019: "train", 2020: "validation", 2021: "test"}
    splits = pd.Series(games["season"].map(names).to_numpy(), index=games["id"])
    best = tune_elo(games, False, splits)

    known = games[games["season"] < 2021]
    outcomes = outcome_classes(known, False)

    def loss(params):
        probs = elo_probabilities(run_elo(known, False, params), outcomes, outcomes >= 0)
        return elo.log_loss(probs, outcomes)

    assert loss(best) < loss(elo.DEFAULT_PARAMS)

    changed = games.copy()
    changed.loc[changed["season"] == 2021, "home_score"] = 0
    changed.loc[changed["season"] == 2021, "away_score"] = 50
    assert tune_elo(changed, False, splits) == best
