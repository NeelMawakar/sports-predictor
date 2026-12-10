from math import erf

import numpy as np
import pandas as pd
import pytest
from test_elo import make_games
from test_pipeline import TODAY, league_data

from predictor import __main__ as cli
from predictor import bayes, ingest
from predictor.bayes import BayesParams, run_bayes
from predictor.leagues import LEAGUES

PLAIN = BayesParams(process=0.01, carry=0.5, home_advantage=0.0, prior_variance=1.0)


def team(result, name):
    return result.teams.set_index("team_id").loc[name]


def extra(row, game_id="x"):
    """One more game, with the given tuple of make_games columns."""
    return make_games([row]).assign(id=game_id)


def test_a_win_raises_the_winner_and_lowers_the_loser_and_both_become_surer():
    games = make_games([("2020-01-01", "a", "b", 2, 1, 2020, False)])
    result = run_bayes(games, False, PLAIN)
    a, b = team(result, "a"), team(result, "b")
    assert a["mean"] > 0 > b["mean"]
    assert a["mean"] == pytest.approx(-b["mean"])
    assert a["sd"] < 1 and b["sd"] < 1


def test_even_teams_differ_only_by_home_advantage():
    games = make_games(
        [
            ("2020-01-01", "a", "b", None, None, 2020, False),
            ("2020-01-01", "c", "d", None, None, 2020, True),
        ]
    )
    pregame = run_bayes(games, False, BayesParams(home_advantage=0.3)).pregame
    assert pregame.loc["g0", "diff"] == pytest.approx(0.3)
    assert pregame.loc["g0", "p_home"] > 0.5
    assert pregame.loc["g1", "p_home"] == pytest.approx(0.5)


def test_a_favourite_still_gains_from_another_win():
    games = make_games(
        [("2020-01-01", "a", "b", 3, 0, 2020, False), ("2020-01-03", "a", "b", 3, 0, 2020, False)]
    )
    result = run_bayes(games, False, PLAIN)
    first = run_bayes(games.iloc[:1], False, PLAIN)
    assert result.pregame.loc["g1", "p_home"] > 0.5  # already favoured, yet it rises again
    assert team(result, "a")["mean"] > team(first, "a")["mean"]


def test_variance_grows_while_a_team_is_idle():
    played = make_games([("2020-01-01", "a", "b", 2, 1, 2020, False)])
    later = pd.concat([played, extra(("2020-03-01", "c", "d", 1, 0, 2020, False))])
    soon, idle = run_bayes(played, False, PLAIN), run_bayes(later, False, PLAIN)
    assert team(idle, "a")["sd"] > team(soon, "a")["sd"]
    assert team(idle, "a")["mean"] == pytest.approx(team(soon, "a")["mean"])


def test_variance_shrinks_with_more_games():
    one = make_games([("2020-01-01", "a", "b", 1, 0, 2020, False)])
    three = make_games([(f"2020-01-0{day}", "a", "b", 1, 0, 2020, False) for day in (1, 2, 3)])
    assert (
        team(run_bayes(three, False, PLAIN), "a")["sd"]
        < team(run_bayes(one, False, PLAIN), "a")["sd"]
    )


def test_a_new_season_shrinks_the_mean_and_raises_the_variance():
    games = make_games(
        [("2020-01-01", "a", "b", 5, 0, 2020, False), ("2020-01-01", "c", "d", 5, 0, 2020, False)]
    )
    start = run_bayes(games, False, PLAIN)
    same_year = run_bayes(
        pd.concat([games, extra(("2020-01-01", "a", "c", None, None, 2020, False))]), False, PLAIN
    )
    new_year = run_bayes(
        pd.concat([games, extra(("2021-01-01", "a", "c", None, None, 2021, False))]), False, PLAIN
    )
    # An unplayed game changes no state, so the final listing is the state after the new season's
    # shrink: the mean halves and the variance is 0.25 * old + 0.75 * prior (prior is 1).
    assert team(new_year, "a")["mean"] == pytest.approx(0.5 * team(start, "a")["mean"])
    assert team(new_year, "a")["sd"] ** 2 == pytest.approx(
        0.25 * team(start, "a")["sd"] ** 2 + 0.75
    )
    assert team(same_year, "a")["mean"] == pytest.approx(team(start, "a")["mean"])


def test_probabilities_sum_to_one_with_and_without_draws():
    rows = [
        ("2020-01-01", "a", "b", 1, 1, 2020, False),
        ("2020-01-02", "b", "c", 2, 0, 2020, False),
        ("2020-01-03", "c", "a", None, None, 2020, True),
    ]
    for draws in (True, False):
        probs = run_bayes(make_games(rows), draws, bayes.DEFAULT_PARAMS).probabilities()
        assert probs.shape == (3, 3 if draws else 2)
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        assert (probs > 0).all()


def test_a_draw_pulls_a_favourite_down_and_a_tie_without_draws_changes_nothing():
    rows = [("2020-01-01", "a", "b", 4, 0, 2020, True), ("2020-01-02", "a", "b", 1, 1, 2020, True)]
    result = run_bayes(make_games(rows), True, PLAIN)
    after_win = run_bayes(make_games(rows[:1]), True, PLAIN)
    assert team(result, "a")["mean"] < team(after_win, "a")["mean"]
    tied = run_bayes(make_games([("2020-01-01", "a", "b", 1, 1, 2020, False)]), False, PLAIN)
    assert team(tied, "a")["mean"] == 0 and team(tied, "a")["sd"] == pytest.approx(1)


def test_unsure_teams_give_probabilities_nearer_the_middle():
    sure = bayes.outcome_probabilities(1.0, 0.0, 0.0, False)[0]
    unsure = bayes.outcome_probabilities(1.0, 3.0, 0.0, False)[0]
    assert 0.5 < unsure < sure


def test_moment_matching_agrees_with_a_numerical_posterior():
    # Home N(0.3, 0.5) and away N(-0.2, 0.8), the home side wins: compare with a grid posterior.
    grid = np.linspace(-6, 6, 1201)
    h, a = np.meshgrid(grid, grid, indexing="ij")
    cdf = np.vectorize(lambda x: 0.5 * (1 + erf(x / 2**0.5)))
    posterior = np.exp(-((h - 0.3) ** 2) / 1.0 - (a + 0.2) ** 2 / 1.6) * cdf(h - a)
    posterior /= posterior.sum()
    mean_h, mean_a = (posterior * h).sum(), (posterior * a).sum()
    var_h = (posterior * (h - mean_h) ** 2).sum()
    total = 0.5 + 0.8
    v, w = bayes._win_terms(0.5 / np.sqrt(1 + total))
    assert 0.3 + 0.5 / np.sqrt(1 + total) * v == pytest.approx(mean_h, abs=1e-3)
    assert -0.2 - 0.8 / np.sqrt(1 + total) * v == pytest.approx(mean_a, abs=1e-3)
    assert 0.5 * (1 - 0.5 / (1 + total) * w) == pytest.approx(var_h, abs=1e-3)


def games_for_leakage():
    return make_games(
        [
            ("2020-01-01", "a", "b", 2, 1, 2020, False),
            ("2020-01-02", "b", "c", 0, 1, 2020, False),
            ("2020-01-03", "a", "c", 3, 3, 2020, False),
            ("2020-01-03", "b", "a", 1, 0, 2020, False),
            ("2020-01-04", "a", "b", 1, 2, 2020, False),
            ("2021-01-05", "c", "a", 2, 0, 2021, False),
        ]
    )


@pytest.mark.parametrize("draws", [False, True])
def test_a_prediction_ignores_the_same_date_and_later_games(draws):
    games = games_for_leakage()
    before = run_bayes(games, draws, bayes.DEFAULT_PARAMS).pregame
    changed = games.copy()
    # Change both games of 2020-01-03 and everything after: the first four predictions, which
    # include both games of that date, must not move.
    for i in (2, 3, 4, 5):
        changed.loc[i, ["home_score", "away_score"]] = [0, 9]
    after = run_bayes(changed, draws, bayes.DEFAULT_PARAMS).pregame
    pd.testing.assert_frame_equal(before.iloc[:4], after.iloc[:4])
    assert not before.iloc[4:].equals(after.iloc[4:])


def test_games_on_one_date_do_not_inform_each_other():
    games = games_for_leakage()
    both = run_bayes(games, False, bayes.DEFAULT_PARAMS).pregame
    without = run_bayes(games.drop(index=3), False, bayes.DEFAULT_PARAMS).pregame
    assert both.loc["g2", "diff"] == without.loc["g2", "diff"]


def test_unplayed_games_are_predicted_but_change_nothing():
    games = games_for_leakage()
    future = pd.concat([games, extra(("2021-06-01", "a", "b", None, None, 2021, False), "z")])
    result = run_bayes(future, False, bayes.DEFAULT_PARAMS)
    assert "z" in result.pregame.index
    baseline = run_bayes(games, False, bayes.DEFAULT_PARAMS)
    assert result.pregame.loc[games["id"]].equals(baseline.pregame)


def test_tuning_never_reads_the_test_games():
    games = league_data(None, "nba")[1].sort_values(["date", "id"])
    seasons = sorted(games["season"].unique())
    split = np.where(games["season"] == seasons[-2], "validation", "train")
    split = np.where(games["season"] == seasons[-1], "test", split)
    splits = pd.Series(split, index=pd.Index(games["id"], name="id"))
    changed = games.copy()
    test = (splits == "test").to_numpy()
    changed.loc[test, ["home_score", "away_score"]] = changed.loc[
        test, ["away_score", "home_score"]
    ].to_numpy()
    assert bayes.tune_bayes(changed, False, splits) == bayes.tune_bayes(games, False, splits)


def test_report_for_a_league_and_the_command(monkeypatch, capsys):
    monkeypatch.setattr(bayes, "GRID", {"process": (0.001, 0.002)})
    monkeypatch.setattr(ingest, "load_games", league_data)
    text = bayes.run(None, ["epl"], 2)
    assert "bayes minus Elo" in text and "variance ignored" in text
    assert "calibration" in text and "±" in text and "test split is not scored" in text
    assert cli.main(["bayes", "--league", "nfl", "--folds", "2"]) == 0
    assert "nfl" in capsys.readouterr().out


def test_fold_settings_are_chosen_without_the_scored_season(monkeypatch):
    seen = []
    real = bayes.tune_bayes
    monkeypatch.setattr(bayes, "GRID", {"process": (0.001,)})

    def spy(games, has_draws, splits):
        seen.append(int(games["season"].max()))
        return real(games, has_draws, splits)

    monkeypatch.setattr(bayes, "tune_bayes", spy)
    games = league_data(None, "nfl")[1]
    results = bayes.fold_results(LEAGUES["nfl"], games, 2, TODAY)
    assert results and len(seen) == len(results)
    assert all(s < r.season for s, r in zip(seen, results, strict=True))
