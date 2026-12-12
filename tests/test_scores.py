from datetime import date

import numpy as np
import pandas as pd
import pytest

from predictor import __main__ as cli
from predictor import scores
from predictor.leagues import LEAGUES

TEAMS = ["A", "B", "C", "D", "E", "F"]
ATTACK = np.array([0.4, 0.2, 0.0, -0.1, -0.2, -0.3])
DEFENCE = np.array([0.3, 0.1, 0.0, 0.0, -0.1, -0.3])


def simulate(seasons=4, seed=0, attack=ATTACK, defence=DEFENCE, home=0.3, base=0.2):
    """Double round robin per season with Poisson goals from known strengths."""
    rng = np.random.default_rng(seed)
    rows = []
    for season in range(1, seasons + 1):
        day = 0
        for i, h in enumerate(TEAMS):
            for j, a in enumerate(TEAMS):
                if i == j:
                    continue
                lam_h = np.exp(base + home + attack[i] - defence[j])
                lam_a = np.exp(base + attack[j] - defence[i])
                date = (pd.Timestamp(f"{2000 + season}-08-01") + pd.Timedelta(days=day)).date()
                rows.append(
                    {
                        "id": f"{season}-{i}-{j}",
                        "season": 2000 + season,
                        "date": date.isoformat(),
                        "home_team_id": h,
                        "away_team_id": a,
                        "home_score": int(rng.poisson(lam_h)),
                        "away_score": int(rng.poisson(lam_a)),
                        "neutral_site": 0,
                        "status": "final",
                    }
                )
                day += 3
    return pd.DataFrame(rows)


def test_recovers_strengths_and_home_advantage():
    games = simulate(seasons=150, seed=1)
    fitted = scores.fit(games, "2100-01-01", half_life=1e6)
    # Only differences are identified; compare centred values.
    est_a = fitted.attack - fitted.attack.mean()
    est_d = fitted.defence - fitted.defence.mean()
    assert np.abs(est_a - (ATTACK - ATTACK.mean())).max() < 0.1
    assert np.abs(est_d - (DEFENCE - DEFENCE.mean())).max() < 0.1
    assert fitted.home_advantage == pytest.approx(0.3, abs=0.05)
    assert abs(fitted.rho) < 0.05  # the simulated goals are independent Poissons


def test_rho_stays_within_its_bound():
    fitted = scores.fit(simulate(seasons=2, seed=2), "2100-01-01", half_life=1e6)
    assert abs(fitted.rho) <= scores.RHO_BOUND


def test_gradient_matches_finite_differences():
    games = simulate(seasons=2, seed=3)
    rng = np.random.default_rng(0)
    idx = {t: i for i, t in enumerate(TEAMS)}
    h = games["home_team_id"].map(idx).to_numpy()
    a = games["away_team_id"].map(idx).to_numpy()
    hg = games["home_score"].to_numpy(float)
    ag = games["away_score"].to_numpy(float)
    neutral = np.zeros(len(games))
    w = rng.uniform(0.2, 1.0, len(games))
    theta = rng.normal(0, 0.1, 3 + 12)
    _, grad = scores._objective(theta, h, a, hg, ag, neutral, w, 6)
    for k in range(len(theta)):
        step = np.zeros_like(theta)
        step[k] = 1e-6
        up = scores._objective(theta + step, h, a, hg, ag, neutral, w, 6)[0]
        down = scores._objective(theta - step, h, a, hg, ag, neutral, w, 6)[0]
        assert grad[k] == pytest.approx((up - down) / 2e-6, rel=1e-4, abs=1e-5)


def test_probabilities_sum_to_one():
    games = simulate(seed=4)
    fitted = scores.fit(games, "2005-01-01", half_life=365)
    grids = scores.score_grids(fitted, games)
    assert grids.shape == (len(games), 11, 11)
    assert (grids >= 0).all()
    assert grids.sum(axis=(1, 2)) == pytest.approx(1.0)
    probs = scores.predict(fitted, games)
    assert probs.sum(axis=1) == pytest.approx(1.0)
    assert (probs >= 0).all()


def test_extreme_goal_rates_never_give_negative_probabilities():
    games = simulate(seed=4)
    fitted = scores.fit(games, "2005-01-01", half_life=365)
    extreme = fitted._replace(base=2.0, rho=0.2) if hasattr(fitted, "_replace") else None
    if extreme is None:
        import dataclasses

        extreme = dataclasses.replace(fitted, base=2.0, rho=0.2)
    grids = scores.score_grids(extreme, games)
    assert (grids >= 0).all()
    assert grids.sum(axis=(1, 2)) == pytest.approx(1.0)


def test_stronger_home_side_is_favoured():
    games = simulate(seasons=20, seed=5)
    fitted = scores.fit(games, "2100-01-01", half_life=1e6)
    match = pd.DataFrame(
        {"home_team_id": ["A", "F"], "away_team_id": ["F", "A"], "neutral_site": [0, 0]}
    )
    probs = scores.predict(fitted, match)
    assert probs[0, 0] > probs[0, 2]
    assert probs[1, 2] > probs[1, 0]


def test_grid_truncation_renormalises_and_loses_little_mass():
    games = simulate(seed=6)
    fitted = scores.fit(games, "2005-01-01", half_life=365)
    small = scores.score_grids(fitted, games.head(5), max_goals=2)
    assert small.shape == (5, 3, 3)
    assert small.sum(axis=(1, 2)) == pytest.approx(1.0)
    big = scores.score_grids(fitted, games.head(5), max_goals=10)
    wide = scores.score_grids(fitted, games.head(5), max_goals=20)
    assert np.abs(big - wide[:, :11, :11]).max() < 1e-3


def test_unseen_team_gets_average_strength():
    fitted = scores.fit(simulate(seed=7), "2005-01-01", half_life=365)
    new = pd.DataFrame({"home_team_id": ["NEW"], "away_team_id": ["OTHER"], "neutral_site": [0]})
    probs = scores.predict(fitted, new)
    assert probs.sum() == pytest.approx(1.0)
    assert probs[0, 0] > probs[0, 2]  # home advantage only
    mixed = pd.DataFrame({"home_team_id": ["A"], "away_team_id": ["NEW"], "neutral_site": [0]})
    assert scores.predict(fitted, mixed).sum() == pytest.approx(1.0)


def test_neutral_site_removes_home_advantage():
    fitted = scores.fit(simulate(seed=8), "2005-01-01", half_life=365)
    match = pd.DataFrame({"home_team_id": ["C"], "away_team_id": ["D"], "neutral_site": [1]})
    swapped = pd.DataFrame({"home_team_id": ["D"], "away_team_id": ["C"], "neutral_site": [1]})
    p, q = scores.predict(fitted, match)[0], scores.predict(fitted, swapped)[0]
    assert p[0] == pytest.approx(q[2], abs=1e-9)


def test_later_results_do_not_change_earlier_predictions():
    games = simulate(seasons=4, seed=9)
    cutoff = "2003-08-01"
    later = games["date"] >= cutoff
    altered = games.copy()
    altered.loc[later, "home_score"] = 7
    altered.loc[later, "away_score"] = 0
    target = games[later].head(10)
    before = scores.predict(scores.fit(games, cutoff, 365), target)
    after = scores.predict(scores.fit(altered, cutoff, 365), target)
    assert np.array_equal(before, after)


def test_cutoff_excludes_unplayed_games_and_bad_input_is_rejected():
    games = simulate(seasons=2, seed=10)
    games["home_score"] = games["home_score"].astype(object)
    games["away_score"] = games["away_score"].astype(object)
    games.loc[games.index[:5], ["status", "home_score", "away_score"]] = ["scheduled", None, None]
    fitted = scores.fit(games, "2002-01-01", half_life=365)
    expected = ((games["date"] < "2002-01-01") & (games["status"] == "final")).sum()
    assert fitted.games == expected
    with pytest.raises(ValueError):
        scores.fit(games, "1990-01-01", 365)
    with pytest.raises(ValueError):
        scores.fit(games, "2002-01-01", 0)


def test_shorter_half_life_follows_recent_form():
    old = simulate(seasons=3, seed=11, attack=np.array([1.0, 0, 0, 0, 0, -1.0]))
    new = simulate(seasons=1, seed=12, attack=np.array([-1.0, 0, 0, 0, 0, 1.0]))
    new["date"] = (pd.to_datetime(new["date"]) + pd.DateOffset(years=3)).dt.date.astype(str)
    both = pd.concat([old, new], ignore_index=True)
    short = scores.fit(both, "2005-06-01", half_life=60)
    long = scores.fit(both, "2005-06-01", half_life=1e6)
    a = short.teams.index("A")
    assert short.attack[a] < long.attack[a]


def test_choose_half_life_uses_only_earlier_dates():
    games = simulate(seasons=4, seed=13)
    pick = scores.choose_half_life(games, 2003)
    assert pick in scores.HALF_LIVES
    altered = games.copy()
    altered.loc[altered["season"] == 2004, "home_score"] = 9
    assert scores.choose_half_life(altered, 2003) == pick


def test_cli_parses_and_high_scoring_league_is_rejected():
    args = cli.parse_args(["scores", "--folds", "2"])
    assert (args.command, args.folds, args.league) == ("scores", 2, ["epl"])
    assert cli.parse_args(["scores", "--league", "nhl", "mlb"]).league == ["nhl", "mlb"]
    with pytest.raises(SystemExit):
        cli.parse_args(["scores", "--league", "nba"])
    with pytest.raises(ValueError):
        scores.compare(LEAGUES["nba"], simulate(), 1)


def no_tie_games(seed=1, seasons=4):
    """Poisson scores where a tie is settled by one extra goal for a random side, as in overtime."""
    games = simulate(seasons=seasons, seed=seed)
    rng = np.random.default_rng(seed)
    tied = (games["home_score"] == games["away_score"]).to_numpy()
    home_wins = rng.random(len(games)) < 0.5
    games.loc[tied & home_wins, "home_score"] += 1
    games.loc[tied & ~home_wins, "away_score"] += 1
    return games


def test_without_draws_probabilities_are_two_columns_and_ties_follow_scoring_rates():
    games = no_tie_games()
    fitted = scores.fit(games, "2005-01-01", 365.0, correction=False)
    probs = scores.predict(fitted, games.head(20), draws=False)
    assert probs.shape == (20, 2)
    assert np.allclose(probs.sum(axis=1), 1)
    three = scores.predict(fitted, games.head(20))
    lam_h, lam_a = scores._rates(fitted, games.head(20))
    expected = three[:, 0] + three[:, 1] * lam_h / (lam_h + lam_a)
    assert np.allclose(probs[:, 0], expected)
    # The split favours the side that scores more, so it never gives the home side less than half
    # of the tie mass when it has the higher rate.
    stronger = lam_h > lam_a
    assert np.all(probs[stronger, 0] >= three[stronger, 0] + three[stronger, 1] / 2 - 1e-12)


def test_correction_off_keeps_rho_zero_and_gradient_still_matches():
    games = no_tie_games()
    assert scores.fit(games, "2005-01-01", 365.0, correction=False).rho == 0.0
    assert scores.fit(games, "2005-01-01", 365.0, correction=True).rho != 0.0
    used = games[games["date"] < "2003-01-01"]
    teams = sorted(TEAMS)
    h = used["home_team_id"].map(teams.index).to_numpy()
    a = used["away_team_id"].map(teams.index).to_numpy()
    args = (
        h, a, used["home_score"].to_numpy(float), used["away_score"].to_numpy(float),
        np.zeros(len(used)), np.ones(len(used)), len(teams), False,
    )  # fmt: skip
    theta = np.random.default_rng(3).normal(0, 0.1, 3 + 2 * len(teams))
    _, grad = scores._objective(theta, *args)
    assert grad[2] == 0.0
    for i in (0, 1, 5):
        step = np.zeros_like(theta)
        step[i] = 1e-6
        numeric = (
            scores._objective(theta + step, *args)[0] - scores._objective(theta - step, *args)[0]
        ) / 2e-6
        assert numeric == pytest.approx(grad[i], rel=1e-4, abs=1e-6)


def test_compare_for_a_league_without_draws_scores_two_class_probabilities():
    games = no_tie_games(seasons=8)
    games["season_type"] = "regular"
    # Eight seasons: three test, one validation, four of history.
    rows = scores.compare(LEAGUES["nhl"], games, 1, today=date(2010, 1, 1))
    assert set(rows["model"]) == {"poisson", "elo", "home"}
    assert (rows["games"] > 0).all()
    assert np.isfinite(rows["log_loss"]).all()
    assert rows.loc[rows["model"] == "poisson", "half_life"].notna().all()


def test_choose_half_life_without_draws_uses_only_earlier_dates():
    games = no_tie_games()
    pick = scores.choose_half_life(games, 2003, draws=False)
    altered = games.copy()
    altered.loc[altered["season"] >= 2004, ["home_score", "away_score"]] = 0
    assert scores.choose_half_life(altered, 2003, draws=False) == pick


def test_summarise_lists_every_model():
    rows = [
        {
            "league_id": "epl",
            "season": 2024,
            "model": model,
            "games": 10,
            "half_life": half,
            "accuracy": 0.5,
            "log_loss": 1.0,
            "brier": 0.6,
        }
        for model, half in (("dixon-coles", 365.0), ("elo", np.nan), ("home", np.nan))
    ]
    text = scores.summarise(pd.DataFrame(rows))
    assert "dixon-coles" in text and "elo" in text and "365d" in text


def test_tied_finals_are_left_out_when_choosing_without_draws():
    games = no_tie_games()
    pick = scores.choose_half_life(games, 2003, draws=False)
    extra = games[games["season"] == 2003].head(5).copy()
    extra["id"] = [f"tie-{i}" for i in range(5)]
    extra["home_score"] = extra["away_score"] = 3
    both = pd.concat([games, extra], ignore_index=True)
    assert scores.choose_half_life(both, 2003, draws=False) == pick
    held = both[(both["season"] == 2003) & (both["home_score"] != both["away_score"])]
    assert set(scores._outcomes(held, draws=False)) <= {0, 1}
