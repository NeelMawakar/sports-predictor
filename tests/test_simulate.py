from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from predictor import __main__ as cli
from predictor import ingest, simulate
from predictor.elo import DEFAULT_PARAMS
from predictor.leagues import LEAGUES
from predictor.split import assign_splits

NBA, EPL = LEAGUES["nba"], LEAGUES["epl"]
TEAMS = list("abcd")
GAMES_PER_SEASON = 24


def season_games(seasons=(2021, 2022, 2023, 2024, 2025, 2026), league="nba", seed=0):
    """A double round robin of four teams per season, one game a day, all finished."""
    rng = np.random.default_rng(seed)
    pairs = [(h, a) for h in TEAMS for a in TEAMS if h != a] * 2
    rows = []
    for season in seasons:
        for i, (home, away) in enumerate(pairs):
            rows.append(
                {
                    "id": f"{league}-{season}-{i:02}",
                    "league_id": league,
                    "season": season,
                    "season_type": "regular",
                    "date": (date(season - 1, 10, 1) + timedelta(days=i)).isoformat(),
                    "home_team_id": home,
                    "away_team_id": away,
                    "home_score": int(rng.integers(0, 4) + (home < away)),
                    "away_score": int(rng.integers(0, 4)),
                    "neutral_site": False,
                    "status": "final",
                }
            )
    return pd.DataFrame(rows).astype({"home_score": "Int64", "away_score": "Int64"})


def team_a_wins(games, season):
    """The games with team a winning every one of the season's games."""
    games = games.copy()
    mask = (games["season"] == season).to_numpy()
    home_a = (games["home_team_id"] == "a").to_numpy()
    games.loc[mask, "home_score"] = np.where(home_a[mask], 9, 0)
    games.loc[mask, "away_score"] = np.where(home_a[mask], 0, 9)
    return games


def sim(games, league=NBA, cutoff=None, **kw):
    season = int(games["season"].max())
    cutoff = cutoff or simulate.cutoff_for(games, season, 0.5)
    kw.setdefault("simulations", 300)
    return simulate.simulate(league, games, season, cutoff, params=DEFAULT_PARAMS, **kw)


def test_same_seed_gives_the_same_table_and_another_seed_does_not():
    games = season_games()
    a, b = sim(games, seed=3).table, sim(games, seed=3).table
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["p_top"], sim(games, seed=4).table["p_top"])


@pytest.mark.parametrize("league", [NBA, EPL])
def test_title_chances_sum_to_one_and_top_chances_to_top(league):
    table = sim(season_games(), league, top=2).table
    assert table["p_title"].sum() == pytest.approx(1)
    assert table["p_top"].sum() == pytest.approx(2)
    assert table["games_left"].sum() == GAMES_PER_SEASON  # 12 games left, two teams each


def test_a_decided_season_gives_zero_and_one():
    games = team_a_wins(season_games(), 2026)
    table = sim(games, cutoff="2099-01-01", top=1).table  # nothing left to play
    assert table["games_left"].sum() == 0
    assert table.set_index("team_id")["p_title"].to_dict() == {"a": 1, "b": 0, "c": 0, "d": 0}
    assert table.set_index("team_id")["p_top"].to_dict() == {"a": 1, "b": 0, "c": 0, "d": 0}


def test_a_lead_that_cannot_be_caught_is_certain():
    # Team a won every game before the cut-off, so it leads by a distance no one can close.
    games = team_a_wins(season_games(), 2026)
    cutoff = simulate.cutoff_for(games, 2026, 0.9)
    table = sim(games, cutoff=cutoff).table.set_index("team_id")
    assert table.loc["a", "p_title"] > 0.99


def test_ties_in_points_split_the_places_evenly():
    points = np.array([10.0, 10.0, 8.0, 10.0])
    np.testing.assert_allclose(simulate.place_shares(points, 1), [1 / 3, 1 / 3, 0, 1 / 3])
    np.testing.assert_allclose(simulate.place_shares(points, 4), [1, 1, 1, 1])
    np.testing.assert_allclose(simulate.place_shares(points, 2), [2 / 3, 2 / 3, 0, 2 / 3])


def test_results_from_the_cutoff_on_do_not_change_ratings_or_simulation():
    games = season_games()
    cutoff = simulate.cutoff_for(games, 2026, 0.5)
    changed = games.copy()
    after = (changed["season"] == 2026) & (changed["date"] >= cutoff)
    changed.loc[after, "home_score"] = 0
    changed.loc[after, "away_score"] = 5
    args = (2026, cutoff, DEFAULT_PARAMS, False)
    base = simulate._remaining_probabilities(NBA, games, *args)
    other = simulate._remaining_probabilities(NBA, changed, *args)
    np.testing.assert_array_equal(base[1], other[1])
    pd.testing.assert_frame_equal(
        sim(games, cutoff=cutoff, seed=1).table, sim(changed, cutoff=cutoff, seed=1).table
    )
    # Results before the cutoff do matter.
    flipped = games.copy()
    first = (flipped["season"] == 2026).idxmax()
    flipped.loc[first, ["home_score", "away_score"]] = [0, 9]
    moved = simulate._remaining_probabilities(NBA, flipped, *args)
    assert not np.allclose(base[1], moved[1])


def test_later_seasons_and_postseason_games_are_ignored():
    games = season_games(seasons=(2021, 2022, 2023, 2024, 2025, 2026, 2027))
    cutoff = simulate.cutoff_for(games, 2026, 0.5)
    run = simulate.simulate
    base = run(NBA, games[games["season"] <= 2026], 2026, cutoff, 300, params=DEFAULT_PARAMS)
    again = run(NBA, games, 2026, cutoff, 300, params=DEFAULT_PARAMS)
    pd.testing.assert_frame_equal(base.table, again.table)
    extra = games[games["season"] == 2026].copy()
    extra["season_type"] = "postseason"
    extra["id"] += "-post"
    extra["date"] = "2026-09-01"  # after the season's last game, so after the cut-off
    padded = pd.concat([games, extra], ignore_index=True)
    more = run(NBA, padded, 2026, cutoff, 300, params=DEFAULT_PARAMS)
    pd.testing.assert_frame_equal(base.table, more.table)


def test_draws_are_simulated_and_points_are_three_one_nothing():
    games = season_games(league="epl")
    table = sim(games, EPL).table
    played = table["points"].sum()
    # 12 games are played. A draw gives 2 points in all and a win 3, so the total is 24 to 36.
    assert 24 <= played <= 36
    per_game = (table["expected_points"].sum() - played) / (table["games_left"].sum() / 2)
    assert 2.0 < per_game < 3.0  # both sides together: a draw is 2, a win is 3
    home, away = simulate.game_points(np.array([2.0, 1.0, 0.0]), np.array([0.0, 1.0, 2.0]), True)
    assert (home.tolist(), away.tolist()) == ([3, 1, 0], [0, 1, 3])


def test_real_ties_count_half_a_win_without_draws():
    home, away = simulate.game_points(np.array([1.0, 2.0]), np.array([1.0, 0.0]), False)
    assert (home.tolist(), away.tolist()) == ([0.5, 1.0], [0.5, 0.0])


def test_nothing_left_to_play_returns_the_standings():
    table = sim(season_games(), cutoff="2999-01-01", top=2).table
    assert table["games_left"].sum() == 0
    assert (table["expected_points"] == table["points"]).all()
    assert table["p_title"].sum() == pytest.approx(1)
    assert table["p_top"].sum() == pytest.approx(2)


def test_the_equal_strength_baseline_ignores_ratings():
    games = season_games()
    cutoff = simulate.cutoff_for(games, 2026, 0.5)
    _, probs = simulate._remaining_probabilities(NBA, games, 2026, cutoff, DEFAULT_PARAMS, True)
    assert (probs == 0.5).all()
    drawn = season_games(league="epl")
    args = (2026, cutoff, DEFAULT_PARAMS, True)
    _, probs = simulate._remaining_probabilities(EPL, drawn, *args)
    np.testing.assert_allclose(probs[:, 0], probs[:, 2])
    np.testing.assert_allclose(probs.sum(axis=1), 1)


def test_bad_arguments_are_refused():
    games = season_games()
    cutoff = simulate.cutoff_for(games, 2026, 0.5)
    run = simulate.simulate
    with pytest.raises(ValueError):
        run(NBA, games, 2026, cutoff, 0, params=DEFAULT_PARAMS)
    with pytest.raises(ValueError):
        run(NBA, games, 2026, cutoff, 10, top=9, params=DEFAULT_PARAMS)
    with pytest.raises(ValueError):
        run(NBA, games, 2030, cutoff, 10, params=DEFAULT_PARAMS)
    with pytest.raises(ValueError):
        simulate.cutoff_for(games, 2026, 1.0)
    assert simulate.default_top(30) == 8 and simulate.default_top(20) == 5


def test_choose_params_needs_earlier_seasons():
    with pytest.raises(ValueError):
        simulate.choose_params(NBA, season_games(seasons=(2025, 2026)), 2026)


def test_check_uses_no_test_season_and_scores_both_models(monkeypatch):
    games = season_games(seasons=range(2019, 2030))
    today = date(2029, 12, 1)
    splits = assign_splits(games, today)
    test_seasons = set(games.loc[(splits == "test").to_numpy(), "season"])
    seasons = simulate.check_seasons(games, 3, today)
    assert len(seasons) == 3 and not set(seasons) & test_seasons
    monkeypatch.setattr(simulate, "choose_params", lambda *a: DEFAULT_PARAMS)
    results = simulate.check(NBA, games, 2, simulations=50, today=today)
    assert set(results["model"]) == {"elo", "equal"}
    assert set(results["season"]) == set(simulate.check_seasons(games, 2, today))
    assert len(results) == 2 * 2 * 2 * 4  # seasons, cut-offs, models, teams
    elo = results[(results["model"] == "elo") & (results["share"] == 0.5)]
    assert elo.groupby("season")["y_title"].sum().eq(1).all()
    text = simulate.format_check(results, 50)
    assert "Elo calibration, title" in text and "baseline" in text


def test_check_with_too_few_seasons_is_refused():
    games = season_games(seasons=(2025, 2026))
    with pytest.raises(ValueError):
        simulate.check(NBA, games, today=date(2026, 12, 1))


def test_cli_simulate_needs_its_arguments(capsys):
    assert cli.main(["simulate", "--league", "nba"]) == 2
    assert "exactly one --league" in capsys.readouterr().err


def test_cli_simulate_prints_a_table(monkeypatch, capsys):
    games = season_games(seasons=range(2019, 2030))
    teams = pd.DataFrame({"id": TEAMS, "league_id": "nba", "name": TEAMS, "abbreviation": TEAMS})
    monkeypatch.setattr(ingest, "load_games", lambda raw_dir, league: (teams, games))
    monkeypatch.setattr(simulate, "choose_params", lambda *a: DEFAULT_PARAMS)
    monkeypatch.setattr(simulate, "completed_seasons", lambda *a: list(range(2019, 2029)))
    cutoff = simulate.cutoff_for(games, 2022, 0.5)
    argv = ["simulate", "--league", "nba", "--season", "2022", "--cutoff", cutoff]
    code = cli.main([*argv, "--simulations", "20"])
    out = capsys.readouterr().out
    assert code == 0 and "season 2022" in out and "title" in out
