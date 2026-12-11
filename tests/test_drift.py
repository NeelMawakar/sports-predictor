import sqlite3
from contextlib import closing

import numpy as np
import pytest

from predictor import drift
from predictor.__main__ import main


def test_threshold_grows_with_the_number_of_windows():
    assert drift.threshold_for(1) == pytest.approx(1.96, abs=0.01)
    assert drift.threshold_for(100) > drift.threshold_for(10) > drift.threshold_for(1)
    with pytest.raises(ValueError):
        drift.threshold_for(0)


def test_window_z_is_zero_when_wins_match_the_forecast_and_signed():
    p = np.full(4, 0.5)
    assert drift.window_z(p, np.array([1.0, 1.0, 0.0, 0.0])) == 0.0
    assert drift.window_z(p, np.ones(4)) > 0 > drift.window_z(p, np.zeros(4))
    assert drift.window_z(p, np.ones(4)) == pytest.approx(2)  # 2 surplus / sd 1
    with pytest.raises(ValueError):
        drift.window_z(np.ones(3), np.ones(3))


def test_split_windows_keeps_a_long_remainder_and_folds_a_short_one():
    assert [(c.start, c.stop) for c in drift.split_windows(250, 100)] == [
        (0, 100),
        (100, 200),
        (200, 250),
    ]
    assert [(c.start, c.stop) for c in drift.split_windows(240, 100)] == [(0, 100), (100, 240)]
    assert drift.split_windows(99, 100) == [slice(0, 99)]
    assert drift.split_windows(49, 100) == []
    with pytest.raises(ValueError):
        drift.split_windows(10, 1)


def synthetic(seed, games=1500, shift=0.0, start=None):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.3, 0.8, games)
    true = p.copy()
    if shift:
        true[start:] = np.clip(true[start:] + shift, 0, 1)
    won = (rng.random(games) < true).astype(float)
    seasons = np.repeat([1, 2, 3], games // 3)
    dates = [f"2024-01-{1 + i % 28:02d}" for i in range(games)]
    return seasons, dates, p, won


def test_calibrated_probabilities_rarely_flag():
    flagged = sum(
        any(w.flagged for w in drift.check_league("x", *synthetic(seed)).windows)
        for seed in range(200)
    )
    assert flagged / 200 < 0.12  # nominal 5%, with room for 200 draws


def test_a_late_shift_is_flagged_in_the_windows_after_it():
    result = drift.check_league("x", *synthetic(1, shift=-0.2, start=1000))
    flagged = [i for i, w in enumerate(result.windows) if w.flagged]
    assert flagged and min(flagged) >= 8  # windows 0-7 end before game 1000 at most
    assert all(w.observed < w.predicted for w in result.windows if w.flagged)


def test_seasons_get_their_own_windows():
    seasons, dates, p, won = synthetic(2)
    result = drift.check_league("x", seasons, dates, p, won, window=100)
    assert {w.season for w in result.windows} == {1, 2, 3}
    assert all(w.games >= 100 for w in result.windows)
    assert drift.check_league("x", seasons, dates, p, won, window=10_000).windows == []
    assert len(drift.check_league("x", seasons, dates, p, won, window=1000).windows) == 3


def make_db(path, games):
    """games: (season, date, home_score, away_score, split, p_home, has_draws)."""
    with closing(sqlite3.connect(path)) as db:
        db.executescript(
            "CREATE TABLE leagues (id TEXT, has_draws INTEGER);"
            "CREATE TABLE games (id TEXT, league_id TEXT, season INT, date TEXT, home_score INT,"
            " away_score INT, status TEXT);"
            "CREATE TABLE predictions (game_id TEXT, split TEXT, p_home REAL);"
            "INSERT INTO leagues VALUES ('a', 0), ('b', 1);"
        )
        for i, (league, season, date, hs, as_, split, p) in enumerate(games):
            status = "final" if hs is not None else "scheduled"
            db.execute(
                "INSERT INTO games VALUES (?,?,?,?,?,?,?)",
                (f"g{i}", league, season, date, hs, as_, status),
            )
            db.execute("INSERT INTO predictions VALUES (?,?,?)", (f"g{i}", split, p))
        db.commit()


def test_read_league_uses_final_test_games_and_skips_unclassed_ties(tmp_path):
    path = tmp_path / "p.db"
    make_db(
        path,
        [
            ("a", 1, "2024-01-02", 5, 3, "test", 0.6),
            ("a", 1, "2024-01-01", 2, 4, "test", 0.4),
            ("a", 1, "2024-01-03", 3, 3, "test", 0.5),  # tie, no draw class: skipped
            ("a", 1, "2024-01-04", None, None, "upcoming", 0.5),
            ("b", 1, "2024-01-03", 1, 1, "test", 0.3),  # draw is a class here: kept, not a home win
        ],
    )
    seasons, dates, p, won = drift.read_league(path, "a")
    assert dates == ["2024-01-01", "2024-01-02"] and won.tolist() == [0.0, 1.0]
    assert drift.read_league(path, "b")[3].tolist() == [0.0]


def test_run_and_cli_messages(tmp_path, capsys):
    with pytest.raises(FileNotFoundError):
        drift.run(tmp_path / "none.db", ["a"])
    path = tmp_path / "p.db"
    make_db(
        path,
        [
            ("a", 1, f"2024-01-{1 + i % 28:02d}", 3 if i % 10 else 0, 1, "test", 0.9)
            for i in range(100)
        ],
    )
    with pytest.raises(ValueError, match="no test predictions for b"):
        drift.run(path, ["b"])
    text = drift.run(path, ["a"])
    assert "a: 1 windows, 0 flagged" in text
    nba = tmp_path / "nba.db"
    make_db(nba, [("nba", 1, "2024-01-01", 3, 1, "test", 0.6)] * 4)
    assert main(["drift", "--db", str(tmp_path / "none.db")]) == 1
    assert "run `predictor build`" in capsys.readouterr().err
    assert main(["drift", "--db", str(nba), "--league", "nba", "--window", "1"]) == 1
    assert "at least 2" in capsys.readouterr().err
    (tmp_path / "bad.db").write_text("not a database")
    assert main(["drift", "--db", str(tmp_path / "bad.db")]) == 1
