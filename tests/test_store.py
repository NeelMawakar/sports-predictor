import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from predictor import store
from predictor.store import StoreError, write_database


@pytest.fixture
def tables():
    games = pd.DataFrame(
        {
            "id": ["nba-1", "nba-2"],
            "league_id": "nba",
            "season": 2027,
            "season_type": "regular",
            "date": ["2026-12-05", "2026-12-07"],
            "home_team_id": ["nba-bos", "nba-chi"],
            "away_team_id": ["nba-chi", "nba-bos"],
            "home_score": pd.array([110, None], dtype="Int64"),
            "away_score": pd.array([100, None], dtype="Int64"),
            "neutral_site": [True, False],
            "status": ["final", "scheduled"],
        }
    )
    return {
        "leagues": pd.DataFrame(
            {"id": ["nba"], "name": ["NBA"], "sport": ["Basketball"], "has_draws": [False]}
        ),
        "teams": pd.DataFrame(
            {
                "id": ["nba-bos", "nba-chi"],
                "league_id": "nba",
                "name": ["Boston Celtics", "Chicago Bulls"],
                "abbreviation": ["BOS", "CHI"],
            }
        ),
        "games": games,
        "predictions": pd.DataFrame(
            {"game_id": ["nba-2"], "split": "upcoming", "p_home": 0.6, "p_draw": 0.0, "p_away": 0.4}
        ),
        "ratings": pd.DataFrame(
            {"team_id": ["nba-bos"], "game_id": "nba-1", "date": "2026-12-05", "elo": 1510.0}
        ),
        "metrics": pd.DataFrame(
            {
                "league_id": ["nba"],
                "model": "elo",
                "games": 10,
                "accuracy": 0.6,
                "log_loss": 0.65,
                "brier": 0.4,
                "accuracy_low": 0.5,
                "accuracy_high": 0.7,
                "log_loss_low": 0.6,
                "log_loss_high": 0.7,
                "brier_low": 0.35,
                "brier_high": 0.45,
            }
        ),
        "gaps": pd.DataFrame(
            {
                "league_id": ["nba"],
                "measure": "log_loss",
                "difference": -0.01,
                "low": -0.03,
                "high": 0.01,
            }
        ),
        "calibration": pd.DataFrame(
            {
                "league_id": ["nba"],
                "bucket_low": 0.5,
                "bucket_high": 0.6,
                "mean_predicted": 0.55,
                "observed": 0.5,
                "games": 10,
            }
        ),
        "explanations": pd.DataFrame(
            {
                "game_id": ["nba-2", "nba-2"],
                "rank": [1, 2],
                "feature": ["elo_diff", "home_rest_days"],
                "effect": [0.12, -0.03],
            }
        ),
        "meta": {"built_at": "2026-12-06T12:00:00Z"},
    }


def query(path, sql):
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(sql).fetchall()


def test_writes_every_table(tmp_path, tables):
    path = tmp_path / "data" / "predictor.db"
    tables["games"] = tables["games"][tables["games"].columns[::-1]]  # matched by name
    write_database(path, **tables)
    for key in tables:
        table = "metric_gaps" if key == "gaps" else key
        assert query(path, f"SELECT count(*) FROM {table}") == [(len(tables[key]),)]
    columns = "id, season, home_score, neutral_site, typeof(home_score), typeof(neutral_site)"
    assert query(path, f"SELECT {columns} FROM games ORDER BY id") == [
        ("nba-1", 2027, 110, 1, "integer", "integer"),
        ("nba-2", 2027, None, 0, "null", "integer"),
    ]
    assert query(path, "SELECT * FROM meta") == [("built_at", "2026-12-06T12:00:00Z")]


def test_replaces_the_old_database(tmp_path, tables):
    path = tmp_path / "predictor.db"
    write_database(path, **tables)
    write_database(path, **tables | {"meta": {"built_at": "later"}})
    assert query(path, "SELECT value FROM meta") == [("later",)]
    assert list(tmp_path.iterdir()) == [path]


def break_foreign_key(tables):
    tables["games"].loc[0, "home_team_id"] = "nba-xxx"


def break_check(tables):
    tables["games"].loc[0, "status"] = "scheduled"


def break_columns(tables):
    tables["teams"] = tables["teams"].drop(columns="name")


def break_probability(tables):
    tables["predictions"]["p_home"] = float("nan")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (break_foreign_key, "games: FOREIGN KEY"),
        (break_check, "games: CHECK"),
        (break_columns, "teams: expected columns"),
        (break_probability, "predictions: NOT NULL"),
    ],
)
def test_an_error_keeps_the_old_file_and_leaves_no_other(tmp_path, tables, damage, message):
    path = tmp_path / "predictor.db"
    path.write_bytes(b"old")
    damage(tables)
    with pytest.raises(StoreError, match=message):
        write_database(path, **tables)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("failures", [2, store.REPLACE_ATTEMPTS])
def test_retries_while_the_target_is_in_use(tmp_path, tables, monkeypatch, failures):
    path = tmp_path / "predictor.db"
    path.write_bytes(b"old")
    replace, waits = store.os.replace, []

    def busy(source, target):
        if len(waits) < failures:
            raise PermissionError("in use")
        replace(source, target)

    monkeypatch.setattr(store.os, "replace", busy)
    monkeypatch.setattr(store.time, "sleep", waits.append)
    if failures < store.REPLACE_ATTEMPTS:
        write_database(path, **tables)
        assert len(waits) == failures
        assert query(path, "SELECT count(*) FROM games") == [(2,)]
    else:
        with pytest.raises(StoreError, match="another program"):
            write_database(path, **tables)
        assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
