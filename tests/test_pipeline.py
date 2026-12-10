import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predictor import __main__ as cli
from predictor import ingest, model, pipeline
from predictor.evaluate import base_rates, log_loss

TODAY = date(2026, 12, 1)


def league_data(raw_dir, league_id):
    """Seasons 2021 to 2026 and a current one, with ties and four scheduled games."""
    rng = np.random.default_rng(0)
    teams = [f"{league_id}-{name}" for name in "abcdef"]
    rows = []
    for season in range(2021, 2028):
        for i in range(60 if season < 2027 else 30):
            home, away = rng.choice(6, 2, replace=False)
            played = season < 2027 or i < 26
            rows.append(
                {
                    "id": f"{league_id}-{season}-{i:02}",
                    "league_id": league_id,
                    "season": season,
                    "season_type": "regular",
                    "date": (date(season - 1, 11, 5) + timedelta(days=i)).isoformat(),
                    "home_team_id": teams[home],
                    "away_team_id": teams[away],
                    "home_score": int(rng.integers(0, 4) + (home < away)) if played else None,
                    "away_score": int(rng.integers(0, 4)) if played else None,
                    "neutral_site": False,
                    "status": "final" if played else "scheduled",
                }
            )
    games = pd.DataFrame(rows).astype({"home_score": "Int64", "away_score": "Int64"})
    names = [team[-1].upper() for team in teams]
    return (
        pd.DataFrame({"id": teams, "league_id": league_id, "name": names, "abbreviation": names}),
        games,
    )


@pytest.fixture
def base_rate_model(monkeypatch):
    """Replaces the network with training base rates, and records what it was trained on."""
    calls = []

    def train(train_inputs, train_outcomes, validation_inputs, validation_outcomes, classes, **kw):
        calls.append((train_outcomes, validation_outcomes))
        return base_rates(train_outcomes, classes)

    monkeypatch.setattr(model, "train", train)
    monkeypatch.setattr(model, "predict", lambda rates, inputs: np.tile(rates, (len(inputs), 1)))
    monkeypatch.setattr(ingest, "load_games", league_data)
    return calls


def test_build_writes_every_table(tmp_path, base_rate_model, capsys):
    db_path = tmp_path / "predictor.db"
    pipeline.build(Path("raw"), db_path, ["nfl", "epl"], TODAY)

    with closing(sqlite3.connect(db_path)) as connection:
        tables = {
            name: pd.read_sql(f"SELECT * FROM {name}", connection)
            for name in (
                "leagues",
                "games",
                "predictions",
                "ratings",
                "metrics",
                "metric_gaps",
                "calibration",
                "explanations",
            )
        }
        meta = dict(connection.execute("SELECT key, value FROM meta"))
    games, predictions = tables["games"], tables["predictions"]
    assert tables["leagues"]["id"].tolist() == ["nfl", "epl"]
    assert set(meta) == {
        "built_at",
        "test_from_nfl",
        "test_from_epl",
        "built_at_nfl",
        "built_at_epl",
    }
    assert meta["test_from_nfl"] == "2024-11-05"
    assert datetime.fromisoformat(meta["built_at"]).utcoffset() == timedelta(0)

    # Two completed seasons and the current one are predicted, and nothing older.
    expected = set(games.loc[games["season"] >= 2025, "id"])
    assert set(predictions["game_id"]) == expected
    scheduled = set(games.loc[games["status"] == "scheduled", "id"])
    assert set(predictions.loc[predictions["split"] == "upcoming", "game_id"]) == scheduled
    np.testing.assert_allclose(predictions[["p_home", "p_draw", "p_away"]].sum(axis=1), 1)
    in_nfl = predictions["game_id"].str.startswith("nfl")
    assert (predictions.loc[in_nfl, "p_draw"] == 0).all()
    assert (predictions.loc[~in_nfl, "p_draw"] > 0).all()

    assert len(tables["ratings"]) == 2 * (games["status"] == "final").sum()

    # All models are scored on the same games. Ties only count where draws are an outcome.
    test = games[(games["season"] >= 2025) & (games["status"] == "final")]
    ties = test["home_score"] == test["away_score"]
    in_league = test["league_id"] == "nfl"
    assert ties[in_league].any()
    counts = {"nfl": (in_league & ~ties).sum(), "epl": (~in_league).sum()}
    metrics = tables["metrics"].set_index(["league_id", "model"])
    for league, count in counts.items():
        assert metrics.loc[league]["games"].to_dict() == dict.fromkeys(cli.MODELS, count)
        buckets = tables["calibration"].query("league_id == @league")
        assert buckets["games"].sum() == count
        # The stand-in network is the home baseline, so their scores must match.
        assert metrics.loc[(league, "neural")].equals(metrics.loc[(league, "home")])

    # Every interval holds its estimate, and the stand-in network is level with the home baseline.
    for measure in ("accuracy", "log_loss", "brier"):
        assert (tables["metrics"][f"{measure}_low"] <= tables["metrics"][measure] + 1e-9).all()
        assert (tables["metrics"][f"{measure}_high"] >= tables["metrics"][measure] - 1e-9).all()
    gaps = tables["metric_gaps"].set_index(["league_id", "measure"])
    assert len(gaps) == 6
    assert (gaps["low"] <= gaps["high"]).all()
    neural_loss = metrics.loc[("nfl", "neural"), "log_loss"]
    expected_gap = neural_loss - metrics.loc[("nfl", "elo"), "log_loss"]
    assert gaps.loc[("nfl", "log_loss"), "difference"] == pytest.approx(expected_gap)

    # Recompute one stored metric from the stored predictions.
    joined = test[in_league & ~ties].merge(predictions, left_on="id", right_on="game_id")
    away_won = (joined["away_score"] > joined["home_score"]).to_numpy(dtype=int)
    stored = joined[["p_home", "p_away"]].to_numpy()
    assert metrics.loc[("nfl", "neural"), "log_loss"] == pytest.approx(log_loss(stored, away_won))

    assert cli.main(["report", "--db", str(db_path)]) == 0
    shown = capsys.readouterr().out
    assert "95% intervals" in shown
    assert "neural vs elo" in shown


def test_test_results_do_not_reach_training(base_rate_model, monkeypatch):
    _, games = league_data(None, "nfl")
    changed = games.copy()
    late = (games["season"] >= 2025) & (games["status"] == "final")
    changed.loc[late, "home_score"] = 0
    changed.loc[late, "away_score"] = 9
    league = pipeline.LEAGUES["nfl"]
    first = pipeline.build_league(league, games, TODAY)
    second = pipeline.build_league(league, changed, TODAY)
    for before, after in zip(*base_rate_model, strict=True):
        assert (before >= 0).all()
        np.testing.assert_array_equal(before, after)
    old = first.ratings["date"] < first.test_from
    pd.testing.assert_frame_equal(first.ratings[old], second.ratings[old])


def test_report_shows_when_a_baseline_wins():
    text = cli.format_report(
        [
            ("nba", "neural", 100, 0.64, 0.63, 0.44),
            ("nba", "elo", 100, 0.65, 0.62, 0.45),
            ("nba", "home", 100, 0.55, 0.69, 0.49),
        ]
    )
    neural, elo = text.splitlines()[2:4]
    assert neural.split() == ["nba", "neural", "100", "0.6400", "0.6300", "0.4400*"]
    assert elo.split() == ["nba", "elo", "100", "0.6500*", "0.6200*", "0.4500"]
    assert (
        "neural vs elo: accuracy -0.0100 (worse), log loss +0.0100 (worse), brier -0.0100" in text
    )


def test_intervals_report_names_who_is_ahead_only_when_the_interval_excludes_zero():
    bounds = [("nba", "neural", 0.6, 0.7, 0.6, 0.7, 0.3, 0.4)]
    gaps = [
        ("nba", "accuracy", 0.01, -0.01, 0.03),
        ("nba", "log_loss", -0.02, -0.03, -0.01),
        ("nba", "brier", 0.01, 0.005, 0.02),
    ]
    text = cli.format_intervals(bounds, gaps)
    assert "0.6000 to 0.7000" in text
    lines = text.splitlines()
    assert lines[-3].endswith("unclear")
    assert lines[-2].endswith("neural better")
    assert lines[-1].endswith("Elo better")


def test_an_interval_ending_exactly_on_zero_counts_as_unclear():
    gaps = [("nfl", "accuracy", -0.02, -0.046, 0.0)]
    assert cli.format_intervals([], gaps).endswith("unclear")


def test_report_without_a_database(tmp_path, capsys):
    assert cli.main(["report", "--db", str(tmp_path / "none.db")]) == 1
    assert "predictor build" in capsys.readouterr().err


def test_build_command_passes_the_chosen_leagues(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "build", lambda *args: calls.append(args))
    cli.main(["build", "--league", "nba", "epl"])
    cli.main(["build"])
    assert [call[2] for call in calls] == [["nba", "epl"], list(pipeline.LEAGUES)]


def read_all(path):
    with closing(sqlite3.connect(path)) as connection:
        names = ("leagues", "teams", "games", "predictions", "ratings", "metrics", "metric_gaps")
        names += ("explanations",)
        tables = {n: pd.read_sql(f"SELECT * FROM {n}", connection) for n in names}
        tables["meta"] = dict(connection.execute("SELECT key, value FROM meta"))
    return tables


def test_building_one_league_keeps_the_others(tmp_path, base_rate_model):
    db_path = tmp_path / "predictor.db"
    pipeline.build(Path("raw"), db_path, ["nfl", "epl"], TODAY)
    before = read_all(db_path)
    pipeline.build(Path("raw"), db_path, ["epl"], date(2026, 12, 2))
    after = read_all(db_path)

    def of_league(tables, name, league):
        frame = tables[name]
        if name == "leagues":
            mask = frame["id"] == league
        elif name in ("predictions", "explanations"):
            mask = frame["game_id"].str.startswith(league)
        elif name == "ratings":
            mask = frame["team_id"].str.startswith(league)
        else:
            mask = frame["league_id"] == league
        return frame[mask].reset_index(drop=True)

    for name in before:
        if name != "meta":
            pd.testing.assert_frame_equal(
                of_league(before, name, "nfl"), of_league(after, name, "nfl")
            )
    assert after["leagues"]["id"].tolist() == ["nfl", "epl"]
    assert len(after["metrics"]) == len(before["metrics"])
    meta_before, meta_after = before["meta"], after["meta"]
    assert meta_after["test_from_nfl"] == meta_before["test_from_nfl"]
    assert meta_after["built_at_nfl"] == meta_before["built_at_nfl"]
    assert meta_after["built_at_epl"] == meta_after["built_at"]


def test_a_rebuilt_league_replaces_its_old_rows_and_order_is_stable(tmp_path, base_rate_model):
    db_path = tmp_path / "predictor.db"
    pipeline.build(Path("raw"), db_path, ["nfl"], TODAY)
    pipeline.build(Path("raw"), db_path, ["epl"], TODAY)
    pipeline.build(Path("raw"), db_path, ["nfl"], TODAY)
    tables = read_all(db_path)
    assert tables["leagues"]["id"].tolist() == ["nfl", "epl"]
    assert tables["games"]["id"].is_unique
    assert tables["metrics"]["league_id"].tolist() == ["nfl"] * 3 + ["epl"] * 3


def test_a_database_without_per_league_times_keeps_its_build_time(tmp_path, base_rate_model):
    db_path = tmp_path / "predictor.db"
    pipeline.build(Path("raw"), db_path, ["nfl", "epl"], TODAY)
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute("DELETE FROM meta WHERE key LIKE 'built_at_%'")
        old = connection.execute("SELECT value FROM meta WHERE key = 'built_at'").fetchone()[0]
    pipeline.build(Path("raw"), db_path, ["epl"], TODAY)
    assert read_all(db_path)["meta"]["built_at_nfl"] == old


def test_an_unreadable_database_stops_a_partial_build_and_stays_put(tmp_path, base_rate_model):
    db_path = tmp_path / "predictor.db"
    db_path.write_bytes(b"not a database" * 20)
    with pytest.raises(pipeline.store.StoreError, match="build all leagues"):
        pipeline.build(Path("raw"), db_path, ["epl"], TODAY)
    assert db_path.read_bytes() == b"not a database" * 20
    # Building every league does not read the old file, so it can replace it.
    pipeline.build(Path("raw"), db_path, list(pipeline.LEAGUES), TODAY)
    assert "nfl" in read_all(db_path)["leagues"]["id"].tolist()


def test_a_league_missing_from_the_old_database_is_simply_not_kept(tmp_path, base_rate_model):
    db_path = tmp_path / "predictor.db"
    pipeline.build(Path("raw"), db_path, ["nfl"], TODAY)
    pipeline.build(Path("raw"), db_path, ["epl"], TODAY)
    assert read_all(db_path)["leagues"]["id"].tolist() == ["nfl", "epl"]
    pipeline.build(Path("raw"), db_path, ["nfl"], TODAY)
    assert set(read_all(db_path)["meta"]) >= {"test_from_epl", "test_from_nfl"}


@pytest.fixture
def elo_network(monkeypatch):
    """A stand-in network whose home-win probability depends only on the Elo difference."""
    monkeypatch.setattr(model, "train", lambda *args, **kw: args[4])  # the number of classes

    def predict(classes, inputs):
        home = 1 / (1 + np.exp(-inputs[:, 0] / 400))
        rest = (1 - home) / (classes - 1)
        return np.column_stack([home, *[rest] * (classes - 1)])

    monkeypatch.setattr(model, "predict", predict)
    monkeypatch.setattr(ingest, "load_games", league_data)


def test_explanations_name_the_input_that_moved_each_prediction(tmp_path, elo_network):
    db_path = tmp_path / "predictor.db"
    pipeline.build(Path("raw"), db_path, ["nfl"], TODAY)
    with closing(sqlite3.connect(db_path)) as connection:
        reasons = pd.read_sql("SELECT * FROM explanations", connection)
        predictions = pd.read_sql("SELECT * FROM predictions", connection)
    assert not reasons.empty
    assert set(reasons["game_id"]) <= set(predictions["game_id"])
    assert set(reasons["feature"]) == {"elo_diff"}  # the only input the stand-in reads
    assert (reasons["rank"] == 1).all()
    merged = reasons.merge(predictions, on="game_id")
    # Above-average Elo for the home side shifts the probability its way, and below-average away.
    assert (merged["effect"].abs() > 0).all()
    assert (
        np.sign(merged["effect"]) == np.sign(merged["p_home"] - merged["p_home"].mean())
    ).mean() > 0.9


def test_a_kept_league_keeps_its_explanations(tmp_path, elo_network):
    db_path = tmp_path / "predictor.db"
    pipeline.build(Path("raw"), db_path, ["nfl", "epl"], TODAY)
    before = read_all(db_path)["explanations"]
    pipeline.build(Path("raw"), db_path, ["epl"], TODAY)
    after = read_all(db_path)["explanations"]
    nfl = lambda frame: frame[frame["game_id"].str.startswith("nfl")].reset_index(drop=True)  # noqa: E731
    assert not nfl(before).empty
    pd.testing.assert_frame_equal(nfl(before), nfl(after))


def test_a_database_from_before_explanations_can_still_be_partly_rebuilt(tmp_path, elo_network):
    db_path = tmp_path / "predictor.db"
    pipeline.build(Path("raw"), db_path, ["nfl", "epl"], TODAY)
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute("DROP TABLE explanations")
    pipeline.build(Path("raw"), db_path, ["epl"], TODAY)
    reasons = read_all(db_path)["explanations"]
    assert not reasons["game_id"].str.startswith("nfl").any()
    assert reasons["game_id"].str.startswith("epl").any()
