"""Writes the SQLite database the server reads."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import time
from collections.abc import Iterable, Mapping
from contextlib import closing
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

REPLACE_ATTEMPTS = 10
REPLACE_DELAY = 0.2  # seconds


class StoreError(RuntimeError):
    """The database could not be written."""


def write_database(
    path: Path,
    leagues: pd.DataFrame,
    teams: pd.DataFrame,
    games: pd.DataFrame,
    predictions: pd.DataFrame,
    ratings: pd.DataFrame,
    metrics: pd.DataFrame,
    gaps: pd.DataFrame,
    calibration: pd.DataFrame,
    explanations: pd.DataFrame,
    meta: Mapping[str, object],
) -> None:
    """Build a new database and swap it into place; on error the old file is untouched."""
    path = Path(path)
    tables = {  # parents before children, so that foreign keys hold
        "leagues": leagues,
        "teams": teams,
        "games": games,
        "predictions": predictions,
        "ratings": ratings,
        "metrics": metrics,
        "metric_gaps": gaps,
        "calibration": calibration,
        "explanations": explanations,
        "meta": pd.DataFrame({"key": list(meta), "value": [str(v) for v in meta.values()]}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # Same directory as the target: a rename is only atomic within one volume.
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(handle)
    temporary = Path(name)
    try:
        _build(temporary, tables)
        _replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_leagues(path: Path, keep: Iterable[str]) -> dict[str, dict[str, pd.DataFrame]]:
    """Return each table's rows for the leagues `keep` that the database at `path` holds.

    The result maps a league id to its frames for leagues, teams, games, predictions, ratings,
    metrics, metric_gaps, calibration and explanations, and its `meta` rows under the key
    "meta". A missing file holds nothing. A file that is not a current database raises
    StoreError, because keeping part of it would write a database that does not match the schema.
    """
    path = Path(path)
    keep = list(keep)
    if not keep or not path.is_file():
        return {}
    kept: dict[str, dict[str, pd.DataFrame]] = {}
    try:
        with closing(sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)) as connection:
            present = {row[0] for row in connection.execute("SELECT id FROM leagues")}
            # Databases built before explanations existed hold none for the leagues they keep.
            explained = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'explanations'"
            ).fetchone()
            for league in (league for league in keep if league in present):
                by_league = {
                    "leagues": "SELECT * FROM leagues WHERE id = ?1 ORDER BY rowid",
                    "teams": "SELECT * FROM teams WHERE league_id = ?1 ORDER BY rowid",
                    "games": "SELECT * FROM games WHERE league_id = ?1 ORDER BY rowid",
                    "predictions": "SELECT p.* FROM predictions p JOIN games g ON g.id = p.game_id"
                    " WHERE g.league_id = ?1 ORDER BY p.rowid",
                    "ratings": "SELECT r.* FROM ratings r JOIN teams t ON t.id = r.team_id"
                    " WHERE t.league_id = ?1 ORDER BY r.rowid",
                    "metrics": "SELECT * FROM metrics WHERE league_id = ?1 ORDER BY rowid",
                    "metric_gaps": "SELECT * FROM metric_gaps WHERE league_id = ?1 ORDER BY rowid",
                    "calibration": "SELECT * FROM calibration WHERE league_id = ?1 ORDER BY rowid",
                    "explanations": "SELECT e.* FROM explanations e JOIN games g"
                    " ON g.id = e.game_id WHERE g.league_id = ?1 ORDER BY e.rowid"
                    if explained
                    else "SELECT '' AS game_id, 0 AS rank, '' AS feature, 0.0 AS effect"
                    " WHERE ?1 = '' AND 0",
                    "meta": "SELECT * FROM meta WHERE key IN ('built_at', 'test_from_' || ?1,"
                    " 'built_at_' || ?1)",
                }
                kept[league] = {
                    table: pd.read_sql_query(query, connection, params=(league,))
                    for table, query in by_league.items()
                }
    except (sqlite3.Error, pd.errors.DatabaseError) as error:
        message = f"Cannot keep leagues from {path} ({error}); build all leagues to replace it"
        raise StoreError(message) from error
    return kept


def _replace(source: Path, target: Path) -> None:
    """Move a file into place, waiting for the server, which briefly opens it to reload."""
    for attempt in range(1, REPLACE_ATTEMPTS + 1):
        try:
            os.replace(source, target)
            return
        except PermissionError as error:
            if attempt == REPLACE_ATTEMPTS:
                message = f"Cannot replace {target}; is another program using it?"
                raise StoreError(message) from error
            time.sleep(REPLACE_DELAY)


def _build(path: Path, tables: Mapping[str, pd.DataFrame]) -> None:
    schema = resources.files("predictor").joinpath("schema.sql").read_text(encoding="utf-8")
    # A sqlite3 connection's own context manager commits but doesn't close, and Windows can't
    # rename an open file.
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(schema)
        with connection:
            for table, frame in tables.items():
                _insert(connection, table, frame)
        violations = connection.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise StoreError(f"Foreign key violations: {violations[:5]}")


def _insert(connection: sqlite3.Connection, table: str, frame: pd.DataFrame) -> None:
    columns = [row[1] for row in connection.execute(f"PRAGMA table_info({table})")]
    if sorted(frame.columns) != sorted(columns):
        raise StoreError(f"{table}: expected columns {columns}, got {list(frame.columns)}")
    values = [[_to_sql(value) for value in frame[column]] for column in columns]
    marks = ", ".join("?" * len(columns))
    try:
        connection.executemany(
            f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({marks})",
            zip(*values, strict=True),
        )
    except sqlite3.Error as error:
        raise StoreError(f"{table}: {error}") from error


def _to_sql(value: object) -> object:
    """Convert pandas and numpy scalars, which sqlite3 can't bind."""
    if pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value
