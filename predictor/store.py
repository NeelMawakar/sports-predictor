"""Writes the SQLite database the server reads."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import time
from collections.abc import Mapping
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
