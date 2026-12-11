"""Drift monitoring: does a league's stored prediction lose calibration during a season?

Reads the held-out test predictions from the database, so it needs no training data. For each
league and season the games are put in date order and cut into consecutive windows of games.
In a window the home-win probabilities should add up to about the number of home wins:

    z = sum(home_won - p_home) / sqrt(sum(p_home * (1 - p_home)))

is close to a standard normal if the probabilities are right and games are independent. A window
is flagged when |z| exceeds a threshold set so that, for a perfectly calibrated league with this
many windows, the chance of any flag is about 5% (a Bonferroni correction). Regular-season and
postseason games share windows. A report only: it
reads test games, so it is never used to choose settings.

What it can and cannot see: it detects a shift in the overall home-win level that lasts about a
window. It does not test whether the probabilities are too confident or too timid, and a drift
shorter than a window, or smaller than a window's noise, is missed. Games are not fully
independent (a team's results are linked), so flags are somewhat more likely than the nominal rate.
"""

from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np

DEFAULT_WINDOW = 100
FALSE_ALARM = 0.05  # chance of any flag in a league with perfect probabilities


@dataclass(frozen=True)
class Window:
    season: int
    start: str
    end: str
    games: int
    predicted: float  # mean p_home
    observed: float  # share of home wins
    z: float
    flagged: bool


@dataclass(frozen=True)
class LeagueDrift:
    league_id: str
    threshold: float
    windows: list[Window]


def threshold_for(windows: int, false_alarm: float = FALSE_ALARM) -> float:
    """The |z| above which a window is flagged, so that all `windows` together flag by chance at
    most `false_alarm` of the time."""
    if windows < 1:
        raise ValueError("need at least one window")
    return NormalDist().inv_cdf(1 - false_alarm / (2 * windows))


def window_z(p_home: np.ndarray, home_won: np.ndarray) -> float:
    """Standardised surplus of home wins over the predicted number."""
    variance = float((p_home * (1 - p_home)).sum())
    if variance <= 0:
        raise ValueError("probabilities of exactly 0 or 1 give no variance")
    return float((home_won - p_home).sum() / math.sqrt(variance))


def split_windows(count: int, size: int) -> list[slice]:
    """Consecutive windows of `size`; a short last window is kept if it has at least half of
    `size`, and otherwise joins the one before it. A season with fewer than `size` games is one
    window if it has at least half of `size`, and otherwise has none."""
    if size < 2:
        raise ValueError("window must be at least 2 games")
    if count < size:
        return [slice(0, count)] if count * 2 >= size else []
    full = count // size
    cuts = [slice(i * size, (i + 1) * size) for i in range(full)]
    rest = count - full * size
    if rest * 2 >= size:
        cuts.append(slice(full * size, count))
    else:
        cuts[-1] = slice((full - 1) * size, count)
    return cuts


def check_league(
    league_id: str,
    seasons: np.ndarray,
    dates: list[str],
    p_home: np.ndarray,
    home_won: np.ndarray,
    window: int = DEFAULT_WINDOW,
    false_alarm: float = FALSE_ALARM,
) -> LeagueDrift:
    """Windows within each season, in the order given (games must already be in date order)."""
    pieces: list[tuple[int, slice]] = []
    for season in dict.fromkeys(seasons.tolist()):
        inside = np.flatnonzero(seasons == season)
        for cut in split_windows(len(inside), window):
            chosen = inside[cut]
            pieces.append((season, slice(int(chosen[0]), int(chosen[-1]) + 1)))
    if not pieces:
        return LeagueDrift(league_id, math.inf, [])
    limit = threshold_for(len(pieces), false_alarm)
    windows = []
    for season, cut in pieces:
        p, won = p_home[cut], home_won[cut]
        z = window_z(p, won)
        windows.append(
            Window(
                season, dates[cut.start], dates[cut.stop - 1], len(p),
                float(p.mean()), float(won.mean()), z, abs(z) > limit,
            )
        )  # fmt: skip
    return LeagueDrift(league_id, limit, windows)


def read_league(db_path: Path, league_id: str):
    """Test games with a home-or-not outcome, in date order. Ties without a class are skipped."""
    with closing(
        sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    ) as connection:
        rows = connection.execute(
            "SELECT g.season, g.date, p.p_home, g.home_score > g.away_score FROM games g"
            " JOIN predictions p ON p.game_id = g.id"
            " WHERE g.league_id = ? AND p.split = 'test' AND g.status = 'final'"
            " AND (g.home_score != g.away_score OR EXISTS"
            "   (SELECT 1 FROM leagues l WHERE l.id = g.league_id AND l.has_draws))"
            " ORDER BY g.date, g.id",
            (league_id,),
        ).fetchall()
    return (
        np.array([r[0] for r in rows], dtype=int),
        [r[1] for r in rows],
        np.array([r[2] for r in rows], dtype=float),
        np.array([r[3] for r in rows], dtype=float),
    )


def format_drift(results: list[LeagueDrift], window: int) -> str:
    lines = [
        f"Calibration drift on the test split: windows of about {window} games within a season,",
        "z = (home wins - predicted) / sd. A window is flagged when |z| passes a limit that gives",
        f"a {FALSE_ALARM:.0%} chance of any flag in a perfectly calibrated league.",
        "",
    ]
    for result in results:
        if not result.windows:
            lines.append(
                f"{result.league_id}: no season has {(window + 1) // 2} games, so no windows"
            )
            continue
        flagged = [w for w in result.windows if w.flagged]
        worst = max(result.windows, key=lambda w: abs(w.z))
        lines.append(
            f"{result.league_id}: {len(result.windows)} windows, {len(flagged)} flagged "
            f"(limit |z| > {result.threshold:.2f}); largest |z| {abs(worst.z):.2f} "
            f"({worst.start} to {worst.end})"
        )
        for w in flagged:
            lines.append(
                f"  season {w.season} {w.start} to {w.end}: {w.games} games, predicted home "
                f"{w.predicted:.3f}, observed {w.observed:.3f}, z {w.z:+.2f}"
            )
    return "\n".join(lines)


def run(db_path: Path, leagues: list[str], window: int = DEFAULT_WINDOW) -> str:
    if not db_path.is_file():
        raise FileNotFoundError(f"{db_path} does not exist; run `predictor build` first")
    results = []
    for league_id in leagues:
        seasons, dates, p_home, home_won = read_league(db_path, league_id)
        if len(p_home) == 0:
            raise ValueError(f"{db_path} has no test predictions for {league_id}")
        results.append(check_league(league_id, seasons, dates, p_home, home_won, window))
    return format_drift(results, window)
