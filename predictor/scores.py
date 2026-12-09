"""A Dixon-Coles score model, as a comparison for the win/draw/loss models.

Goals are Poisson with a mean built from the scoring team's attack, the other side's defence, the
league's average rate and a home advantage. The Dixon-Coles correction `rho` adjusts the four
low scores (0-0, 1-0, 0-1, 1-1), where independent Poissons are known to be off. Older matches
count less: a match's weight halves every `half_life` days before the cutoff. The fit is by
maximum likelihood with a small ridge on the strengths (which also fixes their overall level),
using numpy only. The score grid gives the home, draw and away probabilities.

Only matches dated before the cutoff are used, so a prediction never sees a later result. This is
a report (`predictor scores`), not part of `build` or the app.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import ingest, rolling
from predictor.evaluate import base_rates, score
from predictor.leagues import LEAGUES, League

MAX_GOALS = 10  # the score grid runs 0..MAX_GOALS for each side
RHO_BOUND = 0.2  # keeps every correction factor positive for realistic goal rates
RIDGE = 0.01  # per unit of total weight
HALF_LIVES = (180.0, 365.0, 730.0, 1460.0)  # days; chosen on validation seasons only
MIN_FACTOR = 1e-10


@dataclass(frozen=True)
class ScoreModel:
    """Fitted strengths. A team not listed has average strength (0 attack, 0 defence)."""

    teams: tuple[str, ...]
    attack: np.ndarray
    defence: np.ndarray
    base: float  # log of the average goal rate
    home_advantage: float  # added to the home side's log rate
    rho: float
    half_life: float
    games: int


def _correction(hg, ag, lam_h, lam_a, rho):
    """Dixon-Coles factor for each game; 1 except for scores up to 1-1."""
    tau = np.ones(len(hg))
    tau = np.where((hg == 0) & (ag == 0), 1 - lam_h * lam_a * rho, tau)
    tau = np.where((hg == 0) & (ag == 1), 1 + lam_h * rho, tau)
    tau = np.where((hg == 1) & (ag == 0), 1 + lam_a * rho, tau)
    return np.where((hg == 1) & (ag == 1), 1 - rho, tau)


def _objective(theta, h, a, hg, ag, neutral, w, n):
    """Negative weighted log likelihood plus ridge, and its gradient."""
    base, gamma, raw = theta[0], theta[1], theta[2]
    att, dfn = theta[3 : 3 + n], theta[3 + n :]
    rho = RHO_BOUND * math.tanh(raw)
    lh = base + gamma * (1 - neutral) + att[h] - dfn[a]
    la = base + att[a] - dfn[h]
    lam_h, lam_a = np.exp(lh), np.exp(la)
    tau = np.maximum(_correction(hg, ag, lam_h, lam_a, rho), MIN_FACTOR)
    value = w * (hg * lh - lam_h + ag * la - lam_a + np.log(tau))

    zero_zero = (hg == 0) & (ag == 0)
    zero_one = (hg == 0) & (ag == 1)
    one_zero = (hg == 1) & (ag == 0)
    one_one = (hg == 1) & (ag == 1)
    # Derivatives of log tau with respect to log lam_h, log lam_a and rho.
    d_lh = np.where(zero_zero, -lam_h * lam_a * rho, np.where(zero_one, lam_h * rho, 0.0)) / tau
    d_la = np.where(zero_zero, -lam_h * lam_a * rho, np.where(one_zero, lam_a * rho, 0.0)) / tau
    d_rho = (
        np.where(
            zero_zero,
            -lam_h * lam_a,
            np.where(zero_one, lam_h, np.where(one_zero, lam_a, np.where(one_one, -1.0, 0.0))),
        )
        / tau
    )
    g_h = w * (hg - lam_h + d_lh)
    g_a = w * (ag - lam_a + d_la)
    grad = np.empty_like(theta)
    grad[0] = g_h.sum() + g_a.sum()
    grad[1] = (g_h * (1 - neutral)).sum()
    grad[2] = (w * d_rho).sum() * RHO_BOUND / math.cosh(raw) ** 2
    grad[3 : 3 + n] = np.bincount(h, g_h, n) + np.bincount(a, g_a, n)
    grad[3 + n :] = -np.bincount(a, g_h, n) - np.bincount(h, g_a, n)
    ridge = RIDGE * w.sum()
    cost = -value.sum() + 0.5 * ridge * (att @ att + dfn @ dfn)
    grad = -grad
    grad[3 : 3 + n] += ridge * att
    grad[3 + n :] += ridge * dfn
    return cost, grad


def _minimise(fun, x0, iterations=300, memory=10):
    """L-BFGS with a backtracking line search."""
    x = x0.copy()
    f, g = fun(x)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(iterations):
        q = g.copy()
        alphas = []
        for s, y in reversed(pairs):
            alpha = (s @ q) / (y @ s)
            alphas.append(alpha)
            q -= alpha * y
        if pairs:
            s, y = pairs[-1]
            q *= (s @ y) / (y @ y)
        for (s, y), alpha in zip(pairs, reversed(alphas), strict=True):
            q += s * (alpha - (y @ q) / (y @ s))
        direction = -q
        if direction @ g >= 0:
            direction, pairs = -g, []
        step = 1.0 if pairs else 1.0 / max(np.linalg.norm(g), 1.0)
        for _ in range(40):
            f_new, g_new = fun(x + step * direction)
            if np.isfinite(f_new) and f_new <= f + 1e-4 * step * (g @ direction):
                break
            step /= 2
        else:
            break
        s, y = step * direction, g_new - g
        x = x + s
        converged = abs(f - f_new) < 1e-11 * max(1.0, abs(f))
        f, g = f_new, g_new
        if y @ s > 1e-12:
            pairs = (pairs + [(s, y)])[-memory:]
        if converged:
            break
    return x


def _days(dates) -> np.ndarray:
    return pd.to_datetime(pd.Series(dates)).to_numpy(dtype="datetime64[D]").astype(np.int64)


def fit(games: pd.DataFrame, cutoff: str | date, half_life: float) -> ScoreModel:
    """Fit on the final games dated strictly before `cutoff` (an ISO date); `half_life` in days."""
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    cut = str(cutoff)
    used = games[(games["status"] == "final") & (games["date"] < cut)]
    if used.empty:
        raise ValueError(f"no final games before {cut}")
    teams = tuple(sorted(set(used["home_team_id"]) | set(used["away_team_id"])))
    index = {team: i for i, team in enumerate(teams)}
    n = len(teams)
    h = used["home_team_id"].map(index).to_numpy()
    a = used["away_team_id"].map(index).to_numpy()
    hg = used["home_score"].to_numpy(dtype=float)
    ag = used["away_score"].to_numpy(dtype=float)
    neutral = used["neutral_site"].to_numpy(dtype=float)
    age = _days([cut])[0] - _days(used["date"])
    w = 0.5 ** (age / half_life)
    w = w / w.mean()  # the scale of the weights does not matter; keeps the optimiser well scaled
    start = np.zeros(3 + 2 * n)
    start[0] = math.log(max((hg.sum() + ag.sum()) / (2 * len(used)), 0.1))
    theta = _minimise(lambda t: _objective(t, h, a, hg, ag, neutral, w, n), start)
    return ScoreModel(
        teams=teams,
        attack=theta[3 : 3 + n],
        defence=theta[3 + n :],
        base=float(theta[0]),
        home_advantage=float(theta[1]),
        rho=RHO_BOUND * math.tanh(theta[2]),
        half_life=half_life,
        games=len(used),
    )


def _strengths(fitted: ScoreModel, teams: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    index = {team: i for i, team in enumerate(fitted.teams)}
    pos = teams.map(index)
    known = pos.notna().to_numpy()
    attack, defence = np.zeros(len(teams)), np.zeros(len(teams))
    where = pos[known].astype(int).to_numpy()
    attack[known] = fitted.attack[where]
    defence[known] = fitted.defence[where]
    return attack, defence


def score_grids(fitted: ScoreModel, games: pd.DataFrame, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Score probabilities, shape (games, max_goals + 1, max_goals + 1): home goals by away goals.

    Scores above `max_goals` for either side are dropped and the grid is renormalised to sum to 1;
    with realistic goal rates the dropped mass is tiny. Teams the fit never saw get average
    strength.
    """
    h_att, h_def = _strengths(fitted, games["home_team_id"])
    a_att, a_def = _strengths(fitted, games["away_team_id"])
    neutral = games["neutral_site"].to_numpy(dtype=float)
    lam_h = np.exp(fitted.base + fitted.home_advantage * (1 - neutral) + h_att - a_def)
    lam_a = np.exp(fitted.base + a_att - h_def)
    goals = np.arange(max_goals + 1)
    log_fact = np.array([math.lgamma(k + 1) for k in goals])

    def poisson(lam):
        return np.exp(goals[None, :] * np.log(lam)[:, None] - lam[:, None] - log_fact)

    grid = poisson(lam_h)[:, :, None] * poisson(lam_a)[:, None, :]
    rho = fitted.rho
    # Floored as in fitting, so extreme goal rates never give a negative probability.
    grid[:, 0, 0] *= np.maximum(1 - lam_h * lam_a * rho, MIN_FACTOR)
    grid[:, 0, 1] *= np.maximum(1 + lam_h * rho, MIN_FACTOR)
    grid[:, 1, 0] *= np.maximum(1 + lam_a * rho, MIN_FACTOR)
    grid[:, 1, 1] *= np.maximum(1 - rho, MIN_FACTOR)
    return grid / grid.sum(axis=(1, 2), keepdims=True)


def outcome_probabilities(grids: np.ndarray) -> np.ndarray:
    """Home, draw and away probabilities (columns) from score grids."""
    home = np.tril(np.ones(grids.shape[1:]), -1)  # home goals above away goals
    p_home = (grids * home).sum(axis=(1, 2))
    p_draw = np.trace(grids, axis1=1, axis2=2)
    return np.column_stack([p_home, p_draw, 1 - p_home - p_draw])


def predict(fitted: ScoreModel, games: pd.DataFrame) -> np.ndarray:
    """Home, draw and away probabilities for each game."""
    return outcome_probabilities(score_grids(fitted, games))


def _season_start(games: pd.DataFrame, season: int) -> str:
    return str(games.loc[games["season"] == season, "date"].min())


def _outcomes(games: pd.DataFrame) -> np.ndarray:
    diff = games["home_score"].to_numpy(dtype=float) - games["away_score"].to_numpy(dtype=float)
    return np.where(diff > 0, 0, np.where(diff == 0, 1, 2))


def choose_half_life(
    known: pd.DataFrame, validation_season: int, candidates: tuple[float, ...] = HALF_LIVES
) -> float:
    """The half-life with the lowest log loss on `validation_season`, fitted on earlier dates."""
    held = known[(known["season"] == validation_season) & (known["status"] == "final")]
    start = _season_start(known, validation_season)
    losses = [
        score(predict(fit(known, start, half_life), held), _outcomes(held))["log_loss"]
        for half_life in candidates
    ]
    return candidates[int(np.argmin(losses))]


def compare(
    league: League, games: pd.DataFrame, folds: int = rolling.FOLDS, today: date | None = None
) -> pd.DataFrame:
    """Score the Dixon-Coles model, Elo and the base rates on the rolling-validation folds.

    Per fold the half-life is chosen on the previous season (the fold's validation season) with
    the model fitted on the seasons before it, then the model is refitted on everything before
    the scored season. The test split is never touched, since the folds stop before it.
    """
    if not league.has_draws:
        raise ValueError("the score model derives draws, so it needs a league with draws")
    rows = []
    for fold in rolling.make_folds(league, games, folds, today):
        known = games[games["season"] <= fold.season].reset_index(drop=True)
        stop = sorted(known["season"].unique())[-2]
        half_life = choose_half_life(known, stop)
        fitted = fit(known, _season_start(known, fold.season), half_life)
        target = known[fold.scored]
        outcomes = fold.outcomes[fold.scored]
        probabilities = {
            "dixon-coles": predict(fitted, target),
            "elo": fold.elo[fold.scored],
            "home": np.tile(base_rates(fold.outcomes[fold.training], 3), (len(target), 1)),
        }
        for name, probs in probabilities.items():
            rows.append(
                {
                    "league_id": league.id,
                    "season": fold.season,
                    "model": name,
                    "games": len(target),
                    "half_life": half_life if name == "dixon-coles" else np.nan,
                    **score(probs, outcomes),
                }
            )
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> str:
    """Per season and model scores, then the mean over seasons."""
    lines = [
        f"{'league':<7}{'season':>7}  {'model':<12}{'games':>6}{'half-life':>10}"
        f"{'accuracy':>10}{'log loss':>10}{'brier':>9}"
    ]
    for _, r in results.iterrows():
        half = f"{r['half_life']:.0f}d" if not np.isnan(r["half_life"]) else ""
        lines.append(
            f"{r['league_id']:<7}{r['season']:>7}  {r['model']:<12}{r['games']:>6}{half:>10}"
            f"{r['accuracy']:>10.4f}{r['log_loss']:>10.4f}{r['brier']:>9.4f}"
        )
    lines += ["", f"{'mean over seasons':<21}{'accuracy':>16}{'log loss':>10}{'brier':>9}"]
    for name, part in results.groupby("model", sort=False):
        lines.append(
            f"  {name:<19}{part['accuracy'].mean():>16.4f}{part['log_loss'].mean():>10.4f}"
            f"{part['brier'].mean():>9.4f}"
        )
    lines += [
        "",
        "Half-life is chosen per season on the previous season only; the test split is not used.",
    ]
    return "\n".join(lines)


def run(raw_dir: Path, folds: int = rolling.FOLDS, league_id: str = "epl") -> str:
    """`predictor scores`: the comparison for the Premier League as a table."""
    _, games = ingest.load_games(raw_dir, league_id)
    return summarise(compare(LEAGUES[league_id], games, folds))
