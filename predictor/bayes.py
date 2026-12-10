"""Bayesian ratings: a state-space model that tracks how unsure we are about each team.

Each team has a latent strength, a Gaussian with a mean and a variance, in probit units. Between
games it follows a random walk (its variance grows with the days since the team last played, within
a season) and between seasons the mean shrinks towards 0 and the variance moves towards the prior
variance. A game's outcome is an ordered probit on the strength difference: the home side wins if
`home - away + home_advantage + noise` is above a draw margin, the away side if it is below minus
the margin, otherwise it is drawn (the margin is 0 in leagues without draws). Integrating over both
teams' uncertainty gives `P(home) = Phi((d - margin) / sqrt(1 + v))`, with `d` the mean difference
and `v` the two variances added, so unsure teams give probabilities nearer the middle.

After a result each team is updated by moment matching (assumed density filtering, the TrueSkill
update): the posterior is replaced by the Gaussian with the same mean and variance. No rating
point scale is involved and Elo's margin of victory is ignored: only the result counts.

Games on one date are predicted from the state before that date and updated together, so they
never inform each other (the same rule as `elo.run_elo`). If a team plays twice on a date, its
precision gains from each game are added. Ties in leagues without a draw outcome are not scored
and update nothing.

The settings are chosen by log loss on training and validation seasons only, see `tune_bayes`.
The report compares the model with Elo and the base rate on the rolling-validation folds, and
checks whether the variance is useful. It is not used by `build` or the app.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from datetime import date
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import ingest
from predictor.evaluate import NO_OUTCOME, base_rates, calibration, log_loss, outcome_classes, score
from predictor.leagues import LEAGUES, League
from predictor.rolling import make_folds
from predictor.split import assign_splits

log = logging.getLogger(__name__)

TUNING_SEASONS = 5
FOLDS = 3
MIN_FLOOR = 1e-6  # variances never fall below this
GRID: dict[str, tuple[float, ...]] = {
    "process": (0.00001, 0.00005, 0.0002, 0.0005, 0.001, 0.002, 0.004),
    "carry": (0.4, 0.6, 0.75, 0.9, 0.95, 0.98),
    "home_advantage": (0.1, 0.2, 0.3, 0.4),
    "prior_variance": (0.05, 0.1, 0.25, 0.5, 1.0),
    "draw_margin": (0.15, 0.3, 0.5, 0.7),  # only used in leagues with draws
}


@dataclass(frozen=True)
class BayesParams:
    process: float = 0.001  # variance added per day within a season
    carry: float = 0.75  # share of the mean kept into a new season
    home_advantage: float = 0.2  # in probit units, not applied at neutral sites
    prior_variance: float = 0.5  # new teams start here; seasons pull variance back towards it
    draw_margin: float = 0.5  # half-width of the draw band, in leagues with draws


DEFAULT_PARAMS = BayesParams()


@dataclass(frozen=True)
class BayesResult:
    """`pregame` is indexed by game id in the order of the games given: diff (home minus away mean
    including home advantage), variance (the two teams' variances added) and one probability
    column per class, `p_home`, `p_draw` (only with draws) and `p_away`. `teams` has the mean and
    sd of each team's strength as of `as_of`, the latest game date, scheduled games included
    (so a live league's sd includes random-walk growth up to then), after the time update.
    """

    pregame: pd.DataFrame
    teams: pd.DataFrame
    has_draws: bool

    def probabilities(self) -> np.ndarray:
        columns = ["p_home", "p_draw", "p_away"] if self.has_draws else ["p_home", "p_away"]
        return self.pregame[columns].to_numpy()


def _pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def _cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def outcome_probabilities(
    diff: float, variance: float, margin: float, has_draws: bool
) -> tuple[float, float, float]:
    """(home, draw, away) probabilities. The draw is 0 if the league has none."""
    scale = math.sqrt(1 + variance)
    home = _cdf((diff - margin) / scale)
    away = _cdf((-diff - margin) / scale)
    return (home, 1 - home - away, away) if has_draws else (home, 0.0, 1 - home)


def _win_terms(t: float) -> tuple[float, float]:
    """The mean and variance correction for a win seen with standardised margin `t`."""
    # The ratio of the density to the cdf underflows far in the tail, where it tends to -t.
    if t < -30:
        v = -t  # the ratio tends to -t as t falls, so a win this surprising moves the mean by |t|
    else:
        v = _pdf(t) / _cdf(t)
    return v, v * (v + t)


def _draw_terms(t: float, e: float) -> tuple[float, float]:
    """The same for a draw, with standardised difference `t` and margin `e`."""
    mass = _cdf(e - t) - _cdf(-e - t)
    if mass < 1e-12:  # far from the band the update is a pull towards the band's edge
        v = -(t - e) if t > e else -(t + e)
        return v, 1.0
    v = (_pdf(-e - t) - _pdf(e - t)) / mass
    w = ((e - t) * _pdf(e - t) + (e + t) * _pdf(e + t)) / mass + v * v
    return v, w


def run_bayes(
    games: pd.DataFrame, has_draws: bool, params: BayesParams = DEFAULT_PARAMS
) -> BayesResult:
    """Predict every game from the results of earlier dates and track each team's strength."""
    ordered = games.sort_values(["date", "id"])
    ids, dates = ordered["id"].tolist(), ordered["date"].tolist()
    days = pd.to_datetime(ordered["date"]).to_numpy("datetime64[D]").astype(int).tolist()
    home, away = ordered["home_team_id"].tolist(), ordered["away_team_id"].tolist()
    seasons = ordered["season"].tolist()
    advantage = np.where(ordered["neutral_site"].astype(bool), 0.0, params.home_advantage).tolist()
    final = (ordered["status"] == "final").tolist()
    home_score = ordered["home_score"].to_numpy(float, na_value=np.nan).tolist()
    away_score = ordered["away_score"].to_numpy(float, na_value=np.nan).tolist()
    margin = params.draw_margin if has_draws else 0.0

    mean: dict[str, float] = {}
    variance: dict[str, float] = {}
    last_season: dict[str, int] = {}
    last_day: dict[str, int] = {}

    def enter(team: str, season: int, day: int) -> None:
        """Bring the team's state up to this date: a time update, or a season change."""
        if team not in mean:
            mean[team], variance[team] = 0.0, params.prior_variance
        elif season > last_season[team]:
            carry = params.carry
            mean[team] *= carry
            variance[team] = carry**2 * variance[team] + (1 - carry**2) * params.prior_variance
        else:
            variance[team] += params.process * max(day - last_day[team], 0)
        last_season[team], last_day[team] = season, max(day, last_day.get(team, day))

    rows: list[tuple[float, float, float, float, float]] = []
    for _, group in groupby(range(len(ids)), key=dates.__getitem__):
        day_games = list(group)
        for i in day_games:
            enter(home[i], seasons[i], days[i])
            enter(away[i], seasons[i], days[i])
        shift: dict[str, float] = {}
        precision: dict[str, float] = {}
        for i in day_games:
            h, a = home[i], away[i]
            diff = mean[h] - mean[a] + advantage[i]
            total = variance[h] + variance[a]
            rows.append((diff, total, *outcome_probabilities(diff, total, margin, has_draws)))
            if not final[i] or math.isnan(home_score[i]) or math.isnan(away_score[i]):
                continue
            if home_score[i] == away_score[i] and not has_draws:
                continue
            scale = math.sqrt(1 + total)
            if home_score[i] == away_score[i]:
                v, w = _draw_terms(diff / scale, margin / scale)
                sign = 1.0
            elif home_score[i] > away_score[i]:
                v, w = _win_terms((diff - margin) / scale)
                sign = 1.0
            else:
                v, w = _win_terms((-diff - margin) / scale)
                sign = -1.0
            for team, side in ((h, 1.0), (a, -1.0)):
                var = variance[team]
                shift[team] = shift.get(team, 0.0) + side * sign * var / scale * v
                new_var = max(var * (1 - var / (scale * scale) * w), MIN_FLOOR)
                precision[team] = precision.get(team, 0.0) + 1 / new_var - 1 / var
        for team, change in shift.items():
            mean[team] += change
            variance[team] = 1 / (1 / variance[team] + precision[team])

    as_of = days[-1] if days else 0
    names = list(mean)
    sd = [math.sqrt(variance[t] + params.process * max(as_of - last_day[t], 0)) for t in names]
    pregame = pd.DataFrame(
        rows,
        columns=["diff", "variance", "p_home", "p_draw", "p_away"],
        index=pd.Index(ids, name="id"),
    ).loc[games["id"]]
    if not has_draws:
        pregame = pregame.drop(columns="p_draw")
    teams = pd.DataFrame({"team_id": names, "mean": [mean[t] for t in names], "sd": sd})
    return BayesResult(
        pregame, teams.sort_values("mean", ascending=False, ignore_index=True), has_draws
    )


def tune_bayes(games: pd.DataFrame, has_draws: bool, splits: pd.Series) -> BayesParams:
    """Choose settings by log loss, using games up to the end of validation only.

    Like `elo.tune_elo`: one setting at a time over GRID, repeated while it helps, scored on the
    last few seasons of the training and validation splits.
    """
    split = splits.loc[games["id"]].to_numpy()
    known = games[np.isin(split, ["train", "validation"])]
    outcomes = outcome_classes(known, has_draws)
    recent = sorted(known["season"].unique())[-TUNING_SEASONS:]
    scored = known["season"].isin(recent).to_numpy() & (outcomes != NO_OUTCOME)
    if not scored.any():
        return DEFAULT_PARAMS
    losses: dict[BayesParams, float] = {}

    def loss(params: BayesParams) -> float:
        if params not in losses:
            probs = run_bayes(known, has_draws, params).probabilities()
            losses[params] = log_loss(probs[scored], outcomes[scored])
        return losses[params]

    grid = {k: v for k, v in GRID.items() if has_draws or k != "draw_margin"}
    best = DEFAULT_PARAMS
    for _ in range(3):
        before = best
        for name, values in grid.items():
            best = min([best, *(replace(best, **{name: value}) for value in values)], key=loss)
        if best == before:
            break
    return best


@dataclass(frozen=True)
class FoldResult:
    season: int
    params: BayesParams
    outcomes: np.ndarray
    bayes: np.ndarray
    flat: np.ndarray  # the same means with the variance ignored
    elo: np.ndarray
    home: np.ndarray
    variance: np.ndarray


def fold_results(
    league: League, games: pd.DataFrame, folds: int = FOLDS, today: date | None = None
) -> list[FoldResult]:
    """Each rolling-validation season scored with settings chosen on the seasons before it."""
    results = []
    for fold in make_folds(league, games, folds, today):
        known = games[games["season"] <= fold.season].reset_index(drop=True)
        # Settings come from the seasons before the scored one; the scored season is never read.
        before = known[known["season"] < fold.season]
        stop = int(before["season"].max())
        splits = pd.Series(
            np.where(before["season"] == stop, "validation", "train"),
            index=pd.Index(before["id"], name="id"),
        )
        params = tune_bayes(before, league.has_draws, splits)
        result = run_bayes(known, league.has_draws, params)
        scored = fold.scored
        flat = np.array(
            [
                outcome_probabilities(
                    d, 0.0, params.draw_margin if league.has_draws else 0.0, league.has_draws
                )
                for d in result.pregame["diff"].to_numpy()[scored]
            ]
        )
        classes = 3 if league.has_draws else 2
        flat = flat if league.has_draws else flat[:, [0, 2]]
        results.append(
            FoldResult(
                season=fold.season,
                params=params,
                outcomes=fold.outcomes[scored],
                bayes=result.probabilities()[scored],
                flat=flat,
                elo=fold.elo[scored],
                home=np.tile(base_rates(fold.outcomes[fold.training], classes), (scored.sum(), 1)),
                variance=result.pregame["variance"].to_numpy()[scored],
            )
        )
    return results


def format_league(league: League, results: list[FoldResult]) -> str:
    """Mean measures over the folds, the settings chosen, and checks of the uncertainty."""
    lines = []
    models = {
        "bayes": "bayes",
        "bayes, variance ignored": "flat",
        "elo": "elo",
        "home": "home",
    }
    header = (
        f"{'league':<8}{'model':<26}{'seasons':>8}{'accuracy':>11}{'log loss':>11}{'brier':>11}"
    )
    lines += [header]
    means = {}
    for label, attr in models.items():
        scores = [score(getattr(r, attr), r.outcomes) for r in results]
        cells = {
            m: float(np.mean([s[m] for s in scores])) for m in ("accuracy", "log_loss", "brier")
        }
        means[label] = cells["log_loss"]
        lines.append(
            f"{league.id:<8}{label:<26}{len(results):>8}"
            f"{cells['accuracy']:>11.4f}{cells['log_loss']:>11.4f}{cells['brier']:>11.4f}"
        )
    gap = means["bayes"] - means["elo"]
    verdict = "Bayesian ratings are better" if gap < 0 else "Elo is better"
    lines.append(f"  log loss, bayes minus Elo: {gap:+.4f} ({verdict}; negative favours bayes)")
    lines.append(
        f"  log loss, bayes minus bayes with variance ignored: "
        f"{means['bayes'] - means['bayes, variance ignored']:+.4f}"
    )
    lines.append(
        "  settings by season: "
        + "; ".join(
            f"{r.season}: process {r.params.process}, carry {r.params.carry}, "
            f"home {r.params.home_advantage}, prior {r.params.prior_variance}"
            + (f", margin {r.params.draw_margin}" if league.has_draws else "")
            for r in results
        )
    )
    outcomes = np.concatenate([r.outcomes for r in results])
    probs = np.concatenate([r.bayes for r in results])
    variance = np.concatenate([r.variance for r in results])
    high = variance > np.median(variance)
    for name, mask in (("low", ~high), ("high", high)):
        lines.append(
            f"  {name} uncertainty (combined variance "
            f"{variance[mask].min():.2f} to {variance[mask].max():.2f}, {mask.sum()} games): "
            f"log loss {log_loss(probs[mask], outcomes[mask]):.4f}, "
            f"mean |p - 0.5| {np.abs(probs[mask][:, 0] - 0.5).mean():.3f}"
        )
    table = calibration(probs[:, 0], (outcomes == 0).astype(float), buckets=5)
    lines.append("  calibration of the home-win probability (predicted -> observed, games):")
    lines.append(
        "    "
        + "; ".join(
            f"{r.mean_predicted:.2f} -> {r.observed:.2f} ({r.games})" for r in table.itertuples()
        )
    )
    return "\n".join(lines)


def format_teams(result: BayesResult, names: dict[str, str], top: int = 10) -> str:
    """The strongest and weakest teams' mean and sd."""
    teams = result.teams
    lines = [f"  strength at the latest date (mean ± sd, probit units), top and bottom {top}:"]
    rows = pd.concat([teams.head(top), teams.tail(top)]).drop_duplicates("team_id")
    for row in rows.itertuples():
        lines.append(
            f"    {names.get(row.team_id, row.team_id):<28}{row.mean:>+7.2f} ± {row.sd:.2f}"
        )
    return "\n".join(lines)


def run(raw_dir: Path, leagues: list[str], folds: int = FOLDS) -> str:
    """The report for the given leagues.

    Scores use the rolling-validation folds, so only training and validation seasons. The final
    strengths come from settings chosen on the training and validation splits and then run over
    every finished game up to the latest date, as ratings are.
    """
    parts = []
    for league_id in leagues:
        league = LEAGUES[league_id]
        teams, games = ingest.load_games(raw_dir, league_id)
        parts.append(format_league(league, fold_results(league, games, folds)))
        params = tune_bayes(games, league.has_draws, assign_splits(games))
        names = dict(zip(teams["id"], teams["name"], strict=False))
        parts.append(format_teams(run_bayes(games, league.has_draws, params), names))
    return "\n\n".join(parts) + (
        "\n\nSettings and scores use training and validation seasons only; the test split is not "
        "scored. Few seasons, so small gaps are within noise."
    )
