"""Season simulator: play out the rest of a regular season many times with Elo probabilities.

From a cut-off date, Elo ratings are taken from games before it (games on or after it are hidden
from the rating run, so their results cannot leak in). Every regular-season game from the cut-off
on is then played out `simulations` times and the table is rebuilt each time. Ratings stay fixed
at their cut-off values during the simulation: updating them game by game would barely change the
numbers for the cost of a Python loop over simulated games, and it is not done.

Table: points are 3/1/0 in the Premier League and one per win elsewhere. In NFL and MLB a real tie
counts half a win in the standings (played games and the actual table); simulated games there never
tie, because Elo gives two outcomes. The NHL is ranked by wins, since the data has no overtime-loss
points. Ties in points are broken at random, once per simulation. "Top N" is a place in this
overall league table, not a conference or division playoff berth.

`check` compares the title and top-N probabilities from past training and validation seasons with
what happened, against a baseline of current standings with equal future strength. A report only,
never reading the test split, and nothing in `build` or the app uses it.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import ingest
from predictor.elo import EloParams, elo_probabilities, run_elo, tune_elo
from predictor.evaluate import calibration, outcome_classes
from predictor.leagues import LEAGUES, League
from predictor.split import assign_splits, completed_seasons

log = logging.getLogger(__name__)

SIMULATIONS = 2000
SEED = 0
CUTOFF_SHARES = (0.5, 0.75)
CHECK_SEASONS = 3
MIN_PRIOR_SEASONS = 2
# Ties in points are broken by noise smaller than the gap between any two points totals.
TIEBREAK_SCALE = 0.1
LEVEL = 0.0005  # Brier differences smaller than this are called level


def default_top(teams: int) -> int:
    """The top quarter of the table, rounded up: 8 of 30, 5 of 20. Not tuned on any result."""
    return max(1, math.ceil(teams / 4))


def game_points(
    home_score: np.ndarray, away_score: np.ndarray, has_draws: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Table points of the home and away side for finished games."""
    home_win, away_win = home_score > away_score, home_score < away_score
    tied = ~home_win & ~away_win
    if has_draws:
        return 3.0 * home_win + tied, 3.0 * away_win + tied
    return home_win + 0.5 * tied, away_win + 0.5 * tied


def standings(games: pd.DataFrame, teams: list[str], has_draws: bool) -> np.ndarray:
    """Points of each of `teams` over the finished games given."""
    final = games[games["status"] == "final"]
    home, away = game_points(
        final["home_score"].to_numpy(float), final["away_score"].to_numpy(float), has_draws
    )
    points = pd.Series(0.0, index=teams)
    points = points.add(
        pd.Series(home, index=final["home_team_id"].to_numpy()).groupby(level=0).sum(), fill_value=0
    )
    points = points.add(
        pd.Series(away, index=final["away_team_id"].to_numpy()).groupby(level=0).sum(), fill_value=0
    )
    return points.reindex(teams).to_numpy()


def place_shares(points: np.ndarray, top: int) -> np.ndarray:
    """Each team's share of the top `top` places when equal points split the places evenly.

    This is what a random tiebreak gives in expectation. With no ties it is 1 or 0.
    """
    ahead = (points[None, :] > points[:, None]).sum(axis=1)
    level = (points[None, :] == points[:, None]).sum(axis=1)
    return np.clip((top - ahead) / level, 0.0, 1.0)


@dataclass(frozen=True)
class Simulation:
    """`table` has a row per team: points so far, games left, expected final points, and the
    chances of finishing first (`p_title`) and in the top `top` places (`p_top`).
    """

    season: int
    cutoff: str
    simulations: int
    top: int
    table: pd.DataFrame


def choose_params(league: League, games: pd.DataFrame, season: int) -> EloParams:
    """Elo settings chosen on the seasons before `season` only (the last of them as validation)."""
    prior = games[games["season"] < season].reset_index(drop=True)
    seasons = sorted(prior["season"].unique())
    if len(seasons) < MIN_PRIOR_SEASONS:
        raise ValueError(f"{league.id}: need {MIN_PRIOR_SEASONS} seasons before {season}")
    split = np.where(prior["season"] == seasons[-1], "validation", "train")
    return tune_elo(
        prior, league.has_draws, pd.Series(split, index=pd.Index(prior["id"], name="id"))
    )


def _remaining_probabilities(
    league: League, games: pd.DataFrame, season: int, cutoff: str, params: EloParams, equal: bool
) -> tuple[pd.DataFrame, np.ndarray]:
    """The regular-season games from the cut-off on, and their outcome probabilities.

    Later seasons are dropped and results from the cut-off on are removed before rating, so
    nothing at or after the cut-off can influence the ratings or the draw model.
    """
    known = games[games["season"] <= season].reset_index(drop=True)
    hidden = ((known["season"] == season) & (known["date"] >= cutoff)).to_numpy()
    known["home_score"] = known["home_score"].astype("Float64")
    known["away_score"] = known["away_score"].astype("Float64")
    known.loc[hidden, ["home_score", "away_score"]] = np.nan
    known.loc[hidden, "status"] = "scheduled"
    result = run_elo(known, league.has_draws, params)
    outcomes = outcome_classes(known, league.has_draws)
    if equal:
        result = replace(result, pregame=result.pregame.assign(diff=0.0))
    probs = elo_probabilities(result, outcomes, np.ones(len(known), dtype=bool))
    if equal and league.has_draws:
        draw = probs[:, 1]  # equal strength: no side is favoured, whatever the draw rate
        probs = np.column_stack([(1 - draw) / 2, draw, (1 - draw) / 2])
    remaining = hidden & (known["season_type"] == "regular").to_numpy()
    return known[remaining], probs[remaining]


def simulate(
    league: League,
    games: pd.DataFrame,
    season: int,
    cutoff: str,
    simulations: int = SIMULATIONS,
    seed: int = SEED,
    top: int | None = None,
    params: EloParams | None = None,
    equal_strength: bool = False,
) -> Simulation:
    """Play the season's regular-season games from `cutoff` (YYYY-MM-DD, included) on.

    `params` default to Elo settings chosen on earlier seasons. With `equal_strength` every game
    has equal chances (draws as often as Elo's draw model gives at equal ratings), which keeps the
    standings and drops what Elo knows about the teams.
    """
    if simulations < 1:
        raise ValueError("simulations must be at least 1")
    regular = games[(games["season"] == season) & (games["season_type"] == "regular")]
    if regular.empty:
        raise ValueError(f"{league.id}: no regular-season games in {season}")
    teams = sorted(set(regular["home_team_id"]) | set(regular["away_team_id"]))
    top = default_top(len(teams)) if top is None else top
    if not 1 <= top <= len(teams):
        raise ValueError(f"top must be between 1 and {len(teams)}")
    params = params or choose_params(league, games, season)

    played = regular[regular["date"] < cutoff]
    points = standings(played, teams, league.has_draws)
    left, probs = _remaining_probabilities(league, games, season, cutoff, params, equal_strength)
    left = left.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    index = {team: i for i, team in enumerate(teams)}
    home = np.zeros((len(teams), len(left)))
    away = np.zeros((len(teams), len(left)))
    home[left["home_team_id"].map(index), np.arange(len(left))] = 1
    away[left["away_team_id"].map(index), np.arange(len(left))] = 1
    # Points of the home and away side for each class: home, (draw,) away.
    values = (
        np.array([[3.0, 1.0, 0.0], [0.0, 1.0, 3.0]])
        if league.has_draws
        else np.array([[1.0, 0.0], [0.0, 1.0]])
    )

    draws = rng.random((len(left), simulations))
    cumulative = probs.cumsum(axis=1)[:, :-1]  # the last class takes whatever is left
    classes = (draws[:, None, :] >= cumulative[:, :, None]).sum(axis=1)
    totals = points[:, None] + home @ values[0][classes] + away @ values[1][classes]

    noise = rng.random(totals.shape) * TIEBREAK_SCALE
    place = (-(totals + noise)).argsort(axis=0).argsort(axis=0)
    table = pd.DataFrame(
        {
            "team_id": teams,
            "points": points,
            "games_left": (home.sum(axis=1) + away.sum(axis=1)).astype(int),
            "expected_points": totals.mean(axis=1),
            "p_title": (place == 0).mean(axis=1),
            "p_top": (place < top).mean(axis=1),
        }
    )
    return Simulation(season, cutoff, simulations, top, table)


def cutoff_for(games: pd.DataFrame, season: int, share: float) -> str:
    """The date of the regular-season game `share` of the way through the season's games."""
    if not 0 < share < 1:
        raise ValueError("share must be between 0 and 1")
    regular = games[(games["season"] == season) & (games["season_type"] == "regular")]
    dates = sorted(regular["date"])
    if not dates:
        raise ValueError(f"no regular-season games in {season}")
    return dates[int(share * len(dates))]


def check_seasons(games: pd.DataFrame, seasons: int, today: date | None = None) -> list[int]:
    """The last `seasons` completed seasons of the training and validation splits, oldest first.

    Each needs `MIN_PRIOR_SEASONS` seasons before it. Test seasons never appear.
    """
    if seasons < 1:
        raise ValueError("seasons must be at least 1")
    split = assign_splits(games, today).loc[games["id"]].to_numpy()
    done = set(completed_seasons(games, today))
    usable = {int(s) for s in games["season"][np.isin(split, ["train", "validation"])]} & done
    every = sorted(int(s) for s in games["season"].unique())
    usable = sorted(s for s in usable if every.index(s) >= MIN_PRIOR_SEASONS)
    return usable[-seasons:]


def check(
    league: League,
    games: pd.DataFrame,
    seasons: int = CHECK_SEASONS,
    shares: tuple[float, ...] = CUTOFF_SHARES,
    simulations: int = SIMULATIONS,
    seed: int = SEED,
    today: date | None = None,
) -> pd.DataFrame:
    """Predicted and actual title and top-N outcomes of each team, season and cut-off.

    The columns are league_id, season, share, model (`elo` or `equal`), team_id, p_title, p_top,
    y_title and y_top. The actual columns are shares: equal points split the places evenly, the
    same as a random tiebreak does in expectation.
    """
    rows = []
    for season in check_seasons(games, seasons, today):
        params = choose_params(league, games, season)
        regular = games[(games["season"] == season) & (games["season_type"] == "regular")]
        for share in shares:
            cutoff = cutoff_for(games, season, share)
            for model in ("elo", "equal"):
                sim = simulate(
                    league,
                    games,
                    season,
                    cutoff,
                    simulations,
                    seed,
                    params=params,
                    equal_strength=model == "equal",
                )
                teams = sim.table["team_id"].tolist()
                final = standings(regular, teams, league.has_draws)
                log.info("%s %s %.0f%% %s", league.id, season, share * 100, model)
                rows.append(
                    sim.table[["team_id", "p_title", "p_top"]].assign(
                        league_id=league.id,
                        season=season,
                        share=share,
                        model=model,
                        y_title=place_shares(final, 1),
                        y_top=place_shares(final, sim.top),
                    )
                )
    columns = [
        "league_id",
        "season",
        "share",
        "model",
        "team_id",
        "p_title",
        "p_top",
        "y_title",
        "y_top",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.concat(rows, ignore_index=True)[columns]


def brier(p: pd.Series, y: pd.Series) -> float:
    """Mean squared error of probabilities against actual shares, over teams."""
    return float(((p - y) ** 2).mean())


def format_table(sim: Simulation, names: dict[str, str] | None = None) -> str:
    """One simulated table, best expected points first."""
    names = names or {}
    table = sim.table.sort_values(["expected_points", "p_title"], ascending=False)
    lines = [
        f"season {sim.season}, from {sim.cutoff}, {sim.simulations} simulations, "
        f"top {sim.top} of the regular-season table",
        f"{'team':<24}{'points':>8}{'left':>6}{'expected':>10}{'title':>8}{f'top {sim.top}':>8}",
    ]
    for row in table.itertuples():
        name = names.get(row.team_id, row.team_id)[:23]
        lines.append(
            f"{name:<24}{row.points:>8.1f}{row.games_left:>6}{row.expected_points:>10.1f}"
            f"{row.p_title:>7.1%} {row.p_top:>7.1%}"
        )
    return "\n".join(lines)


def format_check(results: pd.DataFrame, simulations: int = SIMULATIONS) -> str:
    """Brier scores of Elo simulation and the equal-strength baseline, then Elo's calibration."""
    lines = [
        "Season simulator check: training and validation seasons only, never the test split.",
        "Brier score per team (mean of squared error; lower is better) against what happened.",
        "Baseline: current standings, every future game equally likely for both sides.",
    ]
    for league, rows in results.groupby("league_id", sort=False):
        seasons = sorted(rows["season"].unique())
        count = rows.groupby(["season", "share"]).ngroups
        lines += [
            "",
            f"{league}: seasons {', '.join(str(s) for s in seasons)}, {simulations} simulations,"
            f" {count} season-cutoffs",
            f"{'target':<8}{'cutoff':>8}{'elo':>10}{'baseline':>10}{'elo - base':>12}  verdict",
        ]
        for target in ("title", "top"):
            for share in [*sorted(rows["share"].unique()), None]:
                part = rows if share is None else rows[rows["share"] == share]
                scores = {
                    model: brier(
                        part.loc[part["model"] == model, f"p_{target}"],
                        part.loc[part["model"] == model, f"y_{target}"],
                    )
                    for model in ("elo", "equal")
                }
                gap = scores["elo"] - scores["equal"]
                verdict = (
                    "level" if abs(gap) < LEVEL else "Elo better" if gap < 0 else "baseline better"
                )
                label = "all" if share is None else f"{share:.0%}"
                lines.append(
                    f"{target:<8}{label:>8}{scores['elo']:>10.4f}{scores['equal']:>10.4f}"
                    f"{gap:>+12.4f}  {verdict}"
                )
        elo = rows[rows["model"] == "elo"]
        for target in ("title", "top"):
            table = calibration(elo[f"p_{target}"].to_numpy(), elo[f"y_{target}"].to_numpy(), 5)
            lines += ["", f"{league} Elo calibration, {target} (team-season-cutoffs pooled)"]
            lines.append(f"{'predicted':>12}{'mean predicted':>16}{'observed':>10}{'teams':>8}")
            for row in table.itertuples():
                lines.append(
                    f"{row.bucket_low:>5.1f}-{row.bucket_high:<5.1f}{row.mean_predicted:>16.3f}"
                    f"{row.observed:>10.3f}{row.games:>8}"
                )
    lines += [
        "",
        "Few seasons and cut-offs: a verdict here is a small sample, and cut-offs of one season "
        "share their outcome.",
    ]
    return "\n".join(lines)


def run_check(
    raw_dir: Path,
    leagues: list[str],
    seasons: int = CHECK_SEASONS,
    simulations: int = SIMULATIONS,
    seed: int = SEED,
) -> str:
    """The check of the given leagues as text."""
    results = []
    for league_id in leagues:
        _, games = ingest.load_games(raw_dir, league_id)
        results.append(
            check(LEAGUES[league_id], games, seasons, simulations=simulations, seed=seed)
        )
    return format_check(pd.concat(results, ignore_index=True), simulations)


def run(
    raw_dir: Path,
    league_id: str,
    season: int,
    cutoff: str,
    simulations: int = SIMULATIONS,
    seed: int = SEED,
    top: int | None = None,
) -> str:
    """One simulated table of a past, completed season as text."""
    teams, games = ingest.load_games(raw_dir, league_id)
    if season not in completed_seasons(games):
        raise ValueError(f"{league_id} {season} is not a completed season")
    date.fromisoformat(cutoff)
    sim = simulate(LEAGUES[league_id], games, season, cutoff, simulations, seed, top)
    text = format_table(sim, dict(zip(teams["id"], teams["name"], strict=True)))
    if season in check_seasons(games, 100):
        return text
    return text + "\n\nNote: this season is in the test split; the table is a report only."
