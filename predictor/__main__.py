"""Command line: download, build, validate, scores, backtest, ensemble, bayes, simulate, tune."""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from predictor.leagues import LEAGUES

RAW_DIR = Path("data/raw")
DB_PATH = Path("data/predictor.db")
MODELS = ("neural", "elo", "home")
MEASURES = ("accuracy", "log loss", "brier")


def format_report(rows: list[tuple[str, str, int, float, float, float]]) -> str:
    """A table of (league, model, games, accuracy, log loss, Brier) rows.

    An asterisk marks the best value of each measure in a league, whichever model it belongs to.
    """
    lines = [f"{'league':<8}{'model':<8}{'games':>7}{'accuracy':>11}{'log loss':>11}{'brier':>11}"]
    for league in dict.fromkeys(row[0] for row in rows):
        scores = {row[1]: row for row in rows if row[0] == league}
        best = (
            max(row[3] for row in scores.values()),
            min(row[4] for row in scores.values()),
            min(row[5] for row in scores.values()),
        )
        lines.append("")
        for model in MODELS:
            if model not in scores:
                continue
            _, _, games, *values = scores[model]
            cells = "".join(
                f"{value:>10.4f}{'*' if value == top else ' '}"
                for value, top in zip(values, best, strict=True)
            )
            lines.append(f"{league:<8}{model:<8}{games:>7}{cells}".rstrip())
        for baseline in MODELS[1:]:
            if "neural" in scores and baseline in scores:
                lines.append(_compare(scores["neural"][3:], scores[baseline][3:], baseline))
    lines += ["", "* best in league (highest accuracy, lowest log loss and Brier score)"]
    return "\n".join(lines)


def _compare(neural: tuple[float, ...], baseline: tuple[float, ...], name: str) -> str:
    parts = []
    for measure, ours, theirs in zip(MEASURES, neural, baseline, strict=True):
        gain = ours - theirs if measure == "accuracy" else theirs - ours
        verdict = "better" if gain > 0 else "worse" if gain < 0 else "equal"
        parts.append(f"{measure} {ours - theirs:+.4f} ({verdict})")
    return f"  neural vs {name}: " + ", ".join(parts)


def format_intervals(
    metric_rows: list[tuple[str, str, float, float, float, float, float, float]],
    gap_rows: list[tuple[str, str, float, float, float]],
) -> str:
    """95% bootstrap intervals per model, then neural minus Elo with a verdict on each measure."""
    lines = ["", "95% intervals over the test games (resampled with replacement)"]
    lines.append(f"{'league':<8}{'model':<8}{'accuracy':>18}{'log loss':>18}{'brier':>18}")
    for league, model, *bounds in metric_rows:
        cells = "".join(
            f"{f'{low:.4f} to {high:.4f}':>18}"
            for low, high in zip(bounds[::2], bounds[1::2], strict=True)
        )
        lines.append(f"{league:<8}{model:<8}{cells}")
    lines += ["", "neural minus Elo, same resampled games; 'unclear' means the interval holds 0"]
    for league, measure, difference, low, high in gap_rows:
        if low <= 0 <= high:
            verdict = "unclear"
        else:
            better = (difference > 0) == (measure == "accuracy")
            verdict = "neural better" if better else "Elo better"
        label = measure.replace("_", " ")
        lines.append(
            f"{league:<8}{label:<10}{difference:>+9.4f}  ({low:+.4f} to {high:+.4f})  {verdict}"
        )
    return "\n".join(lines)


def report(db_path: Path) -> str:
    """The stored test metrics as a table."""
    if not db_path.is_file():
        raise FileNotFoundError(f"{db_path} does not exist; run `predictor build` first")
    with closing(sqlite3.connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT league_id, model, games, accuracy, log_loss, brier FROM metrics ORDER BY rowid"
        ).fetchall()
        bounds = connection.execute(
            "SELECT league_id, model, accuracy_low, accuracy_high, log_loss_low, log_loss_high,"
            " brier_low, brier_high FROM metrics ORDER BY rowid"
        ).fetchall()
        gaps = connection.execute(
            "SELECT league_id, measure, difference, low, high FROM metric_gaps ORDER BY rowid"
        ).fetchall()
    return format_report(rows) + "\n" + format_intervals(bounds, gaps)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="predictor", description="Predicts game outcomes.")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="download the source datasets")
    download.add_argument("--refresh", action="store_true", help="download files again")
    build = commands.add_parser("build", help="train the models and write the database")
    for command in (download, build):
        command.add_argument(
            "--league", nargs="+", action="extend", choices=list(LEAGUES), help="default: all"
        )
        command.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    validate = commands.add_parser(
        "validate", help="score the models on several past seasons, without the test split"
    )
    validate.add_argument(
        "--league", nargs="+", action="extend", choices=list(LEAGUES), help="default: all"
    )
    validate.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    validate.add_argument("--folds", type=int, default=3, help="seasons to score (default: 3)")
    backtest = commands.add_parser(
        "backtest",
        help="walk-forward report over past seasons including test ones (never choose with it)",
    )
    backtest.add_argument(
        "--league", nargs="+", action="extend", choices=list(LEAGUES), help="default: all"
    )
    backtest.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    backtest.add_argument("--seasons", type=int, default=3, help="seasons to score (default: 3)")
    ensemble = commands.add_parser(
        "ensemble", help="blend of network and Elo with weights learned from earlier seasons"
    )
    ensemble.add_argument(
        "--league", nargs="+", action="extend", choices=list(LEAGUES), help="default: all"
    )
    ensemble.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ensemble.add_argument("--folds", type=int, default=4, help="seasons used (default: 4)")
    bayes = commands.add_parser(
        "bayes", help="Bayesian ratings with uncertainty against Elo, validation seasons only"
    )
    bayes.add_argument(
        "--league", nargs="+", action="extend", choices=list(LEAGUES), help="default: all"
    )
    bayes.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    bayes.add_argument("--folds", type=int, default=3, help="seasons to score (default: 3)")
    simulate = commands.add_parser(
        "simulate",
        help="play out the rest of a past season with Elo (report), or --check against history",
    )
    simulate.add_argument(
        "--league", nargs="+", action="extend", choices=list(LEAGUES), help="default: all (--check)"
    )
    simulate.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    simulate.add_argument("--season", type=int, help="a completed season, the year it ends in")
    simulate.add_argument(
        "--cutoff", help="YYYY-MM-DD inside the season; games from it on are played"
    )
    simulate.add_argument("--simulations", type=int, default=2000, help="default: 2000")
    simulate.add_argument("--seed", type=int, default=0)
    simulate.add_argument(
        "--top", type=int, help="places counted in the top-N chance (default: quarter)"
    )
    simulate.add_argument(
        "--check", action="store_true", help="compare with past training and validation seasons"
    )
    simulate.add_argument("--seasons", type=int, default=3, help="seasons to check (default: 3)")
    tune = commands.add_parser(
        "tune", help="choose each league's network settings by rolling validation and save them"
    )
    tune.add_argument(
        "--league", nargs="+", action="extend", choices=list(LEAGUES), help="default: all"
    )
    tune.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    tune.add_argument("--folds", type=int, default=3, help="seasons to score (default: 3)")
    scores = commands.add_parser(
        "scores", help="Poisson score model against Elo on validation seasons (epl, nhl, mlb)"
    )
    scores.add_argument(
        "--league", nargs="+", choices=["epl", "nhl", "mlb"], default=["epl"], help="default: epl"
    )
    scores.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    scores.add_argument("--folds", type=int, default=3, help="seasons to score (default: 3)")
    drift = commands.add_parser(
        "drift", help="flag test-split windows where home-win calibration drifts (report)"
    )
    drift.add_argument(
        "--league", nargs="+", action="extend", choices=list(LEAGUES), help="default: all"
    )
    drift.add_argument("--db", type=Path, default=DB_PATH)
    drift.add_argument("--window", type=int, default=100, help="games per window (default: 100)")
    show = commands.add_parser("report", help="show the stored test metrics")
    for command in (build, show):
        command.add_argument("--db", type=Path, default=DB_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "report":
        try:
            print(report(args.db))
        except FileNotFoundError as error:
            print(error, file=sys.stderr)
            return 1
        return 0

    if args.command == "drift":
        from predictor.drift import run as run_drift

        try:
            print(run_drift(args.db, list(dict.fromkeys(args.league or LEAGUES)), args.window))
        except (FileNotFoundError, ValueError, sqlite3.Error) as error:
            print(error, file=sys.stderr)
            return 1
        return 0

    # Imported here so that `report` starts without pandas.
    leagues = list(dict.fromkeys(getattr(args, "league", None) or LEAGUES))
    if args.command == "tune":
        from predictor.tuning import tune_leagues

        tune_leagues(args.raw_dir, leagues, args.folds)
    elif args.command == "scores":
        from predictor.scores import run

        print(run(args.raw_dir, args.folds, tuple(args.league)))
    elif args.command == "simulate":
        from predictor import simulate as simulator

        if args.check:
            try:
                print(
                    simulator.run_check(
                        args.raw_dir, leagues, args.seasons, args.simulations, args.seed
                    )
                )
            except ValueError as error:
                print(error, file=sys.stderr)
                return 1
        else:
            if len(leagues) != 1 or args.season is None or args.cutoff is None:
                print(
                    "simulate needs exactly one --league, --season and --cutoff (or --check)",
                    file=sys.stderr,
                )
                return 2
            try:
                print(
                    simulator.run(
                        args.raw_dir,
                        leagues[0],
                        args.season,
                        args.cutoff,
                        args.simulations,
                        args.seed,
                        args.top,
                    )
                )
            except ValueError as error:
                print(error, file=sys.stderr)
                return 1
    elif args.command == "backtest":
        from predictor.backtest import run

        print(run(args.raw_dir, leagues, args.seasons))
    elif args.command == "bayes":
        from predictor.bayes import run as run_bayes

        print(run_bayes(args.raw_dir, leagues, args.folds))
    elif args.command == "ensemble":
        from predictor.ensemble import run as run_ensemble

        print(run_ensemble(args.raw_dir, leagues, args.folds))
    elif args.command == "validate":
        from predictor.rolling import validate

        print(validate(args.raw_dir, leagues, args.folds))
    elif args.command == "download":
        from predictor.sources import download

        download(args.raw_dir, leagues, refresh=args.refresh)
    else:
        from predictor.pipeline import build

        build(args.raw_dir, args.db, leagues)
    return 0


if __name__ == "__main__":
    sys.exit(main())
