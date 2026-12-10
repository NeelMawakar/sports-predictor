import { Link } from "react-router";
import type { Game, Probabilities } from "../api/types";
import { teamPath } from "../lib/paths";
import { percentagesFor, resultOf } from "../lib/predictions";
import { shownReasons } from "../lib/reasons";
import { Verdict } from "./Verdict";

type Props = { game: Game; hasDraws: boolean };

export function GameRow({ game, hasDraws }: Props) {
  const result = resultOf(game);
  const notes = [game.seasonType === "postseason" && "Postseason", game.neutralSite && "Neutral site"]
    .filter(Boolean)
    .join(" · ");

  const side = (which: "home" | "away") => (
    <div className={`side side-${which}${result && result !== which ? " side-not-won" : ""}`}>
      <Link to={teamPath(game.leagueId, game[which].id)}>{game[which].name}</Link>
      {result && <span className="score">{game[`${which}Score`]}</span>}
    </div>
  );

  return (
    <li className="game">
      <div className="sides">
        {side("home")}
        {side("away")}
      </div>
      {game.prediction && <Probability game={game} prediction={game.prediction} hasDraws={hasDraws} />}
      <Reasons game={game} />
      <p className="game-foot small">
        {result ? (
          <Verdict game={game} hasDraws={hasDraws} />
        ) : (
          !game.prediction && <span className="muted">No prediction yet</span>
        )}
        {notes && <span className="muted">{notes}</span>}
      </p>
    </li>
  );
}

function Probability({ game, prediction, hasDraws }: Props & { prediction: Probabilities }) {
  const parts = percentagesFor(prediction, hasDraws);
  return (
    <>
      <div className="bar" aria-hidden="true">
        {parts.map(
          ({ outcome, percent }) =>
            percent > 0 && <span key={outcome} className={`fill-${outcome}`} style={{ flexGrow: percent }} />,
        )}
      </div>
      <div className="percentages">
        {parts.map(({ outcome, percent }) => (
          <span key={outcome}>
            {outcome === "draw" ? (
              <span className="muted">Draw </span>
            ) : (
              <span className="visually-hidden">{game[outcome].name} win chance </span>
            )}
            <strong>{percent}%</strong>
          </span>
        ))}
      </div>
    </>
  );
}

function Reasons({ game }: { game: Game }) {
  const reasons = shownReasons(game);
  if (!game.prediction || reasons.length === 0) return null;
  return (
    <details className="reasons small">
      <summary>Why this prediction</summary>
      <ul>
        {reasons.map(({ feature, label, side, points }) => (
          <li key={feature}>
            {label}: <strong>{side === "home" ? "raises" : "lowers"} {game.home.name}’s win chance by {points} points</strong>
          </li>
        ))}
      </ul>
      <p className="muted">
        How far each input moved the home win chance from what an average value would give. Inputs overlap, so the
        shifts don’t add up.
      </p>
    </details>
  );
}
