import { Link } from "react-router";
import type { Game, Probabilities } from "../api/types";
import { teamPath } from "../lib/paths";
import { percentagesFor, resultOf } from "../lib/predictions";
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
