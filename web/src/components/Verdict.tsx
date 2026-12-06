import type { Game } from "../api/types";
import { percentagesFor, pickFor, verdictFor } from "../lib/predictions";

const VERDICTS = {
  correct: { label: "Correct", icon: "M3 8.5 6.5 12 13 4.5" },
  wrong: { label: "Wrong", icon: "M4 4l8 8M12 4l-8 8" },
  tie: { label: "Tied game", icon: "M3 6h10M3 10.5h10" },
};

/** What was predicted for a finished game and whether that came true. */
export function Verdict({ game, hasDraws }: { game: Game; hasDraws: boolean }) {
  const verdict = verdictFor(game, hasDraws);
  if (!verdict || !game.prediction) return <span className="muted">No prediction</span>;

  const pick = pickFor(game.prediction, hasDraws);
  const { percent } = percentagesFor(game.prediction, hasDraws).find((part) => part.outcome === pick)!;
  const { label, icon } = VERDICTS[verdict];
  return (
    <span>
      <span className={`verdict verdict-${verdict}`}>
        <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
          <path d={icon} />
        </svg>
        {label}
      </span>{" "}
      <span className="muted">
        Pick: {pick === "draw" ? "draw" : game[pick].name} ({percent}%)
      </span>
    </span>
  );
}
