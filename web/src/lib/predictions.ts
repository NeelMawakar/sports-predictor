import type { Game, Probabilities } from "../api/types";

export type Outcome = "home" | "draw" | "away";

/** The outcomes a league's predictions cover, in display order. */
function outcomesFor(hasDraws: boolean): Outcome[] {
  return hasDraws ? ["home", "draw", "away"] : ["home", "away"];
}

/**
 * Whole percentages that add up to exactly 100 (largest remainder method): round everything
 * down, then give the missing points to the values that lost the most.
 */
export function wholePercentages(values: number[]): number[] {
  const sum = values.reduce((a, b) => a + b, 0);
  if (!(sum > 0)) return values.map(() => 0);
  const exact = values.map((value) => (value / sum) * 100);
  const result = exact.map(Math.floor);
  const missing = 100 - result.reduce((a, b) => a + b, 0);
  exact
    .map((value, index) => ({ index, remainder: value - Math.floor(value) }))
    .sort((a, b) => b.remainder - a.remainder || a.index - b.index)
    .slice(0, missing)
    .forEach(({ index }) => result[index]!++);
  return result;
}

export function percentagesFor(prediction: Probabilities, hasDraws: boolean) {
  const outcomes = outcomesFor(hasDraws);
  const percentages = wholePercentages(outcomes.map((outcome) => prediction[outcome]));
  return outcomes.map((outcome, index) => ({ outcome, percent: percentages[index]! }));
}

/** The most likely outcome, from the unrounded probabilities. */
export function pickFor(prediction: Probabilities, hasDraws: boolean): Outcome {
  return outcomesFor(hasDraws).reduce((best, outcome) =>
    prediction[outcome] > prediction[best] ? outcome : best,
  );
}

export function resultOf(game: Game): Outcome | null {
  if (game.status !== "final" || game.homeScore === null || game.awayScore === null) return null;
  if (game.homeScore === game.awayScore) return "draw";
  return game.homeScore > game.awayScore ? "home" : "away";
}

/**
 * "tie" is for a level game in a league whose predictions have no draw (an NFL tie, say):
 * neither possible pick could have been right.
 */
export function verdictFor(game: Game, hasDraws: boolean): "correct" | "wrong" | "tie" | null {
  const result = resultOf(game);
  if (result === null || game.prediction === null) return null;
  if (result === "draw" && !hasDraws) return "tie";
  return pickFor(game.prediction, hasDraws) === result ? "correct" : "wrong";
}
