import type { Gap, Interval, Metrics, ModelId } from "../api/types";

export const MODELS: { id: ModelId; name: string; description: string }[] = [
  { id: "neural", name: "Neural network", description: "Makes the predictions on this site" },
  { id: "elo", name: "Elo alone", description: "Baseline: only the teams’ ratings" },
  { id: "home", name: "Home baseline", description: "Baseline: past home-win rate, same for every game" },
];

export type Measure = {
  id: "accuracy" | "logLoss" | "brier";
  name: string;
  higherIsBetter: boolean;
  explanation: string;
  format: (value: number) => string;
  /** A signed difference, in percentage points for accuracy. */
  formatGap: (value: number) => string;
};

export const MEASURES: Measure[] = [
  {
    id: "accuracy",
    name: "Accuracy",
    higherIsBetter: true,
    explanation: "How often the most likely outcome was the one that happened.",
    format: (value) => `${(value * 100).toFixed(1)}%`,
    formatGap: (value) => `${signed((value * 100).toFixed(1))} points`,
  },
  {
    id: "logLoss",
    name: "Log loss",
    higherIsBetter: false,
    explanation: "How far off the probabilities were, with confident misses punished hardest.",
    format: (value) => value.toFixed(3),
    formatGap: (value) => signed(value.toFixed(3)),
  },
  {
    id: "brier",
    name: "Brier score",
    higherIsBetter: false,
    explanation: "The squared gap between the probabilities and what happened, averaged over games.",
    format: (value) => value.toFixed(3),
    formatGap: (value) => signed(value.toFixed(3)),
  },
];

/** Adds a plus to a positive number and a true minus sign to a negative one; a zero keeps neither. */
function signed(text: string): string {
  if (Number(text) === 0) return text.replace("-", "");
  return text.startsWith("-") ? `\u2212${text.slice(1)}` : `+${text}`;
}

/** "65.3 to 68.7%" style range; the unit of an accuracy range is written once, at the end. */
export function intervalText(measure: Measure, { low, high }: Interval): string {
  const [from, to] = [measure.format(low), measure.format(high)];
  return measure.id === "accuracy" ? `${from.replace("%", "")} to ${to}` : `${from} to ${to}`;
}

/**
 * What the neural network minus Elo gap says. The sign of "better" depends on the measure. When the
 * interval holds zero the data cannot say which model is ahead, whatever the point estimate shows.
 */
export function gapSummary(measure: Measure, gap: Gap): string {
  const range = `${measure.formatGap(gap.low)} to ${measure.formatGap(gap.high)}`;
  const head = `${measure.name}: ${measure.formatGap(gap.difference)} (95% interval ${range}).`;
  if (gap.low <= 0 && gap.high >= 0) {
    return `${head} The interval includes zero, so this gap could be chance.`;
  }
  const neuralAhead = (gap.difference > 0) === measure.higherIsBetter;
  return `${head} ${neuralAhead ? "The neural network" : "Elo alone"} is clearly ahead.`;
}

/** The leading models. Values that look equal as displayed share the lead. */
export function leadersFor(measure: Measure, metrics: Metrics[]): ModelId[] {
  const values = metrics.map((row) => row[measure.id]);
  const best = measure.format(measure.higherIsBetter ? Math.max(...values) : Math.min(...values));
  return metrics.filter((row) => measure.format(row[measure.id]) === best).map((row) => row.model);
}

/** One plain sentence about who did best on a measure, whoever that is. */
export function summaryFor(measure: Measure, metrics: Metrics[]): string | null {
  const neural = metrics.find((row) => row.model === "neural");
  const baselines = metrics.filter((row) => row.model !== "neural");
  if (!neural || baselines.length === 0) return null;

  const value = (id: ModelId) => measure.format(metrics.find((row) => row.model === id)![measure.id]);
  const name = (id: ModelId) => MODELS.find((model) => model.id === id)!.name;
  const leaders = leadersFor(measure, metrics);
  const rival = leadersFor(measure, baselines)[0]!;

  if (!leaders.includes("neural")) {
    return `${leaders.map(name).join(" and ")} beat the neural network, ${value(rival)} to ${value("neural")}.`;
  }
  if (leaders.length > 1) return `${leaders.map(name).join(" and ")} tied for best at ${value("neural")}.`;
  return `The neural network did best, ${value("neural")} to ${value(rival)} for the closest baseline (${name(rival)}).`;
}
