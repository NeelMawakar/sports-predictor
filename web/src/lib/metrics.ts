import type { Metrics, ModelId } from "../api/types";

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
};

export const MEASURES: Measure[] = [
  {
    id: "accuracy",
    name: "Accuracy",
    higherIsBetter: true,
    explanation: "How often the most likely outcome was the one that happened.",
    format: (value) => `${(value * 100).toFixed(1)}%`,
  },
  {
    id: "logLoss",
    name: "Log loss",
    higherIsBetter: false,
    explanation: "How far off the probabilities were, with confident misses punished hardest.",
    format: (value) => value.toFixed(3),
  },
  {
    id: "brier",
    name: "Brier score",
    higherIsBetter: false,
    explanation: "The squared gap between the probabilities and what happened, averaged over games.",
    format: (value) => value.toFixed(3),
  },
];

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
