import { api } from "../api/client";
import type { Metrics, PerformanceResponse } from "../api/types";
import { CalibrationChart } from "../components/CalibrationChart";
import { LatestResult } from "../components/LatestResult";
import { Empty, ErrorNotice, Loading } from "../components/Status";
import { formatDate } from "../lib/dates";
import { gapSummary, intervalText, leadersFor, MEASURES, MODELS, summaryFor } from "../lib/metrics";
import { useRequest } from "../lib/useRequest";
import { useLeague } from "./Layout";

export function PerformancePage() {
  const league = useLeague();
  const { state, retry } = useRequest(league.id, (signal) => api.performance(league.id, signal));
  return (
    <>
      <title>{`${league.name} performance – Sports Predictor`}</title>
      <h1>{league.name} model performance</h1>
      <LatestResult date={league.latestResult} />
      {state.status === "loading" && <Loading label="Loading performance…" />}
      {state.status === "error" && (
        <ErrorNotice what="the performance figures" error={state.error} onRetry={retry} />
      )}
      {state.status === "ready" &&
        (state.data.metrics.length > 0 ? (
          <Performance key={league.id} {...state.data} />
        ) : (
          <Empty title="Not measured yet">
            <p>Figures appear here once the model has been tested on finished games.</p>
          </Empty>
        ))}
    </>
  );
}

function Performance({ testFrom, testTo, metrics, gaps, calibration }: PerformanceResponse) {
  const games = metrics[0]!.games;
  const sameGames = metrics.every((row) => row.games === games);
  const buckets = calibration.filter((bucket) => bucket.games > 0);
  return (
    <>
      <p className="intro">
        Measured on {sameGames && <strong>{games.toLocaleString("en-US")}</strong>} finished games, from{" "}
        <strong>{formatDate(testFrom)}</strong> to <strong>{formatDate(testTo)}</strong>. The neural network was not
        trained on any of them.
      </p>

      <section aria-labelledby="comparison">
        <h2 id="comparison">Compared with two simple baselines</h2>
        <MetricsTable metrics={metrics} showGames={!sameGames} />
        <dl className="measures">
          {MEASURES.map((measure) => (
            <div key={measure.id}>
              <dt>{measure.name}</dt>
              <dd>{measure.explanation}</dd>
              <dd className="finding">{summaryFor(measure, metrics)}</dd>
            </div>
          ))}
        </dl>
        <p className="muted small">
          Under each figure is its 95% interval: when the test games were resampled many times, 95% of the
          resampled figures fell inside it. Small gaps can be chance, especially over few games.
        </p>
        {gaps && (
          <div>
            <h3 id="gap">Neural network minus Elo alone</h3>
            <p className="muted small">
              Both models are scored on the same resampled games, so this is tighter than comparing the two
              intervals above.
            </p>
            <ul aria-labelledby="gap" className="gaps">
              {MEASURES.map((measure) => (
                <li key={measure.id}>{gapSummary(measure, gaps[measure.id])}</li>
              ))}
            </ul>
          </div>
        )}
      </section>

      <section aria-labelledby="calibration">
        <h2 id="calibration">Calibration</h2>
        <p className="intro">
          When the neural network gives home teams a 70% chance, they should win about 70% of the time. Each
          dot is a group of test games with similar predictions.
        </p>
        {buckets.length > 0 ? (
          <CalibrationChart buckets={buckets} />
        ) : (
          <Empty title="No calibration data for this league" />
        )}
      </section>
    </>
  );
}

function MetricsTable({ metrics, showGames }: { metrics: Metrics[]; showGames: boolean }) {
  return (
    <table className="metrics">
      <thead>
        <tr>
          <th scope="col">Model</th>
          {MEASURES.map((measure) => (
            <th key={measure.id} scope="col" className="number">
              {measure.name} <span className="note">{measure.higherIsBetter ? "Higher is better" : "Lower is better"}</span>
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {MODELS.map((model) => {
          const row = metrics.find((candidate) => candidate.model === model.id);
          if (!row) return null;
          return (
            <tr key={model.id}>
              <th scope="row">
                {model.name} <span className="note">{model.description}</span>
                {showGames && <span className="note">{row.games.toLocaleString("en-US")} games</span>}
              </th>
              {MEASURES.map((measure) => {
                const leaders = leadersFor(measure, metrics);
                const leads = metrics.length > 1 && leaders.includes(model.id);
                return (
                  <td key={measure.id} className={leads ? "number leads" : "number"}>
                    {measure.format(row[measure.id])}{" "}
                    {leads && <span className="note">{leaders.length > 1 ? "Tied best" : "Best"}</span>}{" "}
                    <span className="note interval">95%: {intervalText(measure, row.interval[measure.id])}</span>
                  </td>
                );
              })}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
