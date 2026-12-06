import type { CalibrationBucket } from "../api/types";
import { useScrubber } from "../lib/useScrubber";
import { useWidth } from "../lib/useWidth";

const MARGIN = { top: 10, right: 18, left: 44 };
const COUNTS = { gap: 34, height: 52, caption: 24 };
const TICKS = [0, 0.25, 0.5, 0.75, 1];

const percent = (value: number) => `${Math.round(value * 100)}%`;
const range = ({ low, high }: CalibrationBucket) => `${Math.round(low * 100)}–${percent(high)}`;

/** `buckets` must have at least one bucket, and no empty ones. */
export function CalibrationChart({ buckets }: { buckets: CalibrationBucket[] }) {
  const [ref, width] = useWidth<HTMLDivElement>(420);
  const size = width - MARGIN.left - MARGIN.right;
  const x = (value: number) => MARGIN.left + value * size;
  const y = (value: number) => MARGIN.top + (1 - value) * size;
  const countsBottom = y(0) + COUNTS.gap + COUNTS.height;
  const most = Math.max(...buckets.map((bucket) => bucket.games));

  const describe = (index: number) => {
    const bucket = buckets[index]!;
    return `Predicted ${percent(bucket.meanPredicted)}, won ${percent(bucket.observed)}, ${bucket.games.toLocaleString("en-US")} ${bucket.games === 1 ? "game" : "games"}`;
  };
  const { active, props } = useScrubber(
    buckets.map((bucket) => x(bucket.meanPredicted)),
    "Calibration by predicted home win chance",
    describe,
  );

  return (
    <div className="calibration">
      <figure className="chart">
        <ul className="legend">
          <li>
            <span className="key-dot" /> Group of games
          </li>
          <li>
            <span className="key-line" /> Ideal: predicted equals actual
          </li>
        </ul>
        <p className="readout-small">
          {active === null ? (
            <span className="muted">Hover, tap or use the arrow keys to read a group.</span>
          ) : (
            describe(active)
          )}
        </p>
        <p className="tick-title">Home team won</p>
        <div ref={ref} className="plot" {...props}>
          <svg width={width} height={countsBottom + COUNTS.caption} aria-hidden="true">
            {TICKS.map((tick) => (
              <g key={tick}>
                <line className="grid" x1={x(0)} x2={x(1)} y1={y(tick)} y2={y(tick)} />
                <line className="grid" x1={x(tick)} x2={x(tick)} y1={y(0)} y2={y(1)} />
                <text className="tick" x={x(0) - 8} y={y(tick)} dy="0.32em" textAnchor="end">
                  {percent(tick)}
                </text>
                <text className="tick" x={x(tick)} y={y(0) + 17} textAnchor="middle">
                  {percent(tick)}
                </text>
              </g>
            ))}
            <line className="ideal" x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} />
            {buckets.map((bucket, index) => {
              const barHeight = Math.max((bucket.games / most) * COUNTS.height, 1);
              const center = x(bucket.meanPredicted);
              return (
                <g key={bucket.low} className={active === index ? "bucket-active" : undefined}>
                  <line className="miss" x1={center} x2={center} y1={y(bucket.meanPredicted)} y2={y(bucket.observed)} />
                  <circle className="dot" cx={center} cy={y(bucket.observed)} r={active === index ? 7 : 5} />
                  <rect
                    className="count"
                    x={x(bucket.low) + 1}
                    y={countsBottom - barHeight}
                    width={Math.max(x(bucket.high) - x(bucket.low) - 2, 1)}
                    height={barHeight}
                  />
                </g>
              );
            })}
            <line className="axis" x1={x(0)} x2={x(1)} y1={countsBottom} y2={countsBottom} />
            <text className="tick" x={x(0) - 8} y={countsBottom - COUNTS.height} dy="0.6em" textAnchor="end">
              {most.toLocaleString("en-US")}
            </text>
            <text className="tick" x={x(0) - 8} y={countsBottom} textAnchor="end">
              0
            </text>
            <text className="tick" x={x(0.5)} y={countsBottom + 17} textAnchor="middle">
              Games, by predicted home win chance
            </text>
          </svg>
        </div>
        <figcaption className="muted small">
          Left to right: the home team’s predicted win chance. Dots above the line won more often than
          predicted, dots below it less often.
        </figcaption>
      </figure>
      <table className="calibration-table">
        <caption>The same groups in numbers</caption>
        <thead>
          <tr>
            <th scope="col">Range</th>
            <th scope="col" className="number">
              Predicted
            </th>
            <th scope="col" className="number">
              Home won
            </th>
            <th scope="col" className="number">
              Games
            </th>
          </tr>
        </thead>
        <tbody>
          {buckets.map((bucket) => (
            <tr key={bucket.low}>
              <th scope="row">{range(bucket)}</th>
              <td className="number">{percent(bucket.meanPredicted)}</td>
              <td className="number">{percent(bucket.observed)}</td>
              <td className="number">{bucket.games.toLocaleString("en-US")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
