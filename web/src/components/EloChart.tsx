import type { RatingPoint } from "../api/types";
import { dayNumber, formatDate, monthStarts } from "../lib/dates";
import { useScrubber } from "../lib/useScrubber";
import { useWidth } from "../lib/useWidth";

const HEIGHT = 260;
const MARGIN = { top: 12, right: 14, bottom: 26, left: 44 };
/** A longer break than this is an offseason: the line stops instead of implying a trend. */
const BREAK_DAYS = 45;

/** `history` must have at least one point, oldest first. */
export function EloChart({ history, teamName }: { history: RatingPoint[]; teamName: string }) {
  const [ref, width] = useWidth<HTMLDivElement>(640);

  const days = history.map((point) => dayNumber(point.date));
  const from = days[0]!;
  const to = days.at(-1)!;
  const ticks = niceTicks(history.map((point) => point.elo));
  const low = ticks[0]!;
  const high = ticks.at(-1)!;
  const bottom = HEIGHT - MARGIN.bottom;
  const right = width - MARGIN.right;
  const x = (day: number) => MARGIN.left + (to === from ? 0.5 : (day - from) / (to - from)) * (right - MARGIN.left);
  const y = (elo: number) => bottom - ((elo - low) / (high - low)) * (bottom - MARGIN.top);

  const { active, props } = useScrubber(
    days.map(x),
    `${teamName} Elo rating by date`,
    (index) => `${formatDate(history[index]!.date)}: ${Math.round(history[index]!.elo)}`,
  );
  const shown = history[active ?? history.length - 1]!;
  const shownX = x(dayNumber(shown.date));

  const line = history
    .map((point, index) => {
      const at = `${x(days[index]!).toFixed(1)} ${y(point.elo).toFixed(1)}`;
      const startsSegment = index === 0 || days[index]! - days[index - 1]! > BREAK_DAYS;
      // The zero-length line makes a one-game segment visible through its round caps.
      return startsSegment ? `M${at}l0 0` : `L${at}`;
    })
    .join("");

  return (
    <figure className="chart">
      <p className="readout">
        <strong>{Math.round(shown.elo)}</strong>{" "}
        <span className="muted">
          {active === null && "Latest, "}
          {formatDate(shown.date)}
        </span>
      </p>
      <div ref={ref} className="plot" {...props}>
        <svg width={width} height={HEIGHT} aria-hidden="true">
          {ticks.map((tick) => (
            <g key={tick}>
              <line className="grid" x1={MARGIN.left} x2={right} y1={y(tick)} y2={y(tick)} />
              <text className="tick" x={MARGIN.left - 8} y={y(tick)} dy="0.32em" textAnchor="end">
                {tick}
              </text>
            </g>
          ))}
          {monthTicks(from, to, right - MARGIN.left)
            // Labels centered too close to an edge would be cut off.
            .filter(({ day }) => x(day) >= 30 && x(day) <= width - 30)
            .map(({ day, label }) => (
              <g key={day}>
                <line className="axis" x1={x(day)} x2={x(day)} y1={bottom} y2={bottom + 5} />
                <text className="tick" x={x(day)} y={HEIGHT - 6} textAnchor="middle">
                  {label}
                </text>
              </g>
            ))}
          {active !== null && <line className="axis" x1={shownX} x2={shownX} y1={MARGIN.top} y2={bottom} />}
          <path className="line" d={line} />
          <circle className="dot" cx={shownX} cy={y(shown.elo)} r="5" />
        </svg>
      </div>
      <figcaption className="muted small">
        Rating after each game over the last two years, with a gap wherever the team went more than{" "}
        {BREAK_DAYS} days without playing. Hover, tap or use the arrow keys to read a date.
      </figcaption>
      <details>
        <summary>Show ratings as a table</summary>
        <div className="scroll" tabIndex={0} role="region" aria-label="Elo rating by date, table">
          <table>
            <thead>
              <tr>
                <th scope="col">Date</th>
                <th scope="col" className="number">
                  Elo
                </th>
              </tr>
            </thead>
            <tbody>
              {history
                .map((point, index) => (
                  <tr key={index}>
                    <td>{formatDate(point.date)}</td>
                    <td className="number">{Math.round(point.elo)}</td>
                  </tr>
                ))
                .reverse()}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}

/** Round, evenly spaced axis values that enclose the data. */
function niceTicks(values: number[]): number[] {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const step = [10, 20, 25, 50, 100, 200, 250, 500].find((size) => (max - min) / size <= 4) ?? 1000;
  const first = Math.floor(min / step);
  const last = Math.max(Math.ceil(max / step), first + 1);
  return Array.from({ length: last - first + 1 }, (_, index) => (first + index) * step);
}

function monthTicks(from: number, to: number, pixels: number) {
  const pixelsPerMonth = (pixels / Math.max(to - from, 1)) * 30.4;
  const step = [1, 2, 3, 6].find((months) => months * pixelsPerMonth >= 66) ?? 12;
  return monthStarts(from, to, step);
}
