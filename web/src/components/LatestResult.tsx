import { daysAgo, formatDate } from "../lib/dates";

export const STALE_AFTER_DAYS = 14;

/** How old a league's newest result is, since the data source can lag by weeks. */
export function LatestResult({ date, now }: { date: string | null; now?: Date }) {
  if (date === null) return <p className="muted latest-result">No results yet</p>;
  // Dates are US Eastern; a viewer further west can be a day behind, so never show a negative age.
  const days = Math.max(0, daysAgo(date, now));
  const age = days === 0 ? "today" : days === 1 ? "1 day ago" : `${days} days ago`;
  const stale = days > STALE_AFTER_DAYS;
  return (
    <p className="muted latest-result">
      Latest result: {formatDate(date)} ({age}){stale && " – may be out of date"}
    </p>
  );
}
