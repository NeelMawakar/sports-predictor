// The API sends local calendar dates (YYYY-MM-DD). They have no time zone, so they are
// parsed as UTC and formatted as UTC, which keeps the calendar day wherever this runs.

const DAY_MS = 86_400_000;

function utcFormat(options: Intl.DateTimeFormatOptions) {
  return new Intl.DateTimeFormat("en-US", { ...options, timeZone: "UTC" });
}

const formats = {
  full: utcFormat({ weekday: "long", month: "long", day: "numeric", year: "numeric" }),
  short: utcFormat({ month: "short", day: "numeric", year: "numeric" }),
  month: utcFormat({ month: "short", year: "numeric" }),
};

function parse(date: string): number | null {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(date);
  return match ? Date.UTC(Number(match[1]), Number(match[2]) - 1, Number(match[3])) : null;
}

/** "2026-01-05" becomes "Jan 5, 2026" (short) or "Monday, January 5, 2026" (full). */
export function formatDate(date: string, style: "short" | "full" = "short"): string {
  const time = parse(date);
  return time === null ? date : formats[style].format(time);
}

/** Whole days from a YYYY-MM-DD date to today's local calendar day (negative for the future). */
export function daysAgo(date: string, now: Date = new Date()): number {
  const time = parse(date);
  if (time === null) return NaN;
  return Math.round((Date.UTC(now.getFullYear(), now.getMonth(), now.getDate()) - time) / DAY_MS);
}

/** Days since 1970-01-01, for placing dates on an axis. */
export function dayNumber(date: string): number {
  return (parse(date) ?? NaN) / DAY_MS;
}

/** The first day of every `step`-th month (counted from January) between two day numbers. */
export function monthStarts(from: number, to: number, step: number): { day: number; label: string }[] {
  const year = new Date(from * DAY_MS).getUTCFullYear();
  const result: { day: number; label: string }[] = [];
  for (let month = 0, day = 0; (day = Date.UTC(year, month, 1) / DAY_MS) <= to; month += step) {
    if (day >= from) result.push({ day, label: formats.month.format(day * DAY_MS) });
  }
  return result;
}
