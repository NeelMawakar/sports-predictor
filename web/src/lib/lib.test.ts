import { describe, expect, it } from "vitest";
import { makeGame } from "../test/helpers";
import { formatDate } from "./dates";
import { pickFor, verdictFor, wholePercentages } from "./predictions";

describe("formatDate", () => {
  it("keeps the calendar day in a time zone behind UTC", () => {
    expect(new Date("2026-01-05").getDate()).toBe(4); // The trap this guards against.
    expect(formatDate("2026-01-05")).toBe("Jan 5, 2026");
    expect(formatDate("2026-01-05", "full")).toBe("Monday, January 5, 2026");
  });
});

describe("wholePercentages", () => {
  it.each([
    [[0.634, 0.366], [63, 37]],
    [[0.505, 0.495], [51, 49]],
    [[1 / 3, 1 / 3, 1 / 3], [34, 33, 33]],
    [[0.446, 0.277, 0.277], [44, 28, 28]],
    [[1, 0], [100, 0]],
  ])("rounds %j to %j", (values, expected) => {
    const result = wholePercentages(values);
    expect(result.reduce((a, b) => a + b)).toBe(100);
    expect(result).toEqual(expected);
  });
});

describe("picks", () => {
  it("uses unrounded probabilities", () => {
    expect(pickFor({ home: 0.4999, draw: 0, away: 0.5001 }, false)).toBe("away");
    expect(pickFor({ home: 0.3, draw: 0.4, away: 0.3 }, true)).toBe("draw");
  });

  it("judges a level score by whether the league predicts draws", () => {
    const level = makeGame({ status: "final", homeScore: 20, awayScore: 20 });
    expect(verdictFor(level, false)).toBe("tie");
    expect(verdictFor(level, true)).toBe("wrong");
    expect(verdictFor({ ...level, prediction: { home: 0.3, draw: 0.4, away: 0.3 } }, true)).toBe("correct");
    expect(verdictFor({ ...level, prediction: null }, true)).toBeNull();
  });
});
