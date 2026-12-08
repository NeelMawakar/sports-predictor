import { describe, expect, it } from "vitest";
import { gapSummary, intervalText, MEASURES } from "./metrics";

const [accuracy, logLoss] = MEASURES as [(typeof MEASURES)[number], (typeof MEASURES)[number]];

describe("gapSummary", () => {
  it("calls a higher accuracy clearly ahead only when the interval excludes zero", () => {
    expect(gapSummary(accuracy, { difference: 0.02, low: 0.005, high: 0.035 })).toMatch(
      /^Accuracy: \+2\.0 points .* The neural network is clearly ahead\.$/,
    );
    expect(gapSummary(accuracy, { difference: -0.02, low: -0.035, high: -0.005 })).toMatch(/Elo alone is clearly ahead\.$/);
  });

  it("reads a lower log loss as better", () => {
    expect(gapSummary(logLoss, { difference: 0.01, low: 0.004, high: 0.016 })).toMatch(/Elo alone is clearly ahead\.$/);
  });

  it("treats an interval touching zero as unclear and never prints a negative zero", () => {
    const text = gapSummary(logLoss, { difference: -0.0001, low: -0.01, high: 0 });
    expect(text).toContain("includes zero");
    expect(text).toContain("Log loss: 0.000 (95%");
  });
});

describe("intervalText", () => {
  it("writes the percent sign once for accuracy", () => {
    expect(intervalText(accuracy, { low: 0.653, high: 0.687 })).toBe("65.3 to 68.7%");
    expect(intervalText(logLoss, { low: 0.6, high: 0.65 })).toBe("0.600 to 0.650");
  });
});
