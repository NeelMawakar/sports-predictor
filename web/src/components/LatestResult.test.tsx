import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LatestResult } from "./LatestResult";

const now = new Date(2026, 2, 15, 12);

describe("LatestResult", () => {
  it("shows the date and age of a fresh result", () => {
    render(<LatestResult date="2026-03-03" now={now} />);
    expect(screen.getByText("Latest result: Mar 3, 2026 (12 days ago)")).toBeVisible();
    expect(screen.queryByText(/out of date/)).not.toBeInTheDocument();
  });

  it("flags a result older than 14 days", () => {
    render(<LatestResult date="2026-02-28" now={now} />);
    expect(screen.getByText(/Feb 28, 2026 \(15 days ago\) – may be out of date/)).toBeVisible();
  });

  it("does not flag exactly 14 days", () => {
    render(<LatestResult date="2026-03-01" now={now} />);
    expect(screen.queryByText(/out of date/)).not.toBeInTheDocument();
  });

  it("says so when there are no results", () => {
    render(<LatestResult date={null} now={now} />);
    expect(screen.getByText("No results yet")).toBeVisible();
  });

  it("never shows a negative age", () => {
    render(<LatestResult date="2026-03-16" now={now} />);
    expect(screen.getByText("Latest result: Mar 16, 2026 (today)")).toBeVisible();
  });
});
