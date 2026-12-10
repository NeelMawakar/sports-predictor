import { render } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { vi } from "vitest";
import type { Game, League } from "../api/types";
import { routes } from "../routes";

export const NBA: League = { id: "nba", name: "NBA", sport: "Basketball", hasDraws: false, games: 100, latestResult: "2026-01-05", metrics: [] };
export const EPL: League = { id: "epl", name: "Premier League", sport: "Soccer", hasDraws: true, games: 100, latestResult: "2026-01-05", metrics: [] };

export function makeGame(overrides: Partial<Game> = {}): Game {
  return {
    id: "nba-1",
    leagueId: "nba",
    season: 2026,
    seasonType: "regular",
    date: "2026-01-05",
    neutralSite: false,
    status: "scheduled",
    home: { id: "nba-home", name: "Home Town", abbreviation: "HOM" },
    away: { id: "nba-away", name: "Away City", abbreviation: "AWY" },
    homeScore: null,
    awayScore: null,
    prediction: { home: 0.634, draw: 0, away: 0.366 },
    reasons: [],
    ...overrides,
  };
}

export type Reply = { status?: number; body: unknown } | "network error" | "pending";

/** Stubs fetch. Unhandled paths answer with the two leagues or with no games. */
export function stubApi(handle: (url: URL) => Reply | undefined) {
  const requests: { url: string; signal: AbortSignal }[] = [];
  vi.stubGlobal("fetch", (path: string, { signal }: { signal: AbortSignal }) => {
    requests.push({ url: path, signal });
    const url = new URL(path, "http://test");
    const reply =
      handle(url) ??
      (url.pathname === "/api/leagues" ? { body: { leagues: [NBA, EPL] } } : { body: { games: [], total: 0 } });
    if (reply === "network error") return Promise.reject(new TypeError("Failed to fetch"));
    if (reply === "pending") return new Promise(() => {});
    return Promise.resolve(Response.json(reply.body, { status: reply.status ?? 200 }));
  });
  return requests;
}

export function renderApp(path: string) {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(<RouterProvider router={router} />);
  return router;
}
