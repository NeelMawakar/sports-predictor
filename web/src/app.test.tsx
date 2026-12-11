import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import type { PerformanceResponse, TeamResponse } from "./api/types";
import { makeGame, renderApp, stubApi, type Reply } from "./test/helpers";

const upcoming = () => screen.findByRole("region", { name: "Upcoming games" });
const recent = () => screen.findByRole("region", { name: "Recent results" });

/** Answers the games endpoint for one view and leaves the rest to the defaults. */
const gamesFor = (view: string, reply: (url: URL) => Reply) => (url: URL) =>
  url.searchParams.get("view") === view ? reply(url) : undefined;

describe("games", () => {
  it("opens the first league and shows upcoming win chances without a draw", async () => {
    stubApi(gamesFor("upcoming", () => ({ body: { games: [makeGame()], total: 1 } })));
    const router = renderApp("/");
    const game = await within(await upcoming()).findByRole("listitem");
    expect(router.state.location.pathname).toBe("/nba");
    expect(game).toHaveTextContent("Home Town win chance 63%");
    expect(game).toHaveTextContent("Away City win chance 37%");
    expect(screen.queryByText(/draw/i)).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Monday, January 5, 2026" })).toBeVisible();
  });

  it("shows the draw in leagues that have them", async () => {
    const game = makeGame({ leagueId: "epl", prediction: { home: 0.446, draw: 0.277, away: 0.277 } });
    stubApi(gamesFor("upcoming", () => ({ body: { games: [game], total: 1 } })));
    renderApp("/epl");
    expect(await within(await upcoming()).findByRole("listitem")).toHaveTextContent(/44%.*Draw 28%.*28%/);
  });

  it("shows the score, the pick and whether it was right", async () => {
    const final = { status: "final", awayScore: 101 } as const;
    const games = [makeGame({ ...final, id: "a", homeScore: 110 }), makeGame({ ...final, id: "b", homeScore: 90 })];
    stubApi(gamesFor("recent", () => ({ body: { games, total: 2 } })));
    renderApp("/nba");
    const rows = await within(await recent()).findAllByRole("listitem");
    expect(rows[0]).toHaveTextContent(/110.*101.*Correct.*Pick: Home Town \(63%\)/);
    expect(rows[1]).toHaveTextContent(/90.*101.*Wrong.*Pick: Home Town \(63%\)/);
    expect(await upcoming()).toHaveTextContent("No upcoming NBA games");
  });

  it("explains a prediction in words and skips inputs it cannot name", async () => {
    const reasons = [
      { feature: "elo_diff", effect: 0.081 },
      { feature: "home_rest_days", effect: -0.034 },
      { feature: "unknown_input", effect: 0.5 },
      { feature: "postseason", effect: 0.001 },
    ];
    stubApi(gamesFor("upcoming", () => ({ body: { games: [makeGame({ reasons })], total: 1 } })));
    renderApp("/nba");
    const why = await within(await upcoming()).findByText("Why this prediction");
    const game = why.closest(".game")!;
    expect(why.closest("details")).not.toHaveAttribute("open");
    expect(game).toHaveTextContent("Elo rating gap: raises Home Town’s win chance by 8 points");
    expect(game).toHaveTextContent("Home side's rest: lowers Home Town’s win chance by 3 points");
    expect(game).not.toHaveTextContent("unknown_input");
    expect(game).not.toHaveTextContent("Postseason game");
  });

  it("shows no explanation when a game has no reasons", async () => {
    stubApi(gamesFor("upcoming", () => ({ body: { games: [makeGame()], total: 1 } })));
    renderApp("/nba");
    await within(await upcoming()).findByRole("listitem");
    expect(screen.queryByText("Why this prediction")).toBeNull();
  });

  it("loads more pages, and keeps earlier games when a page fails", async () => {
    const all = Array.from({ length: 12 }, (_, index) => makeGame({ id: `g${index}` }));
    let failures = 1;
    const requests = stubApi(
      gamesFor("upcoming", (url) => {
        const offset = Number(url.searchParams.get("offset"));
        if (offset > 0 && failures-- > 0) return "network error";
        return { body: { games: all.slice(offset, offset + 10), total: all.length } };
      }),
    );
    renderApp("/nba");
    const list = within(await upcoming());
    await userEvent.click(await list.findByRole("button", { name: /Load more/ }));
    expect(await list.findByRole("alert")).toHaveTextContent("Couldn’t load more games");
    expect(list.getAllByRole("listitem")).toHaveLength(10);
    await userEvent.click(list.getByRole("button", { name: "Try again" }));
    expect(await list.findByText("All 12 shown")).toBeVisible();
    expect(list.getAllByRole("listitem")).toHaveLength(12);
    expect(list.queryByRole("button")).not.toBeInTheDocument();
    expect(requests.at(-1)!.url).toContain("offset=10");
  });

  it("aborts the old league's requests when the league changes", async () => {
    const requests = stubApi((url) => (url.pathname === "/api/leagues/nba/games" ? "pending" : undefined));
    renderApp("/nba");
    await upcoming();
    await userEvent.click(screen.getByRole("link", { name: "Premier League" }));
    expect(await screen.findByText("No upcoming Premier League games")).toBeVisible();
    const old = requests.filter((request) => request.url.includes("/nba/"));
    expect(old).toHaveLength(2);
    expect(old.every((request) => request.signal.aborted)).toBe(true);
  });
});

it("shows the server's message when the database is missing, and recovers on retry", async () => {
  let missing = true;
  stubApi((url) =>
    missing && url.pathname === "/api/leagues"
      ? { status: 503, body: { error: "Run the build first." } }
      : undefined,
  );
  renderApp("/nba");
  const alert = await screen.findByRole("alert");
  expect(alert).toHaveTextContent("The predictions database isn’t available");
  expect(alert).toHaveTextContent("Run the build first.");
  missing = false;
  await userEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(await upcoming()).toBeVisible();
});

function spread(accuracy: number, a: number, logLoss: number, l: number, brier: number, b: number) {
  return {
    accuracy: { low: accuracy - a, high: accuracy + a },
    logLoss: { low: logLoss - l, high: logLoss + l },
    brier: { low: brier - b, high: brier + b },
  };
}

it("says so plainly when a baseline beats the neural network", async () => {
  const body: PerformanceResponse = {
    testFrom: "2024-10-22",
    testTo: "2025-06-15",
    metrics: [
      { model: "neural", games: 1234, accuracy: 0.641, logLoss: 0.62, brier: 0.215, interval: spread(0.641, 0.02, 0.62, 0.01, 0.215, 0.004) },
      { model: "elo", games: 1234, accuracy: 0.655, logLoss: 0.63, brier: 0.2151, interval: spread(0.655, 0.02, 0.63, 0.01, 0.2151, 0.004) },
      { model: "home", games: 1234, accuracy: 0.55, logLoss: 0.69, brier: 0.248, interval: spread(0.55, 0.02, 0.69, 0.01, 0.248, 0.004) },
    ],
    gaps: {
      accuracy: { difference: -0.014, low: -0.03, high: 0.002 },
      logLoss: { difference: -0.01, low: -0.015, high: -0.005 },
      brier: { difference: 0, low: -0.003, high: 0.003 },
    },
    calibration: [{ low: 0.6, high: 0.7, meanPredicted: 0.65, observed: 0.71, games: 321 }],
  };
  stubApi((url) => (url.pathname.endsWith("/performance") ? { body } : undefined));
  renderApp("/nba/performance");
  expect(await screen.findByText("Elo alone beat the neural network, 65.5% to 64.1%.")).toBeVisible();
  expect(screen.getByText(/^The neural network did best, 0.620 to 0.630/)).toBeVisible();
  expect(screen.getByText("Neural network and Elo alone tied for best at 0.215.")).toBeVisible();
  expect(screen.getByRole("cell", { name: "65.5% Best 95%: 63.5 to 67.5%" })).toBeVisible();
  expect(screen.getByRole("cell", { name: "64.1% 95%: 62.1 to 66.1%" })).toBeVisible();
  const gaps = within(screen.getByRole("list", { name: "Neural network minus Elo alone" }));
  expect(gaps.getByText(/^Accuracy: −1\.4 points \(95% interval −3\.0 points to \+0\.2 points\)\. The interval includes zero/)).toBeVisible();
  expect(gaps.getByText(/^Log loss: −0\.010 .* The neural network is clearly ahead\.$/)).toBeVisible();
  expect(gaps.getByText(/^Brier score: 0\.000 .* includes zero/)).toBeVisible();
  expect(screen.getByText(/Measured on/)).toHaveTextContent("1,234 finished games, from Oct 22, 2024 to Jun 15, 2025");
  expect(screen.getByRole("row", { name: "60–70% 65% 71% 321" })).toBeVisible();
});

it("shows a team without finished games as not rated yet", async () => {
  const details: TeamResponse = {
    team: { id: "nba-new", name: "New Town", abbreviation: "NEW", leagueId: "nba", elo: null },
    history: [],
    games: [],
  };
  stubApi((url) => (url.pathname === "/api/teams/nba-new" ? { body: details } : undefined));
  renderApp("/nba/teams/nba-new");
  expect(await screen.findByRole("heading", { level: 1, name: "New Town Not rated yet" })).toBeVisible();
  expect(screen.getByText("Not rated yet", { selector: "h3, p, div" })).toBeVisible();
  expect(screen.getByText("No finished games yet")).toBeVisible();
});

it("links ratings to a team page whose chart can be read with the keyboard", async () => {
  const team = { id: "nba-home", name: "Home Town", abbreviation: "HOM", elo: 1612.4 };
  const details: TeamResponse = {
    team: { ...team, leagueId: "nba" },
    history: [
      { date: "2026-01-03", elo: 1600 },
      { date: "2026-01-05", elo: 1612.4 },
    ],
    games: [makeGame({ status: "final", homeScore: 99, awayScore: 98 })],
  };
  stubApi((url) => {
    if (url.pathname.endsWith("/teams")) return { body: { teams: [{ ...team, lastPlayed: "2026-01-05" }] } };
    return url.pathname === "/api/teams/nba-home" ? { body: details } : undefined;
  });
  renderApp("/nba/ratings");
  await userEvent.click(await screen.findByRole("link", { name: "Home Town" }));
  const chart = await screen.findByRole("slider");
  expect(chart).toHaveAttribute("aria-valuetext", "Jan 5, 2026: 1612");
  chart.focus();
  await userEvent.keyboard("{ArrowLeft}");
  await waitFor(() => expect(chart).toHaveAttribute("aria-valuetext", "Jan 3, 2026: 1600"));
  expect(screen.getByRole("row", { name: /vs\. Away City Won 99–98 Correct/ })).toBeVisible();
});

describe("season simulator", () => {
  const row = (id: string, name: string, over: object = {}) => ({
    team: { id, name, abbreviation: id.slice(-3).toUpperCase() },
    points: 20,
    gamesLeft: 5,
    expectedPoints: 25.04,
    pTitle: 0.5,
    pTop: 0.8,
    ...over,
  });
  const season = (teams: object[], over: object = {}) => ({
    leagueId: "nba",
    season: 2026,
    simulations: 2000,
    top: 1,
    hasDraws: false,
    gamesLeft: 5,
    unpredictedGames: 0,
    fixed: [],
    teams,
    ...over,
  });
  const base = season([row("nba-home", "Home Town"), row("nba-away", "Away City", { pTitle: 0.5, pTop: 0.2 })]);
  const fixedReply = season(
    [row("nba-home", "Home Town", { pTitle: 0.9, pTop: 1 }), row("nba-away", "Away City", { pTitle: 0.1, pTop: 0.004 })],
    { fixed: [{ gameId: "nba-1", outcome: "home" }] },
  );

  it("shows the table and, after a result is chosen, the changes against none chosen", async () => {
    const requests = stubApi((url) => {
      if (url.pathname === "/api/leagues/nba/season") {
        return { body: url.searchParams.get("fix") === "nba-1:home" ? fixedReply : base };
      }
      return url.searchParams.get("view") === "upcoming" ? { body: { games: [makeGame()], total: 1 } } : undefined;
    });
    renderApp("/nba/season");
    expect(await screen.findByRole("row", { name: /Home Town.*50%.*80%/ })).toBeVisible();
    const choice = await screen.findByRole("button", { name: /HOM wins\s*63%/ });
    expect(choice).toHaveAttribute("aria-pressed", "false");
    await userEvent.click(choice);
    expect(await screen.findByRole("row", { name: /Home Town.*90% \+40.*100% \+20/ })).toBeVisible();
    expect(screen.getByRole("row", { name: /Away City.*10% −40.*<1% −20/ })).toBeVisible();
    expect(screen.getByText(/1 result chosen/)).toBeVisible();
    expect(requests.some((r) => r.url.includes("fix=nba-1%3Ahome"))).toBe(true);
    await userEvent.click(screen.getByRole("button", { name: "Clear chosen results" }));
    expect(await screen.findByText("No results chosen.")).toBeVisible();
    expect(screen.getByRole("row", { name: /Home Town.*50%.*80%/ })).toBeVisible();
  });

  it("drops chosen results when the league changes", async () => {
    const requests = stubApi((url) => {
      if (url.pathname.endsWith("/season")) return { body: base };
      return url.searchParams.get("view") === "upcoming" ? { body: { games: [makeGame()], total: 1 } } : undefined;
    });
    renderApp("/nba/season");
    await userEvent.click(await screen.findByRole("button", { name: /HOM wins\s*63%/ }));
    await screen.findByText(/1 result chosen/);
    await userEvent.click(screen.getByRole("link", { name: "Premier League" }));
    expect(await screen.findByText("No results chosen.")).toBeVisible();
    expect(requests.filter((r) => r.url.includes("/leagues/epl/season")).every((r) => !r.url.includes("fix="))).toBe(true);
  });

  it("offers a draw only where the league has them", async () => {
    stubApi((url) => {
      if (url.pathname.endsWith("/season")) return { body: season([row("epl-a", "A FC")], { leagueId: "epl", hasDraws: true }) };
      return url.searchParams.get("view") === "upcoming"
        ? { body: { games: [makeGame({ leagueId: "epl", prediction: { home: 0.45, draw: 0.28, away: 0.27 } })], total: 1 } }
        : undefined;
    });
    renderApp("/epl/season");
    expect(await screen.findByRole("button", { name: /^Draw\s*28%/ })).toBeVisible();
  });

  it("explains an empty league and a finished season", async () => {
    stubApi((url) =>
      url.pathname.endsWith("/season")
        ? { body: season([], { season: null, gamesLeft: 0 }) }
        : undefined,
    );
    renderApp("/nba/season");
    expect(await screen.findByText("No season to simulate")).toBeVisible();
  });

  it("says when the season is over and when games are left out", async () => {
    stubApi((url) =>
      url.pathname.endsWith("/season")
        ? { body: season([row("nba-home", "Home Town")], { gamesLeft: 0, unpredictedGames: 2 }) }
        : undefined,
    );
    renderApp("/nba/season");
    expect(await screen.findByText("The regular season is over")).toBeVisible();
    expect(screen.getByText(/2 unplayed games have no prediction yet/)).toBeVisible();
    expect(screen.queryByText("What if…")).not.toBeInTheDocument();
  });

  it("shows an error with a retry", async () => {
    stubApi((url) => (url.pathname.endsWith("/season") ? { status: 500, body: { error: "Boom" } } : undefined));
    renderApp("/nba/season");
    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn’t load the season simulation");
  });

  it("is a section in the league navigation", async () => {
    stubApi((url) => (url.pathname.endsWith("/season") ? { body: season([row("nba-home", "Home Town")]) } : undefined));
    renderApp("/nba");
    await userEvent.click(await screen.findByRole("link", { name: "Season" }));
    expect(await screen.findByRole("heading", { level: 1, name: "NBA season" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Season" })).toHaveAttribute("aria-current", "true");
  });
});
