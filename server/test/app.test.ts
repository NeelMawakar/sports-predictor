import { copyFileSync, mkdirSync, mkdtempSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import request from "supertest";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, test, vi } from "vitest";
import { seedDatabase } from "../scripts/seed.ts";
import { createApp } from "../src/app.ts";
import { databaseReader } from "../src/db.ts";
import type { Game, GamesResponse, LeaguesResponse, PerformanceResponse, TeamResponse, TeamsResponse } from "../src/types.ts";

const NOW = new Date(2026, 0, 15, 12);
const TODAY = "2026-01-15";

let templateDir: string;
let dir: string;
let path: string;
let now: Date;
const logError = vi.fn();

beforeAll(() => {
  templateDir = mkdtempSync(join(tmpdir(), "predictor-server-"));
  seedDatabase(join(templateDir, "predictor.db"), NOW);
});

afterAll(() => {
  rmSync(templateDir, { recursive: true, force: true });
});

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "predictor-server-"));
  path = join(dir, "predictor.db");
  now = NOW;
  logError.mockClear();
  copyFileSync(join(templateDir, "predictor.db"), path);
});

afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

function get(url: string) {
  const app = createApp({ readDatabase: databaseReader(path, 0), webDir: join(dir, "web"), now: () => now, logError });
  return request(app).get(url);
}

async function getOk<T>(url: string): Promise<T> {
  const response = await get(url);
  expect(response.status, JSON.stringify(response.body)).toBe(200);
  return response.body as T;
}

function edit(sql: string, file = path) {
  const db = new DatabaseSync(file);
  try {
    db.exec(sql);
  } finally {
    db.close();
  }
}

function addGame(id: string, date: string, options: { season?: number; home?: string; away?: string; final?: boolean } = {}) {
  const { season = 2026, home = "nba-hbr", away = "nba-ced", final = false } = options;
  const scores = final ? "100, 90" : "NULL, NULL";
  edit(`INSERT INTO games (id, league_id, season, season_type, date, home_team_id, away_team_id,
                           home_score, away_score, neutral_site, status)
        VALUES ('${id}', 'nba', ${season}, 'regular', '${date}', '${home}', '${away}', ${scores}, 1,
                '${final ? "final" : "scheduled"}')`);
}

const number = expect.any(Number);
const string = expect.any(String);
const team = { id: string, name: string, abbreviation: string };
const interval = { low: number, high: number };
const metrics = ["neural", "elo", "home"].map((model) => ({
  model,
  games: number,
  accuracy: number,
  logLoss: number,
  brier: number,
  interval: { accuracy: interval, logLoss: interval, brier: interval },
}));
const game = {
  id: string,
  leagueId: "nba",
  season: number,
  seasonType: expect.stringMatching(/^(regular|postseason)$/),
  date: expect.stringMatching(/^\d{4}-\d\d-\d\d$/),
  neutralSite: expect.any(Boolean),
  home: team,
  away: team,
  prediction: { home: number, draw: 0, away: number },
  reasons: expect.any(Array),
};
const finalGame = { ...game, status: "final", homeScore: number, awayScore: number };
const scheduledGame = { ...game, status: "scheduled", homeScore: null, awayScore: null };

const byDateThenId = (a: Game, b: Game) => (a.date + a.id < b.date + b.id ? -1 : 1);

describe("GET /api/health", () => {
  test("reports the build time", async () => {
    expect(await getOk("/api/health")).toStrictEqual({ status: "ok", builtAt: NOW.toISOString() });
  });
});

describe("GET /api/leagues", () => {
  test("lists leagues with their metrics", async () => {
    const { leagues } = await getOk<LeaguesResponse>("/api/leagues");
    expect(leagues).toStrictEqual([
      { id: "nba", name: "NBA (sample data)", sport: "Basketball", hasDraws: false, games: 640, latestResult: string, metrics },
      { id: "epl", name: "Premier League (sample data)", sport: "Soccer", hasDraws: true, games: 640, latestResult: string, metrics },
    ]);
  });

  test("latestResult is the date of the newest final game, ignoring scheduled ones", async () => {
    addGame("nba-newest-final", "2030-01-10", { final: true });
    addGame("nba-later-scheduled", "2031-03-01");
    const { leagues } = await getOk<LeaguesResponse>("/api/leagues");
    expect(leagues.find((league) => league.id === "nba")?.latestResult).toBe("2030-01-10");
  });

  test("latestResult is null for a league without final games", async () => {
    edit("UPDATE games SET status = 'scheduled', home_score = NULL, away_score = NULL WHERE league_id = 'nba'");
    const { leagues } = await getOk<LeaguesResponse>("/api/leagues");
    expect(leagues.find((league) => league.id === "nba")?.latestResult).toBeNull();
    expect(leagues.find((league) => league.id === "epl")?.latestResult).toEqual(string);
  });

  test("gives a league without metrics an empty list", async () => {
    edit("DELETE FROM metrics WHERE league_id = 'nba'");
    const { leagues } = await getOk<LeaguesResponse>("/api/leagues");
    expect(leagues.map((league) => league.metrics.length)).toEqual([0, 3]);
  });
});

describe("GET /api/leagues/:id/games", () => {
  test("upcoming lists scheduled games from today on, soonest first", async () => {
    addGame("nba-postponed", "2026-01-14");
    const { games, total } = await getOk<GamesResponse>("/api/leagues/nba/games?view=upcoming&limit=100");
    expect(total).toBe(48);
    expect(games).toStrictEqual(Array(48).fill(scheduledGame));
    expect(games[0]?.date).toBe(TODAY);
    expect(games).toEqual(games.toSorted(byDateThenId));
  });

  test("upcoming follows the clock, in local time", async () => {
    now = new Date(2026, 0, 15, 23, 59);
    expect((await getOk<GamesResponse>("/api/leagues/nba/games")).total).toBe(48);
    now = new Date(2026, 0, 16, 0, 1);
    const { games, total } = await getOk<GamesResponse>("/api/leagues/nba/games");
    expect(total).toBe(44);
    expect(games[0]?.date).toBe("2026-01-20");
  });

  test("recent lists final games with a test prediction, newest first", async () => {
    addGame("nba-unpredicted", "2026-01-14", { final: true });
    const { games, total } = await getOk<GamesResponse>("/api/leagues/nba/games?view=recent&limit=100");
    expect(total).toBe(2 * 160 + 112);
    expect(games).toStrictEqual(Array(100).fill(finalGame));
    expect(games).toEqual(games.toSorted(byDateThenId).toReversed());
  });

  test("a game without a prediction has null, and flags are booleans", async () => {
    addGame("nba-new", TODAY);
    const { games } = await getOk<GamesResponse>("/api/leagues/nba/games?limit=100");
    expect(games.find(({ id }) => id === "nba-new")).toMatchObject({ prediction: null, neutralSite: true });
    expect(games[0]?.neutralSite).toBe(false);
  });

  test("games carry their reasons, largest first, and none when none are stored", async () => {
    addGame("nba-reasoned", TODAY);
    addGame("nba-plain", TODAY);
    edit(`INSERT INTO predictions VALUES ('nba-reasoned', 'upcoming', 0.7, 0, 0.3);
          INSERT INTO explanations VALUES ('nba-reasoned', 2, 'home_rest_days', -0.04),
                                          ('nba-reasoned', 1, 'elo_diff', 0.12)`);
    const { games } = await getOk<GamesResponse>("/api/leagues/nba/games?limit=100");
    expect(games.find(({ id }) => id === "nba-reasoned")?.reasons).toStrictEqual([
      { feature: "elo_diff", effect: 0.12 },
      { feature: "home_rest_days", effect: -0.04 },
    ]);
    expect(games.find(({ id }) => id === "nba-plain")?.reasons).toStrictEqual([]);
  });

  test("the games on a team page carry reasons too", async () => {
    const { games } = await getOk<GamesResponse>("/api/leagues/nba/games?view=recent&limit=1");
    const [latest] = games;
    edit(`DELETE FROM explanations WHERE game_id = '${latest!.id}';
          INSERT INTO explanations VALUES ('${latest!.id}', 1, 'neutral_site', -0.02)`);
    const { games: teamGames } = await getOk<TeamResponse>(`/api/teams/${latest!.home.id}`);
    expect(teamGames.find(({ id }) => id === latest!.id)?.reasons).toStrictEqual([
      { feature: "neutral_site", effect: -0.02 },
    ]);
  });

  test("draw probabilities are passed on", async () => {
    const { games } = await getOk<GamesResponse>("/api/leagues/epl/games");
    for (const { prediction } of games) {
      expect(prediction!.draw).toBeGreaterThan(0);
      expect(prediction!.home + prediction!.draw + prediction!.away).toBeCloseTo(1);
    }
  });

  test.each(["upcoming", "recent"])("pages of %s games neither repeat nor skip", async (view) => {
    // Four games share each date, so pages of 7 split dates.
    const url = `/api/leagues/nba/games?view=${view}`;
    const { games: expected } = await getOk<GamesResponse>(`${url}&limit=42`);
    const paged: Game[] = [];
    for (let offset = 0; offset < 42; offset += 7) {
      paged.push(...(await getOk<GamesResponse>(`${url}&limit=7&offset=${offset}`)).games);
    }
    expect(paged).toEqual(expected);
    expect(new Set(paged.map(({ id }) => id)).size).toBe(42);
  });

  test("defaults to 20 upcoming games, and is empty past the end", async () => {
    const { games } = await getOk<GamesResponse>("/api/leagues/nba/games");
    expect(games).toHaveLength(20);
    expect(games[0]?.status).toBe("scheduled");
    expect(await getOk("/api/leagues/nba/games?offset=1000")).toEqual({ games: [], total: 48 });
  });

  test.each([
    ["view=past", /^view must be/],
    ["view=", /^view must be/],
    ["view=recent&view=upcoming", /^view must be/],
    ["limit=0", /^limit must be a whole number from 1 to 100$/],
    ["limit=101", /^limit/],
    ["limit=ten", /^limit/],
    ["limit=1.5", /^limit/],
    ["limit=", /^limit/],
    ["limit=5&limit=6", /^limit/],
    ["offset=-1", /^offset must be a whole number, 0 or more$/],
    ["offset=1e3", /^offset/],
    ["offset=99999999999999999999", /^offset/],
  ])("rejects ?%s", async (query, message) => {
    const response = await get(`/api/leagues/nba/games?${query}`);
    expect(response.status).toBe(400);
    expect(response.body).toStrictEqual({ error: expect.stringMatching(message) });
  });
});

describe("GET /api/leagues/:id/teams", () => {
  test("lists teams with their current rating, highest first", async () => {
    const { teams } = await getOk<TeamsResponse>("/api/leagues/nba/teams");
    expect(teams).toStrictEqual(Array(8).fill({ ...team, elo: number, lastPlayed: "2026-01-10" }));
    expect(teams).toEqual(teams.toSorted((a, b) => b.elo - a.elo));
  });

  test("leaves out teams that did not play in the latest season", async () => {
    edit(`INSERT INTO teams VALUES ('nba-gone', 'nba', 'Gone', 'GON'), ('nba-new', 'nba', 'New', 'NEW')`);
    addGame("nba-old", "2024-12-01", { season: 2025, home: "nba-gone", final: true });
    edit(`INSERT INTO ratings VALUES ('nba-gone', 'nba-old', '2024-12-01', 1900)`);
    addGame("nba-next", "2026-10-01", { season: 2027, home: "nba-new" });
    const { teams } = await getOk<TeamsResponse>("/api/leagues/nba/teams");
    expect(teams).toHaveLength(8);
    expect(teams.map(({ id }) => id)).not.toContain("nba-gone");
  });

  test("uses the second game of a doubleheader", async () => {
    addGame("nba-90001", "2026-01-12", { final: true });
    addGame("nba-90002", "2026-01-12", { final: true });
    edit(`INSERT INTO ratings VALUES ('nba-hbr', 'nba-90002', '2026-01-12', 1902),
                                     ('nba-hbr', 'nba-90001', '2026-01-12', 1901)`);
    const { teams } = await getOk<TeamsResponse>("/api/leagues/nba/teams");
    expect(teams[0]).toMatchObject({ id: "nba-hbr", elo: 1902, lastPlayed: "2026-01-12" });
    const { team, history } = await getOk<TeamResponse>("/api/teams/nba-hbr");
    expect(team.elo).toBe(1902);
    expect(history.slice(-2).map(({ elo }) => elo)).toEqual([1901, 1902]);
  });
});

describe("GET /api/leagues/:id/performance", () => {
  test("returns metrics and calibration in order", async () => {
    const body = await getOk<PerformanceResponse>("/api/leagues/nba/performance");
    expect(body).toStrictEqual({ testFrom: "2023-08-31", testTo: string, metrics, gaps: expect.any(Object), calibration: expect.any(Array) });
    expect(body.calibration.length).toBeGreaterThan(3);
    for (const bucket of body.calibration) {
      expect(bucket).toStrictEqual({ low: number, high: number, meanPredicted: number, observed: number, games: number });
    }
    expect(body.calibration).toEqual(body.calibration.toSorted((a, b) => a.low - b.low));
    expect(body.calibration.reduce((sum, { games }) => sum + games, 0)).toBe(body.metrics[0]?.games);
  });

  test("returns an interval for every metric and the gap to Elo, each holding its estimate", async () => {
    const body = await getOk<PerformanceResponse>("/api/leagues/nba/performance");
    for (const row of body.metrics) {
      for (const key of ["accuracy", "logLoss", "brier"] as const) {
        expect(row.interval[key].low).toBeLessThanOrEqual(row[key]);
        expect(row.interval[key].high).toBeGreaterThanOrEqual(row[key]);
      }
    }
    const [neural, elo] = body.metrics;
    expect(body.gaps!.logLoss.difference).toBeCloseTo(neural!.logLoss - elo!.logLoss, 6);
    for (const gap of Object.values(body.gaps!)) {
      expect(gap.low).toBeLessThanOrEqual(gap.difference);
      expect(gap.high).toBeGreaterThanOrEqual(gap.difference);
    }
  });

  test("gaps are null when the database has none, or only some, for the league", async () => {
    edit("DELETE FROM metric_gaps WHERE league_id = 'nba' AND measure = 'brier'");
    expect((await getOk<PerformanceResponse>("/api/leagues/nba/performance")).gaps).toBeNull();
    edit("DELETE FROM metric_gaps WHERE league_id = 'nba'");
    expect((await getOk<PerformanceResponse>("/api/leagues/nba/performance")).gaps).toBeNull();
  });

  test("testTo is the newest final test game and ignores scheduled games", async () => {
    const before = await getOk<PerformanceResponse>("/api/leagues/nba/performance");
    expect(before.testTo >= before.testFrom).toBe(true);
    addGame("nba-91001", "2031-03-01", { final: true });
    addGame("nba-91002", "2031-04-01"); // scheduled, even with a test prediction
    addGame("nba-91003", "2031-05-01", { final: true }); // final, but only an upcoming prediction
    edit(`INSERT INTO predictions VALUES ('nba-91001', 'test', 0.6, 0, 0.4),
                                         ('nba-91002', 'test', 0.6, 0, 0.4),
                                         ('nba-91003', 'upcoming', 0.6, 0, 0.4)`);
    const after = await getOk<PerformanceResponse>("/api/leagues/nba/performance");
    expect(after.testTo).toBe("2031-03-01");
  });

  test("testTo falls back to testFrom when no final test game exists", async () => {
    edit(`DELETE FROM predictions WHERE split = 'test' AND game_id IN (SELECT id FROM games WHERE league_id = 'nba')`);
    const body = await getOk<PerformanceResponse>("/api/leagues/nba/performance");
    expect(body.testTo).toBe(body.testFrom);
  });
});

describe("GET /api/teams/:id", () => {
  test("returns the team, two years of ratings and its last 10 final games", async () => {
    const body = await getOk<TeamResponse>("/api/teams/nba-hbr");
    expect(body.team).toStrictEqual({
      id: "nba-hbr",
      name: "Harbor City Herons",
      abbreviation: "HBR",
      leagueId: "nba",
      elo: body.history.at(-1)?.elo,
    });
    for (const entry of body.history) expect(entry).toStrictEqual({ date: string, elo: number });
    expect(body.history).toEqual(body.history.toSorted((a, b) => (a.date < b.date ? -1 : 1)));
    expect(body.history[0]!.date >= "2024-01-10").toBe(true);
    expect(body.history[0]!.date < "2024-02-01").toBe(true);
    expect(body.history.at(-1)?.date).toBe("2026-01-10");
    expect(body.games).toStrictEqual(Array(10).fill(finalGame));
    expect(body.games).toEqual(body.games.toSorted(byDateThenId).toReversed());
    expect(body.games.every(({ home, away }) => [home.id, away.id].includes("nba-hbr"))).toBe(true);
    expect(new Set(body.games.map(({ home }) => home.id === "nba-hbr")).size).toBe(2);
  });
});

describe("a team without finished games", () => {
  test("is returned with no rating, no history and no results", async () => {
    edit(`INSERT INTO teams VALUES ('nba-new', 'nba', 'New', 'NEW')`);
    addGame("nba-next", "2026-10-01", { season: 2027, home: "nba-new" });
    const body = await getOk<TeamResponse>("/api/teams/nba-new");
    expect(body).toStrictEqual({
      team: { id: "nba-new", name: "New", abbreviation: "NEW", leagueId: "nba", elo: null },
      history: [],
      games: [],
    });
  });
});

describe("not found", () => {
  test.each([
    "/api/leagues/xfl/games",
    "/api/leagues/xfl/teams",
    "/api/leagues/xfl/performance",
    "/api/teams/nba-xxx",
    "/api/teams/nba-hbr'%20OR%20'1'='1",
    "/api/nothing",
    "/api",
    "/no-web-build",
  ])("%s is a JSON 404", async (url) => {
    const response = await get(url);
    expect(response.status).toBe(404);
    expect(response.body).toStrictEqual({ error: string });
  });
});

describe("failures", () => {
  test("a malformed URL is a 400", async () => {
    const response = await get("/api/teams/%E0");
    expect(response.status).toBe(400);
    expect(response.body).toStrictEqual({ error: string });
  });

  test("an unexpected error is logged but not shown", async () => {
    edit("DROP TABLE calibration");
    const response = await get("/api/leagues/nba/performance");
    expect(response.status).toBe(500);
    expect(response.body).toStrictEqual({ error: "Internal server error" });
    expect(logError).toHaveBeenCalledWith(
      "GET /api/leagues/nba/performance failed",
      expect.objectContaining({ message: expect.stringContaining("calibration") }),
    );
  });

  test("a missing database is a 503 until it appears", async () => {
    const app = createApp({ readDatabase: databaseReader(path, 0), webDir: dir, logError });
    expect((await request(app).get("/api/health")).status).toBe(200);
    rmSync(path);
    for (const url of [
      "/api/health",
      "/api/leagues",
      "/api/leagues/nba/games",
      "/api/leagues/nba/teams",
      "/api/leagues/nba/performance",
      "/api/teams/nba-hbr",
    ]) {
      const response = await request(app).get(url);
      expect(response.status, url).toBe(503);
      expect(response.body).toStrictEqual({ error: expect.stringContaining("predictor build") });
      expect(JSON.stringify(response.body)).not.toContain(dir);
    }
    seedDatabase(path, NOW);
    expect((await request(app).get("/api/health")).status).toBe(200);
  });
});

test("a database replaced while the server runs is picked up", async () => {
  const server = createApp({ readDatabase: databaseReader(path, 0), webDir: dir, now: () => now, logError }).listen(0);
  try {
    expect((await request(server).get("/api/health")).body.builtAt).toBe(NOW.toISOString());

    for (let build = 1; build <= 3; build++) {
      const next = join(dir, "next.db");
      const builtAt = new Date(NOW.getTime() + build * 1000);
      seedDatabase(next, builtAt);
      edit(`UPDATE teams SET name = 'Build ${build}' WHERE id = 'nba-hbr'`, next);
      // Fails on Windows if the server still holds the old file open.
      renameSync(next, path);
      expect((await request(server).get("/api/health")).body.builtAt).toBe(builtAt.toISOString());
      expect((await request(server).get("/api/teams/nba-hbr")).body.team.name).toBe(`Build ${build}`);
    }
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});

describe("web app", () => {
  beforeEach(() => {
    mkdirSync(join(dir, "web", "assets"), { recursive: true });
    writeFileSync(join(dir, "web", "index.html"), "<!doctype html><title>App</title>");
    writeFileSync(join(dir, "web", "assets", "app.js"), "export {};");
  });

  test.each(["/", "/leagues/nba", "/teams/nba-hbr"])("%s serves the page", async (url) => {
    const response = await get(url);
    expect(response.status).toBe(200);
    expect(response.type).toBe("text/html");
    expect(response.text).toContain("<title>App</title>");
  });

  test("serves assets, and does not answer for missing ones or API routes with the page", async () => {
    expect((await get("/assets/app.js")).text).toBe("export {};");
    for (const url of ["/assets/old.js", "/api/nothing"]) {
      const response = await get(url);
      expect(response.status).toBe(404);
      expect(response.body).toStrictEqual({ error: string });
    }
  });
});

test("the file is checked for changes once per interval", () => {
  vi.useFakeTimers({ toFake: ["performance"] });
  try {
    const readDatabase = databaseReader(path, 1000);
    const builtAt = () => readDatabase((db) => db.prepare("SELECT value FROM meta WHERE key = 'built_at'").get()?.value);
    expect(builtAt()).toBe(NOW.toISOString());
    edit("UPDATE meta SET value = 'rebuilt' WHERE key = 'built_at'");
    vi.advanceTimersByTime(999);
    expect(builtAt()).toBe(NOW.toISOString());
    vi.advanceTimersByTime(1);
    expect(builtAt()).toBe("rebuilt");
  } finally {
    vi.useRealTimers();
  }
});

test("queries cannot write", () => {
  expect(() => databaseReader(path, 0)((db) => db.exec("DELETE FROM meta"))).toThrow(/readonly/);
});

test("the seed script refuses to overwrite a file", () => {
  const other = join(dir, "other.db");
  writeFileSync(other, "keep me");
  expect(() => seedDatabase(other, NOW)).toThrow(/already exists/);
  expect(() => seedDatabase(path, NOW)).toThrow(/already exists/);
});

describe("GET /api/leagues/:id/season", () => {
  type Season = import("../src/types.ts").SeasonResponse;
  const url = (league: string, ...fix: string[]) =>
    `/api/leagues/${league}/season?` + fix.map((f) => `fix=${encodeURIComponent(f)}`).join("&");
  const openGame = async (league = "nba") => {
    const { games } = await getOk<GamesResponse>(`/api/leagues/${league}/games?view=upcoming&limit=100`);
    return games[0]!;
  };

  test("gives each team's chances, and they add up", async () => {
    const season = await getOk<Season>(url("nba"));
    expect(season).toMatchObject({ leagueId: "nba", season: 2026, simulations: 2000, top: 2, hasDraws: false });
    expect(season.teams).toHaveLength(8);
    expect(season.gamesLeft).toBe(40);
    expect(season.unpredictedGames).toBe(0);
    const sum = (key: "pTitle" | "pTop" | "gamesLeft") => season.teams.reduce((total, t) => total + t[key], 0);
    expect(sum("pTitle")).toBeCloseTo(1, 10);
    expect(sum("pTop")).toBeCloseTo(2, 10);
    expect(sum("gamesLeft")).toBe(80);
    for (const t of season.teams) expect(t.expectedPoints).toBeGreaterThanOrEqual(t.points);
    expect(season.teams.map((t) => t.expectedPoints)).toEqual(season.teams.map((t) => t.expectedPoints).toSorted((a, b) => b - a));
  });

  test("is repeatable", async () => {
    expect(await getOk<Season>(url("nba"))).toStrictEqual(await getOk<Season>(url("nba")));
  });

  test("a fixed result moves only the two teams' expected points, by what the game was worth", async () => {
    const game = await openGame();
    const before = await getOk<Season>(url("nba"));
    const after = await getOk<Season>(url("nba", `${game.id}:home`));
    expect(after.fixed).toStrictEqual([{ gameId: game.id, outcome: "home" }]);
    const find = (s: Season, id: string) => s.teams.find((t) => t.team.id === id)!;
    const pHome = game.prediction!.home;
    // Same random draws, so the shift is exact: a home win is 1 point instead of the chance of one.
    expect(find(after, game.home.id).expectedPoints - find(before, game.home.id).expectedPoints).toBeCloseTo(1 - pHome, 1);
    expect(find(after, game.away.id).expectedPoints).toBeLessThan(find(before, game.away.id).expectedPoints);
    for (const t of before.teams.filter((t) => t.team.id !== game.home.id && t.team.id !== game.away.id)) {
      expect(find(after, t.team.id).expectedPoints).toBe(t.expectedPoints);
    }
  });

  test("with every game fixed the table is certain", async () => {
    const all = await getOk<GamesResponse>("/api/leagues/nba/games?view=upcoming&limit=100");
    const games = all.games.filter((g) => g.seasonType === "regular");
    const season = await getOk<Season>(url("nba", ...games.map((g) => `${g.id}:home`)));
    for (const t of season.teams) {
      const homeGames = games.filter((g) => g.home.id === t.team.id).length;
      expect(t.expectedPoints).toBe(t.points + homeGames);
    }
    expect(season.teams.reduce((total, t) => total + t.pTitle, 0)).toBeCloseTo(1, 10);
  });

  test("counts a draw as one point each in a league with draws", async () => {
    const game = await openGame("epl");
    const before = await getOk<Season>(url("epl"));
    const after = await getOk<Season>(url("epl", `${game.id}:draw`));
    expect(before.hasDraws).toBe(true);
    const home = (s: Season) => s.teams.find((t) => t.team.id === game.home.id)!.expectedPoints;
    expect(home(after) - home(before)).toBeCloseTo(1 - (3 * game.prediction!.home + game.prediction!.draw), 1);
  });

  test("leaves out unplayed games that have no prediction", async () => {
    edit("DELETE FROM predictions WHERE game_id IN (SELECT id FROM games WHERE status = 'scheduled' AND season_type = 'regular' AND league_id = 'nba' LIMIT 5)");
    const season = await getOk<Season>(url("nba"));
    expect(season.gamesLeft).toBe(35);
    expect(season.unpredictedGames).toBe(5);
  });

  test("ignores the postseason", async () => {
    const all = await getOk<GamesResponse>("/api/leagues/nba/games?view=upcoming&limit=100");
    const playoff = all.games.find((g) => g.seasonType === "postseason")!;
    expect((await getOk<Season>(url("nba"))).gamesLeft).toBe(40);
    expect((await get(url("nba", `${playoff.id}:home`))).status).toBe(400);
  });

  test("a tied finished game is half a point each where there are no draws", async () => {
    const before = await getOk<Season>(url("nba"));
    addGame("nba-tied", "2026-01-10", { final: true, home: "nba-hbr", away: "nba-ced" });
    edit("UPDATE games SET away_score = 100 WHERE id = 'nba-tied'");
    const after = await getOk<Season>(url("nba"));
    const pts = (s: Season, id: string) => s.teams.find((t) => t.team.id === id)!.points;
    expect(pts(after, "nba-hbr") - pts(before, "nba-hbr")).toBe(0.5);
    expect(pts(after, "nba-ced") - pts(before, "nba-ced")).toBe(0.5);
  });

  test("can change the number of simulations", async () => {
    expect((await getOk<Season>("/api/leagues/nba/season?simulations=100")).simulations).toBe(100);
  });

  test("rejects requests it cannot answer", async () => {
    const game = await openGame();
    const final = (await getOk<GamesResponse>("/api/leagues/nba/games?view=recent&limit=1")).games[0]!;
    const bad = [
      url("nba", "nba-nonexistent:home"),
      url("nba", final.id + ":home"),
      url("nba", `${game.id}:draw`),
      url("nba", `${game.id}:sideways`),
      url("nba", game.id),
      url("nba", `${game.id}:home`, `${game.id}:away`),
      url("nba", ...Array.from({ length: 51 }, (_, i) => `g${i}:home`)),
      "/api/leagues/nba/season?simulations=99",
      "/api/leagues/nba/season?simulations=5001",
      "/api/leagues/nba/season?simulations=x",
    ];
    for (const path of bad) {
      const response = await get(path);
      expect(response.status, path).toBe(400);
      expect(response.body.error).toEqual(expect.any(String));
    }
    expect((await get("/api/leagues/zzz/season")).status).toBe(404);
  });

  test("a league with no regular-season games gets an empty table", async () => {
    for (const table of ["explanations", "ratings", "predictions"]) {
      edit(`DELETE FROM ${table} WHERE game_id IN (SELECT id FROM games WHERE league_id = 'epl')`);
    }
    edit("DELETE FROM games WHERE league_id = 'epl'");
    expect(await getOk<Season>(url("epl"))).toMatchObject({ season: null, teams: [], gamesLeft: 0, hasDraws: true });
  });
});
