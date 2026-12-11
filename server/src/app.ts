import { existsSync } from "node:fs";
import { join } from "node:path";
import express, { type ErrorRequestHandler, type Express, type Response } from "express";
import { DatabaseUnavailableError, type ReadDatabase } from "./db.ts";
import { DEFAULT_SIMULATIONS, MAX_FIXED, MAX_SIMULATIONS, SimulationInputError, simulateSeason } from "./simulate.ts";
import { getBuiltAt, getGames, getLeagues, getPerformance, getTeam, getTeams, leagueExists } from "./queries.ts";
import type {
  ErrorResponse,
  GamesResponse,
  GamesView,
  HealthResponse,
  LeaguesResponse,
  Outcome,
  PerformanceResponse,
  SeasonResponse,
  TeamResponse,
  TeamsResponse,
} from "./types.ts";

export type AppDependencies = {
  readDatabase: ReadDatabase;
  /** Built web app to serve. It may not exist, or may appear later. */
  webDir: string;
  now?: () => Date;
  logError?: (message: string, error: unknown) => void;
};

const DEFAULT_LIMIT = 20;
const MAX_LIMIT = 100;

class HttpError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export function createApp({
  readDatabase,
  webDir,
  now = () => new Date(),
  logError = console.error,
}: AppDependencies): Express {
  const app = express();
  app.disable("x-powered-by");

  const readLeague: <T>(leagueId: string, query: Parameters<typeof readDatabase<T>>[0]) => T = (leagueId, query) =>
    readDatabase((db) => {
      if (!leagueExists(db, leagueId)) throw new HttpError(404, `Unknown league "${leagueId}"`);
      return query(db);
    });

  app.get("/api/health", (_req, res: Response<HealthResponse>) => {
    res.json({ status: "ok", builtAt: readDatabase(getBuiltAt) });
  });

  app.get("/api/leagues", (_req, res: Response<LeaguesResponse>) => {
    res.json({ leagues: readDatabase(getLeagues) });
  });

  app.get("/api/leagues/:id/games", (req, res: Response<GamesResponse>) => {
    const options = {
      view: parseView(req.query.view),
      limit: parseInteger("limit", req.query.limit, DEFAULT_LIMIT, 1, MAX_LIMIT),
      offset: parseInteger("offset", req.query.offset, 0, 0, Number.MAX_SAFE_INTEGER),
      today: localDate(now()),
    };
    res.json(readLeague(req.params.id, (db) => getGames(db, req.params.id, options)));
  });

  app.get("/api/leagues/:id/teams", (req, res: Response<TeamsResponse>) => {
    res.json({ teams: readLeague(req.params.id, (db) => getTeams(db, req.params.id)) });
  });

  app.get("/api/leagues/:id/performance", (req, res: Response<PerformanceResponse>) => {
    res.json(readLeague(req.params.id, (db) => getPerformance(db, req.params.id)));
  });

  app.get("/api/leagues/:id/season", (req, res: Response<SeasonResponse>) => {
    const simulations = parseInteger("simulations", req.query.simulations, DEFAULT_SIMULATIONS, 100, MAX_SIMULATIONS);
    const fixed = parseFixed(req.query.fix);
    try {
      res.json(readLeague(req.params.id, (db) => simulateSeason(db, req.params.id, fixed, simulations)));
    } catch (error) {
      if (error instanceof SimulationInputError) throw new HttpError(400, error.message);
      throw error;
    }
  });

  app.get("/api/teams/:id", (req, res: Response<TeamResponse>) => {
    const team = readDatabase((db) => getTeam(db, req.params.id));
    if (!team) throw new HttpError(404, `No team "${req.params.id}"`);
    res.json(team);
  });

  app.use("/api", (req) => {
    throw new HttpError(404, `No such endpoint: ${req.method} ${req.baseUrl}${req.path}`);
  });

  app.use(express.static(webDir));
  app.use((req, res, next) => {
    // A missing build asset must stay a 404: the page itself would fail to load as a script.
    const isPage = (req.method === "GET" || req.method === "HEAD") && !req.path.startsWith("/assets/");
    if (!isPage || !existsSync(join(webDir, "index.html"))) {
      throw new HttpError(404, `Not found: ${req.method} ${req.path}`);
    }
    res.sendFile("index.html", { root: webDir }, (error) => {
      if (error) next(error);
    });
  });

  const handleError: ErrorRequestHandler = (error, req, res: Response<ErrorResponse>, next) => {
    if (res.headersSent) {
      next(error);
      return;
    }
    if (error instanceof HttpError) {
      res.status(error.status).json({ error: error.message });
      return;
    }
    if (error instanceof DatabaseUnavailableError) {
      logError(error.message, error.cause);
      res.status(503).json({
        error:
          'The predictions database is not available yet. Run "predictor build" to create it, ' +
          "or check DATABASE_PATH. The server picks it up without a restart.",
      });
      return;
    }
    // Express reports unreadable requests, such as a malformed %-escape, with a 4xx status.
    if (error?.status >= 400 && error?.status < 500) {
      res.status(error.status).json({ error: "The request could not be understood" });
      return;
    }
    logError(`${req.method} ${req.originalUrl} failed`, error);
    res.status(500).json({ error: "Internal server error" });
  };
  app.use(handleError);

  return app;
}

function parseView(value: unknown): GamesView {
  if (value === undefined) return "upcoming";
  if (value === "upcoming" || value === "recent") return value;
  throw new HttpError(400, 'view must be "upcoming" or "recent"');
}

/** `fix=<game id>:<home|draw|away>`, repeated. Game ids may contain colons, so split at the last. */
function parseFixed(value: unknown): Map<string, Outcome> {
  const items = value === undefined ? [] : Array.isArray(value) ? value : [value];
  if (items.length > MAX_FIXED) throw new HttpError(400, `fix can be given at most ${MAX_FIXED} times`);
  const fixed = new Map<string, Outcome>();
  for (const item of items) {
    const cut = typeof item === "string" ? item.lastIndexOf(":") : -1;
    const gameId = cut > 0 ? (item as string).slice(0, cut) : "";
    const outcome = cut > 0 ? (item as string).slice(cut + 1) : "";
    if (gameId === "" || (outcome !== "home" && outcome !== "draw" && outcome !== "away")) {
      throw new HttpError(400, 'fix must look like "<game id>:home", "<game id>:draw" or "<game id>:away"');
    }
    if (fixed.has(gameId)) throw new HttpError(400, `Game "${gameId}" is fixed twice`);
    fixed.set(gameId, outcome);
  }
  return fixed;
}

function parseInteger(name: string, value: unknown, fallback: number, min: number, max: number): number {
  if (value === undefined) return fallback;
  const number = typeof value === "string" && /^\d+$/.test(value) ? Number(value) : Number.NaN;
  if (number >= min && number <= max) return number;
  throw new HttpError(
    400,
    max === Number.MAX_SAFE_INTEGER
      ? `${name} must be a whole number, ${min} or more`
      : `${name} must be a whole number from ${min} to ${max}`,
  );
}

/** YYYY-MM-DD in the server's time zone, because game dates are local dates too. */
function localDate(date: Date): string {
  const pad = (value: number, length: number) => String(value).padStart(length, "0");
  return `${pad(date.getFullYear(), 4)}-${pad(date.getMonth() + 1, 2)}-${pad(date.getDate(), 2)}`;
}
