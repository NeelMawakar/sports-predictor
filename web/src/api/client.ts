import type {
  GamesResponse,
  GamesView,
  LeaguesResponse,
  Outcome,
  PerformanceResponse,
  SeasonResponse,
  TeamResponse,
  TeamsResponse,
} from "./types";

/** A failed request. `status` is null when no usable response arrived. */
export class ApiError extends Error {
  readonly status: number | null;

  constructor(message: string, status: number | null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function get<T>(path: string, signal: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, { signal, headers: { Accept: "application/json" } });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new ApiError("The server could not be reached. Check your connection and try again.", null);
  }

  let body: unknown;
  try {
    body = await response.json();
  } catch (error) {
    if (signal.aborted) throw error;
  }

  if (!response.ok) {
    throw new ApiError(
      errorMessage(body) ?? `The server answered with an error (${response.status}).`,
      response.status,
    );
  }
  if (typeof body !== "object" || body === null) {
    throw new ApiError("The server sent a response this page could not read.", null);
  }
  return body as T;
}

function errorMessage(body: unknown): string | undefined {
  if (typeof body !== "object" || body === null || !("error" in body)) return undefined;
  return typeof body.error === "string" && body.error !== "" ? body.error : undefined;
}

const id = encodeURIComponent;

export const api = {
  leagues: (signal: AbortSignal) => get<LeaguesResponse>("/leagues", signal),
  games: (leagueId: string, view: GamesView, limit: number, offset: number, signal: AbortSignal) =>
    get<GamesResponse>(
      `/leagues/${id(leagueId)}/games?view=${view}&limit=${limit}&offset=${offset}`,
      signal,
    ),
  teams: (leagueId: string, signal: AbortSignal) =>
    get<TeamsResponse>(`/leagues/${id(leagueId)}/teams`, signal),
  performance: (leagueId: string, signal: AbortSignal) =>
    get<PerformanceResponse>(`/leagues/${id(leagueId)}/performance`, signal),
  season: (leagueId: string, fixed: Record<string, Outcome>, signal: AbortSignal) => {
    const query = Object.entries(fixed)
      .map(([gameId, outcome]) => `fix=${id(`${gameId}:${outcome}`)}`)
      .join("&");
    return get<SeasonResponse>(`/leagues/${id(leagueId)}/season${query ? `?${query}` : ""}`, signal);
  },
  team: (teamId: string, signal: AbortSignal) => get<TeamResponse>(`/teams/${id(teamId)}`, signal),
};
