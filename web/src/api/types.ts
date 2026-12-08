// The API contract, as defined in docs/ARCHITECTURE.md.

export type Team = { id: string; name: string; abbreviation: string };

export type Probabilities = { home: number; draw: number; away: number };

export type Game = {
  id: string;
  leagueId: string;
  season: number;
  seasonType: "regular" | "postseason";
  /** Local game date, YYYY-MM-DD. Format it with lib/dates, never with new Date(date). */
  date: string;
  neutralSite: boolean;
  status: "final" | "scheduled";
  home: Team;
  away: Team;
  homeScore: number | null;
  awayScore: number | null;
  prediction: Probabilities | null;
};

export type ModelId = "neural" | "elo" | "home";

export type Metrics = {
  model: ModelId;
  games: number;
  accuracy: number;
  logLoss: number;
  brier: number;
};

export type League = {
  id: string;
  name: string;
  sport: string;
  hasDraws: boolean;
  games: number;
  /** Date (YYYY-MM-DD) of the latest final game, or null when there is none. */
  latestResult: string | null;
  metrics: Metrics[];
};

export type CalibrationBucket = {
  low: number;
  high: number;
  meanPredicted: number;
  observed: number;
  games: number;
};

export type GamesView = "upcoming" | "recent";
export type RatedTeam = Team & { elo: number; lastPlayed: string };
export type RatingPoint = { date: string; elo: number };

export type LeaguesResponse = { leagues: League[] };
export type GamesResponse = { games: Game[]; total: number };
export type TeamsResponse = { teams: RatedTeam[] };
export type PerformanceResponse = {
  testFrom: string;
  testTo: string;
  metrics: Metrics[];
  calibration: CalibrationBucket[];
};
export type TeamResponse = {
  team: Team & { leagueId: string; elo: number };
  history: RatingPoint[];
  games: Game[];
};
