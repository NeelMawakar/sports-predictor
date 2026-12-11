// The API contract, as defined in docs/ARCHITECTURE.md.

export type Team = { id: string; name: string; abbreviation: string };

export type Probabilities = { home: number; draw: number; away: number };

/** An input that moved a prediction. `effect` is the change in home-win probability, -1 to 1. */
export type Reason = { feature: string; effect: number };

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
  /** Largest effects first; empty when none was stored. */
  reasons: Reason[];
};

export type ModelId = "neural" | "elo" | "home";

export type Interval = { low: number; high: number };

export type Metrics = {
  model: ModelId;
  games: number;
  accuracy: number;
  logLoss: number;
  brier: number;
  /** 95% bootstrap intervals over the test games. */
  interval: { accuracy: Interval; logLoss: Interval; brier: Interval };
};

/** Neural minus Elo on the same resampled games. */
export type Gap = { difference: number; low: number; high: number };
export type Gaps = { accuracy: Gap; logLoss: Gap; brier: Gap };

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
  gaps: Gaps | null;
  calibration: CalibrationBucket[];
};
export type TeamResponse = {
  team: Team & { leagueId: string; elo: number | null };
  history: RatingPoint[];
  games: Game[];
};

export type Outcome = "home" | "draw" | "away";

export type SeasonTeam = {
  team: Team;
  points: number;
  gamesLeft: number;
  expectedPoints: number;
  pTitle: number;
  pTop: number;
};

export type SeasonResponse = {
  leagueId: string;
  season: number | null;
  simulations: number;
  top: number;
  hasDraws: boolean;
  gamesLeft: number;
  unpredictedGames: number;
  fixed: { gameId: string; outcome: Outcome }[];
  teams: SeasonTeam[];
};
