// Response shapes of the API, as specified in docs/ARCHITECTURE.md.

export type Team = { id: string; name: string; abbreviation: string };

export type Probabilities = { home: number; draw: number; away: number };

/** An input that moved a prediction. `effect` is the change in home-win probability, from -1 to 1. */
export type Reason = { feature: string; effect: number };

export type Game = {
  id: string;
  leagueId: string;
  season: number;
  seasonType: "regular" | "postseason";
  date: string;
  neutralSite: boolean;
  status: "final" | "scheduled";
  home: Team;
  away: Team;
  homeScore: number | null;
  awayScore: number | null;
  prediction: Probabilities | null;
  /** Largest effects first; empty when the game has no prediction or none was stored. */
  reasons: Reason[];
};

export type Interval = { low: number; high: number };

export type Metrics = {
  model: "neural" | "elo" | "home";
  games: number;
  accuracy: number;
  logLoss: number;
  brier: number;
  /** 95% bootstrap intervals over the test games. */
  interval: { accuracy: Interval; logLoss: Interval; brier: Interval };
};

/** Neural minus Elo on the same resampled games; the interval says whether the gap is clear. */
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

export type Outcome = "home" | "draw" | "away";

export type SeasonTeam = {
  team: Team;
  /** Table points from finished regular-season games. */
  points: number;
  gamesLeft: number;
  expectedPoints: number;
  pTitle: number;
  pTop: number;
};

export type SeasonResponse = {
  leagueId: string;
  /** The latest regular season in the data, or null when the league has none. */
  season: number | null;
  simulations: number;
  /** Number of places that count as the top of the table. */
  top: number;
  hasDraws: boolean;
  /** Unplayed games that were simulated. */
  gamesLeft: number;
  /** Unplayed games left out because they have no stored prediction. */
  unpredictedGames: number;
  fixed: { gameId: string; outcome: Outcome }[];
  teams: SeasonTeam[];
};

export type GamesView = "upcoming" | "recent";

export type HealthResponse = { status: "ok"; builtAt: string };
export type LeaguesResponse = { leagues: League[] };
export type GamesResponse = { games: Game[]; total: number };
export type TeamsResponse = { teams: (Team & { elo: number; lastPlayed: string })[] };
export type PerformanceResponse = { testFrom: string; testTo: string; metrics: Metrics[]; gaps: Gaps | null; calibration: CalibrationBucket[] };
export type TeamResponse = {
  team: Team & { leagueId: string; elo: number | null };
  history: { date: string; elo: number }[];
  games: Game[];
};
export type ErrorResponse = { error: string };
