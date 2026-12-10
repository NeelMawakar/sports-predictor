import type { DatabaseSync, SQLInputValue } from "node:sqlite";
import type {
  CalibrationBucket,
  Game,
  GamesResponse,
  GamesView,
  League,
  Gap,
  Gaps,
  Metrics,
  PerformanceResponse,
  Reason,
  TeamResponse,
  TeamsResponse,
} from "./types.ts";

const HISTORY_YEARS = 2;
const TEAM_GAMES = 10;

type GameRow = {
  id: string;
  leagueId: string;
  season: number;
  seasonType: Game["seasonType"];
  date: string;
  neutralSite: number;
  status: Game["status"];
  homeId: string;
  homeName: string;
  homeAbbreviation: string;
  awayId: string;
  awayName: string;
  awayAbbreviation: string;
  homeScore: number | null;
  awayScore: number | null;
  pHome: number | null;
  pDraw: number | null;
  pAway: number | null;
};

const SELECT_GAMES = `
  SELECT g.id, g.league_id AS leagueId, g.season, g.season_type AS seasonType, g.date,
         g.neutral_site AS neutralSite, g.status,
         h.id AS homeId, h.name AS homeName, h.abbreviation AS homeAbbreviation,
         a.id AS awayId, a.name AS awayName, a.abbreviation AS awayAbbreviation,
         g.home_score AS homeScore, g.away_score AS awayScore,
         p.p_home AS pHome, p.p_draw AS pDraw, p.p_away AS pAway
  FROM games g
  JOIN teams h ON h.id = g.home_team_id
  JOIN teams a ON a.id = g.away_team_id
  LEFT JOIN predictions p ON p.game_id = g.id`;

const SELECT_METRICS = `
  SELECT league_id AS leagueId, model, games, accuracy, log_loss AS logLoss, brier,
         accuracy_low AS accuracyLow, accuracy_high AS accuracyHigh,
         log_loss_low AS logLossLow, log_loss_high AS logLossHigh,
         brier_low AS brierLow, brier_high AS brierHigh
  FROM metrics`;
const METRICS_ORDER = "CASE model WHEN 'neural' THEN 0 WHEN 'elo' THEN 1 ELSE 2 END";

// node:sqlite cannot type rows, so each caller states the columns its SQL selects.
function all<Row>(db: DatabaseSync, sql: string, ...params: SQLInputValue[]): Row[] {
  return db.prepare(sql).all(...params) as Row[];
}

function first<Row>(db: DatabaseSync, sql: string, ...params: SQLInputValue[]): Row | undefined {
  return db.prepare(sql).get(...params) as Row | undefined;
}

function requireMeta(db: DatabaseSync, key: string): string {
  const row = first<{ value: string }>(db, "SELECT value FROM meta WHERE key = ?", key);
  if (!row) throw new Error(`The database has no meta value "${key}"`);
  return row.value;
}

/** Games as the API shows them, with each game's reasons from the explanations table. */
function toGames(db: DatabaseSync, rows: GameRow[]): Game[] {
  const reasons = new Map<string, Reason[]>();
  if (rows.length > 0) {
    const marks = rows.map(() => "?").join(", ");
    const found = all<{ gameId: string; feature: string; effect: number }>(
      db,
      `SELECT game_id AS gameId, feature, effect FROM explanations
       WHERE game_id IN (${marks}) ORDER BY game_id, rank`,
      ...rows.map((row) => row.id),
    );
    for (const { gameId, feature, effect } of found) {
      reasons.set(gameId, [...(reasons.get(gameId) ?? []), { feature, effect }]);
    }
  }
  return rows.map((row) => toGame(row, reasons.get(row.id) ?? []));
}

function toGame(row: GameRow, reasons: Reason[]): Game {
  return {
    id: row.id,
    leagueId: row.leagueId,
    season: row.season,
    seasonType: row.seasonType,
    date: row.date,
    neutralSite: row.neutralSite !== 0,
    status: row.status,
    home: { id: row.homeId, name: row.homeName, abbreviation: row.homeAbbreviation },
    away: { id: row.awayId, name: row.awayName, abbreviation: row.awayAbbreviation },
    homeScore: row.homeScore,
    awayScore: row.awayScore,
    prediction:
      row.pHome === null || row.pDraw === null || row.pAway === null
        ? null
        : { home: row.pHome, draw: row.pDraw, away: row.pAway },
    reasons,
  };
}

type MetricsRow = Omit<Metrics, "interval"> & {
  accuracyLow: number;
  accuracyHigh: number;
  logLossLow: number;
  logLossHigh: number;
  brierLow: number;
  brierHigh: number;
};

function toMetrics(row: MetricsRow): Metrics {
  return {
    model: row.model,
    games: row.games,
    accuracy: row.accuracy,
    logLoss: row.logLoss,
    brier: row.brier,
    interval: {
      accuracy: { low: row.accuracyLow, high: row.accuracyHigh },
      logLoss: { low: row.logLossLow, high: row.logLossHigh },
      brier: { low: row.brierLow, high: row.brierHigh },
    },
  };
}

/** Null when the database has no complete set of gaps for the league. */
function getGaps(db: DatabaseSync, leagueId: string): Gaps | null {
  const rows = all<{ measure: string; difference: number; low: number; high: number }>(
    db,
    "SELECT measure, difference, low, high FROM metric_gaps WHERE league_id = ?",
    leagueId,
  );
  const gap = (measure: string): Gap | undefined => {
    const row = rows.find((candidate) => candidate.measure === measure);
    return row && { difference: row.difference, low: row.low, high: row.high };
  };
  const [accuracy, logLoss, brier] = [gap("accuracy"), gap("log_loss"), gap("brier")];
  return accuracy && logLoss && brier ? { accuracy, logLoss, brier } : null;
}

export function getBuiltAt(db: DatabaseSync): string {
  return requireMeta(db, "built_at");
}

export function leagueExists(db: DatabaseSync, leagueId: string): boolean {
  return first(db, "SELECT 1 FROM leagues WHERE id = ?", leagueId) !== undefined;
}

export function getLeagues(db: DatabaseSync): League[] {
  const metrics = Map.groupBy(
    all<MetricsRow & { leagueId: string }>(db, `${SELECT_METRICS} ORDER BY ${METRICS_ORDER}`),
    (row) => row.leagueId,
  );
  return all<{ id: string; name: string; sport: string; hasDraws: number; games: number; latestResult: string | null }>(
    db,
    `SELECT l.id, l.name, l.sport, l.has_draws AS hasDraws,
            (SELECT COUNT(*) FROM games g WHERE g.league_id = l.id) AS games,
            (SELECT MAX(g.date) FROM games g WHERE g.league_id = l.id AND g.status = 'final') AS latestResult
     FROM leagues l
     ORDER BY l.name, l.id`,
  ).map((row) => ({
    id: row.id,
    name: row.name,
    sport: row.sport,
    hasDraws: row.hasDraws !== 0,
    games: row.games,
    latestResult: row.latestResult,
    metrics: (metrics.get(row.id) ?? []).map(toMetrics),
  }));
}

export function getGames(
  db: DatabaseSync,
  leagueId: string,
  options: { view: GamesView; today: string; limit: number; offset: number },
): GamesResponse {
  const { where, params, order } =
    options.view === "upcoming"
      ? {
          where: "g.league_id = ? AND g.status = 'scheduled' AND g.date >= ?",
          params: [leagueId, options.today],
          order: "g.date, g.id",
        }
      : {
          where: "g.league_id = ? AND g.status = 'final' AND p.split = 'test'",
          params: [leagueId],
          order: "g.date DESC, g.id DESC",
        };
  const count = first<{ total: number }>(
    db,
    `SELECT COUNT(*) AS total FROM games g LEFT JOIN predictions p ON p.game_id = g.id WHERE ${where}`,
    ...params,
  );
  const rows = all<GameRow>(
    db,
    `${SELECT_GAMES} WHERE ${where} ORDER BY ${order} LIMIT ? OFFSET ?`,
    ...params,
    options.limit,
    options.offset,
  );
  return { games: toGames(db, rows), total: count?.total ?? 0 };
}

/** A team played in the latest season if its last rated game belongs to that season. */
export function getTeams(db: DatabaseSync, leagueId: string): TeamsResponse["teams"] {
  return all<TeamsResponse["teams"][number]>(
    db,
    `SELECT t.id, t.name, t.abbreviation, r.elo, r.date AS lastPlayed
     FROM teams t
     JOIN ratings r ON r.team_id = t.id AND r.game_id = (
       SELECT game_id FROM ratings WHERE team_id = t.id ORDER BY date DESC, game_id DESC LIMIT 1
     )
     JOIN games g ON g.id = r.game_id
     WHERE t.league_id = ?1 AND g.season = (
       SELECT season FROM games WHERE league_id = ?1 AND status = 'final'
       ORDER BY date DESC, id DESC LIMIT 1
     )
     ORDER BY r.elo DESC, t.id`,
    leagueId,
  ).map(({ id, name, abbreviation, elo, lastPlayed }) => ({ id, name, abbreviation, elo, lastPlayed }));
}

export function getPerformance(db: DatabaseSync, leagueId: string): PerformanceResponse {
  const testFrom = requireMeta(db, `test_from_${leagueId}`);
  const newest = first<{ testTo: string | null }>(
    db,
    `SELECT MAX(g.date) AS testTo FROM games g JOIN predictions p ON p.game_id = g.id
     WHERE g.league_id = ? AND p.split = 'test' AND g.status = 'final'`,
    leagueId,
  );
  return {
    testFrom,
    // The newest finished test game; the start date if the test split has none.
    testTo: newest?.testTo ?? testFrom,
    metrics: all<MetricsRow>(db, `${SELECT_METRICS} WHERE league_id = ? ORDER BY ${METRICS_ORDER}`, leagueId).map(
      toMetrics,
    ),
    gaps: getGaps(db, leagueId),
    calibration: all<CalibrationBucket>(
      db,
      `SELECT bucket_low AS low, bucket_high AS high, mean_predicted AS meanPredicted, observed, games
       FROM calibration WHERE league_id = ? ORDER BY bucket_low`,
      leagueId,
    ),
  };
}

/** Returns undefined for an unknown team. A team with no finished games has a null rating. */
export function getTeam(db: DatabaseSync, teamId: string): TeamResponse | undefined {
  const team = first<TeamResponse["team"]>(
    db,
    `SELECT t.id, t.name, t.abbreviation, t.league_id AS leagueId, r.elo
     FROM teams t LEFT JOIN ratings r ON r.team_id = t.id
     WHERE t.id = ? ORDER BY r.date DESC, r.game_id DESC LIMIT 1`,
    teamId,
  );
  if (!team) return undefined;
  return {
    team,
    // Counted back from the team's last game, so the chart isn't empty in the off-season
    // or for a team that no longer plays.
    history: all<TeamResponse["history"][number]>(
      db,
      `SELECT date, elo FROM ratings
       WHERE team_id = ?1
         AND date >= (SELECT date(MAX(date), '-${HISTORY_YEARS} years') FROM ratings WHERE team_id = ?1)
       ORDER BY date, game_id`,
      teamId,
    ),
    games: toGames(
      db,
      all<GameRow>(
        db,
        `${SELECT_GAMES}
         WHERE g.status = 'final' AND (g.home_team_id = ?1 OR g.away_team_id = ?1)
         ORDER BY g.date DESC, g.id DESC LIMIT ${TEAM_GAMES}`,
        teamId,
      ),
    ),
  };
}
