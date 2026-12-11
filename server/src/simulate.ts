import type { DatabaseSync } from "node:sqlite";
import type { Outcome, SeasonResponse } from "./types.ts";

export const DEFAULT_SIMULATIONS = 2000;
export const MAX_SIMULATIONS = 5000;
export const MAX_FIXED = 50;
const SEED = 20260101;
// Ties in points are broken by noise smaller than the gap between any two points totals.
const TIEBREAK_SCALE = 0.1;

export class SimulationInputError extends Error {}

type Row = {
  id: string;
  status: "final" | "scheduled";
  homeId: string;
  awayId: string;
  homeScore: number | null;
  awayScore: number | null;
  pHome: number | null;
  pDraw: number | null;
};

/** mulberry32: a small seeded generator, so the same request always gives the same answer. */
function generator(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Table points for (home, away) after an outcome. Without draws a win is 1 point, as in the
 * Python simulator, and a real tie counts half a win to each side. */
function points(outcome: Outcome, hasDraws: boolean): [number, number] {
  if (hasDraws) return outcome === "home" ? [3, 0] : outcome === "away" ? [0, 3] : [1, 1];
  return outcome === "home" ? [1, 0] : outcome === "away" ? [0, 1] : [0.5, 0.5];
}

function playedOutcome(row: Row): Outcome {
  const home = row.homeScore ?? 0;
  const away = row.awayScore ?? 0;
  return home > away ? "home" : home < away ? "away" : "draw";
}

/**
 * Plays out the rest of the league's latest regular season with the stored upcoming
 * predictions (the same probabilities the app shows) and reports each team's expected points
 * and chances of first place and of the top quarter of the table. `fixed` pins chosen games to
 * a result. Games share their random draws across requests, so fixing one game moves other
 * games' outcomes only through the table, never through new noise.
 */
export function simulateSeason(
  db: DatabaseSync,
  leagueId: string,
  fixed: Map<string, Outcome>,
  simulations: number,
): SeasonResponse {
  const league = db.prepare("SELECT has_draws AS hasDraws FROM leagues WHERE id = ?").get(leagueId) as
    | { hasDraws: number }
    | undefined;
  if (!league) throw new Error(`Unknown league ${leagueId}`);
  const hasDraws = league.hasDraws !== 0;

  const season = (
    db.prepare("SELECT MAX(season) AS season FROM games WHERE league_id = ? AND season_type = 'regular'").get(
      leagueId,
    ) as { season: number | null }
  ).season;
  if (season === null) return empty(leagueId, simulations, hasDraws);

  const rows = db
    .prepare(
      `SELECT g.id, g.status, g.home_team_id AS homeId, g.away_team_id AS awayId,
              g.home_score AS homeScore, g.away_score AS awayScore,
              p.p_home AS pHome, p.p_draw AS pDraw
       FROM games g LEFT JOIN predictions p ON p.game_id = g.id
       WHERE g.league_id = ? AND g.season = ? AND g.season_type = 'regular'
       ORDER BY g.date, g.id`,
    )
    .all(leagueId, season) as Row[];

  const names = new Map(
    (
      db.prepare("SELECT id, name, abbreviation FROM teams WHERE league_id = ?").all(leagueId) as {
        id: string;
        name: string;
        abbreviation: string;
      }[]
    ).map((team) => [team.id, team]),
  );
  const teamIds = [...new Set(rows.flatMap((row) => [row.homeId, row.awayId]))].sort();
  const index = new Map(teamIds.map((id, i) => [id, i]));
  const base = new Array<number>(teamIds.length).fill(0);
  const left = new Array<number>(teamIds.length).fill(0);

  const open: Row[] = [];
  let unpredicted = 0;
  for (const row of rows) {
    if (row.status === "final") {
      const [h, a] = points(playedOutcome(row), hasDraws);
      base[index.get(row.homeId)!]! += h;
      base[index.get(row.awayId)!]! += a;
    } else if (row.pHome === null || row.pDraw === null) {
      unpredicted += 1;
    } else {
      open.push(row);
    }
  }

  const openIds = new Set(open.map((row) => row.id));
  for (const id of fixed.keys()) {
    if (!openIds.has(id)) {
      throw new SimulationInputError(`Game "${id}" is not an unplayed, predicted regular-season game of this season`);
    }
  }
  for (const [id, outcome] of fixed) {
    if (outcome === "draw" && !hasDraws) {
      throw new SimulationInputError(`Game "${id}" cannot be a draw in this league`);
    }
  }
  for (const row of open) {
    left[index.get(row.homeId)!]! += 1;
    left[index.get(row.awayId)!]! += 1;
  }

  const teamCount = teamIds.length;
  const top = Math.max(1, Math.ceil(teamCount / 4));
  const random = generator(SEED);
  const total = new Array<number>(teamCount).fill(0);
  const titles = new Array<number>(teamCount).fill(0);
  const tops = new Array<number>(teamCount).fill(0);
  const order = new Array<number>(teamCount);
  const totals = new Array<number>(teamCount);

  for (let run = 0; run < simulations; run += 1) {
    for (let t = 0; t < teamCount; t += 1) totals[t] = base[t]!;
    for (const row of open) {
      const draw = random(); // drawn for every game, so fixing a game leaves the others' draws alone
      const pinned = fixed.get(row.id);
      let outcome: Outcome;
      if (pinned) outcome = pinned;
      else if (draw < row.pHome!) outcome = "home";
      else if (hasDraws && draw < row.pHome! + row.pDraw!) outcome = "draw";
      else outcome = "away";
      const [h, a] = points(outcome, hasDraws);
      totals[index.get(row.homeId)!]! += h;
      totals[index.get(row.awayId)!]! += a;
    }
    for (let t = 0; t < teamCount; t += 1) {
      total[t]! += totals[t]!;
      order[t] = t;
      totals[t]! += random() * TIEBREAK_SCALE;
    }
    order.sort((x, y) => totals[y]! - totals[x]!);
    titles[order[0]!]! += 1;
    for (let place = 0; place < top; place += 1) tops[order[place]!]! += 1;
  }

  const teams = teamIds
    .map((id, i) => {
      const team = names.get(id);
      return {
        team: { id, name: team?.name ?? id, abbreviation: team?.abbreviation ?? id },
        points: base[i]!,
        gamesLeft: left[i]!,
        expectedPoints: total[i]! / simulations,
        pTitle: titles[i]! / simulations,
        pTop: tops[i]! / simulations,
      };
    })
    .sort((a, b) => b.expectedPoints - a.expectedPoints || a.team.id.localeCompare(b.team.id));

  return {
    leagueId,
    season,
    simulations,
    top,
    hasDraws,
    gamesLeft: open.length,
    unpredictedGames: unpredicted,
    fixed: [...fixed].map(([gameId, outcome]) => ({ gameId, outcome })),
    teams,
  };
}

function empty(leagueId: string, simulations: number, hasDraws: boolean): SeasonResponse {
  return {
    leagueId,
    season: null,
    simulations,
    top: 0,
    hasDraws,
    gamesLeft: 0,
    unpredictedGames: 0,
    fixed: [],
    teams: [],
  };
}
