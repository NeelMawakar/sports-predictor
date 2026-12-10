// Builds a small database of made-up results from the real schema, to try the web app without
// training a model and to test the server. Usage: npm run seed -- <path>
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";

const SCHEMA_PATH = resolve(import.meta.dirname, "../../predictor/schema.sql");
const DAY = 24 * 60 * 60 * 1000;
const SEASONS = 4;
const TEST_SEASONS = 3; // two completed seasons and the current one
const ROUNDS_PER_SEASON = 40;
const ROUNDS_PLAYED_THIS_SEASON = 28;

const LEAGUES = [
  { id: "nba", name: "NBA (sample data)", sport: "Basketball", hasDraws: false, points: 112, spread: 11 },
  { id: "epl", name: "Premier League (sample data)", sport: "Soccer", hasDraws: true, points: 1.4, spread: 1.1 },
];

const TEAMS = [
  ["hbr", "Harbor City Herons"],
  ["ced", "Cedar Falls Foxes"],
  ["irn", "Ironbridge Rovers"],
  ["lak", "Lakeside Lynx"],
  ["nor", "Northgate Ravens"],
  ["sum", "Summit Valley Bears"],
  ["riv", "Riverton Royals"],
  ["old", "Old Mill Otters"],
] as const;

type Probabilities = [home: number, draw: number, away: number];
type Interval = { low: number; high: number };
type Scored = { probabilities: Probabilities; outcome: 0 | 1 | 2 };

/** Creates the database. Throws if anything already exists at the path. */
export function seedDatabase(path: string, now: Date = new Date()): void {
  const refuseExisting = () => {
    if (existsSync(path)) throw new Error(`${path} already exists; refusing to overwrite it`);
  };
  refuseExisting();
  const schema = readFileSync(SCHEMA_PATH, "utf8");
  mkdirSync(dirname(path), { recursive: true });

  // Built beside the target and renamed, so a running server never reads a half-written file.
  const temporary = `${path}.${process.pid}.tmp`;
  try {
    const db = new DatabaseSync(temporary);
    try {
      db.exec(schema);
      db.exec("BEGIN");
      fill(db, now);
      db.exec("COMMIT");
    } finally {
      db.close();
    }
    refuseExisting();
    renameSync(temporary, path);
  } finally {
    rmSync(temporary, { force: true });
  }
}

function fill(db: DatabaseSync, now: Date): void {
  const random = seededRandom(7);
  const today = Date.UTC(now.getFullYear(), now.getMonth(), now.getDate());
  const seasonStart = today - ROUNDS_PLAYED_THIS_SEASON * 5 * DAY;
  const currentSeason = new Date(seasonStart + ROUNDS_PER_SEASON * 5 * DAY).getUTCFullYear();
  const isoDate = (time: number) => new Date(time).toISOString().slice(0, 10);

  const insertLeague = db.prepare("INSERT INTO leagues (id, name, sport, has_draws) VALUES (?, ?, ?, ?)");
  const insertTeam = db.prepare("INSERT INTO teams (id, league_id, name, abbreviation) VALUES (?, ?, ?, ?)");
  const insertGame = db.prepare(
    `INSERT INTO games (id, league_id, season, season_type, date, home_team_id, away_team_id,
                        home_score, away_score, neutral_site, status)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  );
  const insertPrediction = db.prepare(
    "INSERT INTO predictions (game_id, split, p_home, p_draw, p_away) VALUES (?, ?, ?, ?, ?)",
  );
  const insertReason = db.prepare(
    "INSERT INTO explanations (game_id, rank, feature, effect) VALUES (?, 1, 'elo_diff', ?)",
  );
  const insertRating = db.prepare("INSERT INTO ratings (team_id, game_id, date, elo) VALUES (?, ?, ?, ?)");
  const insertMetrics = db.prepare(
    `INSERT INTO metrics (league_id, model, games, accuracy, log_loss, brier, accuracy_low, accuracy_high,
                          log_loss_low, log_loss_high, brier_low, brier_high)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  );
  const insertGap = db.prepare(
    "INSERT INTO metric_gaps (league_id, measure, difference, low, high) VALUES (?, ?, ?, ?, ?)",
  );
  const insertCalibration = db.prepare(
    `INSERT INTO calibration (league_id, bucket_low, bucket_high, mean_predicted, observed, games)
     VALUES (?, ?, ?, ?, ?, ?)`,
  );
  const insertMeta = db.prepare("INSERT INTO meta (key, value) VALUES (?, ?)");

  insertMeta.run("built_at", now.toISOString());
  insertMeta.run("sample_data", "Made-up teams and results from server/scripts/seed.ts");

  for (const league of LEAGUES) {
    insertLeague.run(league.id, league.name, league.sport, league.hasDraws ? 1 : 0);
    const teams = TEAMS.map(([slug, name], index) => ({
      id: `${league.id}-${slug}`,
      name,
      abbreviation: slug.toUpperCase(),
      strength: 120 - index * 35,
      elo: 1500,
    }));
    for (const team of teams) insertTeam.run(team.id, league.id, team.name, team.abbreviation);

    const scored: Record<"neural" | "elo" | "home", Scored[]> = { neural: [], elo: [], home: [] };
    const trainOutcomes = [0, 0, 0];
    let testFrom: string | undefined;
    let gameNumber = 0;

    for (let season = 0; season < SEASONS; season++) {
      const seasonsAgo = SEASONS - 1 - season;
      // Rounds are 5 days apart; the first unplayed round of this season is today.
      const start = seasonStart - seasonsAgo * 364 * DAY;
      const isTest = seasonsAgo < TEST_SEASONS;

      for (let round = 0; round < ROUNDS_PER_SEASON; round++) {
        const date = isoDate(start + round * 5 * DAY);
        const played = seasonsAgo > 0 || round < ROUNDS_PLAYED_THIS_SEASON;
        const postseason = round >= ROUNDS_PER_SEASON - 2;

        for (const [first, second] of pairings(teams, round)) {
          const [home, away] = round % 2 === 0 ? [first, second] : [second, first];
          const id = `${league.id}-${String(++gameNumber).padStart(5, "0")}`;
          const neutral = postseason && round === ROUNDS_PER_SEASON - 1;
          const edge = neutral ? 0 : 60;
          const eloProbabilities = fromRatings(home.elo - away.elo + edge, league.hasDraws);
          // Stands in for the network: Elo's view, nudged toward the made-up true strengths.
          const neural = fromRatings(
            (home.elo - away.elo + home.strength - away.strength) / 2 + edge + (random() - 0.5) * 40,
            league.hasDraws,
          );

          let homeScore: number | null = null;
          let awayScore: number | null = null;
          if (played) {
            const margin = (home.strength - away.strength + edge) / 200;
            homeScore = score(league.points + (margin * league.spread) / 2, league.spread, random);
            awayScore = score(league.points - (margin * league.spread) / 2, league.spread, random);
            if (homeScore === awayScore && !league.hasDraws) homeScore += random() < 0.5 ? 3 : -3;
          }
          insertGame.run(
            id,
            league.id,
            currentSeason - seasonsAgo,
            postseason ? "postseason" : "regular",
            date,
            home.id,
            away.id,
            homeScore,
            awayScore,
            neutral ? 1 : 0,
            played ? "final" : "scheduled",
          );
          if (isTest) {
            insertPrediction.run(id, played ? "test" : "upcoming", ...neural);
            // The made-up network differs from Elo only by its nudge, so that is its one reason.
            const effect = (neural[0] ?? 0) - (eloProbabilities[0] ?? 0);
            if (Math.abs(effect) >= 0.005) insertReason.run(id, effect);
          }
          if (homeScore === null || awayScore === null) continue;

          const outcome = homeScore > awayScore ? 0 : homeScore === awayScore ? 1 : 2;
          if (isTest) {
            testFrom ??= date;
            const total = trainOutcomes.reduce((sum, count) => sum + count, 0);
            const baseRates = trainOutcomes.map((count) => count / total) as Probabilities;
            scored.neural.push({ probabilities: neural, outcome });
            scored.elo.push({ probabilities: eloProbabilities, outcome });
            scored.home.push({ probabilities: baseRates, outcome });
          } else {
            trainOutcomes[outcome]! += 1;
          }
          const expected = eloProbabilities[0] + eloProbabilities[1] / 2;
          const change = 20 * (1 - outcome / 2 - expected);
          home.elo += change;
          away.elo -= change;
          insertRating.run(home.id, id, date, home.elo);
          insertRating.run(away.id, id, date, away.elo);
        }
      }
    }

    insertMeta.run(`test_from_${league.id}`, testFrom!);
    for (const [model, games] of Object.entries(scored)) {
      const [count, accuracy, logLoss, brier] = measure(games);
      const [a, l, b] = PER_GAME.map((value) => normalInterval(games.map(value))) as [Interval, Interval, Interval];
      insertMetrics.run(league.id, model, count, accuracy, logLoss, brier, a.low, a.high, l.low, l.high, b.low, b.high);
    }
    PER_GAME.forEach((value, index) => {
      const differences = scored.neural.map((game, i) => value(game) - value(scored.elo[i]!));
      const { low, high } = normalInterval(differences);
      insertGap.run(league.id, ["accuracy", "log_loss", "brier"][index]!, mean(differences), low, high);
    });
    for (let bucket = 0; bucket < 10; bucket++) {
      const games = scored.neural.filter(({ probabilities: [home] }) => Math.min(9, Math.floor(home * 10)) === bucket);
      if (games.length === 0) continue;
      insertCalibration.run(
        league.id,
        bucket / 10,
        (bucket + 1) / 10,
        mean(games.map(({ probabilities: [home] }) => home)),
        mean(games.map(({ outcome }) => (outcome === 0 ? 1 : 0))),
        games.length,
      );
    }
  }
}

/** Round-robin by the circle method: every team plays once per round. */
function pairings<T>(teams: T[], round: number): [T, T][] {
  const [fixed, ...others] = teams as [T, ...T[]];
  const turn = round % others.length;
  const circle = [fixed, ...others.slice(turn), ...others.slice(0, turn)];
  return circle.slice(0, circle.length / 2).map((team, index) => [team, circle[circle.length - 1 - index]!]);
}

function fromRatings(difference: number, hasDraws: boolean): Probabilities {
  const home = 1 / (1 + 10 ** (-difference / 400));
  const draw = hasDraws ? home * (1 - home) : 0;
  return [home - draw / 2, draw, 1 - home - draw / 2];
}

function score(average: number, spread: number, random: () => number): number {
  const normal = random() + random() + random() + random() - 2;
  return Math.max(0, Math.round(average + normal * spread * 1.7));
}

function measure(games: Scored[]): [games: number, accuracy: number, logLoss: number, brier: number] {
  return [
    games.length,
    mean(games.map(({ probabilities: p, outcome }) => (p.indexOf(Math.max(...p)) === outcome ? 1 : 0))),
    mean(games.map(({ probabilities: p, outcome }) => -Math.log(p[outcome]))),
    mean(games.map(({ probabilities: p, outcome }) => p.reduce((sum, q, i) => sum + (q - (i === outcome ? 1 : 0)) ** 2, 0))),
  ];
}

const PER_GAME: ((game: Scored) => number)[] = [
  ({ probabilities: p, outcome }) => (p.indexOf(Math.max(...p)) === outcome ? 1 : 0),
  ({ probabilities: p, outcome }) => -Math.log(p[outcome]!),
  ({ probabilities: p, outcome }) => p.reduce((sum, q, i) => sum + (q - (i === outcome ? 1 : 0)) ** 2, 0),
];

/** A normal-approximation 95% interval for the mean. The real pipeline uses a bootstrap; this is sample data. */
function normalInterval(values: number[]): Interval {
  const center = mean(values);
  const variance = values.reduce((sum, value) => sum + (value - center) ** 2, 0) / Math.max(1, values.length - 1);
  const margin = 1.96 * Math.sqrt(variance / values.length);
  return { low: center - margin, high: center + margin };
}

function mean(values: number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

/** mulberry32, so that every run gives the same results. */
function seededRandom(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

if (import.meta.main) {
  const [path, ...extra] = process.argv.slice(2);
  if (!path || extra.length > 0) {
    console.error("Usage: npm run seed -- <path>");
    process.exit(1);
  }
  try {
    seedDatabase(resolve(path));
    console.log(`Wrote sample data (made-up teams and results) to ${resolve(path)}`);
  } catch (error) {
    console.error(error instanceof Error ? error.message : error);
    process.exit(1);
  }
}
