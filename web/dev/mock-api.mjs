// SAMPLE DATA ONLY. A stand-in for server/ while working on the web app's layout: every team,
// game and figure below is made up. Run `npm run mock-api`, then `npm run dev`.
import { createServer } from "node:http";

const wave = (seed) => (Math.sin(seed * 12.9898) * 43758.5453) % 1;
const random = (seed) => Math.abs(wave(seed));
const day = (offset) => new Date(Date.now() + offset * 86_400_000).toISOString().slice(0, 10);

const metrics = (neural, elo, home) =>
  [["neural", neural], ["elo", elo], ["home", home]].map(([model, [accuracy, logLoss, brier]]) => ({
    model, games: 1480, accuracy, logLoss, brier,
  }));
const leagues = [
  { id: "sample", name: "Sample League", sport: "Basketball", hasDraws: false, metrics: metrics([0.641, 0.628, 0.2193], [0.648, 0.631, 0.2204], [0.552, 0.688, 0.2475]) },
  { id: "draws", name: "Sample Soccer", sport: "Soccer", hasDraws: true, metrics: metrics([0.531, 0.981, 0.583], [0.529, 0.989, 0.588], [0.447, 1.066, 0.643]) },
  { id: "off", name: "Offseason", sport: "Baseball", hasDraws: false, metrics: [] },
].map((league) => ({ ...league, games: 9000 }));

const names = ["Sampleton", "Placeholder Wanderers", "Exampleville", "Mockford United", "Testing Town", "Demo City", "Fixture Falls", "Dummy Harbor", "Stubbington Athletic", "Fakenham"];
const teamsOf = (league) =>
  names.map((name, i) => ({ id: `${league.id}-${i}`, name, abbreviation: name.slice(0, 3).toUpperCase(), elo: 1640 - i * 31 + random(i) * 20, lastPlayed: day(-1 - (i % 3)) }));

function game(league, index, final) {
  const teams = teamsOf(league);
  const seed = index + (final ? 500 : 0);
  const draw = league.hasDraws ? 0.2 + random(seed + 1) * 0.1 : 0;
  const home = (1 - draw) * (0.25 + random(seed) * 0.55);
  const team = ({ id, name, abbreviation }) => ({ id, name, abbreviation });
  const score = (n) => (league.hasDraws ? Math.floor(random(n) * 4) : 90 + Math.floor(random(n) * 40));
  return {
    id: `${league.id}-${final ? "f" : "s"}${index}`, leagueId: league.id, season: 2026,
    seasonType: index === 2 ? "postseason" : "regular", neutralSite: index === 2,
    date: day((final ? -1 : 1) * (1 + Math.floor(index / 4))), status: final ? "final" : "scheduled",
    home: team(teams[index % 10]), away: team(teams[(index + 3) % 10]),
    homeScore: final ? score(seed + 2) : null, awayScore: final ? score(seed + 3) : null,
    prediction: { home, draw, away: 1 - draw - home },
  };
}

function answer(url) {
  const [, , kind, id, part] = url.pathname.split("/");
  if (kind === "leagues" && !id) return { leagues };
  if (kind === "teams") {
    const league = leagues.find((candidate) => id?.startsWith(`${candidate.id}-`));
    const team = league && teamsOf(league).find((candidate) => candidate.id === id);
    if (!team) return null;
    const history = [];
    for (let i = 700, elo = 1500; i > 0; i -= 3) {
      if (i > 330 && i < 450) continue;
      elo += (random(i) - 0.48) * 24;
      history.push({ date: day(-i), elo });
    }
    const games = [0, 10, 20, 30].map((i) => game(league, i + Number(id.split("-")[1]), true));
    return { team: { ...team, elo: history.at(-1).elo, leagueId: league.id }, history, games };
  }
  const league = leagues.find((candidate) => candidate.id === id);
  if (kind !== "leagues" || !league) return null;
  if (part === "teams") return { teams: teamsOf(league) };
  if (part === "performance") {
    const counts = [4, 31, 96, 188, 262, 301, 279, 198, 96, 25];
    const calibration = counts.map((games, i) => {
      const meanPredicted = i / 10 + 0.05;
      return { low: i / 10, high: (i + 1) / 10, meanPredicted, observed: Math.min(1, Math.max(0, meanPredicted + (random(i) - 0.5) * 0.16)), games };
    });
    return { testFrom: day(-420), metrics: league.metrics, calibration: league.metrics.length ? calibration : [] };
  }
  if (part === "games") {
    const final = url.searchParams.get("view") === "recent";
    const total = !final && league.id === "off" ? 0 : 24;
    const offset = Number(url.searchParams.get("offset") ?? 0);
    const limit = Number(url.searchParams.get("limit") ?? 20);
    const games = Array.from({ length: total }, (_, i) => game(league, i, final));
    return { games: games.slice(offset, offset + limit), total };
  }
  return null;
}

createServer((request, response) => {
  const body = answer(new URL(request.url, "http://localhost"));
  response.writeHead(body ? 200 : 404, { "Content-Type": "application/json" });
  response.end(JSON.stringify(body ?? { error: "Not found" }));
}).listen(4000, "localhost", () => console.log("Mock API with SAMPLE DATA on http://localhost:4000"));
