import { useState } from "react";
import { Link } from "react-router";
import { api } from "../api/client";
import type { Game, Outcome, SeasonResponse, SeasonTeam } from "../api/types";
import { Empty, ErrorNotice, Loading } from "../components/Status";
import { formatDate } from "../lib/dates";
import { teamPath } from "../lib/paths";
import { useRequest } from "../lib/useRequest";
import { useLeague } from "./Layout";

const SHOWN = 10;
const MAX_FIXED = 50;

/** Chosen results belong to one league, so a league switch starts the page afresh. */
export function SeasonPage() {
  const league = useLeague();
  return <Season key={league.id} />;
}

function Season() {
  const league = useLeague();
  const [fixed, setFixed] = useState<Record<string, Outcome>>({});
  const [shown, setShown] = useState(SHOWN);
  const key = `${league.id} ${JSON.stringify(Object.entries(fixed).sort())}`;
  const base = useRequest(`${league.id} base`, (signal) => api.season(league.id, {}, signal));
  const scenario = useRequest(key, (signal) => api.season(league.id, fixed, signal));
  const games = useRequest(league.id, (signal) => api.games(league.id, "upcoming", 100, 0, signal));

  const count = Object.keys(fixed).length;
  const baseline = base.state.status === "ready" ? base.state.data : null;
  // Keep showing the last table while a new scenario loads, so the page does not flash empty.
  const [last, setLast] = useState<{ league: string; data: SeasonResponse } | null>(null);
  if (scenario.state.status === "ready" && last?.data !== scenario.state.data) {
    setLast({ league: league.id, data: scenario.state.data });
  }
  const current =
    scenario.state.status === "ready" ? scenario.state.data : last?.league === league.id ? last.data : null;
  const updating = scenario.state.status === "loading" && current !== null;

  const choose = (game: Game, outcome: Outcome) =>
    setFixed((before) => {
      const next = { ...before };
      if (before[game.id] === outcome) delete next[game.id];
      else if (before[game.id] !== undefined || Object.keys(before).length < MAX_FIXED) next[game.id] = outcome;
      return next;
    });

  return (
    <>
      <title>{`${league.name} season – Sports Predictor`}</title>
      <h1>{league.name} season</h1>
      <p className="intro">
        The rest of the season is played out thousands of times, each game drawn from the chances the app predicts for
        it. Choose a result for any game below to see what changes. These are model estimates for the table
        after the regular season, not forecasts of what will happen; the model’s predictions are not updated by
        the results you choose.
      </p>
      {current === null && scenario.state.status === "loading" && <Loading label="Playing out the season…" />}
      {scenario.state.status === "error" && current === null && (
        <ErrorNotice what="the season simulation" error={scenario.state.error} onRetry={scenario.retry} />
      )}
      {current !== null && current.season === null && (
        <Empty title="No season to simulate">
          <p>This league has no regular-season games in the data yet.</p>
        </Empty>
      )}
      {current !== null && current.season !== null && (
        <>
          {current.gamesLeft === 0 && (
            <Empty title="The regular season is over">
              <p>No unplayed games are left, so the table below is final.</p>
            </Empty>
          )}
          {current.unpredictedGames > 0 && (
            <p className="muted" role="note">
              {current.unpredictedGames} unplayed {current.unpredictedGames === 1 ? "game has" : "games have"} no
              prediction yet and {current.unpredictedGames === 1 ? "is" : "are"} left out.
            </p>
          )}
          <p className="muted">
            <span aria-live="polite">
              {count === 0
                ? "No results chosen."
                : `${count} ${count === 1 ? "result" : "results"} chosen; changes are in percentage points against no results chosen.`}
              {updating && " Updating…"}
            </span>{" "}
            {count > 0 && (
              <button type="button" className="button" onClick={() => setFixed({})}>
                Clear chosen results
              </button>
            )}
          </p>
          {scenario.state.status === "error" && (
            <ErrorNotice what="the season simulation" error={scenario.state.error} onRetry={scenario.retry} />
          )}
          <SeasonTable leagueId={league.id} season={current} baseline={count > 0 ? baseline : null} />
        </>
      )}
      {current !== null && current.gamesLeft > 0 && (
        <section aria-labelledby="whatif">
          <h2 id="whatif">What if…</h2>
          <p className="muted">The next 100 upcoming games are listed here; the table counts every unplayed game.</p>
          {games.state.status === "loading" && <Loading label="Loading games…" />}
          {games.state.status === "error" && (
            <ErrorNotice what="the upcoming games" error={games.state.error} onRetry={games.retry} />
          )}
          {games.state.status === "ready" && (
            <WhatIf
              games={games.state.data.games.filter((g) => g.seasonType === "regular" && g.prediction !== null)}
              fixed={fixed}
              hasDraws={league.hasDraws}
              shown={shown}
              onShowMore={() => setShown((n) => n + SHOWN)}
              onChoose={choose}
              atLimit={count >= MAX_FIXED}
            />
          )}
        </section>
      )}
    </>
  );
}

function percent(value: number): string {
  if (value === 0) return "0%";
  if (value === 1) return "100%";
  const rounded = Math.round(value * 100);
  return rounded === 0 ? "<1%" : rounded === 100 ? ">99%" : `${rounded}%`;
}

/** Change in percentage points against the baseline, or "" when it rounds to none. */
function change(now: number, before: number | undefined): string {
  if (before === undefined) return "";
  const points = Math.round((now - before) * 100);
  return points === 0 ? "" : `${points > 0 ? "+" : "−"}${Math.abs(points)}`;
}

function SeasonTable({
  leagueId,
  season,
  baseline,
}: {
  leagueId: string;
  season: SeasonResponse;
  baseline: SeasonResponse | null;
}) {
  const before = new Map(baseline?.teams.map((t) => [t.team.id, t]));
  return (
    <table className="ratings season">
      <caption className="visually-hidden">
        Teams by expected final points, with the chance of finishing first and in the top {season.top}
      </caption>
      <thead>
        <tr>
          <th scope="col" className="number">
            <span aria-hidden="true">#</span>
            <span className="visually-hidden">Rank</span>
          </th>
          <th scope="col">Team</th>
          <th scope="col" className="number">
            Points
          </th>
          <th scope="col" className="number wide-only">
            Left
          </th>
          <th scope="col" className="number">
            Expected
          </th>
          <th scope="col" className="number">
            First
          </th>
          <th scope="col" className="number">
            Top {season.top}
          </th>
        </tr>
      </thead>
      <tbody>
        {season.teams.map((row: SeasonTeam, index) => {
          const old = before.get(row.team.id);
          return (
            <tr key={row.team.id}>
              <td className="number muted">{index + 1}</td>
              <th scope="row">
                <Link to={teamPath(leagueId, row.team.id)}>{row.team.name}</Link>
              </th>
              <td className="number">{row.points}</td>
              <td className="number wide-only muted">{row.gamesLeft}</td>
              <td className="number">
                <strong>{row.expectedPoints.toFixed(1)}</strong>
              </td>
              <td className="number">
                {percent(row.pTitle)} <small className="muted">{change(row.pTitle, old?.pTitle)}</small>
              </td>
              <td className="number">
                {percent(row.pTop)} <small className="muted">{change(row.pTop, old?.pTop)}</small>
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

const LABELS: Record<Outcome, string> = { home: "wins", draw: "draw", away: "wins" };

function WhatIf(props: {
  games: Game[];
  fixed: Record<string, Outcome>;
  hasDraws: boolean;
  shown: number;
  atLimit: boolean;
  onShowMore: () => void;
  onChoose: (game: Game, outcome: Outcome) => void;
}) {
  const { games, fixed, hasDraws, shown, atLimit, onShowMore, onChoose } = props;
  if (games.length === 0) return <p className="muted">No upcoming games with a prediction.</p>;
  const outcomes: Outcome[] = hasDraws ? ["home", "draw", "away"] : ["home", "away"];
  return (
    <>
      {atLimit && <p className="muted">You can choose at most 50 results; clear one to choose another.</p>}
      <ul className="whatif">
        {games.slice(0, shown).map((game) => (
          <li key={game.id}>
            <p>
              <strong>
                {game.away.name} at {game.home.name}
              </strong>{" "}
              <span className="muted">{formatDate(game.date)}</span>
            </p>
            <div role="group" aria-label={`Result of ${game.away.name} at ${game.home.name}`}>
              {outcomes.map((outcome) => (
                <button
                  key={outcome}
                  type="button"
                  className="button"
                  aria-pressed={fixed[game.id] === outcome}
                  onClick={() => onChoose(game, outcome)}
                >
                  {outcome === "draw" ? "Draw" : `${outcome === "home" ? game.home.abbreviation : game.away.abbreviation} ${LABELS[outcome]}`}
                  <span className="muted"> {percent(game.prediction![outcome])}</span>
                </button>
              ))}
            </div>
          </li>
        ))}
      </ul>
      {shown < games.length && (
        <button type="button" className="button" onClick={onShowMore}>
          Show more games
        </button>
      )}
    </>
  );
}
