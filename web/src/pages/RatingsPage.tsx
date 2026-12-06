import { Link } from "react-router";
import { api } from "../api/client";
import type { RatedTeam } from "../api/types";
import { Empty, ErrorNotice, Loading } from "../components/Status";
import { formatDate } from "../lib/dates";
import { teamPath } from "../lib/paths";
import { useRequest } from "../lib/useRequest";
import { useLeague } from "./Layout";

export function RatingsPage() {
  const league = useLeague();
  const { state, retry } = useRequest(league.id, (signal) => api.teams(league.id, signal));
  return (
    <>
      <title>{`${league.name} ratings – Sports Predictor`}</title>
      <h1>{league.name} ratings</h1>
      <p className="intro">
        Elo sums up a team’s results in one number. It rises with wins and falls with losses, and beating a
        strong team counts for more.
      </p>
      {state.status === "loading" && <Loading label="Loading ratings…" />}
      {state.status === "error" && <ErrorNotice what="the team ratings" error={state.error} onRetry={retry} />}
      {state.status === "ready" &&
        (state.data.teams.length > 0 ? (
          <RatingsTable leagueId={league.id} teams={state.data.teams} />
        ) : (
          <Empty title="No rated teams yet">
            <p>Teams appear here after their first game of the season.</p>
          </Empty>
        ))}
    </>
  );
}

function RatingsTable({ leagueId, teams }: { leagueId: string; teams: RatedTeam[] }) {
  const average = teams.reduce((sum, team) => sum + team.elo, 0) / teams.length;
  const widest = Math.max(...teams.map((team) => Math.abs(team.elo - average)), 1);
  return (
    <table className="ratings">
      <caption className="visually-hidden">Teams from highest to lowest Elo rating</caption>
      <thead>
        <tr>
          <th scope="col" className="number">
            <span aria-hidden="true">#</span>
            <span className="visually-hidden">Rank</span>
          </th>
          <th scope="col">Team</th>
          <th scope="col" className="number">
            Elo
          </th>
          <th scope="col" className="number">
            vs. average
          </th>
          <td className="wide-only" />
          <th scope="col" className="wide-only">
            Last played
          </th>
        </tr>
      </thead>
      <tbody>
        {teams.map((team, index) => {
          const difference = team.elo - average;
          return (
            <tr key={team.id}>
              <td className="number muted">{index + 1}</td>
              <th scope="row">
                <Link to={teamPath(leagueId, team.id)}>{team.name}</Link>
              </th>
              <td className="number">
                <strong>{Math.round(team.elo)}</strong>
              </td>
              <td className="number">{signed(difference)}</td>
              <td className="wide-only deviation">
                <span
                  style={{
                    width: `${(Math.abs(difference) / widest) * 50}%`,
                    [difference >= 0 ? "left" : "right"]: "50%",
                  }}
                />
              </td>
              <td className="wide-only muted">{formatDate(team.lastPlayed)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function signed(value: number): string {
  const rounded = Math.round(Math.abs(value));
  if (rounded === 0) return "0";
  return `${value > 0 ? "+" : "−"}${rounded}`;
}
