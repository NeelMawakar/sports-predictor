import { Link, Navigate, useParams } from "react-router";
import { api } from "../api/client";
import type { Game, TeamResponse } from "../api/types";
import { EloChart } from "../components/EloChart";
import { Empty, ErrorNotice, Loading } from "../components/Status";
import { Verdict } from "../components/Verdict";
import { formatDate } from "../lib/dates";
import { leaguePath, teamPath } from "../lib/paths";
import { resultOf } from "../lib/predictions";
import { useRequest } from "../lib/useRequest";
import { useLeague } from "./Layout";

export function TeamPage() {
  const league = useLeague();
  const teamId = useParams().teamId!;
  const { state, retry } = useRequest(teamId, (signal) => api.team(teamId, signal));

  if (state.status === "ready" && state.data.team.leagueId !== league.id) {
    return <Navigate to={teamPath(state.data.team.leagueId, teamId)} replace />;
  }
  return (
    <>
      <p className="small">
        <Link to={leaguePath(league.id, "ratings")}>All {league.name} ratings</Link>
      </p>
      {state.status === "ready" ? (
        // Keyed so that the chart's selected point never carries over to another team.
        <TeamDetails key={teamId} {...state.data} hasDraws={league.hasDraws} />
      ) : (
        <>
          <title>Team – Sports Predictor</title>
          <h1 className="visually-hidden">Team</h1>
          {state.status === "loading" ? (
            <Loading label="Loading team…" />
          ) : (
            <ErrorNotice what="this team" error={state.error} onRetry={retry} />
          )}
        </>
      )}
    </>
  );
}

function TeamDetails({ team, history, games, hasDraws }: TeamResponse & { hasDraws: boolean }) {
  return (
    <>
      <title>{`${team.name} – Sports Predictor`}</title>
      <h1>
        {team.name} <span className="muted">{team.elo === null ? "Not rated yet" : `Elo ${Math.round(team.elo)}`}</span>
      </h1>
      <section aria-labelledby="history">
        <h2 id="history">Elo history</h2>
        {history.length > 0 ? (
          <EloChart history={history} teamName={team.name} />
        ) : (
          <Empty title={team.elo === null ? "Not rated yet" : "No rated games in the last two years"} />
        )}
      </section>
      <section aria-labelledby="results">
        <h2 id="results">Recent results</h2>
        {games.length > 0 ? (
          <table className="results">
            <thead>
              <tr>
                <th scope="col">Game</th>
                <th scope="col">Result</th>
                <th scope="col">Prediction</th>
              </tr>
            </thead>
            <tbody>
              {games.map((game) => (
                <ResultRow key={game.id} game={game} teamId={team.id} hasDraws={hasDraws} />
              ))}
            </tbody>
          </table>
        ) : (
          <Empty title="No finished games yet" />
        )}
      </section>
    </>
  );
}

function ResultRow({ game, teamId, hasDraws }: { game: Game; teamId: string; hasDraws: boolean }) {
  const own = game.home.id === teamId ? "home" : "away";
  const other = own === "home" ? "away" : "home";
  const result = resultOf(game);
  const outcome = result === "draw" ? (hasDraws ? "Draw" : "Tie") : result === own ? "Won" : "Lost";
  return (
    <tr>
      <th scope="row">
        <span className="game-date">{formatDate(game.date)}</span>
        {own === "home" || game.neutralSite ? "vs." : "at"}{" "}
        <Link to={teamPath(game.leagueId, game[other].id)}>{game[other].name}</Link>
      </th>
      <td className="nowrap">
        {outcome}{" "}
        <strong>
          {game[`${own}Score`]}–{game[`${other}Score`]}
        </strong>
      </td>
      <td className="small">
        <Verdict game={game} hasDraws={hasDraws} />
      </td>
    </tr>
  );
}
