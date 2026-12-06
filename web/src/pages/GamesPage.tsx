import { GameList } from "../components/GameList";
import { Empty } from "../components/Status";
import { useLeague } from "./Layout";

export function GamesPage() {
  const league = useLeague();
  return (
    <>
      <title>{`${league.name} games – Sports Predictor`}</title>
      <div className="page-head">
        <h1>
          {league.name} <span className="muted">{league.sport}</span>
        </h1>
        <ul className="legend" aria-label="Bar colors">
          <li>
            <span className="key fill-home" /> Home win
          </li>
          {league.hasDraws && (
            <li>
              <span className="key fill-draw" /> Draw
            </li>
          )}
          <li>
            <span className="key fill-away" /> Away win
          </li>
        </ul>
        <a className="jump small" href="#recent">
          Jump to recent results
        </a>
      </div>
      <div className="columns">
        <GameList
          key={`${league.id} upcoming`}
          league={league}
          view="upcoming"
          title="Upcoming games"
          empty={
            <Empty title={`No upcoming ${league.name} games`}>
              <p>The league may be between seasons, or its next schedule isn’t in the data yet.</p>
            </Empty>
          }
        />
        <GameList
          key={`${league.id} recent`}
          league={league}
          view="recent"
          title="Recent results"
          empty={
            <Empty title="No results to show yet">
              <p>Finished games appear here next to what was predicted for them.</p>
            </Empty>
          }
        />
      </div>
    </>
  );
}
