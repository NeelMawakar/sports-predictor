import { useEffect, useId, useRef, type ReactNode } from "react";
import type { Game, GamesView, League } from "../api/types";
import { formatDate } from "../lib/dates";
import { useGamePages } from "../lib/useGamePages";
import { GameRow } from "./GameRow";
import { ErrorNotice, Loading } from "./Status";

type Props = { league: League; view: GamesView; title: string; empty: ReactNode };

/** One paginated list of games. Key it by league and view (see useGamePages). */
export function GameList({ league, view, title, empty }: Props) {
  const { games, total, status, error, finished, loadNext } = useGamePages(league.id, view);
  const headingId = useId();
  const count = useRef<HTMLParagraphElement>(null);
  const usedLoadMore = useRef(false);

  // The button disappears after the last page, so hand its focus to the count beside it.
  useEffect(() => {
    if (finished && usedLoadMore.current) count.current?.focus({ preventScroll: true });
  }, [finished]);

  return (
    <section id={view} className="game-list" aria-labelledby={headingId}>
      <h2 id={headingId}>{title}</h2>
      {groupByDate(games).map(([date, sameDay]) => (
        <div key={date} className="game-day">
          <h3>
            <time dateTime={date}>{formatDate(date, "full")}</time>
          </h3>
          <ul>
            {sameDay.map((game) => (
              <GameRow key={game.id} game={game} hasDraws={league.hasDraws} />
            ))}
          </ul>
        </div>
      ))}
      {games.length === 0 && status === "loading" && <Loading label="Loading games…" />}
      {games.length === 0 && status === "idle" && empty}
      {status === "error" && (
        <ErrorNotice what={games.length > 0 ? "more games" : "these games"} error={error} onRetry={loadNext} />
      )}
      {games.length > 0 && (
        <div className="more">
          {!finished && status !== "error" && (
            <button
              type="button"
              className="button"
              // Not `disabled`, which would drop keyboard focus while loading.
              aria-disabled={status === "loading"}
              onClick={() => {
                if (status === "loading") return;
                usedLoadMore.current = true;
                loadNext();
              }}
            >
              {status === "loading" ? "Loading…" : "Load more"}
              <span className="visually-hidden"> {title.toLowerCase()}</span>
            </button>
          )}
          <p ref={count} tabIndex={-1} role="status" className="muted small">
            {finished ? `All ${games.length}` : `${games.length} of ${total.toLocaleString("en-US")}`} shown
          </p>
        </div>
      )}
    </section>
  );
}

function groupByDate(games: Game[]): [string, Game[]][] {
  const days = new Map<string, Game[]>();
  for (const game of games) {
    const day = days.get(game.date);
    if (day) day.push(game);
    else days.set(game.date, [game]);
  }
  return [...days];
}
