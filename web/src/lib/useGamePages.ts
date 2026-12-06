import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { Game, GamesView } from "../api/types";

export const PAGE_SIZE = 10;

type Pages = {
  games: Game[];
  total: number;
  /** Rows received so far. Differs from games.length if the data shifted between pages. */
  offset: number;
  finished: boolean;
};

const NO_PAGES: Pages = { games: [], total: 0, offset: 0, finished: false };

/**
 * Loads one league's games page by page. The component using it must be keyed by league and
 * view, so that a change unmounts it and aborts whatever is still loading.
 */
export function useGamePages(leagueId: string, view: GamesView) {
  const [pages, setPages] = useState<Pages>(NO_PAGES);
  const [status, setStatus] = useState<"loading" | "error" | "idle">("loading");
  const [error, setError] = useState<unknown>(null);
  const controller = useRef<AbortController | null>(null);

  const loadAfter = useCallback(
    async (previous: Pages) => {
      controller.current?.abort();
      const { signal } = (controller.current = new AbortController());
      setStatus("loading");
      try {
        const page = await api.games(leagueId, view, PAGE_SIZE, previous.offset, signal);
        if (signal.aborted) return;
        const known = new Set(previous.games.map((game) => game.id));
        const offset = previous.offset + page.games.length;
        setPages({
          games: [...previous.games, ...page.games.filter((game) => !known.has(game.id))],
          total: page.total,
          offset,
          finished: page.games.length === 0 || offset >= page.total,
        });
        setStatus("idle");
      } catch (reason) {
        if (signal.aborted) return;
        setError(reason);
        setStatus("error");
      }
    },
    [leagueId, view],
  );

  useEffect(() => {
    void loadAfter(NO_PAGES);
    return () => controller.current?.abort();
  }, [loadAfter]);

  return { ...pages, status, error, loadNext: () => void loadAfter(pages) };
}
