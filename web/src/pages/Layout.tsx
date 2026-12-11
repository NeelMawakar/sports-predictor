import { useEffect, useRef, type ReactNode } from "react";
import {
  Link,
  Navigate,
  Outlet,
  ScrollRestoration,
  useLocation,
  useOutletContext,
  useParams,
} from "react-router";
import { api } from "../api/client";
import type { League } from "../api/types";
import { ErrorNotice, Loading } from "../components/Status";
import { leaguePath, sectionOf, type Section } from "../lib/paths";
import { useRequest } from "../lib/useRequest";

const SECTIONS: { id: Section; label: string }[] = [
  { id: "games", label: "Games" },
  { id: "ratings", label: "Ratings" },
  { id: "season", label: "Season" },
  { id: "performance", label: "Performance" },
];

/** The league of the current page, for components below Layout. */
export function useLeague(): League {
  return useOutletContext<League>();
}

export function Layout() {
  const { leagueId } = useParams();
  const { pathname } = useLocation();
  const { state, retry } = useRequest("leagues", api.leagues);
  const leagues = state.status === "ready" ? state.data.leagues : [];
  const league = leagues.find((candidate) => candidate.id === leagueId);
  const section = sectionOf(pathname);

  // Following a link inside the page removes that link; without this, focus would be lost.
  const main = useRef<HTMLElement>(null);
  const previousPath = useRef(pathname);
  useEffect(() => {
    if (previousPath.current === pathname) return;
    previousPath.current = pathname;
    if (document.activeElement === document.body) main.current?.focus({ preventScroll: true });
  }, [pathname]);

  let content: ReactNode;
  if (state.status === "loading") {
    content = <Loading label="Loading leagues…" />;
  } else if (state.status === "error") {
    content = (
      <>
        <h1 className="visually-hidden">Sports Predictor</h1>
        <ErrorNotice what="the leagues" error={state.error} onRetry={retry} />
      </>
    );
  } else if (league) {
    content = <Outlet context={league} />;
  } else if (!leagues[0]) {
    content = (
      <>
        <h1>No leagues yet</h1>
        <p className="intro">Leagues appear here once predictions have been built for them.</p>
      </>
    );
  } else if (leagueId === undefined) {
    content = <Navigate to={leaguePath(leagues[0].id)} replace />;
  } else {
    content = (
      <>
        <h1>League not found</h1>
        <p className="intro">There is no league at this address. Choose one from the top of the page.</p>
      </>
    );
  }

  return (
    <>
      {!league && <title>Sports Predictor</title>}
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="masthead">
        <div className="wrap masthead-row">
          <Link to={league ? leaguePath(league.id) : "/"} className="brand">
            Sports Predictor
          </Link>
          {leagues.length > 0 && (
            <nav aria-label="Leagues" className="leagues">
              {leagues.map(({ id, name }) => (
                <Link key={id} to={leaguePath(id, section)} aria-current={id === leagueId ? "true" : undefined}>
                  {name}
                </Link>
              ))}
            </nav>
          )}
        </div>
      </header>
      {league && (
        <nav aria-label={`${league.name} pages`} className="sections">
          <div className="wrap">
            {SECTIONS.map(({ id, label }) => (
              <Link key={id} to={leaguePath(league.id, id)} aria-current={id === section ? "true" : undefined}>
                {label}
              </Link>
            ))}
          </div>
        </nav>
      )}
      <main id="main" ref={main} tabIndex={-1} className="wrap">
        {content}
      </main>
      {league && (
        <footer className="wrap footer muted small">
          Win chances are estimates from a neural network trained on past results.{" "}
          <Link to={leaguePath(league.id, "performance")}>See how its {league.name} predictions have done</Link>
        </footer>
      )}
      <ScrollRestoration />
    </>
  );
}
