import type { RouteObject } from "react-router";
import { GamesPage } from "./pages/GamesPage";
import { Layout } from "./pages/Layout";
import { PerformancePage } from "./pages/PerformancePage";
import { RatingsPage } from "./pages/RatingsPage";
import { SeasonPage } from "./pages/SeasonPage";
import { TeamPage } from "./pages/TeamPage";

function NotFound() {
  return (
    <>
      <title>Page not found – Sports Predictor</title>
      <h1>Page not found</h1>
      <p className="intro">Choose a league or section above.</p>
    </>
  );
}

function Crashed() {
  return (
    <main className="wrap">
      <title>Sports Predictor</title>
      <h1>Something went wrong</h1>
      <p className="intro">
        This page could not be shown. <a href="/">Start over</a>
      </p>
    </main>
  );
}

export const routes: RouteObject[] = [
  {
    path: "/:leagueId?",
    element: <Layout />,
    errorElement: <Crashed />,
    children: [
      { index: true, element: <GamesPage /> },
      { path: "ratings", element: <RatingsPage /> },
      { path: "teams/:teamId", element: <TeamPage /> },
      { path: "season", element: <SeasonPage /> },
      { path: "performance", element: <PerformancePage /> },
      { path: "*", element: <NotFound /> },
    ],
  },
];
