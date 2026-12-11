export type Section = "games" | "ratings" | "season" | "performance";

export function leaguePath(leagueId: string, section: Section = "games"): string {
  const base = `/${encodeURIComponent(leagueId)}`;
  return section === "games" ? base : `${base}/${section}`;
}

export function teamPath(leagueId: string, teamId: string): string {
  return `${leaguePath(leagueId)}/teams/${encodeURIComponent(teamId)}`;
}

/** The section a path belongs to. Team pages hang off the ratings. */
export function sectionOf(pathname: string): Section {
  const part = pathname.split("/")[2];
  if (part === "performance" || part === "season") return part;
  return part === "ratings" || part === "teams" ? "ratings" : "games";
}
