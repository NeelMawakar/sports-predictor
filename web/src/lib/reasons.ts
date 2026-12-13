import type { Game, Reason } from "../api/types";

/** What each model input is called to a reader. Inputs the app does not know are skipped. */
const LABELS: Record<string, string> = {
  elo_diff: "Elo rating gap",
  win_rate_5_diff: "Win rate, last 5 games",
  margin_5_diff: "Scoring margin, last 5 games",
  win_rate_10_diff: "Win rate, last 10 games",
  margin_10_diff: "Scoring margin, last 10 games",
  season_win_rate_diff: "Win rate this season",
  season_margin_diff: "Scoring margin this season",
  home_rest_days: "Home side's rest",
  away_rest_days: "Away side's rest",
  home_back_to_back: "Home side playing on back-to-back days",
  away_back_to_back: "Away side playing on back-to-back days",
  home_games_played: "Home side's games played",
  away_games_played: "Away side's games played",
  head_to_head: "Recent meetings",
  draw_rate_10: "How often both sides drew lately",
  home_absent_share: "Home side's regular players missing from its last game",
  away_absent_share: "Away side's regular players missing from its last game",
  neutral_site: "Neutral venue",
  postseason: "Postseason game",
};

export type ShownReason = { feature: string; label: string; side: "home" | "away"; points: number };

/** Reasons to show, with the favoured side and the shift in whole-game percentage points. */
export function shownReasons(game: Game): ShownReason[] {
  return game.reasons.flatMap(({ feature, effect }: Reason) => {
    const label = LABELS[feature];
    // Under half a point rounds to 0, which would read as "no effect".
    if (label === undefined || !Number.isFinite(effect) || Math.abs(effect) < 0.005) return [];
    return [{ feature, label, side: effect > 0 ? "home" : "away", points: Math.round(Math.abs(effect) * 100) }];
  });
}
