CREATE TABLE leagues (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    sport TEXT NOT NULL,
    has_draws INTEGER NOT NULL
);
CREATE TABLE teams (
    id TEXT PRIMARY KEY,              -- "<league>-<slug>", for example "nba-bos"
    league_id TEXT NOT NULL REFERENCES leagues(id),
    name TEXT NOT NULL,
    abbreviation TEXT NOT NULL
);
CREATE TABLE games (
    id TEXT PRIMARY KEY,              -- "<league>-<source id>"
    league_id TEXT NOT NULL REFERENCES leagues(id),
    season INTEGER NOT NULL,          -- the year the season ends in
    season_type TEXT NOT NULL CHECK (season_type IN ('regular', 'postseason')),
    date TEXT NOT NULL,               -- local game date, YYYY-MM-DD
    home_team_id TEXT NOT NULL REFERENCES teams(id),
    away_team_id TEXT NOT NULL REFERENCES teams(id),
    home_score INTEGER,
    away_score INTEGER,
    neutral_site INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('final', 'scheduled')),
    CHECK ((status = 'final') = (home_score IS NOT NULL AND away_score IS NOT NULL))
);
CREATE INDEX games_by_league_date ON games (league_id, status, date);
CREATE INDEX games_by_home ON games (home_team_id, date);
CREATE INDEX games_by_away ON games (away_team_id, date);
CREATE TABLE predictions (            -- held-out test games and upcoming games only
    game_id TEXT PRIMARY KEY REFERENCES games(id),
    split TEXT NOT NULL CHECK (split IN ('test', 'upcoming')),
    p_home REAL NOT NULL,
    p_draw REAL NOT NULL,             -- 0 in leagues without draws
    p_away REAL NOT NULL
);
CREATE TABLE ratings (                -- Elo after each final game
    team_id TEXT NOT NULL REFERENCES teams(id),
    game_id TEXT NOT NULL REFERENCES games(id),
    date TEXT NOT NULL,
    elo REAL NOT NULL,
    PRIMARY KEY (team_id, game_id)
);
CREATE INDEX ratings_by_team_date ON ratings (team_id, date);
CREATE TABLE metrics (                -- measured on the test split only
    league_id TEXT NOT NULL REFERENCES leagues(id),
    model TEXT NOT NULL CHECK (model IN ('neural', 'elo', 'home')),
    games INTEGER NOT NULL,
    accuracy REAL NOT NULL,
    log_loss REAL NOT NULL,
    brier REAL NOT NULL,
    accuracy_low REAL NOT NULL,           -- 95% bootstrap intervals over the test games
    accuracy_high REAL NOT NULL,
    log_loss_low REAL NOT NULL,
    log_loss_high REAL NOT NULL,
    brier_low REAL NOT NULL,
    brier_high REAL NOT NULL,
    PRIMARY KEY (league_id, model)
);
CREATE TABLE metric_gaps (            -- neural minus Elo on the same resampled games
    league_id TEXT NOT NULL REFERENCES leagues(id),
    measure TEXT NOT NULL CHECK (measure IN ('accuracy', 'log_loss', 'brier')),
    difference REAL NOT NULL,
    low REAL NOT NULL,
    high REAL NOT NULL,
    PRIMARY KEY (league_id, measure)
);
CREATE TABLE calibration (            -- neural model's home-win probability, test split
    league_id TEXT NOT NULL REFERENCES leagues(id),
    bucket_low REAL NOT NULL,
    bucket_high REAL NOT NULL,
    mean_predicted REAL NOT NULL,
    observed REAL NOT NULL,
    games INTEGER NOT NULL,
    PRIMARY KEY (league_id, bucket_low)
);
CREATE TABLE explanations (           -- largest input effects on each prediction, see explain.py
    game_id TEXT NOT NULL REFERENCES games(id),
    rank INTEGER NOT NULL,            -- 1 is the largest effect
    feature TEXT NOT NULL,            -- a column of features.COLUMNS, or elo_diff and the like
    effect REAL NOT NULL,             -- change in home-win probability; positive favours home
    PRIMARY KEY (game_id, rank)
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);  -- built_at, test_from_<league>
