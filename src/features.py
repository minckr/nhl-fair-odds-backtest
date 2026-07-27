"""
features.py
-------------
Builds the pregame feature set for the win-probability model:

  * Rolling team-form  -- win rate and goal differential over each team's
    trailing 5 and 10 games (both home and away games count).
  * Season-to-date form -- win rate and goal differential since the start
    of the current season, computed the same way.
  * Opponent strength -- the opponent's own season-to-date win rate and
    goal differential, so the model sees relative strength, not just one
    side's form.
  * Rest context -- days since each team's last game, capped at 6, plus a
    back-to-back flag.

Every feature for a given game is computed strictly from games that
occurred *before* that game's date, per team, per season (form resets each
season). This file is the one place lookahead bugs would show up, so
`tests/test_features.py` specifically checks that no feature for a game
peeks at that game's own result or any later game.
"""
import pandas as pd
import numpy as np

ROLL_WINDOWS = (5, 10)


def _team_game_log(df: pd.DataFrame) -> pd.DataFrame:
    """Reshape the wide (home_team, away_team) schedule into one row per
    team per game (long format), so rolling stats can be computed per team
    with a single groupby, then reshaped back."""
    home = df[["game_id", "date", "season", "home_team", "away_team",
               "home_goals", "away_goals", "home_win", "home_rest_days"]].copy()
    home = home.rename(columns={
        "home_team": "team", "away_team": "opponent",
        "home_goals": "goals_for", "away_goals": "goals_against",
        "home_win": "win", "home_rest_days": "rest_days",
    })
    home["is_home"] = 1

    away = df[["game_id", "date", "season", "away_team", "home_team",
               "away_goals", "home_goals", "home_win", "away_rest_days"]].copy()
    away = away.rename(columns={
        "away_team": "team", "home_team": "opponent",
        "away_goals": "goals_for", "home_goals": "goals_against",
        "home_win": "home_win_flag", "away_rest_days": "rest_days",
    })
    away["win"] = 1 - away["home_win_flag"]
    away = away.drop(columns=["home_win_flag"])
    away["is_home"] = 0

    long_df = pd.concat([home, away], ignore_index=True)
    long_df["goal_diff"] = long_df["goals_for"] - long_df["goals_against"]
    long_df = long_df.sort_values(["team", "date"]).reset_index(drop=True)
    return long_df


def _add_rolling_and_season_stats(long_df: pd.DataFrame) -> pd.DataFrame:
    out = long_df.copy()

    for w in ROLL_WINDOWS:
        out[f"roll{w}_win_pct"] = np.nan
        out[f"roll{w}_goal_diff"] = np.nan

    out["season_win_pct"] = np.nan
    out["season_goal_diff"] = np.nan
    out["games_played_season"] = 0

    for (team, season), grp in out.groupby(["team", "season"]):
        idx = grp.index
        win = grp["win"].to_numpy(dtype=float)
        gd = grp["goal_diff"].to_numpy(dtype=float)

        # shift by 1 so game i only sees games < i (strictly prior)
        prior_win = np.concatenate(([np.nan], win[:-1]))
        prior_gd = np.concatenate(([np.nan], gd[:-1]))
        cum_games = np.arange(len(grp))  # games played BEFORE this one

        for w in ROLL_WINDOWS:
            roll_win = pd.Series(prior_win).rolling(w, min_periods=1).mean().to_numpy()
            roll_gd = pd.Series(prior_gd).rolling(w, min_periods=1).mean().to_numpy()
            out.loc[idx, f"roll{w}_win_pct"] = roll_win
            out.loc[idx, f"roll{w}_goal_diff"] = roll_gd

        season_win = pd.Series(prior_win).expanding(min_periods=1).mean().to_numpy()
        season_gd = pd.Series(prior_gd).expanding(min_periods=1).mean().to_numpy()
        out.loc[idx, "season_win_pct"] = season_win
        out.loc[idx, "season_goal_diff"] = season_gd
        out.loc[idx, "games_played_season"] = cum_games

    # first game of a season for a team: no history yet -> fill with
    # league-neutral priors (0.5 win pct, 0 goal diff) rather than NaN
    fill_cols = [c for c in out.columns if "win_pct" in c or "goal_diff" in c]
    for c in fill_cols:
        if "win_pct" in c:
            out[c] = out[c].fillna(0.5)
        else:
            out[c] = out[c].fillna(0.0)

    return out


def build_features(games: pd.DataFrame) -> pd.DataFrame:
    """Given the game-level dataframe from `data_loader.load_games`, return
    one row per game with model-ready pregame features plus the target
    (`home_win`) and the columns needed for baselines/backtest
    (`home_ml`, `away_ml`)."""
    long_df = _team_game_log(games)
    long_df = _add_rolling_and_season_stats(long_df)

    keep = ["game_id", "team", "is_home"] + [c for c in long_df.columns if c.startswith("roll")] + \
        ["season_win_pct", "season_goal_diff", "games_played_season", "rest_days"]
    per_team = long_df[keep]

    # each game_id appears twice in per_team (once from the home team's
    # perspective, once from the away team's) -- split before merging or
    # the merge below fans out 1 game -> 4 rows
    home_rows = per_team[per_team["is_home"] == 1].drop(columns=["is_home"])
    away_rows = per_team[per_team["is_home"] == 0].drop(columns=["is_home"])

    home_feats = home_rows.add_suffix("_home").rename(columns={
        "game_id_home": "game_id", "team_home": "home_team_check",
    })
    away_feats = away_rows.add_suffix("_away").rename(columns={
        "game_id_away": "game_id", "team_away": "away_team_check",
    })

    merged = games.merge(home_feats, on="game_id", how="left") \
                  .merge(away_feats, on="game_id", how="left")

    # opponent strength = the OTHER team's season-to-date form, already
    # present as season_win_pct_away / season_win_pct_home from the merges
    # above -- expose with clearer names for readability
    merged["opp_season_win_pct_for_home"] = merged["season_win_pct_away"]
    merged["opp_season_win_pct_for_away"] = merged["season_win_pct_home"]

    merged["is_back_to_back_home"] = (merged["rest_days_home"] <= 1).astype(int)
    merged["is_back_to_back_away"] = (merged["rest_days_away"] <= 1).astype(int)

    # final differential feature set the model actually trains on:
    # home-minus-away framing keeps the feature space compact and makes the
    # home-ice coefficient directly interpretable.
    feat_df = pd.DataFrame({
        "game_id": merged["game_id"],
        "date": merged["date"],
        "season": merged["season"],
        "home_team": merged["home_team"],
        "away_team": merged["away_team"],
        "home_win": merged["home_win"],
        "home_ml": merged["home_ml"],
        "away_ml": merged["away_ml"],

        "diff_roll5_win_pct": merged["roll5_win_pct_home"] - merged["roll5_win_pct_away"],
        "diff_roll10_win_pct": merged["roll10_win_pct_home"] - merged["roll10_win_pct_away"],
        "diff_roll5_goal_diff": merged["roll5_goal_diff_home"] - merged["roll5_goal_diff_away"],
        "diff_roll10_goal_diff": merged["roll10_goal_diff_home"] - merged["roll10_goal_diff_away"],
        "diff_season_win_pct": merged["season_win_pct_home"] - merged["season_win_pct_away"],
        "diff_season_goal_diff": merged["season_goal_diff_home"] - merged["season_goal_diff_away"],
        "opp_strength_diff": merged["opp_season_win_pct_for_home"] - merged["opp_season_win_pct_for_away"],
        "rest_diff": merged["rest_days_home"] - merged["rest_days_away"],
        "home_back_to_back": merged["is_back_to_back_home"],
        "away_back_to_back": merged["is_back_to_back_away"],
        "games_played_diff": merged["games_played_season_home"] - merged["games_played_season_away"],
    })

    return feat_df


FEATURE_COLUMNS = [
    "diff_roll5_win_pct", "diff_roll10_win_pct",
    "diff_roll5_goal_diff", "diff_roll10_goal_diff",
    "diff_season_win_pct", "diff_season_goal_diff",
    "opp_strength_diff", "rest_diff",
    "home_back_to_back", "away_back_to_back",
    "games_played_diff",
]
