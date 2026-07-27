import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import build_features, FEATURE_COLUMNS


def _toy_games():
    """Four games for two teams (A vs B) across a season, hand-constructed
    so we know exactly what each rolling feature should be, and where the
    win/loss pattern is unambiguous."""
    rows = [
        # game 1: A's first game of the season -> neutral prior (0.5)
        dict(game_id="g1", date="2023-10-01", season="2023-24",
             home_team="A", away_team="B", home_goals=3, away_goals=1,
             home_win=1, home_rest_days=4, away_rest_days=4, home_ml=-120, away_ml=110),
        # game 2: A won last time (as home) -> A's prior win pct going into
        # this (away) game should reflect that 1-0 record
        dict(game_id="g2", date="2023-10-03", season="2023-24",
             home_team="C", away_team="A", home_goals=2, away_goals=4,
             home_win=0, home_rest_days=4, away_rest_days=2, home_ml=-105, away_ml=-115),
        # game 3: A is now 2-0 heading in
        dict(game_id="g3", date="2023-10-06", season="2023-24",
             home_team="A", away_team="D", home_goals=1, away_goals=2,
             home_win=0, home_rest_days=3, away_rest_days=4, home_ml=-130, away_ml=120),
        # game 4: A is now 2-1 heading in
        dict(game_id="g4", date="2023-10-08", season="2023-24",
             home_team="A", away_team="E", home_goals=5, away_goals=0,
             home_win=1, home_rest_days=2, away_rest_days=4, home_ml=-150, away_ml=130),
    ]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_first_game_of_season_gets_neutral_prior():
    games = _toy_games()
    feats = build_features(games)
    g1 = feats[feats["game_id"] == "g1"].iloc[0]
    assert g1["diff_season_win_pct"] == 0.0  # both teams 0-0 coming in


def test_no_lookahead_season_win_pct_matches_prior_record_only():
    games = _toy_games()
    feats = build_features(games)

    # going into game 3, A is 2-0 (won g1 as home, won g2 as away) -> 1.0
    g3 = feats[feats["game_id"] == "g3"].iloc[0]
    assert np.isclose(g3["diff_season_win_pct"], 1.0 - 0.5)  # A=1.0 vs D's neutral prior 0.5

    # going into game 4, A is 2-1 (lost g3) -> win pct 2/3
    g4 = feats[feats["game_id"] == "g4"].iloc[0]
    assert np.isclose(g4["diff_season_win_pct"], (2 / 3) - 0.5)


def test_feature_never_uses_same_game_outcome():
    """Regression guard: shuffle the outcome of the LAST game in the toy
    set and confirm none of the earlier games' features change (a feature
    computed with lookahead would leak future results backward)."""
    games = _toy_games()
    feats_before = build_features(games)

    games_altered = games.copy()
    games_altered.loc[games_altered["game_id"] == "g4", "home_win"] = 0
    games_altered.loc[games_altered["game_id"] == "g4", "home_goals"] = 0
    games_altered.loc[games_altered["game_id"] == "g4", "away_goals"] = 3
    feats_after = build_features(games_altered)

    for gid in ["g1", "g2", "g3"]:
        row_before = feats_before[feats_before["game_id"] == gid][FEATURE_COLUMNS].iloc[0]
        row_after = feats_after[feats_after["game_id"] == gid][FEATURE_COLUMNS].iloc[0]
        pd.testing.assert_series_equal(row_before, row_after, check_names=False)


def test_back_to_back_flag():
    rows = [
        dict(game_id="x1", date="2023-10-01", season="2023-24",
             home_team="A", away_team="B", home_goals=3, away_goals=1,
             home_win=1, home_rest_days=0, away_rest_days=4, home_ml=-120, away_ml=110),
        dict(game_id="x2", date="2023-10-02", season="2023-24",
             home_team="C", away_team="D", home_goals=2, away_goals=1,
             home_win=1, home_rest_days=3, away_rest_days=2, home_ml=-130, away_ml=120),
    ]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    feats = build_features(df)

    x1 = feats[feats["game_id"] == "x1"].iloc[0]
    assert x1["home_back_to_back"] == 1  # 0 rest days
    x2 = feats[feats["game_id"] == "x2"].iloc[0]
    assert x2["home_back_to_back"] == 0  # 3 rest days
    assert x2["away_back_to_back"] == 0  # 2 rest days, not <=1
