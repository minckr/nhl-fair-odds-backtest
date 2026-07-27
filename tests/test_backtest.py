import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_games
from src.features import build_features
from src.model import chronological_split, fit_model, predict_proba
from src.backtest import run_backtest, backtest_summary


def test_backtest_only_bets_when_edge_exceeds_threshold():
    games = load_games()
    feats = build_features(games)
    split = chronological_split(feats)
    model = fit_model(split.train)
    probs = predict_proba(model, split.test)

    bets_df = run_backtest(split.test, probs, edge_threshold=0.03)
    assert (bets_df["edge"] >= 0.03).all()


def test_backtest_pnl_consistent_with_wins_and_losses():
    games = load_games()
    feats = build_features(games)
    split = chronological_split(feats)
    model = fit_model(split.train)
    probs = predict_proba(model, split.test)

    bets_df = run_backtest(split.test, probs, edge_threshold=0.03, flat_stake=1.0)
    losers = bets_df[bets_df["won"] == 0]
    winners = bets_df[bets_df["won"] == 1]
    assert (losers["pnl"] == -1.0).all()
    assert (winners["pnl"] > 0).all()


def test_backtest_summary_roi_matches_pnl_over_stake():
    games = load_games()
    feats = build_features(games)
    split = chronological_split(feats)
    model = fit_model(split.train)
    probs = predict_proba(model, split.test)

    bets_df = run_backtest(split.test, probs, edge_threshold=0.03)
    summary = backtest_summary(bets_df)
    expected_roi = 100 * bets_df["pnl"].sum() / bets_df["stake"].sum()
    assert np.isclose(summary["roi_pct"], expected_roi)


def test_higher_threshold_means_fewer_or_equal_bets():
    games = load_games()
    feats = build_features(games)
    split = chronological_split(feats)
    model = fit_model(split.train)
    probs = predict_proba(model, split.test)

    loose = run_backtest(split.test, probs, edge_threshold=0.01)
    strict = run_backtest(split.test, probs, edge_threshold=0.10)
    assert len(strict) <= len(loose)
