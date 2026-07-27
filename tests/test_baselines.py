import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_games
from src.features import build_features
from src.model import chronological_split, fit_model, predict_proba
from src.baselines import naive_home_baseline, market_favorite_baseline, disagreement_cases, disagreement_summary


def _get_split():
    games = load_games()
    feats = build_features(games)
    return chronological_split(feats)


def test_naive_baseline_is_constant():
    split = _get_split()
    preds = naive_home_baseline(split.train, split.test)
    assert len(set(np.round(preds, 8))) == 1
    assert 0.4 < preds[0] < 0.65  # sane home-ice win rate


def test_market_baseline_is_devigged_probability_pair():
    split = _get_split()
    home_probs = market_favorite_baseline(split.test)
    assert np.all(home_probs > 0) and np.all(home_probs < 1)


def test_disagreement_cases_only_include_actual_disagreements():
    split = _get_split()
    model = fit_model(split.train)
    model_prob = predict_proba(model, split.test)
    market_prob = market_favorite_baseline(split.test)

    disagree_df = disagreement_cases(split.test, model_prob, market_prob)
    assert (disagree_df["model_favorite"] != disagree_df["market_favorite"]).all()


def test_disagreement_summary_win_rates_in_bounds():
    split = _get_split()
    model = fit_model(split.train)
    model_prob = predict_proba(model, split.test)
    market_prob = market_favorite_baseline(split.test)
    disagree_df = disagreement_cases(split.test, model_prob, market_prob)
    summary = disagreement_summary(disagree_df)
    assert 0 <= summary["model_favorite_win_rate"] <= 1
    assert 0 <= summary["market_favorite_win_rate"] <= 1
