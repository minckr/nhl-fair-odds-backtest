import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_games
from src.features import build_features
from src.model import chronological_split, fit_model, predict_proba


def test_chronological_split_no_time_overlap():
    games = load_games(seasons=["2021-22", "2022-23", "2023-24"])
    feats = build_features(games)
    split = chronological_split(feats, test_frac=0.2)
    assert split.train["date"].max() <= split.test["date"].min()


def test_chronological_split_sizes_roughly_match_fraction():
    games = load_games()
    feats = build_features(games)
    split = chronological_split(feats, test_frac=0.25)
    frac = len(split.test) / (len(split.train) + len(split.test))
    assert abs(frac - 0.25) < 0.02


def test_model_predictions_are_valid_probabilities():
    games = load_games()
    feats = build_features(games)
    split = chronological_split(feats)
    model = fit_model(split.train)
    probs = predict_proba(model, split.test)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert len(probs) == len(split.test)


def test_model_beats_random_guessing_on_log_loss():
    from src.evaluation import score_predictions
    games = load_games()
    feats = build_features(games)
    split = chronological_split(feats)
    model = fit_model(split.train)
    probs = predict_proba(model, split.test)
    metrics = score_predictions(split.test["home_win"], probs)
    # log loss of always predicting 0.5 is ln(2) ~= 0.693
    assert metrics["log_loss"] < np.log(2)
