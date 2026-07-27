"""
baselines.py
--------------
Two baselines the model has to beat, plus disagreement-case analysis
between the model and the market:

  * naive home-team baseline -- predicts every game with the training
    set's overall home-win rate (a single constant probability). Answers
    "how much does the model add over just knowing home ice matters?"
  * market-favorite baseline -- uses the closing bookmaker moneyline,
    de-vigged into a probability, as the prediction. This is the bar that
    actually matters: professional oddsmakers price in far more
    information than four engineered features, so beating -- or even just
    matching -- this baseline out-of-sample is meaningful.
"""
import numpy as np
import pandas as pd

from .odds import american_to_implied_prob, remove_vig_two_way


def naive_home_baseline(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> np.ndarray:
    home_rate = train_df["home_win"].mean()
    return np.full(len(eval_df), home_rate)


def market_favorite_baseline(eval_df: pd.DataFrame) -> np.ndarray:
    """De-vigged market-implied probability of the home team winning."""
    home_imp = american_to_implied_prob(eval_df["home_ml"].to_numpy())
    away_imp = american_to_implied_prob(eval_df["away_ml"].to_numpy())
    home_fair, _ = remove_vig_two_way(home_imp, away_imp)
    return home_fair


def disagreement_cases(eval_df: pd.DataFrame, model_prob: np.ndarray, market_prob: np.ndarray) -> pd.DataFrame:
    """Games where the model's favorite differs from the market's
    favorite, with each side's win/loss recorded, so we can see whether
    the model's disagreements are informed or just noise."""
    model_favors_home = model_prob >= 0.5
    market_favors_home = market_prob >= 0.5
    disagree_mask = model_favors_home != market_favors_home

    out = eval_df.loc[disagree_mask, ["game_id", "date", "home_team", "away_team", "home_win"]].copy()
    out["model_prob_home"] = model_prob[disagree_mask]
    out["market_prob_home"] = market_prob[disagree_mask]
    out["model_favorite"] = np.where(model_favors_home[disagree_mask], out["home_team"], out["away_team"])
    out["market_favorite"] = np.where(market_favors_home[disagree_mask], out["home_team"], out["away_team"])
    out["model_favorite_won"] = (
        (out["model_favorite"] == out["home_team"]).astype(int) == out["home_win"]
    ).astype(int)
    out["market_favorite_won"] = (
        (out["market_favorite"] == out["home_team"]).astype(int) == out["home_win"]
    ).astype(int)
    return out.reset_index(drop=True)


def disagreement_summary(disagree_df: pd.DataFrame) -> dict:
    if len(disagree_df) == 0:
        return {"n_disagreements": 0}
    return {
        "n_disagreements": len(disagree_df),
        "model_favorite_win_rate": float(disagree_df["model_favorite_won"].mean()),
        "market_favorite_win_rate": float(disagree_df["market_favorite_won"].mean()),
    }
