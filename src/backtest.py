"""
backtest.py
-------------
Converts the model's win probabilities into fair odds and backtests a
simple value-betting rule against the closing bookmaker moneylines on the
out-of-sample games: bet on a side whenever the model's probability
exceeds the market's de-vigged implied probability by more than
`edge_threshold`, staking a flat unit per bet.

This is a research backtest, not a real trading system -- no bankroll
management beyond flat staking, no line shopping across books, and the
"market" here is the single closing line in the dataset. Treat the ROI
figure as a sanity check on whether the model's disagreements with the
market are informative, not as a real strategy.
"""
import numpy as np
import pandas as pd

from .odds import american_to_decimal, american_to_implied_prob, remove_vig_two_way


def run_backtest(eval_df: pd.DataFrame, model_prob_home: np.ndarray, edge_threshold: float = 0.03,
                  flat_stake: float = 1.0) -> pd.DataFrame:
    df = eval_df.reset_index(drop=True).copy()
    df["model_prob_home"] = model_prob_home
    df["model_prob_away"] = 1 - model_prob_home

    home_imp = american_to_implied_prob(df["home_ml"].to_numpy())
    away_imp = american_to_implied_prob(df["away_ml"].to_numpy())
    fair_home, fair_away = remove_vig_two_way(home_imp, away_imp)
    df["market_prob_home"] = fair_home
    df["market_prob_away"] = fair_away

    df["edge_home"] = df["model_prob_home"] - df["market_prob_home"]
    df["edge_away"] = df["model_prob_away"] - df["market_prob_away"]

    dec_home = american_to_decimal(df["home_ml"].to_numpy())
    dec_away = american_to_decimal(df["away_ml"].to_numpy())

    bets = []
    for i, row in df.iterrows():
        side = None
        if row["edge_home"] >= edge_threshold and row["edge_home"] >= row["edge_away"]:
            side = "home"
        elif row["edge_away"] >= edge_threshold and row["edge_away"] > row["edge_home"]:
            side = "away"
        if side is None:
            continue

        won = (side == "home" and row["home_win"] == 1) or (side == "away" and row["home_win"] == 0)
        dec = dec_home[i] if side == "home" else dec_away[i]
        pnl = flat_stake * (dec - 1) if won else -flat_stake

        bets.append({
            "game_id": row["game_id"],
            "date": row["date"],
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "side": side,
            "edge": row["edge_home"] if side == "home" else row["edge_away"],
            "decimal_odds": dec,
            "won": int(won),
            "stake": flat_stake,
            "pnl": pnl,
        })

    bets_df = pd.DataFrame(bets)
    if len(bets_df) > 0:
        bets_df = bets_df.sort_values("date").reset_index(drop=True)
        bets_df["cumulative_pnl"] = bets_df["pnl"].cumsum()
    return bets_df


def backtest_summary(bets_df: pd.DataFrame) -> dict:
    if len(bets_df) == 0:
        return {"n_bets": 0}
    total_staked = bets_df["stake"].sum()
    total_pnl = bets_df["pnl"].sum()
    return {
        "n_bets": len(bets_df),
        "win_rate": float(bets_df["won"].mean()),
        "total_staked": float(total_staked),
        "total_pnl": float(total_pnl),
        "roi_pct": float(100 * total_pnl / total_staked),
    }
