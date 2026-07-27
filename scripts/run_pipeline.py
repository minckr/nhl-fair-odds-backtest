"""
run_pipeline.py
------------------
End-to-end run: load games -> build features -> chronological train/test
split -> fit logistic regression -> evaluate vs. baselines -> disagreement
analysis -> confidence-bucket analysis -> fair-odds value-betting backtest
-> save all figures and tables to results/.

    python scripts/run_pipeline.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import load_games
from src.features import build_features, FEATURE_COLUMNS
from src.model import chronological_split, fit_model, predict_proba, coefficient_table
from src.evaluation import score_predictions, calibration_table, confidence_bucket_performance
from src.baselines import naive_home_baseline, market_favorite_baseline, disagreement_cases, disagreement_summary
from src.backtest import run_backtest, backtest_summary

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 11,
})


def main():
    print("Loading games...")
    games = load_games()
    print(f"  {len(games)} games across seasons {sorted(games['season'].unique())}")

    print("Building features...")
    feats = build_features(games)

    print("Chronological train/test split...")
    split = chronological_split(feats, test_frac=0.25)
    print(f"  train: {len(split.train)} games (through {split.train['date'].max().date()})")
    print(f"  test:  {len(split.test)} games ({split.test['date'].min().date()} - {split.test['date'].max().date()})")

    print("Fitting logistic regression...")
    model = fit_model(split.train)
    model_prob_test = predict_proba(model, split.test)

    y_test = split.test["home_win"].to_numpy()

    # ---- baselines ----
    naive_prob_test = naive_home_baseline(split.train, split.test)
    market_prob_test = market_favorite_baseline(split.test)

    model_metrics = score_predictions(y_test, model_prob_test)
    naive_metrics = score_predictions(y_test, naive_prob_test)
    market_metrics = score_predictions(y_test, market_prob_test)

    metrics_df = pd.DataFrame([
        {"model": "logistic_regression", **model_metrics},
        {"model": "naive_home_baseline", **naive_metrics},
        {"model": "market_favorite_baseline", **market_metrics},
    ])
    metrics_df.to_csv(TAB_DIR / "metrics_summary.csv", index=False)
    print(metrics_df.to_string(index=False))

    # ---- coefficients ----
    coef_df = coefficient_table(model)
    coef_df.to_csv(TAB_DIR / "model_coefficients.csv", index=False)

    # ---- calibration ----
    calib_df = calibration_table(y_test, model_prob_test, n_bins=10)
    calib_df.to_csv(TAB_DIR / "calibration_table.csv", index=False)

    # ---- confidence buckets ----
    conf_df = confidence_bucket_performance(y_test, model_prob_test)
    conf_df.to_csv(TAB_DIR / "confidence_bucket_performance.csv", index=False)
    print("\nConfidence-bucket performance (out-of-sample):")
    print(conf_df.to_string(index=False))

    # ---- disagreement analysis ----
    disagree_df = disagreement_cases(split.test, model_prob_test, market_prob_test)
    disagree_df.to_csv(TAB_DIR / "disagreement_cases.csv", index=False)
    disagree_summary = disagreement_summary(disagree_df)
    print(f"\nModel vs. market disagreements: {disagree_summary}")

    # ---- value-betting backtest ----
    bets_df = run_backtest(split.test, model_prob_test, edge_threshold=0.03)
    bets_df.to_csv(TAB_DIR / "backtest_bets.csv", index=False)
    bt_summary = backtest_summary(bets_df)
    print(f"\nBacktest summary: {bt_summary}")

    summary_rows = [
        {"metric": k, "value": v} for k, v in {
            **{f"disagree_{k}": v for k, v in disagree_summary.items()},
            **{f"backtest_{k}": v for k, v in bt_summary.items()},
            "split_date": str(split.split_date.date()),
        }.items()
    ]
    pd.DataFrame(summary_rows).to_csv(TAB_DIR / "run_summary.csv", index=False)

    # ============ FIGURES ============

    # 1. Calibration / reliability curve
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.plot(calib_df["mean_predicted_prob"], calib_df["observed_win_rate"],
            "o-", color="#1f6feb", label="Logistic regression")
    ax.set_xlabel("Mean predicted P(home win)")
    ax.set_ylabel("Observed home win rate")
    ax.set_title("Calibration Curve (out-of-sample)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "calibration_curve.png", dpi=150)
    plt.close(fig)

    # 2. ROC curves: model vs market vs naive
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, prob, color in [
        ("Logistic regression", model_prob_test, "#1f6feb"),
        ("Market favorite", market_prob_test, "#da3633"),
        ("Naive home baseline", naive_prob_test, "#8b949e"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = score_predictions(y_test, prob)["roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color)
    ax.plot([0, 1], [0, 1], "--", color="lightgray")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC Curve: Model vs. Baselines (out-of-sample)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)

    # 3. Confidence-bucket accuracy
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(conf_df["confidence_band"], conf_df["accuracy"], color="#1f6feb", alpha=0.85)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("|P(home win) - 0.5|  (confidence band)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Out-of-Sample Accuracy by Model Confidence")
    for i, row in conf_df.iterrows():
        ax.text(i, row["accuracy"] + 0.01, f"n={row['n_games']}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confidence_performance.png", dpi=150)
    plt.close(fig)

    # 4. Metric comparison bar chart
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    metric_names = ["log_loss", "brier_score", "roc_auc"]
    titles = ["Log Loss (lower better)", "Brier Score (lower better)", "ROC AUC (higher better)"]
    colors = ["#1f6feb", "#da3633", "#8b949e"]
    for ax, m, title in zip(axes, metric_names, titles):
        ax.bar(metrics_df["model"], metrics_df[m], color=colors)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
    fig.suptitle("Model vs. Baselines (out-of-sample)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "metric_comparison.png", dpi=150)
    plt.close(fig)

    # 5. Backtest cumulative P&L
    if len(bets_df) > 0:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(pd.to_datetime(bets_df["date"]), bets_df["cumulative_pnl"], color="#1f6feb")
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative P&L (flat 1-unit stakes)")
        ax.set_title(f"Value-Betting Backtest: Cumulative P&L "
                      f"({bt_summary['n_bets']} bets, ROI {bt_summary['roi_pct']:.1f}%)")
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(FIG_DIR / "backtest_equity_curve.png", dpi=150)
        plt.close(fig)

    # 6. Model coefficients
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_coef = coef_df.sort_values("coefficient")
    colors_c = ["#da3633" if c < 0 else "#1f6feb" for c in plot_coef["coefficient"]]
    ax.barh(plot_coef["feature"], plot_coef["coefficient"], color=colors_c)
    ax.axvline(0, color="gray", linewidth=1)
    ax.set_title("Standardized Logistic Regression Coefficients")
    ax.set_xlabel("Coefficient (standardized feature scale)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_coefficients.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved figures to {FIG_DIR}")
    print(f"Saved tables to {TAB_DIR}")


if __name__ == "__main__":
    main()
