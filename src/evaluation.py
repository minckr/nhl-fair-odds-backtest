"""
evaluation.py
---------------
Scoring and calibration diagnostics for the win-probability model:
log loss, Brier score, ROC AUC, accuracy, and a reliability (calibration)
curve comparing predicted probability buckets to observed win rates.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, accuracy_score
from sklearn.calibration import calibration_curve


def score_predictions(y_true, y_prob) -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "log_loss": log_loss(y_true, y_prob),
        "brier_score": brier_score_loss(y_true, y_prob),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "n": len(y_true),
    }


def calibration_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({
        "mean_predicted_prob": mean_pred,
        "observed_win_rate": frac_pos,
    })


def confidence_bucket_performance(y_true, y_prob, edges=(0.0, 0.05, 0.10, 0.20, 1.0)) -> pd.DataFrame:
    """Bucket predictions by |P(home win) - 0.5| (distance from a coin
    flip) and report accuracy + log loss per bucket. Answers: is the model
    actually more reliable when it's more confident?"""
    y_true = np.asarray(y_true)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    confidence = np.abs(y_prob - 0.5)

    labels = [f"{edges[i]:.2f}-{edges[i+1]:.2f}" for i in range(len(edges) - 1)]
    bucket_idx = np.digitize(confidence, edges[1:-1], right=True)

    rows = []
    for i, label in enumerate(labels):
        mask = bucket_idx == i
        if mask.sum() == 0:
            continue
        yt, yp = y_true[mask], y_prob[mask]
        y_pred = (yp >= 0.5).astype(int)
        rows.append({
            "confidence_band": label,
            "n_games": int(mask.sum()),
            "accuracy": float((y_pred == yt).mean()),
            "log_loss": float(log_loss(yt, yp, labels=[0, 1])) if len(np.unique(yt)) > 0 else np.nan,
            "mean_confidence": float(confidence[mask].mean()),
        })
    return pd.DataFrame(rows)
