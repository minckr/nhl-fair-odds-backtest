"""
model.py
---------
Trains and applies the pregame win-probability model: a logistic
regression over the differential features in `features.FEATURE_COLUMNS`,
fit on a chronological (not random) train/test split so evaluation
reflects genuine out-of-sample forecasting -- the model never sees the
future during training.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS


@dataclass
class ChronoSplit:
    train: pd.DataFrame
    test: pd.DataFrame
    split_date: pd.Timestamp


def chronological_split(feat_df: pd.DataFrame, test_frac: float = 0.25) -> ChronoSplit:
    """Order games by date and hold out the most recent `test_frac` as the
    test set. With 3 seasons of data this puts essentially all of the
    final season out-of-sample."""
    ordered = feat_df.sort_values("date").reset_index(drop=True)
    split_idx = int(len(ordered) * (1 - test_frac))
    split_date = ordered.iloc[split_idx]["date"]
    train = ordered.iloc[:split_idx].reset_index(drop=True)
    test = ordered.iloc[split_idx:].reset_index(drop=True)
    return ChronoSplit(train=train, test=test, split_date=split_date)


def fit_model(train_df: pd.DataFrame):
    """Fit a standardized logistic regression on the training split.
    Returns (fitted_pipeline_components) as a small dict so callers can
    apply it to new data without re-fitting the scaler."""
    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_df["home_win"].to_numpy(dtype=int)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    clf.fit(X_train_scaled, y_train)

    return {"scaler": scaler, "clf": clf}


def predict_proba(model, df: pd.DataFrame) -> np.ndarray:
    """Return P(home team wins) for each row of df."""
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    X_scaled = model["scaler"].transform(X)
    return model["clf"].predict_proba(X_scaled)[:, 1]


def coefficient_table(model) -> pd.DataFrame:
    """Standardized-scale logistic regression coefficients, sorted by
    absolute effect size, for interpretability in the README/notebook."""
    coefs = model["clf"].coef_[0]
    return pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "coefficient": coefs,
        "abs_coefficient": np.abs(coefs),
    }).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
