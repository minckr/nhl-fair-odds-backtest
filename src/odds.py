"""
odds.py
--------
Conversions between American moneylines, decimal odds, and implied
probabilities, plus vig ("overround") removal and probability -> fair-odds
conversion.
"""
import numpy as np


def american_to_decimal(ml):
    ml = np.asarray(ml, dtype=float)
    dec = np.where(ml > 0, 1 + ml / 100.0, 1 + 100.0 / np.abs(ml))
    return dec


def decimal_to_implied_prob(dec):
    dec = np.asarray(dec, dtype=float)
    return 1.0 / dec


def american_to_implied_prob(ml):
    return decimal_to_implied_prob(american_to_decimal(ml))


def remove_vig_two_way(prob_a, prob_b):
    """Given two raw implied probabilities (which sum to > 1 because of the
    bookmaker's overround), rescale proportionally so they sum to 1. This is
    the standard "multiplicative" de-vig method."""
    prob_a = np.asarray(prob_a, dtype=float)
    prob_b = np.asarray(prob_b, dtype=float)
    total = prob_a + prob_b
    return prob_a / total, prob_b / total


def prob_to_american(p):
    """Convert a win probability into the "fair" American moneyline that
    would exist with zero vig."""
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    fair = np.where(
        p >= 0.5,
        -100.0 * p / (1 - p),
        100.0 * (1 - p) / p,
    )
    return np.round(fair).astype(int)


def prob_to_decimal(p):
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return 1.0 / p


def market_vig(home_ml, away_ml):
    """Overround (vig) implied by a pair of American moneylines, e.g. 0.045
    means the book's two implied probabilities sum to 1.045."""
    home_imp = american_to_implied_prob(home_ml)
    away_imp = american_to_implied_prob(away_ml)
    return home_imp + away_imp - 1.0
