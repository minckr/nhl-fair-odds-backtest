import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.odds import (
    american_to_decimal, decimal_to_implied_prob, american_to_implied_prob,
    remove_vig_two_way, prob_to_american, market_vig,
)


def test_american_to_decimal_favorite():
    assert np.isclose(american_to_decimal(-200), 1.5)


def test_american_to_decimal_underdog():
    assert np.isclose(american_to_decimal(150), 2.5)


def test_implied_prob_roundtrip_no_vig():
    # a fair (no-vig) even-money line implies exactly 50%
    assert np.isclose(american_to_implied_prob(100), 0.5)


def test_remove_vig_sums_to_one():
    home_imp = american_to_implied_prob(-150)
    away_imp = american_to_implied_prob(130)
    fair_home, fair_away = remove_vig_two_way(home_imp, away_imp)
    assert np.isclose(fair_home + fair_away, 1.0)


def test_prob_to_american_roundtrips_to_same_implied_prob():
    for p in [0.3, 0.45, 0.5, 0.62, 0.8]:
        ml = prob_to_american(p)
        back = american_to_implied_prob(ml)
        assert abs(back - p) < 0.01


def test_prob_to_american_favorite_is_negative():
    assert prob_to_american(0.7) < 0


def test_prob_to_american_underdog_is_positive():
    assert prob_to_american(0.3) > 0


def test_market_vig_positive_for_standard_book_lines():
    # a standard -110/-110 book line has a positive overround
    v = market_vig(-110, -110)
    assert v > 0
    assert v < 0.15
