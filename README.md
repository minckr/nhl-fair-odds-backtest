# NHL Fair Odds Model and Betting Backtest

A pregame NHL win-probability model built on rolling team-form, season-to-date,
opponent-strength, and rest-context features — trained and evaluated with
chronological (no-lookahead) train/test splits, benchmarked against a naive
home-ice baseline and the bookmaker's own market-favorite baseline, and used
to convert probabilities into fair odds for a value-betting backtest against
closing moneylines.

**Stack:** Python, pandas, scikit-learn, matplotlib

## What this project does

1. **Feature engineering** (`src/features.py`) — for every game, computes each
   team's rolling 5- and 10-game win rate and goal differential, season-to-date
   win rate and goal differential, the opponent's own season-to-date strength,
   and rest context (days of rest, back-to-back flag). Every feature is
   computed strictly from games *before* the one being predicted — no feature
   for a game is allowed to see that game's own result or any later result
   (see `tests/test_features.py` for the regression tests that check this
   directly).
2. **Model** (`src/model.py`) — a standardized logistic regression fit on a
   chronological train/test split (train on the first ~75% of games by date,
   test on the most recent ~25%), so evaluation reflects genuine
   out-of-sample forecasting rather than data leakage from a random split.
3. **Evaluation** (`src/evaluation.py`) — log loss, Brier score, ROC AUC,
   accuracy, a calibration (reliability) curve, and a confidence-bucket
   breakdown that checks whether the model is actually more accurate when
   it's more confident.
4. **Baselines** (`src/baselines.py`) — a naive home-ice-only baseline
   (always predict the training set's overall home win rate), and a
   market-favorite baseline built from the closing bookmaker moneyline,
   de-vigged into a probability. The model's disagreements with the market
   favorite are broken out separately (`results/tables/disagreement_cases.csv`).
5. **Fair odds + backtest** (`src/odds.py`, `src/backtest.py`) — converts the
   model's probabilities into fair American odds and backtests a simple
   value-betting rule (bet when the model's edge over the de-vigged market
   price exceeds a threshold) against the closing moneylines in the dataset.

## Results (out-of-sample, 983 games, 2023-12-01 through 2024-04-17)

| Model | Log Loss ↓ | Brier Score ↓ | ROC AUC ↑ | Accuracy |
|---|---|---|---|---|
| Logistic regression | 0.6727 | 0.2399 | 0.6106 | 58.5% |
| Naive home-ice baseline | 0.6894 | 0.2481 | 0.5000 | 56.2% |
| **Market-favorite baseline** | **0.6481** | **0.2280** | **0.6646** | **63.2%** |

![Model vs. baselines metric comparison](results/figures/metric_comparison.png)

**The honest headline: the market beats the model.** The logistic regression
clears the naive home-ice baseline on every metric — rolling form and rest
context are picking up real signal — but it does not beat the closing
bookmaker line. That's the expected and, frankly, more credible result:
professional oddsmakers price in injuries, goaltender starts, lineup news,
and far more history than four engineered features can capture. A model that
claimed to beat the market with a plain logistic regression on this feature
set would be a red flag, not an achievement.

![ROC curve: model vs. baselines](results/figures/roc_curve.png)

### Calibration

The model's predicted probabilities track observed win rates closely across
the probability range, with a slight tendency to underconfidence in the
50–60% band and a small favorite-overconfidence wobble at the top bin (small
sample there — see bucket counts below).

![Calibration curve](results/figures/calibration_curve.png)

### Confidence-based performance

|Confidence band (\|P − 0.5\|)|Games|Accuracy|Log loss|
|---|---|---|---|
|0.00–0.05|578|53.5%|0.690|
|0.05–0.10|297|63.3%|0.661|
|0.10–0.20|106|72.6%|0.605|
|0.20–1.00|2|50.0%|0.822|

![Confidence-band accuracy](results/figures/confidence_performance.png)

Accuracy climbs cleanly as the model's confidence increases through the first
three bands — a good sign that the confidence score itself is informative,
not just noise — though the model is rarely highly confident (only 108 of 983
games clear a 10-point edge from a coin flip), which tracks with how tightly
matched most NHL games are.

### Model vs. market disagreements

On the 252 out-of-sample games (25.6%) where the model's favorite differed
from the market's favorite, the market favorite won 59.1% of the time versus
40.9% for the model's favorite — another way of seeing the same result above:
when the model and the market disagree, bet the market.

### Fair-odds value-betting backtest

Betting flat 1-unit stakes whenever the model's edge over the de-vigged market
price exceeded 3 percentage points produced 814 bets, a 35.7% win rate on
underdog-heavy value bets, and an ROI of **−3.9%**.

![Backtest cumulative P&L](results/figures/backtest_equity_curve.png)

This is presented as a research sanity check, not a trading strategy: no line
shopping across books, no bankroll management beyond flat staking, and a
single closing line per game. A negative ROI here is the expected outcome
given the model doesn't beat the market baseline above — it's included to
show the backtest machinery works end to end and gives a second, betting-native
view of the same market-beats-model finding.

### Feature importance

![Standardized logistic regression coefficients](results/figures/model_coefficients.png)

Trailing 10-game form (goal differential and win rate) and trailing 5-game
win rate carry the largest standardized coefficients — recent form matters
more than full-season record, which lines up with how streaky NHL teams are
possession- and goaltending-wise over a given month.

## A note on the data

This sandbox has no internet access, so the results above were generated
against a **calibrated synthetic dataset** (`data/nhl_games_sample.csv`,
built by `scripts/generate_sample_data.py`) rather than live NHL data — this
is what lets the repo run and produce real, already-executed results with
zero setup. It's not random noise: it simulates three full 32-team seasons
with per-team latent strength that drifts game to game, a back-to-back-aware
schedule, Poisson-ish scorelines, and closing moneylines built from the true
win probability plus market noise and a realistic ~4.5% vig — which is why
the home win rate (~53%) and market performance land in the same range as
real NHL history and real market-efficiency research.

`src/data_loader.py` is written against the real NHL public API
(`api-web.nhle.com`) with a template for merging in real historical odds; on
a machine with internet access, set `refresh=True` (and fill in the
date-walking loop noted in the docstring) to pull live data, rerun
`scripts/run_pipeline.py`, and every number and chart in this README updates
to the real thing.

## Project structure

```
nhl-fair-odds-backtest/
├── src/
│   ├── data_loader.py    # NHL API loader (live) + offline sample loader
│   ├── features.py       # rolling form, season-to-date, opponent strength, rest
│   ├── model.py           # logistic regression + chronological split
│   ├── evaluation.py      # log loss, Brier, ROC AUC, calibration, confidence buckets
│   ├── baselines.py       # naive home-ice + market-favorite baselines, disagreements
│   ├── odds.py             # American/decimal/implied-probability conversions, de-vig
│   └── backtest.py         # fair-odds value-betting backtest
├── scripts/
│   ├── generate_sample_data.py   # offline synthetic dataset generator
│   └── run_pipeline.py            # end-to-end run -> results/figures, results/tables
├── notebooks/
│   └── walkthrough.ipynb   # narrative walkthrough (run locally to populate outputs)
├── tests/                   # 24 tests: odds math, no-lookahead features, model, baselines, backtest
├── data/
│   └── nhl_games_sample.csv
├── results/
│   ├── figures/             # 6 charts, already generated
│   └── tables/               # 7 CSVs: metrics, coefficients, calibration, disagreements, bets
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt

# regenerate the offline sample dataset (optional -- already checked in)
python scripts/generate_sample_data.py

# run the full pipeline: features -> model -> evaluation -> baselines -> backtest
python scripts/run_pipeline.py

# run the test suite
pytest tests/ -v

# or open the narrative notebook
jupyter notebook notebooks/walkthrough.ipynb
```

To run against real data instead of the offline sample, fill in the
date-walking loop in `src/data_loader.py`'s `_fetch_live` function against
the NHL public API, call `load_games(refresh=True)`, and rerun
`scripts/run_pipeline.py`.
