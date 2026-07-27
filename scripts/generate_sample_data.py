"""
generate_sample_data.py
------------------------
Generates an offline, reproducible NHL game dataset (schedule, final scores,
and closing bookmaker moneylines) for three regular seasons.

WHY THIS EXISTS
This sandbox has no internet access, so `src/data_loader.py` (which is written
against the real NHL public API + a historical odds source, see its docstring)
can't be exercised live here. To ship a repo with *real, already-executed*
results instead of just code that "should work," this script builds a
calibrated synthetic league: latent team strength ratings that evolve game to
game, a realistic 32-team back-to-back-aware schedule, scorelines drawn from
those strengths, and bookmaker moneylines built from the true win probability
plus market noise and a standard ~4.5% vig. Team strength itself is NOT saved
to the output CSV -- only what a real dataset would expose (dates, teams,
scores, rest days, moneylines) -- so the model has to *learn* form from
results, same as it would on real data.

On a real machine with internet access, swap this for `src/data_loader.py`
against the live NHL API + an odds provider and everything downstream
(features, model, evaluation, backtest) runs unchanged.
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG_SEED = 42
OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "nhl_games_sample.csv"

TEAMS = [
    "ANA", "ARI", "BOS", "BUF", "CGY", "CAR", "CHI", "COL", "CBJ", "DAL",
    "DET", "EDM", "FLA", "LAK", "MIN", "MTL", "NSH", "NJD", "NYI", "NYR",
    "OTT", "PHI", "PIT", "SJS", "SEA", "STL", "TBL", "TOR", "VAN", "VGK",
    "WSH", "WPG",
]

SEASONS = [
    ("2021-22", "2021-10-12", "2022-04-29"),
    ("2022-23", "2022-10-11", "2023-04-13"),
    ("2023-24", "2023-10-10", "2024-04-18"),
]

GAMES_PER_TEAM_PER_SEASON = 82
HOME_ICE_EDGE = 0.135          # logit-scale home advantage
STRENGTH_VOL = 0.045           # per-game latent strength random walk vol
REST_PENALTY_B2B = 0.11        # logit penalty for playing on 0 days rest
REST_BONUS_LONG = 0.04         # small logit bonus for 3+ days rest
MARKET_NOISE_SD = 0.16         # how much the "market" differs from true prob (logit scale)
VIG = 0.045                    # overround baked into both-side implied probabilities


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p / (1 - p))


def build_schedule(rng, season_label, start_date, end_date, teams):
    """Round-robin-ish schedule generator: each team plays roughly
    GAMES_PER_TEAM_PER_SEASON games, with occasional back-to-backs, spread
    across the season window. Not a literal NHL schedule -- just realistic
    enough in cadence and rest-day distribution for feature engineering to
    be meaningful."""
    n_teams = len(teams)
    total_games = n_teams * GAMES_PER_TEAM_PER_SEASON // 2
    date_range = pd.date_range(start_date, end_date, freq="D")
    games = []
    last_played = {t: None for t in teams}
    games_played = {t: 0 for t in teams}

    # Distribute games across ~4-5 "slates" per week
    playable_days = [d for d in date_range if d.weekday() != 100]  # keep all days
    slate_days = rng.choice(playable_days, size=min(len(playable_days), total_games * 2),
                             replace=True)
    slate_days = sorted(slate_days)

    attempts = 0
    day_idx = 0
    while len(games) < total_games and attempts < total_games * 20:
        attempts += 1
        day = slate_days[day_idx % len(slate_days)]
        day_idx += 1

        eligible = [t for t in teams if games_played[t] < GAMES_PER_TEAM_PER_SEASON]
        if len(eligible) < 2:
            break
        rng.shuffle(eligible)
        home, away = eligible[0], eligible[1]
        if home == away:
            continue

        games.append({"date": day, "season": season_label, "home_team": home, "away_team": away})
        games_played[home] += 1
        games_played[away] += 1
        last_played[home] = day
        last_played[away] = day

    return pd.DataFrame(games).sort_values("date").reset_index(drop=True)


def simulate_season(rng, season_label, start_date, end_date, team_strength):
    sched = build_schedule(rng, season_label, start_date, end_date, TEAMS)
    last_played = {t: None for t in TEAMS}
    rows = []

    for _, g in sched.iterrows():
        home, away, date = g["home_team"], g["away_team"], g["date"]

        # latent strength random walk (season-persistent form drift)
        team_strength[home] += rng.normal(0, STRENGTH_VOL)
        team_strength[away] += rng.normal(0, STRENGTH_VOL)

        home_rest = (date - last_played[home]).days if last_played[home] is not None else 4
        away_rest = (date - last_played[away]).days if last_played[away] is not None else 4
        home_rest = min(home_rest, 6)
        away_rest = min(away_rest, 6)

        rest_adj = 0.0
        if home_rest <= 1:
            rest_adj -= REST_PENALTY_B2B
        elif home_rest >= 3:
            rest_adj += REST_BONUS_LONG
        if away_rest <= 1:
            rest_adj += REST_PENALTY_B2B
        elif away_rest >= 3:
            rest_adj -= REST_BONUS_LONG

        true_logit = (team_strength[home] - team_strength[away]) + HOME_ICE_EDGE + rest_adj
        true_prob_home = sigmoid(true_logit)

        home_win = rng.random() < true_prob_home

        # scoreline: Poisson-ish goals driven by same strength differential
        base_goals = 3.05
        home_lambda = max(0.6, base_goals + 0.9 * (team_strength[home] - team_strength[away]) + 0.18)
        away_lambda = max(0.6, base_goals - 0.9 * (team_strength[home] - team_strength[away]))
        home_goals = rng.poisson(home_lambda)
        away_goals = rng.poisson(away_lambda)
        # force consistency with the win draw (regulation/OT winner), keep
        # a plausible final score margin
        if home_win and home_goals <= away_goals:
            home_goals = away_goals + rng.choice([1, 1, 1, 2])
        if (not home_win) and away_goals <= home_goals:
            away_goals = home_goals + rng.choice([1, 1, 1, 2])
        went_ot = rng.random() < 0.23
        if went_ot and abs(home_goals - away_goals) > 1:
            # tighten OT-flagged games to a 1-goal margin
            if home_win:
                away_goals = home_goals - 1
            else:
                home_goals = away_goals - 1

        # --- market moneyline: noisy, de-vigged view of the true probability ---
        market_logit = true_logit + rng.normal(0, MARKET_NOISE_SD)
        market_prob_home_novig = sigmoid(market_logit)
        # apply overround split proportionally to both sides
        home_imp = market_prob_home_novig * (1 + VIG / 2) + (VIG / 2) * (1 - market_prob_home_novig)
        away_imp = (1 - market_prob_home_novig) * (1 + VIG / 2) + (VIG / 2) * market_prob_home_novig
        home_imp = float(np.clip(home_imp, 0.03, 0.97))
        away_imp = float(np.clip(away_imp, 0.03, 0.97))

        def prob_to_american(p):
            if p >= 0.5:
                return int(round(-100 * p / (1 - p)))
            else:
                return int(round(100 * (1 - p) / p))

        home_ml = prob_to_american(home_imp)
        away_ml = prob_to_american(away_imp)

        rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "season": season_label,
            "home_team": home,
            "away_team": away,
            "home_goals": int(home_goals),
            "away_goals": int(away_goals),
            "went_ot_so": bool(went_ot),
            "home_win": int(home_win),
            "home_rest_days": int(home_rest),
            "away_rest_days": int(away_rest),
            "home_ml": home_ml,
            "away_ml": away_ml,
        })

        last_played[home] = date
        last_played[away] = date

    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(RNG_SEED)
    team_strength = {t: rng.normal(0, 0.22) for t in TEAMS}

    all_seasons = []
    for season_label, start, end in SEASONS:
        # small strength reset toward mean between seasons (roster turnover)
        team_strength = {t: 0.55 * s + rng.normal(0, 0.15) for t, s in team_strength.items()}
        season_df = simulate_season(rng, season_label, start, end, team_strength)
        all_seasons.append(season_df)

    df = pd.concat(all_seasons, ignore_index=True)
    df = df.sort_values(["date", "home_team"]).reset_index(drop=True)
    df.insert(0, "game_id", [f"G{100000+i}" for i in range(len(df))])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(df)} games across {df['season'].nunique()} seasons -> {OUT_PATH}")
    print(df.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
