"""
data_pipeline.py
FIFA World Cup 2026 — Data Pipeline & Feature Engineering
Author: Kishan Edimadakala
=============================================================
Builds a structured dataset of team-level features including:
  - FIFA rankings (June 2026)
  - Historical World Cup performance
  - ELO ratings (approximated from results)
  - Betting market implied probabilities
  - Group assignments (WC 2026, 48 teams, 12 groups)
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple

# ─────────────────────────────────────────────
#  1. RAW TEAM DATA  (FIFA rankings + metrics)
# ─────────────────────────────────────────────

TEAMS_RAW = [
    # (team, group, fifa_rank, elo_approx, wc_titles, wc_finals, avg_goals_scored, avg_goals_conceded, win_pct, draw_pct, betting_odds)
    # Group A
    ("Mexico",            "A",  14,  1876, 0, 0, 1.45, 1.30, 0.42, 0.28, 35.0),
    ("South Africa",      "A",  52,  1580, 0, 0, 0.95, 1.40, 0.32, 0.24, 200.0),
    ("South Korea",       "A",  22,  1760, 0, 0, 1.20, 1.25, 0.38, 0.26, 75.0),
    ("Czech Republic",    "A",  38,  1680, 0, 0, 1.10, 1.15, 0.35, 0.30, 120.0),
    # Group B
    ("Canada",            "B",  30,  1710, 0, 0, 1.15, 1.20, 0.36, 0.27, 90.0),
    ("Bosnia-Herzegovina","B",  55,  1560, 0, 0, 0.90, 1.35, 0.30, 0.25, 220.0),
    ("Qatar",             "B",  58,  1540, 0, 0, 0.85, 1.45, 0.28, 0.22, 250.0),
    ("Switzerland",       "B",  17,  1820, 0, 0, 1.35, 1.10, 0.40, 0.32, 55.0),
    # Group C
    ("Brazil",            "C",   6,  2050, 5, 7, 1.95, 0.85, 0.68, 0.18, 9.5),
    ("Morocco",           "C",  11,  1895, 0, 0, 1.30, 0.95, 0.45, 0.30, 45.0),
    ("Haiti",             "C",  83,  1490, 0, 0, 0.70, 1.60, 0.24, 0.20, 400.0),
    ("Scotland",          "C",  36,  1690, 0, 0, 1.10, 1.20, 0.35, 0.28, 140.0),
    # Group D
    ("United States",     "D",  17,  1820, 0, 0, 1.30, 1.15, 0.40, 0.28, 55.0),
    ("Paraguay",          "D",  39,  1670, 0, 0, 1.05, 1.25, 0.34, 0.30, 130.0),
    ("Australia",         "D",  23,  1750, 0, 0, 1.20, 1.20, 0.37, 0.27, 80.0),
    ("Turkey",            "D",  41,  1660, 0, 0, 1.00, 1.20, 0.33, 0.30, 150.0),
    # Group E
    ("Germany",           "E",   3,  2020, 4, 8, 1.85, 0.90, 0.65, 0.20, 14.0),
    ("Curaçao",           "E",  82,  1500, 0, 0, 0.75, 1.55, 0.25, 0.22, 380.0),
    ("Ivory Coast",       "E",  34,  1700, 0, 0, 1.15, 1.25, 0.36, 0.27, 110.0),
    ("Ecuador",           "E",  40,  1665, 0, 0, 1.05, 1.20, 0.33, 0.28, 145.0),
    # Group F
    ("Netherlands",       "F",   8,  1950, 0, 3, 1.75, 1.00, 0.58, 0.22, 20.0),
    ("Japan",             "F",  15,  1850, 0, 0, 1.40, 1.05, 0.48, 0.27, 50.0),
    ("Sweden",            "F",  29,  1720, 0, 0, 1.25, 1.10, 0.42, 0.28, 95.0),
    ("Tunisia",           "F",  28,  1725, 0, 0, 1.10, 1.20, 0.36, 0.26, 100.0),
    # Group G
    ("Belgium",           "G",   7,  1960, 0, 0, 1.80, 0.95, 0.60, 0.22, 22.0),
    ("Egypt",             "G",  32,  1705, 0, 0, 1.20, 1.15, 0.37, 0.26, 105.0),
    ("Iran",              "G",  21,  1770, 0, 0, 1.15, 1.10, 0.38, 0.28, 70.0),
    ("New Zealand",       "G",  97,  1450, 0, 0, 0.65, 1.70, 0.22, 0.18, 500.0),
    # Group H
    ("Spain",             "H",   1,  2080, 1, 1, 2.05, 0.75, 0.72, 0.18, 4.5),
    ("Cape Verde",        "H",  68,  1530, 0, 0, 0.80, 1.50, 0.27, 0.22, 300.0),
    ("Saudi Arabia",      "H",  56,  1550, 0, 0, 0.90, 1.40, 0.29, 0.23, 240.0),
    ("Uruguay",           "H",  16,  1840, 2, 2, 1.45, 1.00, 0.52, 0.25, 52.0),
    # Group I
    ("France",            "I",   3,  2030, 2, 3, 1.90, 0.80, 0.68, 0.20, 5.0),
    ("Senegal",           "I",  18,  1810, 0, 0, 1.30, 1.05, 0.44, 0.28, 60.0),
    ("Iraq",              "I",  63,  1540, 0, 0, 0.90, 1.50, 0.28, 0.23, 280.0),
    ("Norway",            "I",  43,  1655, 0, 0, 1.25, 1.10, 0.42, 0.27, 160.0),
    # Group J
    ("Argentina",         "J",   1,  2090, 3, 5, 2.00, 0.70, 0.70, 0.19, 9.5),
    ("Algeria",           "J",  35,  1695, 0, 0, 1.10, 1.20, 0.35, 0.28, 115.0),
    ("Austria",           "J",  25,  1740, 0, 0, 1.30, 1.10, 0.43, 0.27, 85.0),
    ("Jordan",            "J",  66,  1535, 0, 0, 0.80, 1.45, 0.26, 0.22, 290.0),
    # Group K
    ("Portugal",          "K",   5,  2010, 0, 0, 1.85, 0.90, 0.62, 0.22, 8.0),
    ("DR Congo",          "K",  60,  1545, 0, 0, 0.85, 1.45, 0.28, 0.23, 260.0),
    ("Uzbekistan",        "K",  62,  1540, 0, 0, 0.85, 1.45, 0.27, 0.22, 270.0),
    ("Colombia",          "K",  13,  1875, 0, 0, 1.55, 1.05, 0.50, 0.27, 38.0),
    # Group L
    ("England",           "L",   4,  2015, 1, 1, 1.85, 0.85, 0.62, 0.22, 7.0),
    ("Croatia",           "L",  10,  1900, 0, 1, 1.50, 0.98, 0.54, 0.24, 42.0),
    ("Ghana",             "L",  72,  1520, 0, 0, 0.90, 1.50, 0.27, 0.23, 320.0),
    ("Panama",            "L",  62,  1540, 0, 0, 0.80, 1.45, 0.26, 0.22, 290.0),
]

COLUMNS = [
    "team", "group", "fifa_rank", "elo_rating", "wc_titles",
    "wc_finals", "avg_goals_scored", "avg_goals_conceded",
    "win_pct", "draw_pct", "betting_odds"
]


def build_team_features() -> pd.DataFrame:
    """
    Construct the base feature DataFrame for all 48 teams.
    Derives additional engineered features on top of raw stats.
    """
    df = pd.DataFrame(TEAMS_RAW, columns=COLUMNS)

    # ── Derived features ──────────────────────────────────────────────────────
    # Implied win probability from betting odds (1/odds, normalised per group later)
    df["implied_prob"] = 1.0 / df["betting_odds"]

    # ELO normalised (0–1 scale)
    elo_min, elo_max = df["elo_rating"].min(), df["elo_rating"].max()
    df["elo_norm"] = (df["elo_rating"] - elo_min) / (elo_max - elo_min)

    # Rank score: higher = better (inverted rank)
    df["rank_score"] = 1.0 / df["fifa_rank"]

    # Goal differential rate
    df["goal_diff_rate"] = df["avg_goals_scored"] - df["avg_goals_conceded"]

    # Tournament experience: log-scaled titles & finals
    df["tournament_exp"] = np.log1p(df["wc_titles"] * 3 + df["wc_finals"])

    # Composite strength index (weighted combination)
    df["strength_index"] = (
        0.30 * df["elo_norm"] +
        0.25 * df["rank_score"] / df["rank_score"].max() +
        0.20 * df["implied_prob"] / df["implied_prob"].max() +
        0.15 * df["win_pct"] +
        0.10 * (df["goal_diff_rate"] - df["goal_diff_rate"].min()) /
                (df["goal_diff_rate"].max() - df["goal_diff_rate"].min())
    )

    return df.sort_values("strength_index", ascending=False).reset_index(drop=True)


def build_match_dataset(df: pd.DataFrame, n_synthetic: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic historical match dataset for model training.
    Uses real team strength indices to make outcomes realistic.
    Simulates approx. WC-style matches between pairs of teams.
    """
    rng = np.random.default_rng(seed)
    teams = df["team"].tolist()
    strength = dict(zip(df["team"], df["strength_index"]))
    elo = dict(zip(df["team"], df["elo_rating"]))

    rows = []
    all_pairs = [(t1, t2) for i, t1 in enumerate(teams) for t2 in teams[i+1:]]
    sampled_pairs = [all_pairs[i] for i in rng.choice(len(all_pairs), n_synthetic, replace=True)]

    for home, away in sampled_pairs:
        s_h, s_a = strength[home], strength[away]
        e_h, e_a = elo[home], elo[away]

        # Goal expectation via Poisson means
        base_goals = 1.25
        lambda_h = base_goals * (s_h / (s_h + s_a)) * 2.0 + 0.2  # slight home advantage
        lambda_a = base_goals * (s_a / (s_h + s_a)) * 2.0

        goals_h = rng.poisson(lambda_h)
        goals_a = rng.poisson(lambda_a)

        if goals_h > goals_a:
            result = 1   # home win
        elif goals_h < goals_a:
            result = -1  # away win
        else:
            result = 0   # draw

        elo_diff = e_h - e_a
        rows.append({
            "home_team": home,
            "away_team": away,
            "home_elo": e_h,
            "away_elo": e_a,
            "elo_diff": elo_diff,
            "home_strength": s_h,
            "away_strength": s_a,
            "strength_diff": s_h - s_a,
            "home_fifa_rank": df.loc[df["team"] == home, "fifa_rank"].values[0],
            "away_fifa_rank": df.loc[df["team"] == away, "fifa_rank"].values[0],
            "rank_diff": df.loc[df["team"] == home, "fifa_rank"].values[0] -
                         df.loc[df["team"] == away, "fifa_rank"].values[0],
            "home_win_pct": df.loc[df["team"] == home, "win_pct"].values[0],
            "away_win_pct": df.loc[df["team"] == away, "win_pct"].values[0],
            "home_goal_diff": df.loc[df["team"] == home, "goal_diff_rate"].values[0],
            "away_goal_diff": df.loc[df["team"] == away, "goal_diff_rate"].values[0],
            "home_goals": goals_h,
            "away_goals": goals_a,
            "result": result,  # 1 = home win, 0 = draw, -1 = away win
        })

    return pd.DataFrame(rows)


def get_feature_columns() -> list:
    """Returns the list of feature columns used for model training."""
    return [
        "elo_diff", "strength_diff", "rank_diff",
        "home_win_pct", "away_win_pct",
        "home_goal_diff", "away_goal_diff",
        "home_strength", "away_strength",
        "home_elo", "away_elo",
    ]


if __name__ == "__main__":
    print("=== FIFA World Cup 2026 — Data Pipeline ===\n")
    teams_df = build_team_features()
    print(f"Teams loaded: {len(teams_df)}")
    print("\nTop 10 teams by Strength Index:")
    print(teams_df[["team", "group", "fifa_rank", "elo_rating", "strength_index"]].head(10).to_string(index=False))

    matches_df = build_match_dataset(teams_df)
    print(f"\nSynthetic match dataset: {len(matches_df)} rows")
    print(f"Result distribution:\n{matches_df['result'].value_counts().to_string()}")
