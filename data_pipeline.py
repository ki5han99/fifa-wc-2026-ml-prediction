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
    # (team, group, fifa_rank, elo_rating, wc_titles, wc_finals, avg_goals_scored, avg_goals_conceded, win_pct, draw_pct, betting_odds)
    # fifa_rank: real FIFA ranking (top 20 verified via FIFA/Wikipedia, 11 Jun 2026; rest ordered by live Elo rank)
    # elo_rating: live rating from eloratings.net (fetched 15 Jun 2026)
    # Group A
    ("Mexico", "A",  14,  1881, 0, 0, 1.45, 1.30, 0.42, 0.28, 35.0),
    ("South Africa", "A",  46,  1511, 0, 0, 0.95, 1.40, 0.32, 0.24, 200.0),
    ("South Korea", "A",  27,  1786, 0, 0, 1.20, 1.25, 0.38, 0.26, 75.0),
    ("Czech Republic", "A",  33,  1712, 0, 0, 1.10, 1.15, 0.35, 0.30, 120.0),
    # Group B
    ("Canada", "B",  30,  1767, 0, 0, 1.15, 1.20, 0.36, 0.27, 90.0),
    ("Bosnia-Herzegovina", "B",  40,  1616, 0, 0, 0.90, 1.35, 0.30, 0.25, 220.0),
    ("Qatar", "B",  48,  1447, 0, 0, 0.85, 1.45, 0.28, 0.22, 250.0),
    ("Switzerland", "B",  19,  1865, 0, 0, 1.35, 1.10, 0.40, 0.32, 55.0),
    # Group C
    ("Brazil", "C",   6,  1978, 5, 7, 1.95, 0.85, 0.68, 0.18, 9.5),
    ("Morocco", "C",   7,  1840, 0, 0, 1.30, 0.95, 0.45, 0.30, 45.0),
    ("Haiti", "C",  45,  1536, 0, 0, 0.70, 1.60, 0.24, 0.20, 400.0),
    ("Scotland", "C",  26,  1794, 0, 0, 1.10, 1.20, 0.35, 0.28, 140.0),
    # Group D
    ("United States", "D",  17,  1780, 0, 0, 1.30, 1.15, 0.40, 0.28, 55.0),
    ("Paraguay", "D",  28,  1780, 0, 0, 1.05, 1.25, 0.34, 0.30, 130.0),
    ("Australia", "D",  24,  1839, 0, 0, 1.20, 1.20, 0.37, 0.27, 80.0),
    ("Turkey", "D",  23,  1849, 0, 0, 1.00, 1.20, 0.33, 0.30, 150.0),
    # Group E
    ("Germany", "E",  10,  1939, 4, 8, 1.85, 0.90, 0.65, 0.20, 14.0),
    ("Curaçao", "E",  49,  1427, 0, 0, 0.75, 1.55, 0.25, 0.22, 380.0),
    ("Ivory Coast", "E",  36,  1695, 0, 0, 1.15, 1.25, 0.36, 0.27, 110.0),
    ("Ecuador", "E",  21,  1938, 0, 0, 1.05, 1.20, 0.33, 0.28, 145.0),
    # Group F
    ("Netherlands", "F",   8,  1944, 0, 3, 1.75, 1.00, 0.58, 0.22, 20.0),
    ("Japan", "F",  18,  1910, 0, 0, 1.40, 1.05, 0.48, 0.27, 50.0),
    ("Sweden", "F",  34,  1712, 0, 0, 1.25, 1.10, 0.42, 0.28, 95.0),
    ("Tunisia", "F",  39,  1628, 0, 0, 1.10, 1.20, 0.36, 0.26, 100.0),
    # Group G
    ("Belgium", "G",   9,  1894, 0, 0, 1.80, 0.95, 0.60, 0.22, 22.0),
    ("Egypt", "G",  35,  1696, 0, 0, 1.20, 1.15, 0.37, 0.26, 105.0),
    ("Iran", "G",  20,  1772, 0, 0, 1.15, 1.10, 0.38, 0.28, 70.0),
    ("New Zealand", "G",  44,  1562, 0, 0, 0.65, 1.70, 0.22, 0.18, 500.0),
    # Group H
    ("Spain", "H",   2,  2157, 1, 1, 2.05, 0.75, 0.72, 0.18, 4.5),
    ("Cape Verde", "H",  42,  1578, 0, 0, 0.80, 1.50, 0.27, 0.22, 300.0),
    ("Saudi Arabia", "H",  43,  1576, 0, 0, 0.90, 1.40, 0.29, 0.23, 240.0),
    ("Uruguay", "H",  16,  1892, 2, 2, 1.45, 1.00, 0.52, 0.25, 52.0),
    # Group I
    ("France", "I",   3,  2063, 2, 3, 1.90, 0.80, 0.68, 0.20, 5.0),
    ("Senegal", "I",  15,  1860, 0, 0, 1.30, 1.05, 0.44, 0.28, 60.0),
    ("Iraq", "I",  41,  1607, 0, 0, 0.90, 1.50, 0.28, 0.23, 280.0),
    ("Norway", "I",  22,  1914, 0, 0, 1.25, 1.10, 0.42, 0.27, 160.0),
    # Group J
    ("Argentina", "J",   1,  2115, 3, 6, 2.00, 0.70, 0.70, 0.19, 9.5),
    ("Algeria", "J",  29,  1772, 0, 0, 1.10, 1.20, 0.35, 0.28, 115.0),
    ("Austria", "J",  25,  1830, 0, 0, 1.30, 1.10, 0.43, 0.27, 85.0),
    ("Jordan", "J",  37,  1680, 0, 0, 0.80, 1.45, 0.26, 0.22, 290.0),
    # Group K
    ("Portugal", "K",   5,  1989, 0, 0, 1.85, 0.90, 0.62, 0.22, 8.0),
    ("DR Congo", "K",  38,  1652, 0, 0, 0.85, 1.45, 0.28, 0.23, 260.0),
    ("Uzbekistan", "K",  32,  1714, 0, 0, 0.85, 1.45, 0.27, 0.22, 270.0),
    ("Colombia", "K",  13,  1982, 0, 0, 1.55, 1.05, 0.50, 0.27, 38.0),
    # Group L
    ("England", "L",   4,  2024, 1, 1, 1.85, 0.85, 0.62, 0.22, 7.0),
    ("Croatia", "L",  11,  1912, 0, 1, 1.50, 0.98, 0.54, 0.24, 42.0),
    ("Ghana", "L",  47,  1510, 0, 0, 0.90, 1.50, 0.27, 0.23, 320.0),
    ("Panama", "L",  31,  1730, 0, 0, 0.80, 1.45, 0.26, 0.22, 290.0),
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
