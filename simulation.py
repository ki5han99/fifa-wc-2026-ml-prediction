"""
simulation.py
FIFA World Cup 2026 — Monte Carlo Tournament Simulator
Author: Kishan Edimadakala
=============================================================
Simulates the full 2026 FIFA World Cup bracket using Monte Carlo:
  - Group Stage (12 groups × 4 teams, round-robin)
  - Round of 32 (32 teams — top 2 per group + 8 best 3rd place)
  - Round of 16 → Quarterfinals → Semifinals → Final

Uses the weighted ensemble of all 4 ML models for every match.
Runs N simulations and aggregates win probabilities.
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

from data_pipeline import build_team_features, build_match_dataset, get_feature_columns
from models import build_models, train_and_evaluate, ensemble_predict, build_feature_vector
import live_data


# ─────────────────────────────────────────────
#  WORLD CUP 2026 BRACKET STRUCTURE
# ─────────────────────────────────────────────

GROUPS = {
    "A": ["Mexico", "South Africa", "South Korea", "Czech Republic"],
    "B": ["Canada", "Bosnia-Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}


def simulate_match(
    home: str, away: str,
    models_results: dict,
    team_df: pd.DataFrame,
    feat_cols: list,
    classes: np.ndarray,
    rng: np.random.Generator,
    neutral: bool = True
) -> str:
    """
    Simulate a single match. Returns winner's name.
    In knockout stage: no draws allowed (resolved via penalty shootout probability).
    """
    x = build_feature_vector(home, away, team_df, feat_cols)
    proba = ensemble_predict(models_results, x, classes)

    p_home = proba.get(1, 0.35)
    p_draw = proba.get(0, 0.25)
    p_away = proba.get(-1, 0.40)

    # Slightly reduce home advantage for neutral venues (WC is mostly neutral)
    if neutral:
        shift = p_home * 0.05
        p_home -= shift
        p_away += shift

    # Normalise
    total = p_home + p_draw + p_away
    p_home /= total; p_draw /= total; p_away /= total

    outcome = rng.choice(["home", "draw", "away"], p=[p_home, p_draw, p_away])

    if outcome == "home":
        return home
    elif outcome == "away":
        return away
    else:
        # Penalty shootout: slight edge to the stronger team
        h_str = team_df.loc[team_df["team"] == home, "strength_index"].values[0]
        a_str = team_df.loc[team_df["team"] == away, "strength_index"].values[0]
        pen_p_home = h_str / (h_str + a_str)
        return home if rng.random() < pen_p_home else away


def simulate_group_stage(
    groups: dict,
    models_results: dict,
    team_df: pd.DataFrame,
    feat_cols: list,
    classes: np.ndarray,
    rng: np.random.Generator,
    live_state: Optional[Dict[str, dict]] = None
) -> Tuple[Dict[str, str], Dict[str, str], List[dict]]:
    """
    Simulate all group stage matches (round-robin within each group).
    If `live_state` is provided (from live_data.get_group_stage_state),
    each group's standings are seeded with real completed results and
    only the remaining fixtures are simulated.
    Returns:
      - group_winners: {group_id: team}
      - group_runners_up: {group_id: team}
      - third_place_teams: list of {team, group, points, gd, gs} sorted by points desc
    """
    group_winners = {}
    group_runners_up = {}
    all_third = []

    for grp_id, teams in groups.items():
        if live_state and grp_id in live_state:
            standings = {t: dict(s) for t, s in live_state[grp_id]["standings"].items()}
            played_pairs = live_state[grp_id]["played_pairs"]
        else:
            standings = {t: {"pts": 0, "gd": 0, "gs": 0} for t in teams}
            played_pairs = set()

        # Round-robin: 6 matches (already-played pairs are skipped)
        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                t1, t2 = teams[i], teams[j]
                if frozenset((t1, t2)) in played_pairs:
                    continue
                x = build_feature_vector(t1, t2, team_df, feat_cols)
                proba = ensemble_predict(models_results, x, classes)

                p_h = proba.get(1, 0.35); p_d = proba.get(0, 0.25); p_a = proba.get(-1, 0.40)
                total = p_h + p_d + p_a
                p_h /= total; p_d /= total; p_a /= total

                outcome = rng.choice(["home", "draw", "away"], p=[p_h, p_d, p_a])

                # Simulate goals (Poisson)
                s1 = team_df.loc[team_df["team"] == t1, "strength_index"].values[0]
                s2 = team_df.loc[team_df["team"] == t2, "strength_index"].values[0]
                lambda1 = 1.3 * s1 / (s1 + s2) * 2 + 0.3
                lambda2 = 1.3 * s2 / (s1 + s2) * 2 + 0.3
                g1 = int(rng.poisson(lambda1)); g2 = int(rng.poisson(lambda2))

                # Override direction to match simulated outcome
                if outcome == "home" and g1 <= g2:
                    g1 = g2 + 1
                elif outcome == "away" and g2 <= g1:
                    g2 = g1 + 1
                elif outcome == "draw":
                    g2 = g1

                if outcome == "home":
                    standings[t1]["pts"] += 3
                elif outcome == "away":
                    standings[t2]["pts"] += 3
                else:
                    standings[t1]["pts"] += 1
                    standings[t2]["pts"] += 1

                standings[t1]["gd"] += g1 - g2
                standings[t2]["gd"] += g2 - g1
                standings[t1]["gs"] += g1
                standings[t2]["gs"] += g2

        # Sort by pts → gd → gs → strength
        sorted_teams = sorted(
            standings.items(),
            key=lambda x: (
                x[1]["pts"], x[1]["gd"], x[1]["gs"],
                team_df.loc[team_df["team"] == x[0], "strength_index"].values[0]
            ),
            reverse=True
        )

        group_winners[grp_id] = sorted_teams[0][0]
        group_runners_up[grp_id] = sorted_teams[1][0]
        third = sorted_teams[2]
        all_third.append({
            "team": third[0], "group": grp_id,
            "pts": third[1]["pts"], "gd": third[1]["gd"], "gs": third[1]["gs"]
        })

    # Best 8 third-place teams
    all_third_sorted = sorted(
        all_third,
        key=lambda x: (x["pts"], x["gd"], x["gs"]),
        reverse=True
    )
    best_third = [t["team"] for t in all_third_sorted[:8]]

    return group_winners, group_runners_up, best_third


def simulate_knockout(
    r32_teams: List[str],
    models_results: dict,
    team_df: pd.DataFrame,
    feat_cols: list,
    classes: np.ndarray,
    rng: np.random.Generator
) -> Tuple[str, dict]:
    """
    Simulate knockout rounds from R32 → Final.
    Returns the champion and a dict of round-by-round results.
    """
    rounds = {
        "Round of 32": [],
        "Round of 16": [],
        "Quarterfinals": [],
        "Semifinals": [],
        "Final": [],
    }
    current_round = list(r32_teams)

    round_names = ["Round of 32", "Round of 16", "Quarterfinals", "Semifinals", "Final"]
    for rnd_name in round_names:
        next_round = []
        for i in range(0, len(current_round), 2):
            if i + 1 < len(current_round):
                t1, t2 = current_round[i], current_round[i + 1]
                winner = simulate_match(t1, t2, models_results, team_df, feat_cols, classes, rng, neutral=True)
                rounds[rnd_name].append({"match": f"{t1} vs {t2}", "winner": winner})
                next_round.append(winner)
        current_round = next_round

    champion = current_round[0] if current_round else "Unknown"
    return champion, rounds


def run_tournament_simulation(
    n_simulations: int = 10000,
    seed: int = 2026,
    use_live_data: bool = False
) -> dict:
    """
    Run the full Monte Carlo simulation.
    If `use_live_data` is True, fetches real World Cup 2026 group-stage
    results (via live_data.py) and seeds the simulation with them —
    only fixtures that haven't been played yet are simulated.
    Returns aggregated win probabilities and stage-by-stage reach rates.
    """
    print(f"\n{'='*60}")
    print(f"  Running {n_simulations:,} Monte Carlo tournament simulations")
    print(f"{'='*60}")

    live_state = None
    if use_live_data:
        print("\n[0/3] Fetching live World Cup 2026 results...")
        live_state = live_data.get_group_stage_state(GROUPS)
        played = sum(len(v["played_pairs"]) for v in live_state.values())
        if played:
            print(f"    {played} group-stage match(es) already played — seeding simulation with real results")
        else:
            print("    No completed matches found / live data unavailable — simulating from scratch")

    # Prepare data & models
    team_df = build_team_features()
    match_df = build_match_dataset(team_df, n_synthetic=8000)
    feat_cols = get_feature_columns()
    X = match_df[feat_cols].values
    y = match_df["result"].values
    classes = np.array([-1, 0, 1])

    print("\n[1/3] Training ML models...")
    raw_models = build_models()
    models_results = train_and_evaluate(raw_models, X, y, cv_folds=5)

    print(f"\n[2/3] Simulating {n_simulations:,} tournaments...")
    rng = np.random.default_rng(seed)

    # Counters
    all_teams = [t for teams in GROUPS.values() for t in teams]
    win_counts = defaultdict(int)
    stage_counts = {
        "Group Stage Exit": defaultdict(int),
        "Round of 32": defaultdict(int),
        "Round of 16": defaultdict(int),
        "Quarterfinals": defaultdict(int),
        "Semifinals": defaultdict(int),
        "Final": defaultdict(int),
        "Champion": defaultdict(int),
    }

    for sim_i in range(n_simulations):
        if (sim_i + 1) % 1000 == 0:
            print(f"    Simulation {sim_i+1:>6,} / {n_simulations:,}  ({(sim_i+1)/n_simulations*100:.0f}%)")

        # Group stage
        g_winners, g_runners, best_third = simulate_group_stage(
            GROUPS, models_results, team_df, feat_cols, classes, rng, live_state=live_state
        )

        # Build R32 bracket (32 teams: 24 group qualifiers + 8 best 3rd)
        qualifiers = list(g_winners.values()) + list(g_runners.values()) + best_third

        # Track group exits
        for t in all_teams:
            if t not in qualifiers:
                stage_counts["Group Stage Exit"][t] += 1

        # Simulate knockout
        champion, knockout_rounds = simulate_knockout(
            qualifiers, models_results, team_df, feat_cols, classes, rng
        )

        win_counts[champion] += 1
        stage_counts["Champion"][champion] += 1

        # Track stage progression
        for rnd_name, matches in knockout_rounds.items():
            for m in matches:
                stage_counts[rnd_name][m["winner"]] += 1

    print("\n[3/3] Aggregating results...")

    # Build results DataFrame
    rows = []
    for team in all_teams:
        group = team_df.loc[team_df["team"] == team, "group"].values[0]
        rank = team_df.loc[team_df["team"] == team, "fifa_rank"].values[0]
        elo = team_df.loc[team_df["team"] == team, "elo_rating"].values[0]
        strength = team_df.loc[team_df["team"] == team, "strength_index"].values[0]
        rows.append({
            "team": team,
            "group": group,
            "fifa_rank": rank,
            "elo_rating": elo,
            "strength_index": round(strength, 4),
            "win_probability": round(win_counts[team] / n_simulations * 100, 2),
            "p_final": round(stage_counts["Final"][team] / n_simulations * 100, 2),
            "p_semifinal": round(stage_counts["Semifinals"][team] / n_simulations * 100, 2),
            "p_quarterfinal": round(stage_counts["Quarterfinals"][team] / n_simulations * 100, 2),
            "p_round16": round(stage_counts["Round of 16"][team] / n_simulations * 100, 2),
            "p_round32": round(stage_counts["Round of 32"][team] / n_simulations * 100, 2),
            "p_group_exit": round(stage_counts["Group Stage Exit"][team] / n_simulations * 100, 2),
        })

    results_df = pd.DataFrame(rows).sort_values("win_probability", ascending=False).reset_index(drop=True)

    return {
        "results_df": results_df,
        "models_results": models_results,
        "team_df": team_df,
        "n_simulations": n_simulations,
        "classes": classes,
    }


if __name__ == "__main__":
    sim_output = run_tournament_simulation(n_simulations=5000)
    df = sim_output["results_df"]

    print("\n" + "=" * 65)
    print("  TOP 15 WORLD CUP 2026 WINNER PREDICTIONS")
    print("=" * 65)
    top15 = df.head(15)[["team", "group", "fifa_rank", "win_probability", "p_final", "p_semifinal"]]
    print(top15.to_string(index=False))

    print(f"\n🏆  PREDICTED WINNER: {df.iloc[0]['team']} ({df.iloc[0]['win_probability']:.1f}%)")
    print(f"🥈  Runner-up odds:   {df.iloc[1]['team']} ({df.iloc[1]['win_probability']:.1f}%)")
    print(f"🥉  Third place odds: {df.iloc[2]['team']} ({df.iloc[2]['win_probability']:.1f}%)")
