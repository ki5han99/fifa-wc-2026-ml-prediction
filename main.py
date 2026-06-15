"""
main.py
FIFA World Cup 2026 — Main Entry Point
Author: Kishan Edimadakala
=============================================================
Run this file to execute the full pipeline:
  1. Build data & features
  2. Train 4 ML models
  3. Run Monte Carlo tournament simulation
  4. Print full results

Usage:
  python main.py                    # 5,000 simulations (fast)
  python main.py --sims 10000       # 10,000 simulations (recommended)
  python main.py --sims 50000       # 50,000 simulations (thorough, ~5 min)
  python main.py --live             # seed with real, live WC 2026 results
                                     # (requires FOOTBALL_DATA_ORG_KEY in .env)

Requirements:
  pip install pandas numpy scikit-learn xgboost
"""

import argparse
import time
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description="FIFA World Cup 2026 ML Predictor")
    parser.add_argument("--sims", type=int, default=5000, help="Number of Monte Carlo simulations (default: 5000)")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026)")
    parser.add_argument("--live", action="store_true",
                         help="Seed the simulation with real, live World Cup 2026 results "
                              "(requires FOOTBALL_DATA_ORG_KEY in .env)")
    args = parser.parse_args()

    print("\n" + "╔" + "═"*60 + "╗")
    print("║" + "  FIFA WORLD CUP 2026 — ML PREDICTION ENGINE".center(60) + "║")
    print("║" + "  By Kishan Edimadakala".center(60) + "║")
    print("╚" + "═"*60 + "╝\n")

    t0 = time.time()

    from simulation import run_tournament_simulation

    sim_output = run_tournament_simulation(
        n_simulations=args.sims,
        seed=args.seed,
        use_live_data=args.live
    )

    df = sim_output["results_df"]
    elapsed = time.time() - t0

    print(f"\n✅ Completed {args.sims:,} simulations in {elapsed:.1f}s")
    print("\n" + "═"*70)
    print("  FULL TOURNAMENT PREDICTION RESULTS — ALL 48 TEAMS")
    print("═"*70)
    pd.set_option("display.max_rows", 50)
    pd.set_option("display.float_format", "{:.2f}".format)
    print(df[["team","group","fifa_rank","win_probability","p_final","p_semifinal","p_quarterfinal"]].to_string(index=False))

    print("\n" + "═"*70)
    champion = df.iloc[0]
    runner = df.iloc[1]
    third = df.iloc[2]

    print(f"\n  🏆  PREDICTED CHAMPION : {champion['team']:20s} {champion['win_probability']:.1f}%")
    print(f"  🥈  Runner-up          : {runner['team']:20s} {runner['win_probability']:.1f}%")
    print(f"  🥉  3rd place          : {third['team']:20s} {third['win_probability']:.1f}%")
    print("\n" + "═"*70)

    # Model performance summary
    print("\n  ML MODEL PERFORMANCE (5-fold CV):")
    for name, result in sim_output["models_results"].items():
        print(f"  {name:22s}  Acc: {result['cv_accuracy']:.4f} ± {result['cv_accuracy_std']:.4f}  |  F1: {result['cv_f1']:.4f}")

    print("\n  Data sources: FIFA Rankings June 2026 | ELO ratings | Historical WC data | Betting odds")
    print("  Models: Logistic Regression | Random Forest | XGBoost | Neural Network (MLP)")
    print(f"  Simulations: {args.sims:,} full tournament runs\n")


if __name__ == "__main__":
    main()
