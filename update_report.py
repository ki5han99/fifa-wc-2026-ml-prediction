"""
update_report.py
FIFA World Cup 2026 — Live Report Refresh
=============================================================
On-demand refresh: pulls live World Cup 2026 results, re-runs
the Monte Carlo simulation seeded with those real results, and
regenerates the top-20 predictions table + winner podium inside
FIFA_WC_2026_Prediction_Report.html.

Usage:
  python update_report.py --sims 10000
"""

import argparse
import re

from simulation import run_tournament_simulation

REPORT_FILE = "FIFA_WC_2026_Prediction_Report.html"

MEDALS = {1: "🥇", 2: "🥈", 3: "🥉"}


def build_predictions_js(results_df, top_n: int = 20) -> str:
    rows = []
    for i, row in results_df.head(top_n).iterrows():
        rows.append(
            f'  {{rank:{i+1}, team:"{row.team}", group:"{row.group}", '
            f'fifaRank:{int(row.fifa_rank)}, elo:{int(row.elo_rating)}, '
            f'winProb:{row.win_probability}, pFinal:{row.p_final}, '
            f'pSF:{row.p_semifinal}, strength:{row.strength_index}}},'
        )
    return "const predictions = [\n" + "\n".join(rows) + "\n];"


def replace_predictions(html: str, results_df) -> str:
    new_block = build_predictions_js(results_df)
    return re.sub(r"const predictions = \[.*?\];", new_block, html, flags=re.DOTALL)


def replace_podium(html: str, results_df) -> str:
    for podium_rank in (1, 2, 3):
        row = results_df.iloc[podium_rank - 1]
        medal = MEDALS[podium_rank]
        pattern = (
            rf'(<div class="podium-block podium-{podium_rank}">\s*'
            rf'<div class="podium-medal">).*?(</div>\s*'
            rf'<div class="podium-team">).*?(</div>\s*'
            rf'<div class="podium-prob">).*?(</div>\s*'
            rf'<div class="podium-rank">).*?(</div>)'
        )
        replacement = (
            rf'\g<1>{medal}\g<2>{row.team}\g<3>{row.win_probability}%'
            rf'\g<4>FIFA Rank #{int(row.fifa_rank)} · Group {row.group}\g<5>'
        )
        html = re.sub(pattern, replacement, html, flags=re.DOTALL)
    return html


def fix_bar_normalization(html: str) -> str:
    return re.sub(
        r"const barW = Math\.round\(r\.winProb / [\d.]+ \* 100\);",
        "const barW = Math.round(r.winProb / predictions[0].winProb * 100);",
        html,
    )


def main():
    parser = argparse.ArgumentParser(description="Refresh the WC 2026 HTML report with live data")
    parser.add_argument("--sims", type=int, default=10000, help="Number of Monte Carlo simulations")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    args = parser.parse_args()

    sim_output = run_tournament_simulation(n_simulations=args.sims, seed=args.seed, use_live_data=True)
    results_df = sim_output["results_df"]

    with open(REPORT_FILE) as f:
        html = f.read()

    html = replace_predictions(html, results_df)
    html = replace_podium(html, results_df)
    html = fix_bar_normalization(html)

    with open(REPORT_FILE, "w") as f:
        f.write(html)

    top3 = results_df.head(3)
    print(f"\n✅ Updated {REPORT_FILE}")
    print(f"   🏆 {top3.iloc[0].team} ({top3.iloc[0].win_probability}%)")
    print(f"   🥈 {top3.iloc[1].team} ({top3.iloc[1].win_probability}%)")
    print(f"   🥉 {top3.iloc[2].team} ({top3.iloc[2].win_probability}%)")


if __name__ == "__main__":
    main()
