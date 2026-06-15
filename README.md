# FIFA World Cup 2026 — ML Prediction Engine 🏆

An end-to-end machine learning pipeline that predicts outcomes for the **2026 FIFA World Cup** (48 teams, 12 groups — the real confirmed draw). It combines feature engineering, a 4-model ensemble, and a Monte Carlo tournament simulator to estimate each team's chance of winning the tournament, reaching the final, semifinals, and beyond.

A polished, dark-themed HTML report (`FIFA_WC_2026_Prediction_Report.html`) visualizes the full results — ready to share as a standalone showcase.

---

## Overview

The project runs in three stages:

1. **Data Pipeline** — builds a feature-rich dataset for all 48 teams (FIFA rankings, ELO ratings, historical World Cup performance, scoring/conceding rates, win %, and betting market implied probabilities), then derives a composite **Strength Index** per team. A synthetic 8,000-match training dataset is generated via Poisson-distributed goal simulation, weighted by team strength.
2. **Model Training** — trains 4 classifiers (Logistic Regression, Random Forest, XGBoost, Neural Network) on the synthetic match data with 5-fold stratified cross-validation, then combines them into a CV-accuracy-weighted ensemble.
3. **Tournament Simulation** — runs a Monte Carlo simulation of the entire World Cup bracket (group stage → Round of 32 → Round of 16 → Quarterfinals → Semifinals → Final), using the ensemble to drive match outcome probabilities across thousands of simulated tournaments.

Optionally, a **live data mode** (`--live`) pulls real, in-progress World Cup 2026 results so the simulation is seeded with actual completed matches and only simulates what's left to be played.

---

## Data Sources

| Field | Source |
|-------|--------|
| FIFA World Ranking | Official FIFA/Coca-Cola Men's World Ranking (verified top 20, 11 Jun 2026); remaining teams ordered by live Elo rank |
| ELO Rating | [eloratings.net](https://www.eloratings.net/) World Football Elo Ratings (live) |
| WC Titles / Finals | Historical record (official FIFA World Cup results) |
| Group Draw | Real confirmed FIFA World Cup 2026 draw (48 teams, 12 groups) |
| Live Scores / Standings | [football-data.org](https://www.football-data.org/) API (`--live` mode) |
| Goal averages, win/draw %, betting odds | Estimated baseline figures (not yet sourced from a live odds/stats feed) |

---

## Features

- ✅ Real 2026 World Cup draw — 48 teams across 12 groups (A–L)
- ✅ Feature engineering: ELO ratings, FIFA rankings, historical titles/finals, goal differential, win/draw %, betting odds → implied probability
- ✅ Composite **Strength Index** combining all signals into a single per-team score
- ✅ Synthetic match dataset generation via Poisson goal simulation
- ✅ 4-model ML ensemble (Logistic Regression, Random Forest, XGBoost, Neural Network) with 5-fold CV
- ✅ Weighted ensemble prediction (`ensemble_predict`) for any head-to-head matchup
- ✅ Full Monte Carlo tournament simulator: group stage round-robin → 8 best third-place teams → knockout rounds with penalty-shootout tiebreaks
- ✅ Aggregated win % and stage-reach % (Final, Semifinal, Quarterfinal, Round of 16, Round of 32, Group Stage exit) for every team
- ✅ Standalone interactive HTML report with charts, group breakdowns, and a predicted bracket

---

## Project Structure

```
.
├── data_pipeline.py    # Team features, strength index, synthetic match dataset
├── models.py           # 4 ML models, training/eval, ensemble prediction
├── simulation.py        # Monte Carlo tournament simulator (group + knockout)
├── live_data.py          # Live World Cup 2026 results (football-data.org)
├── main.py              # CLI entry point — runs the full pipeline
├── update_report.py      # Refreshes the HTML report with live-seeded predictions
├── FIFA_WC_2026_Prediction_Report.html  # Standalone results dashboard
└── requirements.txt
```

---

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/fifa-wc-2026-ml-prediction.git
cd fifa-wc-2026-ml-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python main.py --sims 10000
```

| Flag | Default | Description |
|------|---------|-------------|
| `--sims` | `5000` | Number of Monte Carlo tournament simulations |
| `--seed` | `2026` | Random seed for reproducibility |
| `--live` | off | Seed the simulation with real, live World Cup 2026 results (see [Live Data Mode](#live-data-mode)) |

Running `main.py` will:
1. Build the team feature dataset and synthetic match dataset
2. Train all 4 models with 5-fold cross-validation and print performance metrics
3. Simulate `--sims` full tournaments
4. Print the full 48-team prediction table, predicted champion/runner-up/3rd place, and model performance summary

To view the visual report, simply open `FIFA_WC_2026_Prediction_Report.html` in any browser.

---

## Live Data Mode

While the 2026 World Cup is underway, the pipeline can pull real match results and standings from the [football-data.org](https://www.football-data.org/) API and seed the simulation with them — already-played group matches are locked in with their real scores, and only the remaining fixtures are simulated.

**Setup:**
1. Get a free API key from [football-data.org](https://www.football-data.org/client/register)
2. Create a `.env` file in the project root (already gitignored):
   ```
   FOOTBALL_DATA_ORG_KEY=your_key_here
   ```

**Usage:**
```bash
# Print live-seeded predictions to the console
python main.py --live --sims 10000

# Refresh the HTML report's top-20 table and podium with live-seeded predictions
python update_report.py --sims 10000
```

`live_data.py` can also be run standalone to print the current group-stage standings:
```bash
python live_data.py
```

> Note: live mode currently re-seeds the **group stage** only. The predicted knockout bracket and group qualification markers in the HTML report remain illustrative.

---

## Model Descriptions

| Model | Role |
|-------|------|
| **Logistic Regression** | Interpretable multinomial baseline (scaled features) |
| **Random Forest** | 300-tree ensemble with class balancing, captures non-linear interactions |
| **XGBoost** | Gradient-boosted trees (300 estimators), wrapped with a 0-indexed label remapper for the `{-1, 0, 1}` outcome space |
| **Neural Network** | MLP with 128→64→32 hidden layers, adaptive learning rate, early stopping |

Each model predicts match outcome probabilities for **away win (-1)**, **draw (0)**, and **home win (1)**. The final **ensemble** averages each model's probabilities, weighted by its cross-validated accuracy.

---

## Tournament Simulation Logic

- **Group Stage**: round-robin (6 matches per group), outcomes drawn from ensemble probabilities, goals simulated via Poisson distributions tied to each team's strength index. Standings ranked by points → goal difference → goals scored → strength index.
- **Knockout Bracket**: top 2 from each group + the 8 best third-place teams form the Round of 32. Each round (R32 → R16 → QF → SF → Final) is simulated head-to-head; draws are resolved via a penalty-shootout probability weighted by strength index.
- **Aggregation**: across all simulations, the engine tracks each team's championship rate and probability of reaching every stage (Final, Semifinal, Quarterfinal, Round of 16, Round of 32, or exiting in the group stage).

---

## Sample Results

Based on a 2,000-simulation run (live-seeded with real, in-progress World Cup 2026 group-stage results), the top predicted contenders:

| Rank | Team | Group | FIFA Rank | Win Probability | Reach Final | Reach Semifinal |
|------|------|-------|-----------|------------------|--------------|------------------|
| 1 | 🇦🇷 Argentina | J | 1 | 14.8% | 14.8% | 23.6% |
| 2 | 🇪🇸 Spain | H | 2 | 14.6% | 14.6% | 20.6% |
| 3 | 🇫🇷 France | I | 3 | 9.3% | 9.3% | 14.0% |
| 4 | 🏴 England | L | 4 | 8.2% | 8.2% | 13.6% |
| 5 | 🇧🇷 Brazil | C | 6 | 6.9% | 6.9% | 11.5% |

### Model Performance (5-fold CV Accuracy)

| Model | CV Accuracy | F1 Score |
|-------|-------------|----------|
| Logistic Regression | 60.5% | 0.459 |
| XGBoost | 60.2% | 0.472 |
| Neural Network (MLP) | 60.5% | 0.458 |
| Random Forest | 42.4% | 0.447 |

*Results will vary slightly with different `--sims` and `--seed` values.*

---

## Tech Stack

- **Python 3**
- [pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/) — data manipulation and Poisson-based match simulation
- [scikit-learn](https://scikit-learn.org/) — Logistic Regression, Random Forest, MLP, cross-validation, metrics
- [XGBoost](https://xgboost.readthedocs.io/) — gradient boosting classifier
- [Chart.js](https://www.chartjs.org/) — interactive charts in the HTML report

---

## Disclaimer

This project is for **educational and entertainment purposes only**. While team rankings and ELO ratings are real, match outcomes are driven by a synthetic training dataset and simplified statistical models — predictions are not intended for betting or any real-world decision making.

---

## Author

**Kishan Edimadakala**
