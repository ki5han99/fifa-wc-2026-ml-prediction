# FIFA World Cup 2026 — ML Prediction Engine 🏆

An end-to-end machine learning pipeline that predicts outcomes for the **2026 FIFA World Cup** (48 teams, 12 groups — the real confirmed draw). It combines feature engineering, a 4-model ensemble, and a Monte Carlo tournament simulator to estimate each team's chance of winning the tournament, reaching the final, semifinals, and beyond.

A polished, dark-themed HTML report (`FIFA_WC_2026_Prediction_Report.html`) visualizes the full results — ready to share as a standalone showcase.

---

## Overview

The project runs in three stages:

1. **Data Pipeline** — builds a feature-rich dataset for all 48 teams (FIFA rankings, ELO ratings, historical World Cup performance, scoring/conceding rates, win %, and betting market implied probabilities), then derives a composite **Strength Index** per team. A synthetic 8,000-match training dataset is generated via Poisson-distributed goal simulation, weighted by team strength.
2. **Model Training** — trains 4 classifiers (Logistic Regression, Random Forest, XGBoost, Neural Network) on the synthetic match data with 5-fold stratified cross-validation, then combines them into a CV-accuracy-weighted ensemble.
3. **Tournament Simulation** — runs a Monte Carlo simulation of the entire World Cup bracket (group stage → Round of 32 → Round of 16 → Quarterfinals → Semifinals → Final), using the ensemble to drive match outcome probabilities across thousands of simulated tournaments.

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
├── main.py              # CLI entry point — runs the full pipeline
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

Running `main.py` will:
1. Build the team feature dataset and synthetic match dataset
2. Train all 4 models with 5-fold cross-validation and print performance metrics
3. Simulate `--sims` full tournaments
4. Print the full 48-team prediction table, predicted champion/runner-up/3rd place, and model performance summary

To view the visual report, simply open `FIFA_WC_2026_Prediction_Report.html` in any browser.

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

Based on a 5,000-simulation run, the top predicted contenders:

| Rank | Team | Group | FIFA Rank | Win Probability | Reach Final | Reach Semifinal |
|------|------|-------|-----------|------------------|--------------|------------------|
| 1 | 🇪🇸 Spain | H | 1 | 19.8% | 38.2% | 62.4% |
| 2 | 🇫🇷 France | I | 3 | 16.4% | 33.1% | 57.2% |
| 3 | 🇧🇷 Brazil | C | 6 | 12.1% | 26.8% | 50.3% |
| 4 | 🇦🇷 Argentina | J | 1 | 10.3% | 23.4% | 46.1% |
| 5 | 🇩🇪 Germany | E | 3 | 8.7% | 19.6% | 41.2% |

### Model Performance (5-fold CV Accuracy)

| Model | CV Accuracy | F1 Score |
|-------|-------------|----------|
| Logistic Regression | 63.3% | 0.491 |
| XGBoost | 53.8% | 0.503 |
| Neural Network (MLP) | 52.4% | 0.496 |
| Random Forest | 51.1% | 0.481 |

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

This project is for **educational and entertainment purposes only**. Predictions are based on synthetic data, approximated ELO ratings, and simplified statistical models — they are not intended for betting or any real-world decision making.

---

## Author

**Kishan Edimadakala**
