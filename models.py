"""
models.py
FIFA World Cup 2026 — ML Model Suite
Author: Kishan Edimadakala
=============================================================
Trains and evaluates 4 machine learning models:
  1. Logistic Regression      — interpretable baseline
  2. Random Forest            — ensemble, handles non-linearity
  3. XGBoost                  — gradient boosting, state-of-the-art tabular
  4. Neural Network (MLP)     — deep learning baseline

Each model predicts match outcomes: 1 (home win), 0 (draw), -1 (away win)
Outputs: per-model metrics + ensemble win probability for each team.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    log_loss, f1_score, roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    print("[Warning] XGBoost not installed. Falling back to GradientBoostingClassifier.")
    from sklearn.ensemble import GradientBoostingClassifier
    XGBOOST_AVAILABLE = False

from data_pipeline import build_team_features, build_match_dataset, get_feature_columns

# Label encoder for XGBoost (requires 0-indexed classes)
_label_map = {-1: 0, 0: 1, 1: 2}
_label_unmap = {0: -1, 1: 0, 2: 1}


# ─────────────────────────────────────────────
#  MODEL DEFINITIONS
# ─────────────────────────────────────────────

def build_models() -> dict:
    """Instantiate all 4 models with tuned hyperparameters."""
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=1.0, max_iter=1000, multi_class="multinomial",
            solver="lbfgs", random_state=42
        ))
    ])

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_split=10,
        min_samples_leaf=4, max_features="sqrt",
        class_weight="balanced", random_state=42, n_jobs=-1
    )

    if XGBOOST_AVAILABLE:
        from sklearn.pipeline import Pipeline as _Pipeline
        from sklearn.preprocessing import FunctionTransformer
        # XGBoost needs 0-indexed labels; wrap with a label-remapping pipeline
        class XGBLabelWrapper:
            """Thin wrapper that remaps {-1,0,1} → {0,1,2} for XGBoost."""
            def __init__(self, xgb_model):
                self.xgb_model = xgb_model
            def fit(self, X, y):
                y_mapped = np.array([_label_map[yi] for yi in y])
                self.xgb_model.fit(X, y_mapped)
                return self
            def predict(self, X):
                raw = self.xgb_model.predict(X)
                return np.array([_label_unmap[int(r)] for r in raw])
            def predict_proba(self, X):
                return self.xgb_model.predict_proba(X)
            def get_params(self, deep=True):
                return self.xgb_model.get_params(deep=deep)
            def set_params(self, **params):
                self.xgb_model.set_params(**params); return self

        _xgb_core = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, gamma=1,
            min_child_weight=5,
            eval_metric="mlogloss", random_state=42, n_jobs=-1
        )
        xgb = XGBLabelWrapper(_xgb_core)
    else:
        from sklearn.ensemble import GradientBoostingClassifier
        xgb = GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42
        )

    nn = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu", solver="adam",
            alpha=0.001, batch_size=64,
            learning_rate="adaptive", max_iter=500,
            early_stopping=True, validation_fraction=0.1,
            random_state=42
        ))
    ])

    return {"Logistic Regression": lr, "Random Forest": rf, "XGBoost": xgb, "Neural Network": nn}


# ─────────────────────────────────────────────
#  TRAINING & EVALUATION
# ─────────────────────────────────────────────

def train_and_evaluate(models: dict, X: np.ndarray, y: np.ndarray, cv_folds: int = 5) -> dict:
    """
    Train all models with cross-validation and return per-model metrics.
    Also fits each model on the full training set for simulation use.
    """
    results = {}
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    for name, model in models.items():
        print(f"\n{'─'*50}")
        print(f"  Training: {name}")
        print(f"{'─'*50}")

        # XGBLabelWrapper: sklearn CV can't clone it easily; do manual CV
        if hasattr(model, 'xgb_model'):
            # Manual k-fold for XGBoost wrapper
            cv_acc_list, cv_f1_list = [], []
            for train_idx, val_idx in skf.split(X, y):
                import copy
                m_copy = copy.deepcopy(model)
                m_copy.fit(X[train_idx], y[train_idx])
                y_val_pred = m_copy.predict(X[val_idx])
                cv_acc_list.append(accuracy_score(y[val_idx], y_val_pred))
                cv_f1_list.append(f1_score(y[val_idx], y_val_pred, average="weighted", zero_division=0))
            cv_scores = np.array(cv_acc_list)
            cv_f1 = np.array(cv_f1_list)
        else:
            cv_scores = cross_val_score(model, X, y, cv=skf, scoring="accuracy", n_jobs=-1)
            cv_f1 = cross_val_score(model, X, y, cv=skf, scoring="f1_weighted", n_jobs=-1)

        print(f"  CV Accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"  CV F1 Score : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")

        # Full-data fit (for simulation)
        model.fit(X, y)
        y_pred = model.predict(X)
        train_acc = accuracy_score(y, y_pred)

        print(f"  Train Acc   : {train_acc:.4f}")
        print(classification_report(y, y_pred, target_names=["Away Win", "Draw", "Home Win"], zero_division=0))

        results[name] = {
            "model": model,
            "cv_accuracy": float(cv_scores.mean()),
            "cv_accuracy_std": float(cv_scores.std()),
            "cv_f1": float(cv_f1.mean()),
            "cv_f1_std": float(cv_f1.std()),
            "train_accuracy": float(train_acc),
            "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        }

    return results


# ─────────────────────────────────────────────
#  PREDICTION FUNCTION
# ─────────────────────────────────────────────

def predict_match_proba(model, home_features: np.ndarray, classes: np.ndarray) -> dict:
    """
    Returns probabilities for {away_win, draw, home_win} from a fitted model.
    classes = [-1, 0, 1]
    XGBLabelWrapper returns proba in order [0,1,2] → remap to [-1,0,1].
    """
    try:
        proba = model.predict_proba(home_features.reshape(1, -1))[0]
        if hasattr(model, 'xgb_model'):
            # XGB returns proba for classes [0,1,2] = [away,draw,home]
            return {-1: proba[0], 0: proba[1], 1: proba[2]}
        return dict(zip(classes, proba))
    except AttributeError:
        pred = model.predict(home_features.reshape(1, -1))[0]
        out = {c: 0.05 for c in classes}
        out[pred] = 0.90
        return out


def ensemble_predict(models_results: dict, X_match: np.ndarray, classes: np.ndarray) -> dict:
    """
    Weighted ensemble: weights based on each model's CV accuracy.
    Returns averaged probability dict.
    """
    weights = {n: r["cv_accuracy"] for n, r in models_results.items()}
    total_w = sum(weights.values())

    combined = {c: 0.0 for c in classes}
    for name, result in models_results.items():
        proba = predict_match_proba(result["model"], X_match, classes)
        w = weights[name] / total_w
        for c in classes:
            combined[c] += w * proba.get(c, 0.0)

    return combined


def build_feature_vector(home: str, away: str, team_df: pd.DataFrame, feat_cols: list) -> np.ndarray:
    """Build a feature vector for a head-to-head match."""
    home_row = team_df[team_df["team"] == home].iloc[0]
    away_row = team_df[team_df["team"] == away].iloc[0]

    return np.array([
        home_row["elo_rating"] - away_row["elo_rating"],           # elo_diff
        home_row["strength_index"] - away_row["strength_index"],   # strength_diff
        home_row["fifa_rank"] - away_row["fifa_rank"],             # rank_diff
        home_row["win_pct"],                                        # home_win_pct
        away_row["win_pct"],                                        # away_win_pct
        home_row["goal_diff_rate"],                                 # home_goal_diff
        away_row["goal_diff_rate"],                                 # away_goal_diff
        home_row["strength_index"],                                 # home_strength
        away_row["strength_index"],                                 # away_strength
        home_row["elo_rating"],                                     # home_elo
        away_row["elo_rating"],                                     # away_elo
    ])


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  FIFA World Cup 2026 — ML Model Training Suite")
    print("=" * 60)

    # Build dataset
    team_df = build_team_features()
    match_df = build_match_dataset(team_df, n_synthetic=8000)
    feat_cols = get_feature_columns()

    X = match_df[feat_cols].values
    y = match_df["result"].values
    classes = np.array([-1, 0, 1])  # away win, draw, home win

    print(f"\nDataset: {X.shape[0]} matches × {X.shape[1]} features")
    print(f"Class balance: {dict(zip(*np.unique(y, return_counts=True)))}")

    # Train
    models = build_models()
    results = train_and_evaluate(models, X, y, cv_folds=5)

    # Summary table
    print("\n" + "=" * 60)
    print("  MODEL PERFORMANCE SUMMARY")
    print("=" * 60)
    summary_rows = []
    for name, r in results.items():
        summary_rows.append({
            "Model": name,
            "CV Accuracy": f"{r['cv_accuracy']:.4f} ± {r['cv_accuracy_std']:.4f}",
            "CV F1": f"{r['cv_f1']:.4f} ± {r['cv_f1_std']:.4f}",
            "Train Acc": f"{r['train_accuracy']:.4f}",
        })
    print(pd.DataFrame(summary_rows).to_string(index=False))

    # Quick sanity check
    print("\n── Sample prediction: France vs Argentina ──")
    x_vec = build_feature_vector("France", "Argentina", team_df, feat_cols)
    ens_proba = ensemble_predict(results, x_vec, classes)
    print(f"  Away win (ARG) : {ens_proba.get(-1, 0):.3f}")
    print(f"  Draw           : {ens_proba.get(0, 0):.3f}")
    print(f"  Home win (FRA) : {ens_proba.get(1, 0):.3f}")
