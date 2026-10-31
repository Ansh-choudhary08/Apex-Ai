"""Model training module: Logistic Regression, Random Forest, and XGBoost.

XGBoost hyperparameters are found via Optuna (25 trials, 5-fold stratified CV
on the training partition only).  No validation or test data touches any fitting
step until the final XGBoost early-stopping callback, which is explicitly an
accepted exception: early stopping only controls *when* to stop adding trees; it
does not allow val statistics to leak into the feature-transformation pipeline.

All three trained pipelines (preprocessor + classifier) are saved with joblib.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features.build_features import load_preprocessor
from src.utils import load_config, set_seed, setup_logger

logger = setup_logger("src.models.train")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------------------------

def train_logistic_regression(
    X_train_t: np.ndarray,
    y_train: np.ndarray,
    lr_preprocessor: Pipeline,
    config: dict[str, Any],
    seed: int = 42,
) -> Pipeline:
    """Fit a balanced Logistic Regression on pre-transformed training data and
    wrap with the fitted LR preprocessor into a single serving Pipeline.

    Args:
        X_train_t: Training features already transformed by lr_preprocessor.
        y_train: Binary target array.
        lr_preprocessor: Fitted LR preprocessing Pipeline (sentinel → scale).
        config: Project config dictionary.
        seed: Random seed.

    Returns:
        Serving Pipeline (lr_preprocessor → LogisticRegression).
    """
    lr_cfg = config.get("models", {}).get("logistic_regression", {})
    clf = LogisticRegression(
        penalty=lr_cfg.get("penalty", "l2"),
        C=lr_cfg.get("C", 0.1),
        solver=lr_cfg.get("solver", "lbfgs"),
        max_iter=lr_cfg.get("max_iter", 1000),
        class_weight=lr_cfg.get("class_weight", "balanced"),
        random_state=seed,
    )
    logger.info("Fitting Logistic Regression on %d training rows …", len(X_train_t))
    clf.fit(X_train_t, y_train)
    logger.info("LR training complete.")

    return Pipeline([("preprocessor", lr_preprocessor), ("classifier", clf)])


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------

def train_random_forest(
    X_train_t: np.ndarray,
    y_train: np.ndarray,
    tree_preprocessor: Pipeline,
    config: dict[str, Any],
    seed: int = 42,
) -> Pipeline:
    """Fit a balanced Random Forest on pre-transformed training data and
    wrap with the tree preprocessor into a serving Pipeline.

    Args:
        X_train_t: Training features already transformed by tree_preprocessor.
        y_train: Binary target array.
        tree_preprocessor: Fitted tree preprocessing Pipeline.
        config: Project config dictionary.
        seed: Random seed.

    Returns:
        Serving Pipeline (tree_preprocessor → RandomForestClassifier).
    """
    rf_cfg = config.get("models", {}).get("random_forest", {})
    clf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=50,
        class_weight=rf_cfg.get("class_weight", "balanced_subsample"),
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )
    logger.info("Fitting Random Forest (300 trees) on %d rows …", len(X_train_t))
    clf.fit(X_train_t, y_train)
    logger.info("RF training complete.")

    return Pipeline([("preprocessor", tree_preprocessor), ("classifier", clf)])


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------

def _optuna_objective(
    trial: optuna.Trial,
    X_train_t: np.ndarray,
    y_train: np.ndarray,
    scale_pos_weight: float,
    seed: int,
) -> float:
    """Optuna objective: maximise mean 5-fold stratified CV ROC-AUC on
    pre-transformed training data only.  No validation data is used here.

    Args:
        trial: Optuna trial object.
        X_train_t: Transformed training feature matrix.
        y_train: Binary target vector.
        scale_pos_weight: Negative-to-positive class ratio.
        seed: Random seed for reproducibility.

    Returns:
        Mean 5-fold stratified CV ROC-AUC (higher is better).
    """
    params: dict[str, Any] = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 250),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "gamma": trial.suggest_float("gamma", 0.0, 2.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
    }

    clf = XGBClassifier(
        **params,
        learning_rate=0.03,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        eval_metric="auc",
        random_state=seed,
        n_jobs=-1,
        verbosity=0,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_score(clf, X_train_t, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
    return float(scores.mean())


def tune_xgboost_optuna(
    X_train_t: np.ndarray,
    y_train: np.ndarray,
    scale_pos_weight: float,
    n_trials: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Optuna TPE search for XGBoost hyperparameters.

    All optimisation is performed exclusively on ``X_train_t`` (training data
    already transformed by the fitted tree preprocessor).

    Args:
        X_train_t: Pre-transformed training features.
        y_train: Binary target array.
        scale_pos_weight: Negative / positive class ratio.
        n_trials: Number of Optuna trials.
        seed: Random seed.

    Returns:
        Dictionary of best hyperparameters found.
    """
    logger.info(
        "Starting Optuna search: %d trials, 5-fold CV (train partition only) …",
        n_trials,
    )
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        lambda trial: _optuna_objective(trial, X_train_t, y_train, scale_pos_weight, seed),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    logger.info(
        "Optuna finished. Best CV ROC-AUC: %.5f  Best params: %s",
        study.best_value, study.best_params,
    )
    return study.best_params


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------

def train_xgboost(
    X_train_t: np.ndarray,
    y_train: np.ndarray,
    X_val_t: np.ndarray,
    y_val: np.ndarray,
    tree_preprocessor: Pipeline,
    config: dict[str, Any],
    seed: int = 42,
    n_optuna_trials: int = 25,
) -> tuple[Pipeline, dict[str, Any]]:
    """Tune and train XGBoost with early stopping on the validation set.

    Phase 1 – Optuna (train CV only, 25 trials):
        Finds optimal tree structure, regularisation, and sampling params.
    Phase 2 – Final model (train → early stop on val AUC):
        Retrains with best params from Optuna; validation AUC drives early stopping.
        NOTE: using val AUC for early stopping is an accepted deviation from
        strict leakage isolation because it controls only *n_estimators* and
        does not influence feature transformation statistics.

    Args:
        X_train_t: Pre-transformed training features (numpy array).
        y_train: Training target array.
        X_val_t: Pre-transformed validation features (numpy array).
        y_val: Validation target array.
        tree_preprocessor: Already-fitted tree preprocessing Pipeline.
        config: Project config dictionary.
        seed: Random seed.
        n_optuna_trials: Number of Optuna search trials.

    Returns:
        Tuple of (serving_Pipeline, best_params_dict).
    """
    xgb_cfg = config.get("models", {}).get("xgboost", {})
    scale_pos_weight = float((y_train == 0).sum()) / float((y_train == 1).sum())
    logger.info("XGBoost scale_pos_weight = %.3f", scale_pos_weight)

    # Phase 1: Optuna search (train-only CV)
    best_params = tune_xgboost_optuna(
        X_train_t, y_train, scale_pos_weight, n_trials=n_optuna_trials, seed=seed
    )

    # Phase 2: Retrain final model with early stopping on validation AUC
    logger.info("Retraining XGBoost with Optuna best params + early stopping …")
    final_params = {k: v for k, v in best_params.items() if k not in ("n_estimators", "learning_rate")}
    final_clf = XGBClassifier(
        **final_params,
        n_estimators=xgb_cfg.get("n_estimators", 500),
        learning_rate=0.03,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        eval_metric="auc",
        early_stopping_rounds=50,
        random_state=seed,
        n_jobs=-1,
        verbosity=0,
    )
    final_clf.fit(
        X_train_t,
        y_train,
        eval_set=[(X_val_t, y_val)],
        verbose=False,
    )
    best_iter = final_clf.best_iteration + 1
    best_val_auc = final_clf.best_score
    logger.info(
        "XGBoost training complete. Best iteration: %d, Best val AUC: %.5f",
        best_iter,
        best_val_auc,
    )

    # Build serving pipeline (preprocessor already fitted; will only call .transform())
    serving_pipe = Pipeline([
        ("preprocessor", tree_preprocessor),
        ("classifier", final_clf),
    ])
    return serving_pipe, best_params


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI entry point: train all three models and save serving pipelines."""
    parser = argparse.ArgumentParser(description="Train LR, RF, and XGBoost models.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--n-optuna-trials",
        type=int,
        default=25,
        help="Number of Optuna trials for XGBoost tuning.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    seed = config["reproducibility"]["seed"]
    set_seed(seed)

    # ---- Load data --------------------------------------------------------
    train_df = pd.read_parquet(config["data"]["train_path"])
    val_df = pd.read_parquet(config["data"]["val_path"])
    target_col = config["data"]["target_column"]

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].values
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col].values

    # ---- Load pre-fitted preprocessors ------------------------------------
    artifacts_cfg = config["features"]["pipeline_artifacts"]
    lr_preprocessor = load_preprocessor(artifacts_cfg["lr_preprocessor"])
    tree_preprocessor = load_preprocessor(artifacts_cfg["tree_preprocessor"])

    # ---- Pre-transform data (avoids double-fitting in Pipeline.fit) -------
    logger.info("Transforming training data through both preprocessors …")
    X_train_lr = lr_preprocessor.transform(X_train)
    X_train_tree = tree_preprocessor.transform(X_train)
    X_val_tree = tree_preprocessor.transform(X_val)
    logger.info(
        "Transform complete. LR shape: %s  Tree shape: %s",
        X_train_lr.shape, X_train_tree.shape,
    )

    # ---- Train models -----------------------------------------------------
    lr_pipe = train_logistic_regression(X_train_lr, y_train, lr_preprocessor, config, seed)
    rf_pipe = train_random_forest(X_train_tree, y_train, tree_preprocessor, config, seed)
    xgb_pipe, best_xgb_params = train_xgboost(
        X_train_tree, y_train,
        X_val_tree, y_val,
        tree_preprocessor, config, seed,
        n_optuna_trials=args.n_optuna_trials,
    )

    # ---- Save artifacts ---------------------------------------------------
    models_dir = Path(config["models"]["artifacts_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "LR": models_dir / "pipeline_lr.joblib",
        "RF": models_dir / "pipeline_rf.joblib",
        "XGB": models_dir / "pipeline_xgb.joblib",
    }
    for name, (pipe, path) in zip(paths.keys(), [(lr_pipe, paths["LR"]), (rf_pipe, paths["RF"]), (xgb_pipe, paths["XGB"])], strict=False):
        joblib.dump(pipe, path)
        logger.info("%s pipeline saved → %s", name, path.resolve())

    # Champion model alias
    joblib.dump(xgb_pipe, models_dir / "champion_pipeline.joblib")
    logger.info("Champion pipeline saved → %s", (models_dir / "champion_pipeline.joblib").resolve())

    logger.info("Phase 3 training complete.  All models saved.")


if __name__ == "__main__":
    main()
