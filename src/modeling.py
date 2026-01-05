from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config_loader import load_config
from src.dimensionality import build_reducer
from src.feature_engineering import build_feature_engineer
from src.feature_selection import build_selector
from src.universal_preprocessor import build_preprocessor as build_universal_preprocessor

# Project root = parent of src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------
# Column normalization helpers (kept consistent with data_quality._norm_col)
# --------------------------------------------------------------------
def _norm_col_name(s: str) -> str:
    """
    Normalize column names:
      - cast to str
      - collapse whitespace (tabs/newlines/multiple spaces) into single space
      - strip ends
    """
    x = str(s) if s is not None else ""
    x = " ".join(x.split())
    return x.strip()


def _norm_list(cols: Iterable[str]) -> List[str]:
    return [_norm_col_name(str(c)) for c in cols if c is not None]


# --------------------------------------------------------------------
# Data loading and splitting
# --------------------------------------------------------------------
# --------------------------------------------------------------------
# Data loading and splitting
# --------------------------------------------------------------------
def load_data_and_split(
    config_path: str,
    cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[dict, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Load dataset and return train/test splits.

    Backward compatible:
      - load_data_and_split("configs/x.yaml")
      - load_data_and_split("configs/x.yaml", cfg=cfg_dict)
    """
    import difflib

    if cfg is None:
        cfg = load_config(PROJECT_ROOT / config_path)

    # Resolve dataset path
    raw_rel_path = cfg["paths"]["raw_data"]
    raw_path = Path(raw_rel_path) if Path(raw_rel_path).is_absolute() else (PROJECT_ROOT / raw_rel_path)
    raw_path_resolved = raw_path.resolve()

    # Separator (support cfg.data.sep or cfg.paths.sep; default ';')
    sep = (cfg.get("data", {}) or {}).get("sep", (cfg.get("paths", {}) or {}).get("sep", ";"))

    # Read CSV with UTF-8 BOM tolerance first, fallback if needed
    try:
        df = pd.read_csv(raw_path_resolved, sep=sep, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(raw_path_resolved, sep=sep)

    # --- normalize dataframe column names (tabs/newlines/multi-spaces) ---
    df.columns = [_norm_col_name(c) for c in df.columns]
    df.columns = (
        df.columns.astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # prefer prediction.target_column, fallback target.column, then "Target"
    target_col = (
        (cfg.get("prediction", {}) or {}).get("target_column")
        or (cfg.get("target", {}) or {}).get("column")
        or "Target"
    )
    target_col = _norm_col_name(target_col)

    if target_col not in df.columns:
        cols = list(map(str, df.columns.tolist()))
        preview = cols[:30]
        close = difflib.get_close_matches(target_col, cols, n=5, cutoff=0.6)

        msg = (
            f"Target column '{target_col}' not found in data.\n"
            f"- Config: {config_path}\n"
            f"- File:   {raw_path_resolved}\n"
            f"- Sep:    {sep!r}\n"
            f"- Columns (first {len(preview)} of {len(cols)}): {preview}\n"
        )
        if close:
            msg += f"- Did you mean one of these? {close}\n"
        raise ValueError(msg)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # ---- Split config ----
    split_cfg = cfg.get("split", {}) or {}
    test_size = float(split_cfg.get("test_size", 0.2))
    random_state = int(split_cfg.get("random_state", cfg.get("random_state", 42)))

    # Determine task type (classification vs regression) for stratify safety
    task_cfg = cfg.get("task", {}) or {}
    task_type = str(task_cfg.get("type", "")).strip().lower()

    if task_type not in {"classification", "regression", "clustering"}:
        # fallback to prediction.task_type if task.type not set
        pred = cfg.get("prediction", {}) or {}
        pt = str(pred.get("task_type", "")).strip().lower()
        task_type = "regression" if pt == "regression" else "classification"

    stratify_requested = bool(split_cfg.get("stratify", True))

    # Stratify only makes sense for classification
    stratify = y if (task_type == "classification" and stratify_requested) else None

    # ---- Train/test split with safe fallback for tiny/imbalanced datasets ----
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )
    except ValueError as e:
        # If stratified split fails (common on tiny toy datasets), retry without stratify once.
        if stratify is not None:
            print(f"(Split warning: stratify split failed: {e!s} — retrying without stratify.)")
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=random_state,
                stratify=None,
            )
        else:
            raise

    # Always return the cfg actually used
    return cfg, X_train, X_test, y_train, y_test


# --------------------------------------------------------------------
# Preprocessor builder
# --------------------------------------------------------------------
def build_preprocessor(
    cfg: dict,
    X: pd.DataFrame,
    target_col: str = "Target",
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """
    Delegates preprocessing to src/universal_preprocessor.
    Keeps return shape: (preprocessor, numeric_cols, categorical_cols).
    """
    df_tmp = X.copy()
    preproc, fg = build_universal_preprocessor(cfg, df=df_tmp, target_col=target_col)
    return preproc, list(fg.numeric), list(fg.categorical)


# --------------------------------------------------------------------
# Model builders
# --------------------------------------------------------------------
def build_models(preprocessor: ColumnTransformer, cfg: dict | None = None) -> Dict[str, Pipeline]:
    """
    Create a dictionary of model pipelines keyed by model name.
    Each pipeline = (optional feature engineering) + preprocessor + (optional selection) + (optional reduction) + estimator.

    Notes:
      - For regression, `models_to_train` can reuse ["random_forest","grad_boost"] or add ["lin_reg","ridge"].
      - For classification, default keys are ["log_reg","random_forest","grad_boost"].
    """
    cfg = cfg or {}

    modeling_cfg = cfg.get("modeling", {}) or {}
    allow = modeling_cfg.get("models_to_train", None)
    allow_set = set([str(x).strip() for x in allow]) if isinstance(allow, list) and len(allow) > 0 else None

    task_type = str((cfg.get("task", {}) or {}).get("type", "classification")).lower().strip()

    # Optional steps (shared)
    feat_eng = build_feature_engineer(cfg)  # transformer or "passthrough"
    selector = build_selector(cfg, task_type=task_type)  # transformer or None
    reducer = build_reducer(cfg)  # reducer or None

    models: Dict[str, Pipeline] = {}

    def _base_steps() -> List[tuple]:
        steps: List[tuple] = []
        if feat_eng != "passthrough":
            steps.append(("feat_eng", feat_eng))
        steps.append(("preprocess", preprocessor))
        if selector is not None:
            steps.append(("select", selector))
        if reducer is not None:
            steps.append(("reduce", reducer))
        return steps

    # -------------------------
    # Classification estimators
    # -------------------------
    if task_type == "classification":
        if allow_set is None or "log_reg" in allow_set:
            models["log_reg"] = Pipeline(_base_steps() + [("clf", LogisticRegression(max_iter=1000))])

        if allow_set is None or "random_forest" in allow_set:
            models["random_forest"] = Pipeline(
                _base_steps() + [("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))]
            )

        if allow_set is None or "grad_boost" in allow_set:
            models["grad_boost"] = Pipeline(_base_steps() + [("clf", GradientBoostingClassifier(random_state=42))])

        return models

    # -------------------------
    # Regression estimators
    # -------------------------
    if task_type == "regression":
        if allow_set is None or "lin_reg" in allow_set:
            models["lin_reg"] = Pipeline(_base_steps() + [("reg", LinearRegression())])

        if allow_set is None or "ridge" in allow_set:
            models["ridge"] = Pipeline(_base_steps() + [("reg", Ridge(alpha=1.0, random_state=42))])

        # allow reuse of same keys as classification for demo convenience
        if allow_set is None or "random_forest" in allow_set:
            models["random_forest"] = Pipeline(
                _base_steps() + [("reg", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))]
            )

        if allow_set is None or "grad_boost" in allow_set:
            models["grad_boost"] = Pipeline(_base_steps() + [("reg", GradientBoostingRegressor(random_state=42))])

        return models

    # Fallback: unknown task type
    return models


# --------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------
def train_models(
    models: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Dict[str, Pipeline]:
    """Fit each model pipeline and return a dict of trained models."""
    fitted: Dict[str, Pipeline] = {}
    for name, model in models.items():
        print(f"Training model: {name} ...")
        fitted[name] = model.fit(X_train, y_train)
    return fitted


def evaluate_models(
    models: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    task_type: str = "classification",
    primary_metric: Optional[str] = None,  # accepted for compatibility; sorting happens in run_experiment
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Evaluate each model on the test set.

    Returns:
      - results_df: metrics by model (index=model)
      - conf_mats: confusion matrices (classification only; empty dict otherwise)
    """
    task_type = str(task_type).lower().strip()
    rows: List[Dict[str, Any]] = []
    conf_mats: Dict[str, np.ndarray] = {}

    if task_type == "classification":
        for name, model in models.items():
            print(f"Evaluating model: {name} ...")
            y_pred = model.predict(X_test)

            rows.append(
                {
                    "model": name,
                    "accuracy": accuracy_score(y_test, y_pred),
                    "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
                    "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
                    "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
                    "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
                }
            )
            conf_mats[name] = confusion_matrix(y_test, y_pred)

        results_df = pd.DataFrame(rows).set_index("model").sort_values("f1_macro", ascending=False)
        return results_df, conf_mats

    if task_type == "regression":
        for name, model in models.items():
            print(f"Evaluating model: {name} ...")
            y_pred = model.predict(X_test)

            rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
            mae = float(mean_absolute_error(y_test, y_pred))
            r2 = float(r2_score(y_test, y_pred))

            rows.append({"model": name, "rmse": rmse, "mae": mae, "r2": r2})

        results_df = pd.DataFrame(rows).set_index("model").sort_values("rmse", ascending=True)
        return results_df, conf_mats

    # keep clustering as “not implemented” for now (engine-level placeholder)
    results_df = pd.DataFrame(
        [{"model": n, "note": f"task_type={task_type} not supported"} for n in models]
    ).set_index("model")
    return results_df, conf_mats
