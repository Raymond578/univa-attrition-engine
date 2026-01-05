from __future__ import annotations

from pathlib import Path
from typing import Tuple, Dict, Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from src.config_loader import load_config

from src.universal_preprocessor import build_preprocessor as build_universal_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def load_data(config: Dict[str, Any]) -> pd.DataFrame:
    raw_rel = Path(config["paths"]["raw_data"])
    raw_path = raw_rel if raw_rel.is_absolute() else (PROJECT_ROOT / raw_rel)

    sep = config.get("data", {}).get("sep", ";")
    df = pd.read_csv(raw_path, sep=sep)
    return df

def get_feature_groups(config: Dict[str, Any]) -> Dict[str, list]:
    feats = config["features"]
    return {
        "numeric_scaled": feats.get("numeric_scaled", []),
        "categorical_raw": feats.get("categorical_raw", []),
    }

def build_preprocessor(config: Dict[str, Any], df: pd.DataFrame | None = None) -> ColumnTransformer:
    """
    Backward compatible:
    - If df is provided, we build a UNIVERSAL preprocessor (inference + config overrides).
    - If df is None, we keep old behavior based on config feature lists.
    """
    if df is not None:
        target_col = config.get("prediction", {}).get("target_column") or config.get("target", {}).get("column") or "Target"
        preproc, _fg = build_universal_preprocessor(config, df=df, target_col=target_col)
        return preproc

    # Old behavior (unchanged)
    groups = get_feature_groups(config)
    transformers = []

    if groups["numeric_scaled"]:
        transformers.append(("num_scaled", StandardScaler(), groups["numeric_scaled"]))

    if groups["categorical_raw"]:
        transformers.append(("cat_onehot", OneHotEncoder(handle_unknown="ignore"), groups["categorical_raw"]))

    return ColumnTransformer(transformers=transformers)

def train_test_split_from_config(
    df: pd.DataFrame,
    config: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    target_col = config["prediction"]["target_column"]
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # NEW: config-driven split (backward compatible with your existing config.get("random_state", 42))
    split_cfg = config.get("split", {}) or {}
    test_size = split_cfg.get("test_size", 0.2)
    random_state = split_cfg.get("random_state", config.get("random_state", 42))
    stratify = y if split_cfg.get("stratify", True) else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    print("DEBUG:", "train cols", len(X_train.columns), "test cols", len(X_test.columns))
    print("DEBUG different cols:", set(X_train.columns) ^ set(X_test.columns))

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    cfg = load_config("configs/student_dropout.yaml")
    df = load_data(cfg)
    print("Shape:", df.shape)
    preproc = build_preprocessor(cfg)
    X_train, X_test, y_train, y_test = train_test_split_from_config(df, cfg)
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
