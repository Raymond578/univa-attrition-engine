from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class FeatureGroups:
    numeric: List[str]
    categorical: List[str]
    to_drop: List[str]


def _get_target_col(cfg: Dict[str, Any]) -> str:
    # support both config styles already present in your repo
    if "prediction" in cfg and "target_column" in cfg["prediction"]:
        return cfg["prediction"]["target_column"]
    if "target" in cfg and "column" in cfg["target"]:
        return cfg["target"]["column"]
    return "Target"


def infer_feature_groups(
    cfg: Dict[str, Any],
    df: pd.DataFrame,
    target_col: Optional[str] = None,
) -> FeatureGroups:
    """
    Universal inference + config override.

    Supports BOTH feature naming styles currently present:
      - features.numeric / features.categorical / features.to_drop   (modeling.py style)
      - features.numeric_scaled / features.categorical_raw           (data_prep.py style)

    If not provided, infers:
      - numeric: number dtypes
      - categorical: object/category/bool
    """
    target_col = target_col or _get_target_col(cfg)

    feat_cfg = cfg.get("features", {}) or {}

    # Accept either schema
    numeric_override = feat_cfg.get("numeric")
    categorical_override = feat_cfg.get("categorical")
    to_drop = list(feat_cfg.get("to_drop", []) or [])

    # data_prep naming
    numeric_scaled = feat_cfg.get("numeric_scaled")
    categorical_raw = feat_cfg.get("categorical_raw")

    if numeric_override is None and numeric_scaled is not None:
        numeric_override = numeric_scaled
    if categorical_override is None and categorical_raw is not None:
        categorical_override = categorical_raw

    cols = [c for c in df.columns if c != target_col and c not in to_drop]
    X = df[cols]

    # Infer if overrides are missing or empty
    if not numeric_override:
        numeric = list(X.select_dtypes(include=["number"]).columns)
    else:
        numeric = [c for c in numeric_override if c in X.columns]

    if not categorical_override:
        categorical = list(X.select_dtypes(include=["object", "category", "bool"]).columns)
    else:
        categorical = [c for c in categorical_override if c in X.columns]

    # Safety: ensure no target/to_drop
    numeric = [c for c in numeric if c != target_col and c not in to_drop]
    categorical = [c for c in categorical if c != target_col and c not in to_drop]

    # Avoid overlap: default overlap to categorical unless explicitly numeric
    overlap = set(numeric) & set(categorical)
    if overlap and numeric_override:
        # keep overlap in numeric only if explicitly numeric_override included it
        keep_num = set([c for c in overlap if c in numeric_override])
        move_to_cat = overlap - keep_num
        numeric = [c for c in numeric if c not in move_to_cat]
        categorical = sorted(set(categorical) | set(move_to_cat))

    return FeatureGroups(numeric=sorted(set(numeric)), categorical=sorted(set(categorical)), to_drop=sorted(set(to_drop)))


def build_preprocessor(
    cfg: Dict[str, Any],
    df: pd.DataFrame,
    target_col: Optional[str] = None,
) -> Tuple[ColumnTransformer, FeatureGroups]:
    """
    Builds a universal ColumnTransformer:
      - numeric -> StandardScaler
      - categorical -> OneHotEncoder(handle_unknown='ignore')
    """
    target_col = target_col or _get_target_col(cfg)
    fg = infer_feature_groups(cfg=cfg, df=df, target_col=target_col)

    numeric_transformer = Pipeline([("scaler", StandardScaler())])
    categorical_transformer = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, fg.numeric),
            ("cat", categorical_transformer, fg.categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor, fg
