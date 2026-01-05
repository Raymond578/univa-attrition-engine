from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import re
from copy import deepcopy

import yaml

class ConfigError(Exception):
    pass

def _norm_name(x: Any) -> str:
    """
    Normalize a column/feature name to match dataset cleaning:
    - collapse all whitespace (tabs/newlines/multiple spaces) into single spaces
    - strip leading/trailing whitespace
    """
    return re.sub(r"\s+", " ", str(x)).strip()

def _norm_list(xs: Any) -> list[str]:
    if xs is None:
        return []
    if not isinstance(xs, list):
        return []
    out: list[str] = []
    for v in xs:
        s = _norm_name(v)
        if s:
            out.append(s)
    return out


# --- Metric alias normalization (backward compatible) ---
_METRIC_ALIASES = {
    "macro_f1": "f1_macro",
    "f1-macro": "f1_macro",
    "weighted_f1": "f1_weighted",
    "f1-weighted": "f1_weighted",
}

def _norm_metric_name(x: Any) -> str:
    s = str(x).strip()
    k = s.lower().replace(" ", "_")
    return _METRIC_ALIASES.get(k, k)

def _norm_metric_list(xs: Any) -> list[str]:
    if xs is None:
        return []
    if not isinstance(xs, list):
        return []
    out: list[str] = []
    for v in xs:
        s = _norm_metric_name(v)
        if s:
            out.append(s)
    return out


def _normalize_config_fields(cfg: Dict[str, Any]) -> None:
    """
    Mutates cfg in-place: normalize target/features/fairness names so they align
    with how we sanitize dataframe columns (tabs/newlines/extra spaces).
    """

    # prediction.target_column (preferred)
    pred = cfg.get("prediction", {}) or {}
    if isinstance(pred, dict) and pred.get("target_column") is not None:
        pred["target_column"] = _norm_name(pred["target_column"])

    # legacy target.column
    tgt = cfg.get("target", {}) or {}
    if isinstance(tgt, dict) and tgt.get("column") is not None:
        tgt["column"] = _norm_name(tgt["column"])

    # features.* lists
    feats = cfg.get("features", {}) or {}
    if isinstance(feats, dict):
        for k in ["numeric_scaled", "categorical_raw", "binary_flags", "ignore", "derived", "id_columns"]:
            if k in feats:
                feats[k] = _norm_list(feats.get(k))

    # fairness.sensitive_features
    fair = cfg.get("fairness", {}) or {}
    if isinstance(fair, dict) and "sensitive_features" in fair:
        fair["sensitive_features"] = _norm_list(fair.get("sensitive_features"))

    # optional feature_engineering column lists (future-proof)
    fe = cfg.get("feature_engineering", {}) or {}
    if isinstance(fe, dict):
        log1p = fe.get("log1p", {}) or {}
        if isinstance(log1p, dict) and "columns" in log1p:
            log1p["columns"] = _norm_list(log1p.get("columns"))

        binning = fe.get("binning", {}) or {}
        if isinstance(binning, dict) and "columns" in binning:
            binning["columns"] = _norm_list(binning.get("columns"))

    # metrics.primary / metrics.secondary (normalize aliases like macro_f1 -> f1_macro)
    mets = cfg.get("metrics", {}) or {}
    if isinstance(mets, dict):
        if "primary" in mets and mets.get("primary") is not None:
            mets["primary"] = _norm_metric_name(mets.get("primary"))
        if "secondary" in mets:
            mets["secondary"] = _norm_metric_list(mets.get("secondary"))


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise ConfigError(f"Config file not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ConfigError(f"Config must be a YAML mapping/dict: {cfg_path}")

    # ✅ normalize config fields to match dataframe column sanitation
    _normalize_config_fields(config)
    #print("DEBUG metrics:", config.get("metrics"))

    _validate_basic_config(config, cfg_path)
    return config

def _get_target_column(config: Dict[str, Any]) -> str | None:
    pred = config.get("prediction", {}) or {}
    if isinstance(pred, dict):
        tc = pred.get("target_column")
        if tc:
            return str(tc)

    # legacy fallback
    tgt = config.get("target", {}) or {}
    if isinstance(tgt, dict):
        tc = tgt.get("column")
        if tc:
            return str(tc)

    return None


def _get_task_type(config: Dict[str, Any]) -> str | None:
    """
    Accept:
      - task.type: classification/regression/clustering
      - prediction.task_type: multiclass/binary/classification/regression/clustering
    """
    task = config.get("task", {}) or {}
    if isinstance(task, dict):
        t = (task.get("type") or "").strip().lower()
        if t in {"classification", "regression", "clustering"}:
            return t

    pred = config.get("prediction", {}) or {}
    if isinstance(pred, dict):
        pt = (pred.get("task_type") or "").strip().lower()
        if pt in {"multiclass", "binary", "classification"}:
            return "classification"
        if pt in {"regression"}:
            return "regression"
        if pt in {"clustering"}:
            return "clustering"

    return None


def _validate_basic_config(config: Dict[str, Any], source: Path) -> None:
    # Always required
    for key in ["paths", "features"]:
        if key not in config:
            raise ConfigError(f"Missing required top-level key '{key}' in config: {source}")

    paths = config.get("paths", {}) or {}
    if not isinstance(paths, dict):
        raise ConfigError(f"'paths' must be a mapping in config: {source}")

    if "raw_data" not in paths:
        raise ConfigError(f"paths.raw_data is required in config: {source}")

    # At least one of prediction/task must exist (can be both)
    has_prediction = "prediction" in config and isinstance(config.get("prediction"), dict)
    has_task = "task" in config and isinstance(config.get("task"), dict)

    if not (has_prediction or has_task):
        raise ConfigError(
            f"Config must include either 'prediction:' or 'task:' section (or both): {source}"
        )

    # Target column must be discoverable
    target_col = _get_target_column(config)
    if not target_col:
        raise ConfigError(
            f"Target column not found. Provide prediction.target_column (preferred) or target.column: {source}"
        )

    # Task type must be discoverable
    task_type = _get_task_type(config)
    if not task_type:
        raise ConfigError(
            f"Task type not found. Provide task.type or prediction.task_type: {source}"
        )

