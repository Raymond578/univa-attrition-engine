from __future__ import annotations

from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# -----------------------------
# Helpers
# -----------------------------
def _normalize_colname(s: str) -> str:
    return str(s).strip().lower().replace(" ", "_")


def _auto_sensitive_candidates(X: pd.DataFrame) -> List[str]:
    """
    Heuristic: try to find sensitive-ish columns across domains.
    Users should override via YAML: fairness.sensitive_features
    """
    candidates: List[str] = []
    col_norm = {_normalize_colname(c): c for c in X.columns}

    # common patterns
    for key in ["gender", "sex", "age", "race", "ethnicity", "nationality", "marital_status"]:
        for norm, orig in col_norm.items():
            if key in norm and orig not in candidates:
                candidates.append(orig)

    return candidates


def _bin_age(series: pd.Series, bins: List[int], labels: Optional[List[str]] = None) -> pd.Series:
    if labels is None:
        labels = [f"{bins[i]}-{bins[i+1]-1}" for i in range(len(bins) - 1)]
    return pd.cut(series.astype(float), bins=bins, labels=labels, include_lowest=True, right=False)


def _rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# -----------------------------
# Public API
# -----------------------------
def build_sensitive_groups(
    X_test: pd.DataFrame,
    cfg: Dict[str, Any],
    sensitive_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Returns:
      groups_df: DataFrame with one column per sensitive feature (values are group labels)
      info: dict describing what we chose
    """
    fair_cfg = cfg.get("fairness", {}) or {}
    if sensitive_cols is None:
        sensitive_cols = fair_cfg.get("sensitive_features")

    if not sensitive_cols:
        sensitive_cols = _auto_sensitive_candidates(X_test)

    used = [c for c in sensitive_cols if c in X_test.columns]

    groups = pd.DataFrame(index=X_test.index)
    info: Dict[str, Any] = {"sensitive_columns": used, "dropped_missing": []}

    # optional age binning if any age-like column exists
    age_bins = fair_cfg.get("age_bins", [0, 18, 25, 35, 45, 60, 200])
    for col in used:
        norm = _normalize_colname(col)
        s = X_test[col]

        # Handle missing
        if s.isna().any():
            info["dropped_missing"].append(col)

        if "age" in norm:
            groups[col] = _bin_age(s, bins=list(age_bins)).astype("object")
        else:
            groups[col] = s.astype("object")

    # remove rows with missing sensitive values (fairness metrics require defined groups)
    if len(info["dropped_missing"]) > 0:
        mask = ~groups.isna().any(axis=1)
        groups = groups.loc[mask]

    return groups, info


def group_sliced_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    groups_df: pd.DataFrame,
    min_group_size: int = 30,
    *,
    task_type: str = "classification",
) -> pd.DataFrame:
    """
    Compute group-level metrics for each sensitive feature.

    Output is a long dataframe:
      group_feature, group_value, n, metric, value

    Classification metrics:
      - accuracy
      - macro_f1
      - recall_{class} (one-vs-rest)

    Regression metrics:
      - rmse
      - mae
      - r2
      - residual_mean
      - residual_std
    """
    task_type = str(task_type).lower().strip()

    # Align on index intersection (in case we dropped missing sensitive values)
    idx = groups_df.index.intersection(y_true.index)
    y_t = y_true.loc[idx]
    y_p = pd.Series(y_pred, index=y_true.index).loc[idx]
    groups_df = groups_df.loc[idx]

    rows: List[Dict[str, Any]] = []

    if task_type == "classification":
        classes = list(pd.Series(y_t).unique())

        for feat in groups_df.columns:
            for group_val, sub_idx in groups_df.groupby(feat).groups.items():
                if len(sub_idx) < min_group_size:
                    continue
                yt_g = y_t.loc[sub_idx]
                yp_g = y_p.loc[sub_idx]

                rows.append({
                    "group_feature": feat,
                    "group_value": str(group_val),
                    "n": int(len(sub_idx)),
                    "metric": "accuracy",
                    "value": float(accuracy_score(yt_g, yp_g)),
                })
                rows.append({
                    "group_feature": feat,
                    "group_value": str(group_val),
                    "n": int(len(sub_idx)),
                    "metric": "macro_f1",
                    "value": float(f1_score(yt_g, yp_g, average="macro", zero_division=0)),
                })

                # per-class recall
                for cls in classes:
                    rec = recall_score((yt_g == cls), (yp_g == cls), zero_division=0)
                    rows.append({
                        "group_feature": feat,
                        "group_value": str(group_val),
                        "n": int(len(sub_idx)),
                        "metric": f"recall_{cls}",
                        "value": float(rec),
                    })

        return pd.DataFrame(rows)

    if task_type == "regression":
        for feat in groups_df.columns:
            for group_val, sub_idx in groups_df.groupby(feat).groups.items():
                if len(sub_idx) < min_group_size:
                    continue
                yt_g = y_t.loc[sub_idx].astype(float)
                yp_g = y_p.loc[sub_idx].astype(float)

                resid = yp_g - yt_g
                rows.append({
                    "group_feature": feat,
                    "group_value": str(group_val),
                    "n": int(len(sub_idx)),
                    "metric": "rmse",
                    "value": _rmse(yt_g, yp_g),
                })
                rows.append({
                    "group_feature": feat,
                    "group_value": str(group_val),
                    "n": int(len(sub_idx)),
                    "metric": "mae",
                    "value": float(mean_absolute_error(yt_g, yp_g)),
                })
                rows.append({
                    "group_feature": feat,
                    "group_value": str(group_val),
                    "n": int(len(sub_idx)),
                    "metric": "r2",
                    "value": float(r2_score(yt_g, yp_g)),
                })
                rows.append({
                    "group_feature": feat,
                    "group_value": str(group_val),
                    "n": int(len(sub_idx)),
                    "metric": "residual_mean",
                    "value": float(np.mean(resid)),
                })
                rows.append({
                    "group_feature": feat,
                    "group_value": str(group_val),
                    "n": int(len(sub_idx)),
                    "metric": "residual_std",
                    "value": float(np.std(resid)),
                })

        return pd.DataFrame(rows)

    # unsupported -> empty
    return pd.DataFrame(rows)


def fairness_summary_multiclass(
    y_true: pd.Series,
    y_pred: np.ndarray,
    groups_df: pd.DataFrame,
    min_group_size: int = 30,
) -> Dict[str, Any]:
    """
    Multiclass fairness diagnostics using one-vs-rest:
      - Demographic parity: predicted positive rate per class (by group)
      - Equalized odds: TPR per class (by group), using y_true as condition

    Returns a JSON-serializable dict.
    """
    idx = groups_df.index.intersection(y_true.index)
    y_t = y_true.loc[idx]
    y_p = pd.Series(y_pred, index=y_true.index).loc[idx]
    groups_df = groups_df.loc[idx]

    classes = list(pd.Series(y_t).unique())

    out: Dict[str, Any] = {
        "task_type": "classification",
        "classes": classes,
        "min_group_size": int(min_group_size),
        "by_sensitive_feature": {},
    }

    for feat in groups_df.columns:
        dp_rows = []
        eo_rows = []

        # group mapping
        for group_val, sub_idx in groups_df.groupby(feat).groups.items():
            if len(sub_idx) < min_group_size:
                continue
            yt_g = y_t.loc[sub_idx]
            yp_g = y_p.loc[sub_idx]

            for cls in classes:
                # Demographic parity (predicted positive rate for class)
                pred_pos_rate = float(np.mean(yp_g == cls))
                dp_rows.append({
                    "sensitive_feature": feat,
                    "group": str(group_val),
                    "class": str(cls),
                    "n": int(len(sub_idx)),
                    "predicted_positive_rate": pred_pos_rate,
                })

                # Equalized odds proxy: TPR (recall) for class (condition on y_true==cls)
                mask = (yt_g == cls)
                denom = int(mask.sum())
                if denom == 0:
                    tpr = None
                else:
                    tpr = float(np.mean(yp_g[mask] == cls))
                eo_rows.append({
                    "sensitive_feature": feat,
                    "group": str(group_val),
                    "class": str(cls),
                    "n": int(len(sub_idx)),
                    "true_class_count": denom,
                    "tpr": tpr,
                })

        # compute gaps (max-min) per class for dp and eo
        dp_df = pd.DataFrame(dp_rows)
        eo_df = pd.DataFrame(eo_rows)

        dp_gaps = []
        eo_gaps = []
        if not dp_df.empty:
            for cls in classes:
                vals = dp_df.loc[dp_df["class"] == str(cls), "predicted_positive_rate"].astype(float)
                if len(vals) >= 2:
                    dp_gaps.append({"class": str(cls), "gap": float(vals.max() - vals.min())})
        if not eo_df.empty:
            for cls in classes:
                vals = eo_df.loc[(eo_df["class"] == str(cls)) & (eo_df["tpr"].notna()), "tpr"].astype(float)
                if len(vals) >= 2:
                    eo_gaps.append({"class": str(cls), "gap": float(vals.max() - vals.min())})

        out["by_sensitive_feature"][feat] = {
            "demographic_parity": dp_rows,
            "equalized_odds": eo_rows,
            "dp_gaps": dp_gaps,
            "eo_gaps": eo_gaps,
        }

    return out

def group_sliced_metrics_regression(
    y_true: pd.Series,
    y_pred: np.ndarray,
    groups_df: pd.DataFrame,
    min_group_size: int = 30,
) -> pd.DataFrame:
    return group_sliced_metrics(
        y_true=y_true,
        y_pred=y_pred,
        groups_df=groups_df,
        min_group_size=min_group_size,
        task_type="regression",
    )


def fairness_summary_regression(
    y_true: pd.Series,
    y_pred: np.ndarray,
    groups_df: pd.DataFrame,
    min_group_size: int = 30,
    *,
    metrics: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Regression fairness diagnostics (group-disparity audit).

    For each sensitive feature and each group:
      - rmse, mae, r2
      - residual_mean, residual_std

    Also computes gaps (max-min) across groups per metric, per sensitive feature.
    """
    if metrics is None:
        metrics = ["rmse", "mae", "residual_mean"]

    idx = groups_df.index.intersection(y_true.index)
    y_t = y_true.loc[idx].astype(float)
    y_p = pd.Series(y_pred, index=y_true.index).loc[idx].astype(float)
    groups_df = groups_df.loc[idx]

    out: Dict[str, Any] = {
        "task_type": "regression",
        "min_group_size": int(min_group_size),
        "metrics": [str(m) for m in metrics],
        "by_sensitive_feature": {},
    }

    for feat in groups_df.columns:
        rows = []

        for group_val, sub_idx in groups_df.groupby(feat).groups.items():
            if len(sub_idx) < min_group_size:
                continue

            yt_g = y_t.loc[sub_idx]
            yp_g = y_p.loc[sub_idx]
            resid = yp_g - yt_g

            payload = {
                "sensitive_feature": feat,
                "group": str(group_val),
                "n": int(len(sub_idx)),
                "rmse": _rmse(yt_g, yp_g),
                "mae": float(mean_absolute_error(yt_g, yp_g)),
                "r2": float(r2_score(yt_g, yp_g)),
                "residual_mean": float(np.mean(resid)),
                "residual_std": float(np.std(resid)),
            }
            rows.append(payload)

        df = pd.DataFrame(rows)

        gaps: List[Dict[str, Any]] = []
        if not df.empty:
            for m in metrics:
                if m not in df.columns:
                    continue
                vals = pd.to_numeric(df[m], errors="coerce").dropna()
                if len(vals) >= 2:
                    gaps.append({"metric": str(m), "gap": float(vals.max() - vals.min())})

        out["by_sensitive_feature"][feat] = {
            "group_metrics": rows,
            "metric_gaps": gaps,
        }

    return out
