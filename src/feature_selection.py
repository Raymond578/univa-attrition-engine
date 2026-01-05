from __future__ import annotations

from typing import Dict, Any

from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.linear_model import LogisticRegression, Lasso


def build_selector(cfg: Dict[str, Any], task_type: str = "classification"):
    """
    Config-driven feature selection.
    Supported methods:
      - variance: VarianceThreshold
      - embedded_l1: SelectFromModel with L1 model (LogReg for classification, Lasso for regression)
    """
    fs = cfg.get("feature_selection", {}) or {}
    if not bool(fs.get("enabled", False)):
        return None

    method = str(fs.get("method", "embedded_l1")).lower()
    params = fs.get("params", {}) or {}

    if method == "variance":
        thresh = float(params.get("threshold", 0.0))
        return VarianceThreshold(threshold=thresh)

    if method == "embedded_l1":
        threshold = params.get("threshold", "median")
        if task_type == "regression":
            alpha = float(params.get("alpha", 0.001))
            estimator = Lasso(alpha=alpha, random_state=int(cfg.get("random_state", 42)))
        else:
            C = float(params.get("C", 1.0))
            estimator = LogisticRegression(
                penalty="l1",
                solver="saga",
                C=C,
                max_iter=5000,
                n_jobs=-1,
                random_state=int(cfg.get("random_state", 42)),
            )
        return SelectFromModel(estimator=estimator, threshold=threshold)

    # Unknown method -> disabled
    return None
