from __future__ import annotations

from typing import Dict, Any, Union, Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA, TruncatedSVD

try:
    from scipy import sparse
except Exception:
    sparse = None


def _is_sparse(X) -> bool:
    if sparse is None:
        return False
    return sparse.issparse(X)


def _svd_components_from_float(n_components: float, default: int = 50) -> int:
    """
    TruncatedSVD requires an int n_components.
    If user gives float (e.g., 0.95), we choose a safe default.
    """
    if 0 < float(n_components) < 1:
        return int(default)
    return int(n_components)


class AutoDimReducer(BaseEstimator, TransformerMixin):
    """
    Universal dimensionality reduction step.

    - If method == "pca":
        - dense input -> PCA
        - sparse input -> TruncatedSVD (PCA-like for sparse)
    - If method == "svd": always TruncatedSVD
    Supports float n_components for PCA (e.g., 0.95 variance) and safe SVD fallback.
    """

    def __init__(self, method: str = "pca", n_components: Union[int, float] = 0.95, random_state: int = 42):
        self.method = method
        self.n_components = n_components
        self.random_state = random_state

        self.reducer_ = None
        self.explained_variance_ratio_ = None  # for reporting

    def fit(self, X, y=None):
        method = str(self.method).lower()
        n = self.n_components

        x_sparse = _is_sparse(X)

        if method == "svd":
            n_int = _svd_components_from_float(n, default=50)
            self.reducer_ = TruncatedSVD(n_components=n_int, random_state=self.random_state)
            self.reducer_.fit(X)
        else:
            # method == "pca" (default)
            if x_sparse:
                # PCA doesn't like sparse; use SVD
                n_int = _svd_components_from_float(n, default=50)
                self.reducer_ = TruncatedSVD(n_components=n_int, random_state=self.random_state)
                self.reducer_.fit(X)
            else:
                # Dense PCA:
                # If n is float < 1, force full solver (variance-based)
                if isinstance(n, float) and 0 < n < 1:
                    self.reducer_ = PCA(n_components=n, svd_solver="full")
                else:
                    # int components; randomized is fast + uses random_state
                    self.reducer_ = PCA(n_components=int(n), svd_solver="randomized", random_state=self.random_state)
                self.reducer_.fit(X)

        # expose explained_variance_ratio_ if available
        if hasattr(self.reducer_, "explained_variance_ratio_"):
            self.explained_variance_ratio_ = getattr(self.reducer_, "explained_variance_ratio_")

        return self

    def transform(self, X):
        if self.reducer_ is None:
            raise RuntimeError("AutoDimReducer is not fitted yet.")
        return self.reducer_.transform(X)

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y=y)
        return self.transform(X)


def build_reducer(cfg: Dict[str, Any]):
    """
    Config-driven dimensionality reduction.
    YAML:
      dim_reduction:
        enabled: true/false
        method: "pca" or "svd"
        n_components: 0.95 (PCA variance) OR int (components)
        random_state: 42
    """
    dr = cfg.get("dim_reduction", {}) or {}
    if not bool(dr.get("enabled", False)):
        return None

    method = str(dr.get("method", "pca"))
    n_components = dr.get("n_components", 0.95)
    rs = int(dr.get("random_state", cfg.get("random_state", 42)))

    # ensure numeric
    try:
        if isinstance(n_components, str):
            n_components = float(n_components) if "." in n_components else int(n_components)
    except Exception:
        n_components = 0.95

    return AutoDimReducer(method=method, n_components=n_components, random_state=rs)
