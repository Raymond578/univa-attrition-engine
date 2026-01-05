from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


@dataclass
class FeatureEngineeringConfig:
    enabled: bool = False

    # Generic FE knobs (universal)
    missing_indicators: bool = True

    winsorize_enabled: bool = False
    winsorize_lower_q: float = 0.01
    winsorize_upper_q: float = 0.99

    rare_cats_enabled: bool = False
    rare_min_freq: float = 0.01
    rare_other_label: str = "__OTHER__"

    log1p_enabled: bool = False
    log1p_columns: Optional[List[str]] = None

    binning_enabled: bool = False
    binning_columns: Optional[List[str]] = None
    binning_bins: int = 5
    binning_strategy: str = "quantile"  # "quantile" or "uniform"


def _cfg(cfg: Dict[str, Any]) -> FeatureEngineeringConfig:
    fe = cfg.get("feature_engineering", {}) or {}
    wins = fe.get("winsorize", {}) or {}
    rare = fe.get("rare_categories", {}) or {}
    log1p = fe.get("log1p", {}) or {}
    binning = fe.get("binning", {}) or {}

    return FeatureEngineeringConfig(
        enabled=bool(fe.get("enabled", False)),
        missing_indicators=bool(fe.get("missing_indicators", True)),

        winsorize_enabled=bool(wins.get("enabled", False)),
        winsorize_lower_q=float(wins.get("lower_quantile", 0.01)),
        winsorize_upper_q=float(wins.get("upper_quantile", 0.99)),

        rare_cats_enabled=bool(rare.get("enabled", False)),
        rare_min_freq=float(rare.get("min_freq", 0.01)),
        rare_other_label=str(rare.get("other_label", "__OTHER__")),

        log1p_enabled=bool(log1p.get("enabled", False)),
        log1p_columns=log1p.get("columns", None),

        binning_enabled=bool(binning.get("enabled", False)),
        binning_columns=binning.get("columns", None),
        binning_bins=int(binning.get("n_bins", 5)),
        binning_strategy=str(binning.get("strategy", "quantile")),
    )


class TabularFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Universal, config-driven feature engineering for tabular data.

    Works on pandas DataFrames and returns a pandas DataFrame.
    """

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self._fe = _cfg(cfg)

        # learned on fit()
        self._numeric_cols: List[str] = []
        self._cat_cols: List[str] = []
        self._winsor_limits: Dict[str, tuple[float, float]] = {}
        self._rare_maps: Dict[str, set] = {}
        self._missing_cols: List[str] = []

    def fit(self, X: pd.DataFrame, y=None):
        if not self._fe.enabled:
            return self

        X = X.copy()

        self._numeric_cols = list(X.select_dtypes(include=["number"]).columns)
        self._cat_cols = list(X.select_dtypes(include=["object", "category", "bool"]).columns)

        # Missing indicator columns
        if self._fe.missing_indicators:
            self._missing_cols = [c for c in X.columns if X[c].isna().any()]

        # Winsorization limits (numeric only)
        if self._fe.winsorize_enabled:
            lo_q = self._fe.winsorize_lower_q
            hi_q = self._fe.winsorize_upper_q
            for c in self._numeric_cols:
                s = pd.to_numeric(X[c], errors="coerce")
                lo = float(s.quantile(lo_q))
                hi = float(s.quantile(hi_q))
                if lo > hi:
                    lo, hi = hi, lo
                self._winsor_limits[c] = (lo, hi)

        # Rare-category grouping (categorical only)
        if self._fe.rare_cats_enabled:
            min_freq = self._fe.rare_min_freq
            for c in self._cat_cols:
                vc = X[c].astype("object").fillna(self._fe.rare_other_label).value_counts(normalize=True)
                keep = set(vc[vc >= min_freq].index.tolist())
                self._rare_maps[c] = keep

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._fe.enabled:
            return X

        df = X.copy()

        # 1) Missing indicators
        if self._fe.missing_indicators and self._missing_cols:
            for c in self._missing_cols:
                df[f"{c}__is_missing"] = df[c].isna().astype(int)

        # 2) Winsorize numeric columns
        if self._fe.winsorize_enabled and self._winsor_limits:
            for c, (lo, hi) in self._winsor_limits.items():
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce").clip(lower=lo, upper=hi)

        # 3) Rare categories to __OTHER__
        if self._fe.rare_cats_enabled and self._rare_maps:
            other = self._fe.rare_other_label
            for c, keep in self._rare_maps.items():
                if c in df.columns:
                    s = df[c].astype("object").fillna(other)
                    df[c] = np.where(s.isin(keep), s, other)

        # 4) Optional log1p
        if self._fe.log1p_enabled:
            cols = self._fe.log1p_columns or []
            for c in cols:
                if c in df.columns:
                    s = pd.to_numeric(df[c], errors="coerce")
                    # log1p requires >= -1
                    df[f"{c}__log1p"] = np.where(s >= -1, np.log1p(s), np.nan)

        # 5) Optional binning (creates categorical bins)
        if self._fe.binning_enabled:
            cols = self._fe.binning_columns or []
            n_bins = self._fe.binning_bins
            strat = self._fe.binning_strategy
            for c in cols:
                if c in df.columns:
                    s = pd.to_numeric(df[c], errors="coerce")
                    newc = f"{c}__bin"
                    try:
                        if strat == "uniform":
                            df[newc] = pd.cut(s, bins=n_bins, duplicates="drop").astype("object")
                        else:
                            df[newc] = pd.qcut(s, q=n_bins, duplicates="drop").astype("object")
                    except Exception:
                        # if binning fails (too few unique values), skip
                        pass

        return df


def build_feature_engineer(cfg: Dict[str, Any]):
    """
    Returns:
      - TabularFeatureEngineer(cfg) if enabled
      - "passthrough" if disabled
    """
    fe = _cfg(cfg)
    if not fe.enabled:
        return "passthrough"
    return TabularFeatureEngineer(cfg)
