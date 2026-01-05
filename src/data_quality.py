from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd


@dataclass
class DataIssue:
    severity: str   # "info" | "warn" | "error"
    category: str   # "schema" | "missingness" | "types" | ...
    message: str
    details: Optional[Dict[str, Any]] = None

def _norm_col(x: Any) -> str:
    """
    Normalize column names for contract comparisons.
    Keeps it deterministic and consistent with modeling's final sanitize:
      - cast to str
      - collapse any whitespace (tabs/newlines/multiple spaces) into single space
      - strip ends
    """
    s = str(x) if x is not None else ""
    s = " ".join(s.split())  # collapses all whitespace incl. tabs/newlines
    return s.strip()

def _collect_expected_feature_cols(cfg: Dict[str, Any]) -> Set[str]:
    feats = cfg.get("features", {}) or {}
    expected: Set[str] = set()

    for k in ["numeric_scaled", "numeric_raw", "categorical_raw", "binary_flags", "onehot", "ordinal", "text"]:
        for col in (feats.get(k) or []):
            expected.add(_norm_col(col))

    return expected

def _get_target_col(cfg: Dict[str, Any]) -> str:
    pred = cfg.get("prediction", {}) or {}
    if pred.get("target_column"):
        return _norm_col(pred["target_column"])
    
    tgt = cfg.get("target", {}) or {}
    if tgt.get("column"):
        return _norm_col(tgt["column"])
    
    return "Target"

def assess_dataset(
    df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[DataIssue]]:
    """
    Deterministic dataset contract + quality assessment.
    Returns (summary_dict, issues_list).
    """
    issues: List[DataIssue] = []

    dq_cfg = cfg.get("data_quality", {}) or {}

    # ---- YAML-aligned settings (with backward-compatible fallbacks) ----
    enforce_feature_lists = bool(dq_cfg.get("enforce_feature_lists", dq_cfg.get("require_feature_columns", True)))
    allow_extra_columns = bool(dq_cfg.get("allow_extra_columns", True))
    allow_missing_columns = bool(dq_cfg.get("allow_missing_columns", not enforce_feature_lists))
    target_required = bool(dq_cfg.get("target_required", True))

    max_missing_frac = float(dq_cfg.get("max_missing_rate", dq_cfg.get("max_missing_frac", 0.20)))
    top_n_missing_cols = int(dq_cfg.get("top_n_missing_cols", 15))

    duplicate_rows_mode = str(dq_cfg.get("duplicate_rows", "warn")).lower()  # ignore|warn|fail
    label_issues_mode = str(dq_cfg.get("label_issues", "warn")).lower()      # ignore|warn|fail

    target_col = _get_target_col(cfg)
    expected_features = _collect_expected_feature_cols(cfg)

    # ---- normalize dataset columns defensively ----
    raw_cols = [str(c) for c in df.columns]
    cols = [_norm_col(c) for c in df.columns]
    col_set = set(cols)

    # maps for rename hints
    norm_map = {raw: _norm_col(raw) for raw in raw_cols}
    norm_to_raw: Dict[str, List[str]] = {}
    for raw, n in norm_map.items():
        norm_to_raw.setdefault(n, []).append(raw)

    def _sev_from_mode(mode: str, default: str = "warn") -> str:
        mode = (mode or default).lower()
        if mode == "fail":
            return "error"
        if mode == "ignore":
            return "info"
        return "warn"

    # --------------------
    # Schema contract checks
    # --------------------
    if target_required and target_col not in col_set:
        issues.append(
            DataIssue(
                severity="error",
                category="schema",
                message=f"Target column '{target_col}' not found in dataset.",
                details={"target_col": target_col, "raw_candidates": norm_to_raw.get(target_col, [])},
            )
        )

    missing_features = sorted(list(expected_features - col_set))
    extra_features = sorted(list(col_set - expected_features - {target_col}))

    # Missing expected features
    if missing_features:
        if enforce_feature_lists and (not allow_missing_columns):
            sev = "error"
            msg = f"Missing {len(missing_features)} feature columns required by YAML (enforce_feature_lists=true)."
        elif enforce_feature_lists:
            sev = "warn"
            msg = f"Missing {len(missing_features)} feature columns from YAML (enforce_feature_lists=true, allow_missing_columns=true)."
        else:
            sev = "info"
            msg = f"Missing {len(missing_features)} feature columns listed in YAML (enforce_feature_lists=false)."

        issues.append(
            DataIssue(
                severity=sev,
                category="schema",
                message=msg,
                details={"missing_features": missing_features[:200]},
            )
        )

    if (not allow_extra_columns) and extra_features:
        issues.append(
            DataIssue(
                severity="warn",
                category="schema",
                message=f"Found {len(extra_features)} extra columns not listed in YAML (allow_extra_columns=false).",
                details={"extra_columns": extra_features[:200]},
            )
        )
    elif extra_features:
        issues.append(
            DataIssue(
                severity="info",
                category="schema",
                message=f"Found {len(extra_features)} extra columns not listed in YAML (these will be ignored unless you add them).",
                details={"extra_columns": extra_features[:200]},
            )
        )

    # --------------------
    # Missingness checks
    # --------------------
    # Use normalized column names when computing missingness display
    df_norm = df.copy()
    df_norm.columns = cols

    miss = df_norm.isna().mean().sort_values(ascending=False)
    worst = miss[miss > 0].head(top_n_missing_cols)

    too_missing = miss[miss > max_missing_frac]
    if len(too_missing) > 0:
        issues.append(
            DataIssue(
                severity="warn",
                category="missingness",
                message=f"{len(too_missing)} columns exceed missingness threshold ({max_missing_frac:.0%}).",
                details={"too_missing": too_missing.head(50).to_dict()},
            )
        )

    # --------------------
    # Duplicate row checks
    # --------------------
    dup_count = int(df_norm.duplicated().sum())
    if dup_count > 0:
        sev = _sev_from_mode(duplicate_rows_mode, default="warn")
        issues.append(
            DataIssue(
                severity=sev,
                category="duplicates",
                message=f"Found {dup_count} duplicate rows.",
                details={"duplicate_rows": dup_count, "mode": duplicate_rows_mode},
            )
        )

    # --------------------
    # Label sanity checks
    # --------------------
    # Only if target exists
    if target_col in df_norm.columns:
        y = df_norm[target_col]

        n_missing_y = int(pd.isna(y).sum())
        if n_missing_y > 0:
            sev = _sev_from_mode(label_issues_mode, default="warn")
            issues.append(
                DataIssue(
                    severity=sev,
                    category="label",
                    message=f"Target column has {n_missing_y} missing values.",
                    details={"missing_target": n_missing_y, "mode": label_issues_mode},
                )
            )

        pred = cfg.get("prediction", {}) or {}
        classes = pred.get("classes") or []
        if isinstance(classes, list) and classes:
            observed = set([str(v) for v in pd.Series(y).dropna().unique()])
            expected = set([str(v) for v in classes])
            unexpected = sorted(list(observed - expected))
            missing_labels = sorted(list(expected - observed))

            if unexpected:
                sev = _sev_from_mode(label_issues_mode, default="warn")
                issues.append(
                    DataIssue(
                        severity=sev,
                        category="label",
                        message=f"Observed target has labels not listed in YAML prediction.classes ({len(unexpected)}).",
                        details={"unexpected_labels": unexpected[:50]},
                    )
                )

            if missing_labels:
                issues.append(
                    DataIssue(
                        severity="info",
                        category="label",
                        message=f"Some YAML classes are not present in this dataset/split ({len(missing_labels)}).",
                        details={"missing_labels_in_data": missing_labels[:50]},
                    )
                )

    # --------------------
    # Remediation categories (deterministic)
    # --------------------
    remediation: Dict[str, List[str]] = {
        "schema_contract": [],
        "missingness": [],
        "duplicates": [],
        "label": [],
    }

    if target_required and target_col not in col_set:
        remediation["schema_contract"].append(
            f"Add/rename the target column to '{target_col}' (matches YAML prediction.target_column)."
        )

    if missing_features:
        remediation["schema_contract"].append(
            "Fix missing feature columns: rename dataset columns to match YAML, remove missing columns from YAML, "
            "or engineer them upstream."
        )

    if extra_features and not allow_extra_columns:
        remediation["schema_contract"].append(
            "Drop extra columns upstream, or add them under YAML features to include them."
        )

    if len(too_missing) > 0:
        remediation["missingness"].append(
            "For high-missingness columns: decide imputation strategy, add missing_indicators, "
            "or remove columns if they carry little signal."
        )

    if dup_count > 0:
        remediation["duplicates"].append(
            "Deduplicate upstream (or define a unique-key policy) before training."
        )

    # label suggestions only when issues exist
    if any(i.category == "label" for i in issues):
        remediation["label"].append(
            "Validate target labels against YAML prediction.classes; fix unexpected values and handle missing targets."
        )

    # flat suggestions for compatibility with your current renderer
    suggestions: List[str] = [s for cat in remediation.values() for s in cat]

    summary = {
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "target_col": target_col,
        "expected_feature_count": int(len(expected_features)),
        "missing_feature_count": int(len(missing_features)),
        "extra_column_count": int(len(extra_features)),
        "missingness_top": worst.to_dict(),
        "thresholds": {
            "max_missing_frac": max_missing_frac,
            "enforce_feature_lists": enforce_feature_lists,
            "allow_missing_columns": allow_missing_columns,
            "allow_extra_columns": allow_extra_columns,
            "target_required": target_required,
            "duplicate_rows_mode": duplicate_rows_mode,
            "label_issues_mode": label_issues_mode,
        },
        "remediation": remediation,
        "suggestions": suggestions,
        "issues": [issue.__dict__ for issue in issues],
    }
    return summary, issues

def has_blocking_errors(issues: List[DataIssue]) -> bool:
    return any(i.severity == "error" for i in issues)


def render_md_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Data Quality & Schema Contract Report\n")
    lines.append(f"- Rows: **{summary['shape']['rows']}**")
    lines.append(f"- Columns: **{summary['shape']['cols']}**")
    lines.append(f"- Target: **{summary['target_col']}**\n")

    lines.append("## Summary\n")
    lines.append(f"- Expected features (YAML): **{summary['expected_feature_count']}**")
    lines.append(f"- Missing required features: **{summary['missing_feature_count']}**")
    lines.append(f"- Extra columns: **{summary['extra_column_count']}**\n")

    lines.append("## Top missingness\n")
    if summary["missingness_top"]:
        for k, v in list(summary["missingness_top"].items())[:15]:
            lines.append(f"- {k}: {v:.2%}")
    else:
        lines.append("- (No missing values detected.)")

    lines.append("\n## Issues\n")
    if summary["issues"]:
        for it in summary["issues"]:
            lines.append(f"- **{it['severity'].upper()}** [{it['category']}]: {it['message']}")
    else:
        lines.append("- None")

    lines.append("\n## Recommendations\n")
    if summary["suggestions"]:
        for s in summary["suggestions"]:
            lines.append(f"- {s}")
    else:
        lines.append("- None")

    return "\n".join(lines) + "\n"
