#!/usr/bin/env python3
"""
UNiVA Optional Utility: Batch prediction to a standardized `predictions.csv`.

Design goals:
- Non-breaking: does not touch training or core engine logic.
- Consistent output schema for both classification and regression.
- Config-aware: loads YAML via src.config_loader to align with feature lists and column normalization.
- Graceful: clear messages + non-zero return codes on contract failures.

Usage (examples):
  python -m scripts.predict --config configs/student_dropout_classification.yaml --model models/<domain>/<run_id>/model.joblib --input data/raw/students_raw.csv --include-proba --validate
  python -m scripts.predict --config configs/student_dropout_regression.yaml    --model models/<domain>/<run_id>/model.joblib --input data/raw/students_raw.csv --include-truth --validate
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import joblib


def _try_import_univa() -> Tuple[bool, str]:
    try:
        from src.config_loader import load_config  # noqa: F401
        return True, ""
    except Exception as e:
        return False, f"UNiVA imports failed: {e!r}. Are you running inside the UNiVA repo (with src/ available)?"


def _read_csv(input_path: Path, sep: str = ",") -> pd.DataFrame:
    try:
        return pd.read_csv(input_path, sep=sep, encoding="utf-8-sig")
    except Exception:
        return pd.read_csv(input_path, sep=sep)


def _norm_col_name_fallback(x: Any) -> str:
    s = str(x)
    return " ".join(s.split()).strip()


def _normalize_df_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    try:
        from src.modeling import _norm_col_name  # type: ignore
        df.columns = [_norm_col_name(c) for c in df.columns]
    except Exception:
        df.columns = [_norm_col_name_fallback(c) for c in df.columns]
    df.columns = df.columns.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return df


def _get_task_and_target(cfg: Dict[str, Any]) -> Tuple[str, str]:
    pred = cfg.get("prediction", {}) or {}
    tgt = cfg.get("target", {}) or {}
    task = cfg.get("task", {}) or {}

    task_type = (task.get("type") or pred.get("task_type") or "").strip().lower()
    if task_type in {"multiclass", "binary"}:
        task_type = "classification"
    if task_type not in {"classification", "regression"}:
        raise ValueError(f"Unsupported or missing task type in config. Got: {task_type!r}")

    target_col = (pred.get("target_column") or tgt.get("column") or "").strip()
    if not target_col:
        raise ValueError("Missing target column in config (prediction.target_column preferred).")

    target_col = _norm_col_name_fallback(target_col)
    return task_type, target_col


def _get_id_columns(cfg: Dict[str, Any]) -> list[str]:
    feats = cfg.get("features", {}) or {}
    ids = feats.get("id_columns") if isinstance(feats, dict) else None
    if not isinstance(ids, list):
        return []
    return [_norm_col_name_fallback(x) for x in ids if str(x).strip()]


def _get_feature_columns(cfg: Dict[str, Any]) -> list[str]:
    feats = cfg.get("features", {}) or {}
    cols: list[str] = []
    if isinstance(feats, dict):
        for k in ["numeric_scaled", "categorical_raw", "binary_flags", "derived"]:
            v = feats.get(k)
            if isinstance(v, list):
                cols.extend([_norm_col_name_fallback(x) for x in v if str(x).strip()])
        ignore = feats.get("ignore")
        if isinstance(ignore, list):
            ignore_set = set(_norm_col_name_fallback(x) for x in ignore)
            cols = [c for c in cols if c not in ignore_set]

    # De-dup preserve order
    seen = set()
    out = []
    for c in cols:
        if c and c not in seen:
            out.append(c)
            seen.add(c)
    return out


def _parse_run_context(model_path: Path) -> Dict[str, str]:
    parts = model_path.resolve().parts
    ctx = {"domain": "unknown_domain", "run_id": "unknown_run", "model_name": model_path.stem}
    try:
        idx = parts.index("models")
        if idx + 2 < len(parts):
            ctx["domain"] = parts[idx + 1]
            ctx["run_id"] = parts[idx + 2]
    except Exception:
        pass
    return ctx


def _safe_validate_against_contract(df: pd.DataFrame, cfg: Dict[str, Any]) -> Tuple[bool, str]:
    try:
        from src.data_quality import assess_dataset, has_blocking_errors  # type: ignore
        assessment, issues = assess_dataset(df, cfg)
        if has_blocking_errors(issues):
            msgs = []
            for it in issues[:25]:
                try:
                    msgs.append(f"- {it.code}: {it.message}")
                except Exception:
                    msgs.append(f"- {str(it)}")
            return False, "Blocking data-quality errors:\n" + "\n".join(msgs)
        return True, "Data-quality validation passed."
    except Exception as e:
        return True, f"(Validation skipped) Could not run UNiVA data_quality module: {e!r}"


def _standardize_predictions_output(
    *,
    df_in: pd.DataFrame,
    y_pred,
    task_type: str,
    class_labels: Optional[list[str]],
    proba: Optional[pd.DataFrame],
    id_cols: list[str],
    target_col: Optional[str],
    include_truth: bool,
    ctx: Dict[str, str],
) -> pd.DataFrame:
    now = datetime.now().isoformat(timespec="seconds")

    out = pd.DataFrame()

    # row_id: first id column if present in df; else use index
    row_id_src = id_cols[0] if id_cols else None
    if row_id_src and row_id_src in df_in.columns:
        out["row_id"] = df_in[row_id_src].astype(str)
    else:
        out["row_id"] = df_in.index.astype(str)

    # other id columns (useful for business consumption)
    for c in id_cols:
        if c in df_in.columns and c != row_id_src:
            out[c] = df_in[c]

    out["y_pred"] = y_pred

    # proba columns (classification)
    if task_type == "classification" and proba is not None and class_labels is not None:
        for lab in class_labels:
            if lab in proba.columns:
                out[f"proba_{lab}"] = proba[lab]

    # include truth if requested and present
    if include_truth and target_col and (target_col in df_in.columns):
        out["y_true"] = df_in[target_col]
        if task_type == "classification":
            out["correct"] = (out["y_true"].astype(str) == out["y_pred"].astype(str))
        else:
            try:
                out["error"] = out["y_true"].astype(float) - out["y_pred"].astype(float)
            except Exception:
                pass

    # traceability (stable schema)
    out["domain"] = ctx.get("domain", "unknown_domain")
    out["run_id"] = ctx.get("run_id", "unknown_run")
    out["model_name"] = ctx.get("model_name", "model")
    out["task_type"] = task_type
    out["scored_at"] = now

    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="UNiVA batch prediction to standardized predictions.csv")
    ap.add_argument("--config", type=str, required=True, help="Path to YAML config used to train the model.")
    ap.add_argument("--model", type=str, required=True, help="Path to model.joblib (fitted pipeline).")
    ap.add_argument("--input", type=str, required=True, help="Input CSV to score.")
    ap.add_argument(
        "--output",
        type=str,
        default="",
        help="Output predictions.csv path. If empty, auto-pick reports/<domain>/<run_id>/predictions.csv when possible.",
    )
    ap.add_argument("--include-proba", action="store_true", help="Include predict_proba columns when available (classification).")
    ap.add_argument("--no-proba", action="store_true", help="Force disable proba output even if model supports it.")
    ap.add_argument("--include-truth", action="store_true", help="If target exists in input, include y_true and error/correct columns.")
    ap.add_argument("--validate", action="store_true", help="Run UNiVA data_quality validation before scoring (recommended).")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    model_path = Path(args.model)
    input_path = Path(args.input)

    if not cfg_path.exists():
        print(f"ERROR: Config not found: {cfg_path}", file=sys.stderr)
        return 2
    if not model_path.exists():
        print(f"ERROR: Model not found: {model_path}", file=sys.stderr)
        return 2
    if not input_path.exists():
        print(f"ERROR: Input CSV not found: {input_path}", file=sys.stderr)
        return 2

    ok, msg = _try_import_univa()
    if not ok:
        print(f"ERROR: {msg}", file=sys.stderr)
        return 2

    from src.config_loader import load_config  # type: ignore

    cfg = load_config(cfg_path)

    sep = (cfg.get("data", {}) or {}).get("sep", ",")
    df = _normalize_df_columns(_read_csv(input_path, sep=sep))

    task_type, target_col = _get_task_and_target(cfg)
    id_cols = _get_id_columns(cfg)
    feat_cols = _get_feature_columns(cfg)

    if args.validate:
        okv, msgv = _safe_validate_against_contract(df, cfg)
        if not okv:
            print(msgv, file=sys.stderr)
            return 3
        print(msgv)

    # X construction: use feature list when provided; else use all non-target columns
    if feat_cols:
        missing = [c for c in feat_cols if c not in df.columns]
        if missing:
            print("ERROR: Input is missing required feature columns from config:", file=sys.stderr)
            for m in missing[:50]:
                print(" -", m, file=sys.stderr)
            print("Tip: Run the engine Phase 1 (data quality) to get remediation guidance.", file=sys.stderr)
            return 3
        X = df[feat_cols].copy()
    else:
        X = df.copy()

    # Drop target if present (avoid leakage)
    if target_col in X.columns:
        X = X.drop(columns=[target_col])

    pipe = joblib.load(model_path)

    y_pred = pipe.predict(X)

    proba_df = None
    class_labels = None
    want_proba = bool(args.include_proba) and not bool(args.no_proba)

    if task_type == "classification" and want_proba and hasattr(pipe, "predict_proba"):
        try:
            proba = pipe.predict_proba(X)
            if hasattr(pipe, "classes_"):
                class_labels = [str(x) for x in pipe.classes_]
            else:
                class_labels = [str(i) for i in range(proba.shape[1])]
            proba_df = pd.DataFrame(proba, columns=class_labels)
        except Exception:
            proba_df, class_labels = None, None

    ctx = _parse_run_context(model_path)

    out = _standardize_predictions_output(
        df_in=df,
        y_pred=y_pred,
        task_type=task_type,
        class_labels=class_labels,
        proba=proba_df,
        id_cols=id_cols,
        target_col=target_col,
        include_truth=bool(args.include_truth),
        ctx=ctx,
    )

    # Output path selection
    out_path: Path
    if args.output and args.output.strip():
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        # Prefer reports/<domain>/<run_id>/predictions.csv if running in repo
        root = None
        for p in [cfg_path.parent, *cfg_path.parents]:
            if (p / "reports").exists() and (p / "src").exists():
                root = p
                break
        if root:
            out_path = root / "reports" / ctx["domain"] / ctx["run_id"] / "predictions.csv"
            out_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_path = Path("predictions.csv")

    out.to_csv(out_path, index=False, encoding="utf-8")
    print(f"✅ Wrote predictions: {out_path}")
    print(f"Rows: {len(out):,} | Task: {task_type} | Domain: {ctx.get('domain')} | Run: {ctx.get('run_id')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
