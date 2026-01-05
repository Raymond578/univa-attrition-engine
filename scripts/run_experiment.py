from __future__ import annotations

import os
import argparse
import sys
import io
import traceback

import numpy as np
import pandas as pd
import json

from pathlib import Path

# Ensure repo root is on sys.path so `import src...` works when running as a script
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from contextlib import contextmanager

from src.data_quality import assess_dataset, has_blocking_errors, render_md_report

# --- Ensure repo root is on sys.path so `import src...` works (MUST be before src imports) ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# -------------------------------------------------------------------------------------------

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.config_loader import load_config
from src import modeling

from src.artifacts import (
    make_run_id,
    build_run_paths,
    save_pipeline,
    save_latest_pointer,
    save_config_snapshot,
    save_data_fingerprint,
    save_metrics,
    save_notes,
    save_run_manifest,
)

from src.report_plots import (
    plot_missingness,
    plot_numeric_corr,
    plot_confusion_matrix,
    plot_per_class_f1,
    plot_learning_curve,
    plot_permutation_importance,
    plot_regression_actual_vs_pred,
    plot_regression_residuals,
    plot_explained_variance,
    plot_group_metric_bars,
    plot_tpr_gap_heatmap,
    plot_group_metrics_heatmap,
)

from src.fairness_audit import (
    build_sensitive_groups,
    group_sliced_metrics,
    group_sliced_metrics_regression,
    fairness_summary_multiclass,
    fairness_summary_regression,
)

from src.genai_pipeline import run_genai_for_run


class _Logger:
    """Write to console AND a file."""
    def __init__(self, console, file_obj):
        self.console = console
        self.file_obj = file_obj

    def write(self, s: str) -> int:
        # Write to console
        self.console.write(s)
        self.console.flush()
        # Write to log file
        self.file_obj.write(s)
        self.file_obj.flush()
        return len(s)

    def flush(self) -> None:
        self.console.flush()
        self.file_obj.flush()

    def isatty(self) -> bool:
        # Keep interactive-friendly behavior where possible
        return getattr(self.console, "isatty", lambda: False)()


def _setup_run_log(project_root: Path, domain: str, run_id: str):
    """
    Capture all console output for this run into:
      logs/<domain>/<run_id>.log
    Returns (log_file_handle, orig_stdout, orig_stderr, log_path)
    """
    logs_dir = project_root / "logs" / domain
    logs_dir.mkdir(parents=True, exist_ok=True)

    log_path = logs_dir / f"{run_id}.log"

    # run-level log: overwrite per run (use "a" if you prefer append)
    f = open(log_path, "w", encoding="utf-8")

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    f.write("=" * 90 + "\n")
    f.write(f"RUN START  | {stamp} | domain={domain} | run_id={run_id}\n")
    f.write("=" * 90 + "\n\n")
    f.flush()

    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = _Logger(orig_out, f)
    sys.stderr = _Logger(orig_err, f)

    return f, orig_out, orig_err, log_path


# ---------------------------
# Helpers
# ---------------------------
def _get_domain(cfg: Dict[str, Any], config_path: str) -> str:
    meta = cfg.get("meta", {}) or {}
    domain = meta.get("domain_label") or cfg.get("domain")
    if domain:
        return str(domain).replace(" ", "_").lower()
    return Path(config_path).stem.replace(" ", "_").lower()


def _get_raw_path(cfg: Dict[str, Any], project_root: Path) -> Path:
    raw_rel = Path(cfg["paths"]["raw_data"])
    return raw_rel if raw_rel.is_absolute() else (project_root / raw_rel)


def _normalize_task_type(cfg: Dict[str, Any]) -> str:
    """
    Accepts different schema styles:
    - cfg.task.type = classification/regression/clustering
    - cfg.prediction.task_type = multiclass/binary/regression/clustering
    Defaults to classification.
    """
    task_cfg = cfg.get("task", {}) or {}
    t = (task_cfg.get("type") or "").strip().lower()
    if t in {"classification", "regression", "clustering"}:
        return t

    pred = cfg.get("prediction", {}) or {}
    pt = (pred.get("task_type") or "").strip().lower()
    if pt in {"multiclass", "binary", "classification"}:
        return "classification"
    if pt in {"regression"}:
        return "regression"
    if pt in {"clustering"}:
        return "clustering"

    return "classification"


def _banner(lines: list[str]) -> None:
    print("\n" + "=" * 78)
    for ln in lines:
        print(ln)
    print("=" * 78 + "\n")


def _phase(title: str) -> None:
    print("\n" + "-" * 78)
    print(title)
    print("-" * 78)


def _infer_num_cat_cols(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Lightweight inference for story printing only.
    Universal_preprocessor may do more, but this is a safe overview.
    """
    num_cols = list(df.select_dtypes(include=["number", "bool"]).columns)
    cat_cols = [c for c in df.columns if c not in num_cols]
    return num_cols, cat_cols


def _print_phase4_saved(saved_items: List[Path]) -> None:
    if not saved_items:
        print("Phase 4 outputs: (none recorded)")
        return
    print("\n✅ Phase 4 outputs saved:")
    for p in saved_items:
        try:
            print(" -", p)
        except Exception:
            pass


def _compute_excluded_groups_preview(
    groups_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    min_group_size: int,
    max_preview: int = 8,
    kept_metric: str = "accuracy",
) -> pd.DataFrame:
    """
    Compute which groups (feature=value) are below min_group_size.

    groups_df: one column per sensitive feature.
    metrics_df: output from group_sliced_metrics(), containing columns:
        group_feature, group_value, n, metric, value

    kept_metric: metric name to use when deciding which groups are "kept"
                 (default: "accuracy" for classification).
    """
    # Gather all raw group counts from groups_df
    raw_rows = []
    for col in groups_df.columns:
        vc = groups_df[col].value_counts(dropna=False)
        for gv, n in vc.items():
            raw_rows.append({"group_feature": col, "group_value": str(gv), "n_raw": int(n)})
    raw_counts = pd.DataFrame(raw_rows)

    if metrics_df is None or metrics_df.empty:
        # If we have no metrics, we can still preview excluded groups
        excluded = raw_counts[raw_counts["n_raw"] < min_group_size].sort_values(
            ["group_feature", "n_raw"], ascending=[True, True]
        )
        return excluded.head(max_preview)

    # Use the metrics_df group list (post-filtered) as the “kept” set
    kept = (
        metrics_df[metrics_df["metric"] == kept_metric][["group_feature", "group_value"]]
        .drop_duplicates()
        .copy()
        if "metric" in metrics_df.columns
        else metrics_df[["group_feature", "group_value"]].drop_duplicates().copy()
    )

    merged = raw_counts.merge(
        kept,
        on=["group_feature", "group_value"],
        how="left",
        indicator=True,
    )
    merged["kept"] = merged["_merge"].eq("both")
    merged.drop(columns=["_merge"], inplace=True)

    excluded = merged[(merged["n_raw"] < min_group_size)].sort_values(
        ["group_feature", "n_raw"], ascending=[True, True]
    )

    return excluded.head(max_preview)


def _should_skip_learning_curve(
    *,
    task_type: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    lc_enabled: bool,
    lc_cv: int,
    lc_min_train_rows: int,
    lc_require_min_class_ge_cv: bool,
) -> Optional[str]:
    """
    Returns a string reason if we should skip learning curve, else None.
    """
    if not lc_enabled:
        return "disabled via reporting.learning_curve.enabled=false"

    n_train = int(len(X_train))
    if n_train < int(lc_min_train_rows):
        return f"train rows ({n_train}) < min_train_rows ({lc_min_train_rows})"

    t = str(task_type).lower().strip()
    if t == "classification":
        y = pd.Series(y_train)
        if y.nunique(dropna=False) < 2:
            return "training target has < 2 classes"

        if lc_require_min_class_ge_cv:
            try:
                min_class = int(y.value_counts(dropna=False).min())
                if min_class < int(lc_cv):
                    return f"minority class count ({min_class}) < cv ({lc_cv}) -> unstable StratifiedKFold"
            except Exception:
                # If anything goes wrong, be conservative and skip
                return "unable to validate class counts for CV stability"

    elif t == "regression":
        # Practical minimum for CV to behave; not a strict rule but avoids silly fold sizes
        if n_train < int(lc_cv) * 2:
            return f"train rows ({n_train}) too small for cv={lc_cv}"

    return None


# ---------------------------
# Main
# ---------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML config path, e.g. configs/student_dropout.yaml")
    args = ap.parse_args()

    # ------------------------------------------------------------------
    # IMPORTANT: set up run log BEFORE loading YAML so config parse errors
    # are captured in the log file too.
    # Output folders are keyed off the config filename (stable + predictable).
    # ------------------------------------------------------------------
    domain = Path(args.config).stem.replace(" ", "_").lower()
    run_id = make_run_id(domain)

    log_f = None
    orig_out = None
    orig_err = None
    log_path = None

    try:
        log_f, orig_out, orig_err, log_path = _setup_run_log(PROJECT_ROOT, domain, run_id)
        print(f"(Run log will be saved to: {log_path})")

        # Load raw config (for paths/meta). Do this AFTER log setup.
        try:
            cfg = load_config(PROJECT_ROOT / args.config)
        except Exception:
            print(f"❌ Failed to load YAML config: {args.config}")
            traceback.print_exc()

            # Create a small proof artifact under reports/<domain>/<run_id>/ so test evidence exists
            err_dir = PROJECT_ROOT / "reports" / domain / run_id
            err_dir.mkdir(parents=True, exist_ok=True)
            (err_dir / "config_load_error.txt").write_text(
                "Failed to load YAML config. See stack trace in run log.\n"
                f"Config: {args.config}\n",
                encoding="utf-8",
            )
            return 2

        # Keep domain folders stable (config filename), but report if YAML suggests another label
        try:
            cfg_domain = _get_domain(cfg, args.config)
            if cfg_domain != domain:
                print(
                    f"(Note: cfg domain_label '{cfg_domain}' differs from config filename; "
                    f"using '{domain}' for output folders.)"
                )
        except Exception:
            pass

        mlops_cfg = cfg.get("mlops", {}) or {}
        models_root = mlops_cfg.get("models_root", "models")
        reports_root = mlops_cfg.get("reports_root", "reports")

        run_paths = build_run_paths(
            project_root=PROJECT_ROOT,
            domain=domain,
            run_id=run_id,
            models_root=models_root,
            reports_root=reports_root,
        )

        raw_path = _get_raw_path(cfg, PROJECT_ROOT)

        # Track saved items for Phase 4 narration
        saved_phase4: List[Path] = []

        # Load data via modeling (keeps notebooks consistent)
        _phase("🧩 Phase 1/6 — Data loading + split")
        try:
            cfg, X_train, X_test, y_train, y_test = modeling.load_data_and_split(args.config)
        except ValueError as e:
            print("🛑 Data quality gate blocked the run (graceful exit).")
            print(str(e))
            return 3

        # task_type: prefer cfg task/prediction schema, fallback to cfg
        task_type = _normalize_task_type(cfg)

        # -------------------------------------------------------
        # Reporting / plotting controls (YAML-driven)
        # -------------------------------------------------------
        reporting_cfg = cfg.get("reporting", {}) or {}
        lc_cfg = reporting_cfg.get("learning_curve", {}) or {}
        LC_ENABLED = bool(lc_cfg.get("enabled", True))
        LC_CV = int(lc_cfg.get("cv", 3))
        LC_MIN_TRAIN_ROWS = int(lc_cfg.get("min_train_rows", 50))
        LC_REQUIRE_MIN_CLASS_GE_CV = bool(lc_cfg.get("require_min_class_count_ge_cv", True))

        # Permutation importance controls (can be expensive on wide tabular data)
        pi_cfg = reporting_cfg.get("permutation_importance", {}) or {}
        PI_ENABLED = bool(pi_cfg.get("enabled", True))
        PI_TOP_N = int(pi_cfg.get("top_n", 20))
        PI_N_REPEATS = int(pi_cfg.get("n_repeats", 3))
        PI_MAX_ROWS = int(pi_cfg.get("max_rows", 2000))


        # --- Data Quality / Contract Check ---
        dq_cfg = cfg.get("data_quality", {}) or {}
        dq_mode = str(dq_cfg.get("mode", "warn")).lower()  # "warn" | "fail"

        target_col = (
            cfg.get("target", {}).get("column")
            or cfg.get("prediction", {}).get("target_column")
            or "Target"
        )

        # Assess full dataset (train + test) for more universal coverage
        df_assess = pd.concat(
            [
                X_train.assign(**{target_col: y_train.values}),
                X_test.assign(**{target_col: y_test.values}),
            ],
            axis=0,
            ignore_index=True,
        )

        dq_summary, dq_issues = assess_dataset(df_assess, cfg)

        run_paths.reports_dir.mkdir(parents=True, exist_ok=True)

        dq_json = run_paths.reports_dir / "data_quality.json"
        dq_md = run_paths.reports_dir / "data_quality.md"
        dq_json.write_text(json.dumps(dq_summary, indent=2, default=str), encoding="utf-8")
        dq_md.write_text(render_md_report(dq_summary), encoding="utf-8")

        print(f"Data quality report: {dq_md}")

        if dq_mode == "fail" and has_blocking_errors(dq_issues):
            print("❌ Blocking dataset contract errors found. Exiting early (data_quality.mode=fail).")
            sys.exit(2)

        models_list = (cfg.get("modeling", {}) or {}).get("models_to_train", [])
        primary_metric = (cfg.get("metrics", {}) or {}).get("primary", "macro_f1")

        feat_cfg = (cfg.get("features", {}) or {})
        num_cols = list(feat_cfg.get("numeric_scaled", []) or [])
        cat_cols = list(feat_cfg.get("categorical_raw", []) or [])
        bin_cols = list(feat_cfg.get("binary_flags", []) or [])

        n_features = X_train.shape[1]
        total_missing = int(X_train.isna().sum().sum())
        n_rows_train, n_rows_test = int(len(X_train)), int(len(X_test))

        _banner([
            "🚀 UNiVA Experiment Run",
            f"Domain: {domain} | Run ID: {run_id}",
            f"Task: {task_type} | Primary metric: {primary_metric}",
            f"Config: {args.config}",
            f"Dataset: {raw_path}",
            f"Target: {target_col}",
            f"Train/Test: {n_rows_train} / {n_rows_test} rows",
            f"Features: {n_features} (numeric_scaled={len(num_cols)}, categorical_raw={len(cat_cols)}, binary_flags={len(bin_cols)})",
            f"Missing values in train features (total cells): {total_missing}",
            f"Models: {models_list if models_list else 'default set'}",
        ])

        # Build models
        _phase("🧠 Phase 2/6 — Build pipeline + train candidate models")
        preproc, _, _ = modeling.build_preprocessor(cfg, X_train, target_col=target_col)
        models = modeling.build_models(preproc, cfg)

        print("Models to train:", list(models.keys()))
        fitted = modeling.train_models(models, X_train, y_train)

        # Evaluate + select
        _phase("📊 Phase 3/6 — Evaluate + select best model")

        primary_metric = str(primary_metric or "macro_f1").lower().strip()

        results_df, _conf_mats = modeling.evaluate_models(
            fitted,
            X_test,
            y_test,
            task_type=task_type,
            primary_metric=primary_metric,
        )

        # If user chose a metric that exists, sort accordingly.
        # Otherwise, fall back to a sensible default per task.
        if primary_metric in results_df.columns:
            lower_is_better = {"rmse", "mae", "mse"}
            results_df = results_df.sort_values(primary_metric, ascending=(primary_metric in lower_is_better))
        else:
            # Safety fallback
            if str(task_type).lower().strip() == "regression" and "rmse" in results_df.columns:
                results_df = results_df.sort_values("rmse", ascending=True)
            elif "macro_f1" in results_df.columns:
                results_df = results_df.sort_values("macro_f1", ascending=False)
            elif "f1_macro" in results_df.columns:
                results_df = results_df.sort_values("f1_macro", ascending=False)

        best_model_name = results_df.index[0]
        best_pipeline = fitted[best_model_name]
        y_pred = None

        print(f"\n🏆 Best model selected: {best_model_name} (ranked by {primary_metric})")
        try:
            print(results_df.head(3).to_string())
        except Exception:
            pass

        # ---- Phase 4: Save artifacts + generate reports ----
        _phase("📦 Phase 4/6 — Save artifacts + generate reports")

        # Feature Selection + Dim Reduction artifacts (if present in pipeline)
        try:
            pre = best_pipeline.named_steps.get("preprocess")
            feature_names = list(pre.get_feature_names_out()) if pre is not None and hasattr(pre, "get_feature_names_out") else None

            sel = best_pipeline.named_steps.get("select")
            if sel is not None and hasattr(sel, "get_support") and feature_names is not None:
                mask = sel.get_support()
                selected = [n for n, keep in zip(feature_names, mask) if keep]
                selected_path = run_paths.reports_dir / "selected_features.txt"
                selected_path.write_text("\n".join(selected), encoding="utf-8")
                saved_phase4.append(selected_path)
        except Exception:
            pass

        try:
            red = best_pipeline.named_steps.get("reduce")
            if red is not None:
                ev_path = run_paths.reports_dir / "explained_variance.png"
                plot_explained_variance(red, ev_path)
                saved_phase4.append(ev_path)
        except Exception:
            pass

        # Save core artifacts
        save_pipeline(run_paths, best_pipeline)

        try:
            save_latest_pointer(run_paths, best_pipeline)
        except Exception as e:
            print(f"⚠️ save_latest_pointer skipped due to error: {e!r}")

        save_config_snapshot(run_paths, cfg)
        save_data_fingerprint(run_paths, raw_path)

        saved_phase4.extend([
            run_paths.model_path,
            run_paths.metrics_path,
            run_paths.config_snapshot_path,
            run_paths.data_fingerprint_path,
        ])

        # Save leaderboard
        leaderboard_csv = run_paths.reports_dir / "leaderboard.csv"
        results_df.reset_index().to_csv(leaderboard_csv, index=False)
        saved_phase4.append(leaderboard_csv)

        # Universal EDA plots (always)
        miss_path = run_paths.reports_dir / "missingness.png"
        corr_path = run_paths.reports_dir / "numeric_corr.png"

        try:
            plot_missingness(X_train, miss_path, top_n=20)
            saved_phase4.append(miss_path)
        except Exception:
            pass

        try:
            plot_numeric_corr(X_train, corr_path, max_cols=30)
            saved_phase4.append(corr_path)
        except Exception:
            pass

        # Metrics payload (task-aware)
        metrics: Dict[str, Any] = {
            "domain": domain,
            "run_id": run_id,
            "task_type": task_type,
            "best_model": best_model_name,
            "leaderboard": results_df.reset_index().to_dict(orient="records"),
        }

        # Task-specific metrics + plots
        if task_type == "classification":
            y_pred = best_pipeline.predict(X_test)
            labels = sorted(list(pd.Series(y_test).unique()))
            report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            cm = confusion_matrix(y_test, y_pred, labels=labels)

            metrics.update(
                {
                    "classification_report": report_dict,
                    "confusion_matrix_labels": labels,
                    "confusion_matrix": cm.tolist(),
                }
            )

            cm_path = run_paths.reports_dir / "confusion_matrix.png"
            cmn_path = run_paths.reports_dir / "confusion_matrix_normalized.png"
            f1_path = run_paths.reports_dir / "per_class_f1.png"
            pi_path = run_paths.reports_dir / "permutation_importance.png"

            plot_confusion_matrix(cm, labels, cm_path, normalize=False)
            plot_confusion_matrix(cm, labels, cmn_path, normalize=True)
            plot_per_class_f1(report_dict, f1_path)
            if PI_ENABLED:
                # Sample test rows for speed on large datasets
                X_pi, y_pi = X_test, y_test
                try:
                    if hasattr(X_pi, "__len__") and len(X_pi) > PI_MAX_ROWS:
                        X_pi = X_pi.sample(n=PI_MAX_ROWS, random_state=random_state)
                        y_pi = y_test.loc[X_pi.index]
                except Exception:
                    pass
                plot_permutation_importance(best_pipeline, X_pi, y_pi, pi_path, top_n=PI_TOP_N, scoring="f1_macro", n_repeats=PI_N_REPEATS)


            saved_phase4.extend([cm_path, cmn_path, f1_path])
            if PI_ENABLED:
                saved_phase4.append(pi_path)

            # Learning curve (guarded)
            lc_path = run_paths.reports_dir / "learning_curve.png"
            lc_reason = _should_skip_learning_curve(
                task_type=task_type,
                X_train=X_train,
                y_train=pd.Series(y_train),
                lc_enabled=LC_ENABLED,
                lc_cv=LC_CV,
                lc_min_train_rows=LC_MIN_TRAIN_ROWS,
                lc_require_min_class_ge_cv=LC_REQUIRE_MIN_CLASS_GE_CV,
            )
            if lc_reason:
                print(f"(Learning curve skipped: {lc_reason})")
            else:
                try:
                    plot_learning_curve(best_pipeline, X_train, y_train, lc_path, scoring="f1_macro", cv=LC_CV)
                    saved_phase4.append(lc_path)
                except Exception as e:
                    print("⚠️ Learning curve skipped due to error:", repr(e))

        elif task_type == "regression":
            y_pred = best_pipeline.predict(X_test)
            rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
            mae = float(mean_absolute_error(y_test, y_pred))
            r2 = float(r2_score(y_test, y_pred))
            metrics.update({"rmse": rmse, "mae": mae, "r2": r2})

            avp_path = run_paths.reports_dir / "actual_vs_pred.png"
            res_path = run_paths.reports_dir / "residuals_vs_pred.png"
            plot_regression_actual_vs_pred(y_test, y_pred, avp_path)
            plot_regression_residuals(y_test, y_pred, res_path)
            saved_phase4.extend([avp_path, res_path])

            # Learning curve (guarded)
            lc_path = run_paths.reports_dir / "learning_curve.png"
            lc_reason = _should_skip_learning_curve(
                task_type=task_type,
                X_train=X_train,
                y_train=pd.Series(y_train),
                lc_enabled=LC_ENABLED,
                lc_cv=LC_CV,
                lc_min_train_rows=LC_MIN_TRAIN_ROWS,
                lc_require_min_class_ge_cv=LC_REQUIRE_MIN_CLASS_GE_CV,
            )
            if lc_reason:
                print(f"(Learning curve skipped: {lc_reason})")
            else:
                try:
                    plot_learning_curve(
                        best_pipeline,
                        X_train,
                        y_train,
                        lc_path,
                        scoring="neg_root_mean_squared_error",
                        cv=LC_CV,
                    )
                    saved_phase4.append(lc_path)
                except Exception as e:
                    print("⚠️ Learning curve skipped due to error:", repr(e))

            # Permutation importance (best-effort for regression)
            if PI_ENABLED:
                try:
                    pi_path = run_paths.reports_dir / "permutation_importance.png"
                    # Sample test rows for speed on large datasets
                    X_pi, y_pi = X_test, y_test
                    try:
                        if hasattr(X_pi, "__len__") and len(X_pi) > PI_MAX_ROWS:
                            X_pi = X_pi.sample(n=PI_MAX_ROWS, random_state=random_state)
                            y_pi = y_test.loc[X_pi.index]
                    except Exception:
                        pass
                    try:
                        plot_permutation_importance(
                            best_pipeline,
                            X_pi,
                            y_pi,
                            pi_path,
                            top_n=PI_TOP_N,
                            scoring="neg_root_mean_squared_error",
                            n_repeats=PI_N_REPEATS,
                        )
                    except Exception:
                        plot_permutation_importance(
                            best_pipeline,
                            X_pi,
                            y_pi,
                            pi_path,
                            top_n=PI_TOP_N,
                            scoring="neg_mean_squared_error",
                            n_repeats=PI_N_REPEATS,
                        )
                    saved_phase4.append(pi_path)
                except Exception:
                    pass

        elif task_type == "clustering":
            metrics.update({"note": "task_type=clustering set, but clustering training/reporting is not implemented in current engine."})
        else:
            metrics.update({"note": f"Unknown task_type={task_type}. No task-specific plots generated."})

        save_metrics(run_paths, metrics)

        save_notes(
            run_paths,
            {
                "reports_dir": str(run_paths.reports_dir),
                "how_to_load": f"joblib.load('{run_paths.model_path.as_posix()}')",
                "how_to_predict": "pipeline.predict(df_features)",
            },
        )

        # Phase 4 narration: print saved outputs
        _print_phase4_saved(saved_phase4)

                # -------------------------------------------------------
        # Fairness / Bias Audit
        # -------------------------------------------------------
        fair_dir = None
        fair_cfg = cfg.get("fairness", {}) or {}

        # ---- Phase 5 gating (task-aware) ----
        fairness_enabled = bool(fair_cfg.get("enabled", False))

        if not fairness_enabled:
            print("\n(Fairness audit disabled — set fairness.enabled: true in YAML to enable.)")

        elif y_pred is None:
            print("\n------------------------------------------------------------------------------")
            print("🧭 Phase 5/6 — Ethical AI: Bias/Fairness audit")
            print("------------------------------------------------------------------------------")
            print("(Skipped — predictions required for fairness audit.)")

        elif task_type not in {"classification", "regression"}:
            print("\n------------------------------------------------------------------------------")
            print("🧭 Phase 5/6 — Ethical AI: Bias/Fairness audit")
            print("------------------------------------------------------------------------------")
            print(f"(Skipped — fairness audit currently supports task_type='classification' or 'regression'; got task_type='{task_type}'.)")

        else:
            _phase("🧭 Phase 5/6 — Ethical AI: Bias/Fairness audit")
            try:
                min_group = int(fair_cfg.get("min_group_size", 30))

                groups_df, group_info = build_sensitive_groups(
                    X_test,
                    cfg=cfg,
                    sensitive_cols=fair_cfg.get("sensitive_features"),
                )

                # Compute task-aware group metrics
                if task_type == "classification":
                    metrics_df = group_sliced_metrics(
                        y_true=y_test,
                        y_pred=y_pred,
                        groups_df=groups_df,
                        min_group_size=min_group,
                    )
                else:
                    metrics_df = group_sliced_metrics_regression(
                        y_true=y_test,
                        y_pred=y_pred,
                        groups_df=groups_df,
                        min_group_size=min_group,
                    )

                # If nothing qualifies, skip gracefully
                if metrics_df is None or metrics_df.empty:
                    print("(Skipped — no groups met min_group_size after filtering missing sensitive values.)")
                else:
                    if task_type == "classification":
                        fairness = fairness_summary_multiclass(
                            y_true=y_test,
                            y_pred=y_pred,
                            groups_df=groups_df,
                            min_group_size=min_group,
                        )
                    else:
                        # Optional metric list for regression (YAML override)
                        reg_metrics = fair_cfg.get("regression_metrics")
                        if isinstance(reg_metrics, list) and len(reg_metrics) > 0:
                            reg_metrics = [str(m).strip().lower() for m in reg_metrics]
                        else:
                            reg_metrics = None

                        fairness = fairness_summary_regression(
                            y_true=y_test,
                            y_pred=y_pred,
                            groups_df=groups_df,
                            min_group_size=min_group,
                            metrics=reg_metrics,
                        )

                    fairness["group_info"] = group_info

                    fair_dir = run_paths.reports_dir / "fairness"
                    fair_dir.mkdir(parents=True, exist_ok=True)

                    metrics_csv = fair_dir / "group_metrics.csv"
                    metrics_df.to_csv(metrics_csv, index=False)

                    fair_json = fair_dir / "fairness_summary.json"
                    fair_json.write_text(json.dumps(fairness, indent=2, default=float), encoding="utf-8")

                    # Plots
                    if task_type == "classification":
                        bars_path = fair_dir / "macro_f1_by_group.png"
                        heat_path = fair_dir / "tpr_gap_heatmap.png"
                        plot_group_metric_bars(metrics_df, metric_col="macro_f1", out_path=bars_path)
                        plot_tpr_gap_heatmap(fairness, out_path=heat_path)

                    else:
                        bars_rmse = fair_dir / "rmse_by_group.png"
                        bars_mae = fair_dir / "mae_by_group.png"
                        heat_path = fair_dir / "group_metrics_heatmap.png"

                        # Regression bars
                        plot_group_metric_bars(metrics_df, metric_col="rmse", out_path=bars_rmse)
                        plot_group_metric_bars(metrics_df, metric_col="mae", out_path=bars_mae)

                        # Heatmap of group metrics (top groups)
                        plot_group_metrics_heatmap(
                            metrics_df,
                            metric_cols=["rmse", "mae", "residual_mean"],
                            out_path=heat_path,
                            max_groups=int(fair_cfg.get("max_groups_heatmap", 30)),
                        )

                    # Story-friendly console summary
                    print("\n🧭 Fairness/Bias audit summary")
                    print("Task type:", task_type)
                    print("Sensitive features used:", group_info.get("sensitive_columns"))
                    print("Min group size:", min_group)
                    print("Saved to:", fair_dir)

                    # Group sizes
                    metric_for_counts = "accuracy" if task_type == "classification" else "rmse"
                    counts = (
                        metrics_df[metrics_df["metric"].astype(str).str.lower() == metric_for_counts]
                        .sort_values(["group_feature", "n"], ascending=[True, False])
                        [["group_feature", "group_value", "n"]]
                        .drop_duplicates()
                    )
                    print("\nGroup sizes (top):")
                    try:
                        print(counts.head(10).to_string(index=False))
                    except Exception:
                        pass

                    # Excluded groups preview
                    excluded_preview = _compute_excluded_groups_preview(
                        groups_df,
                        metrics_df,
                        min_group_size=min_group,
                        kept_metric=metric_for_counts,
                        max_preview=8,
                    )
                    if excluded_preview.shape[0] > 0:
                        total_excluded = int((excluded_preview["n_raw"] < min_group).sum())
                        print(f"\nGroups excluded (< {min_group} rows): at least {total_excluded} (preview below)")
                        print(excluded_preview.to_string(index=False))
                    else:
                        print(f"\nGroups excluded (< {min_group} rows): none detected (or none measurable).")

                    # Gaps summary
                    by_feat = fairness.get("by_sensitive_feature", {}) or {}
                    if task_type == "classification":
                        for feat, payload in by_feat.items():
                            dp_gaps = sorted(payload.get("dp_gaps", []), key=lambda x: x.get("gap", 0), reverse=True)[:3]
                            eo_gaps = sorted(payload.get("eo_gaps", []), key=lambda x: x.get("gap", 0), reverse=True)[:3]

                            print(f"\n• {feat}")
                            if dp_gaps:
                                dp_txt = ", ".join([f"{d['class']}={d['gap']:.3f}" for d in dp_gaps])
                                print("  Demographic parity gaps (top):", dp_txt)
                            else:
                                print("  Demographic parity gaps: (insufficient groups)")

                            if eo_gaps:
                                eo_txt = ", ".join([f"{d['class']}={d['gap']:.3f}" for d in eo_gaps])
                                print("  Equalized odds (TPR) gaps (top):", eo_txt)
                            else:
                                print("  Equalized odds (TPR) gaps: (insufficient groups)")
                    else:
                        for feat, payload in by_feat.items():
                            gaps = sorted(payload.get("metric_gaps", []), key=lambda x: x.get("gap", 0), reverse=True)[:3]
                            print(f"\n• {feat}")
                            if gaps:
                                gtxt = ", ".join([f"{d['metric']}={d['gap']:.3f}" for d in gaps])
                                print("  Metric gaps (top):", gtxt)
                            else:
                                print("  Metric gaps: (insufficient groups)")

                    print("\nSaved fairness metrics CSV:", metrics_csv)
                    print("Saved fairness summary JSON:", fair_json)
                    print("Saved fairness plots in:", fair_dir)

            except Exception as e:
                print("⚠️ Fairness audit skipped due to error:", repr(e))
        # -------------------------------------------------------
        # (Optional) Generative AI documentation
        # -------------------------------------------------------
        gen_out = None
        genai_dir = None
        gen_cfg = cfg.get("genai", {}) or {}
        if bool(gen_cfg.get("enabled", False)):
            print("\n------------------------------------------------------------------------------")
            print("🪄 Phase 6/6 — GenAI: Auto-docs (EDA summary, data dictionary, interpretation)")
            print("------------------------------------------------------------------------------")
            try:
                gen_out = run_genai_for_run(
                    project_root=PROJECT_ROOT,
                    cfg=cfg,
                    config_path=args.config,
                    domain=domain,
                    run_id=run_id,
                    reports_dir=run_paths.reports_dir,
                )
                genai_dir = gen_out.genai_dir
                print("Saved GenAI outputs to:", genai_dir)
                if gen_out.eda_summary_path: print(" -", gen_out.eda_summary_path)
                if gen_out.data_dictionary_path: print(" -", gen_out.data_dictionary_path)
                if gen_out.model_interpretation_path: print(" -", gen_out.model_interpretation_path)
                if gen_out.bundle_path: print(" -", gen_out.bundle_path)
            except Exception as e:
                print("⚠️ GenAI step skipped due to error:", repr(e))
        else:
            print("\n(GenAI disabled — set genai.enabled: true in YAML to enable.)")

        # ---- Optional MLOps-lite: run manifest (non-breaking) ----
        try:
            extra_manifest = {
                "mlops": {
                    "fairness_dir": str(fair_dir) if fair_dir is not None else None,
                    "genai_dir": str(genai_dir) if genai_dir is not None else None,
                }
            }
            manifest_path = save_run_manifest(
                run_paths,
                project_root=PROJECT_ROOT,
                config_path=Path(args.config),
                raw_data_path=raw_path,
                task_type=task_type,
                best_model=best_model_name,
                primary_metric=primary_metric,
                extra=extra_manifest,
            )
            print("Saved run manifest:", manifest_path)
        except Exception as e:
            print("⚠️ Run manifest skipped due to error:", repr(e))

        # Runtime summary (final “closing scene”)
        _phase("✅ Run complete — pointers to artifacts")
        print("Run ID:", run_id)
        print("Domain:", domain)
        print("Task type:", task_type)
        print("Best model:", best_model_name)
        print("Saved model:", run_paths.model_path)
        print("Saved metrics:", run_paths.metrics_path)
        print("Saved leaderboard CSV:", leaderboard_csv)
        print("Saved config snapshot:", run_paths.config_snapshot_path)
        print("Saved data fingerprint:", run_paths.data_fingerprint_path)
        if fair_dir is not None:
            print("Saved fairness audit:", fair_dir)
        print("Reports dir:", run_paths.reports_dir)
        if genai_dir is not None and genai_dir.exists():
            print("Saved GenAI docs:", genai_dir)

    except Exception:
        # Full traceback to log file
        print("\n❌ Unhandled exception occurred. Full traceback below:\n")
        traceback.print_exc()
        raise

    finally:
        # footer
        if log_f is not None:
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_f.write("\n" + "-" * 90 + "\n")
            log_f.write(f"RUN END    | {stamp} | domain={domain} | run_id={run_id}\n")
            log_f.write("-" * 90 + "\n")
            log_f.flush()

        # restore stdout/stderr
        if orig_out is not None:
            sys.stdout = orig_out
        if orig_err is not None:
            sys.stderr = orig_err
        if log_f is not None:
            log_f.close()

        if log_path is not None:
            print(f"Run log saved to: {log_path}")


if __name__ == "__main__":
    raise SystemExit(main())
