from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import learning_curve
from sklearn.inspection import permutation_importance


def plot_missingness(df: pd.DataFrame, out_path: Path, top_n: int = 20) -> None:
    miss = df.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0].head(top_n)

    fig = plt.figure()
    ax = fig.add_subplot(111)

    if len(miss) == 0:
        ax.text(0.5, 0.5, "No missing values detected", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.bar(range(len(miss)), miss.values)
        ax.set_title(f"Missingness (Top {min(top_n, len(miss))})")
        ax.set_ylabel("Missing fraction")
        ax.set_xticks(range(len(miss)))
        ax.set_xticklabels(miss.index.tolist(), rotation=70, ha="right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_numeric_corr(df: pd.DataFrame, out_path: Path, max_cols: int = 30) -> None:
    num = df.select_dtypes(include=["number"]).copy()

    fig = plt.figure()
    ax = fig.add_subplot(111)

    if num.shape[1] == 0:
        ax.text(0.5, 0.5, "No numeric columns available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return

    # avoid huge unreadable plots
    if num.shape[1] > max_cols:
        num = num.iloc[:, :max_cols]

    corr = num.corr(numeric_only=True)

    im = ax.imshow(corr.values)
    ax.set_title("Numeric Correlation Heatmap (raw numeric)")
    ax.set_xticks(range(corr.shape[1]))
    ax.set_yticks(range(corr.shape[0]))
    ax.set_xticklabels(corr.columns.tolist(), rotation=70, ha="right")
    ax.set_yticklabels(corr.index.tolist())
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, labels: List[str], out_path: Path, normalize: bool = False) -> None:
    cm_to_plot = cm.astype(float)
    title = "Confusion Matrix"

    if normalize:
        row_sums = cm_to_plot.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        cm_to_plot = cm_to_plot / row_sums
        title = "Confusion Matrix (Normalized)"

    fig = plt.figure()
    ax = fig.add_subplot(111)
    im = ax.imshow(cm_to_plot)

    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    for i in range(cm_to_plot.shape[0]):
        for j in range(cm_to_plot.shape[1]):
            val = cm_to_plot[i, j]
            text = f"{val:.2f}" if normalize else f"{int(val)}"
            ax.text(j, i, text, ha="center", va="center")

    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_class_f1(report_dict: Dict[str, Any], out_path: Path) -> None:
    # classification_report(output_dict=True) includes per-class keys
    class_keys = [k for k in report_dict.keys() if k not in ["accuracy", "macro avg", "weighted avg"]]
    f1s = [report_dict[k].get("f1-score", 0.0) for k in class_keys]

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.bar(range(len(class_keys)), f1s)
    ax.set_title("Per-Class F1 Score")
    ax.set_ylabel("F1")
    ax.set_xticks(range(len(class_keys)))
    ax.set_xticklabels(class_keys, rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_learning_curve(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    out_path: Path,
    scoring: str = "f1_macro",
    cv: int = 3,
) -> None:
    train_sizes = np.linspace(0.2, 1.0, 5)
    sizes, train_scores, val_scores = learning_curve(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        train_sizes=train_sizes,
        n_jobs=-1,
    )

    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(sizes, train_mean, marker="o", label="Train")
    ax.plot(sizes, val_mean, marker="o", label="CV")
    ax.set_title(f"Learning Curve ({scoring})")
    ax.set_xlabel("Training examples")
    ax.set_ylabel(scoring)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _safe_get_feature_names(pipeline) -> Optional[List[str]]:
    try:
        pre = pipeline.named_steps.get("preprocessor")
        if pre is None:
            return None
        if hasattr(pre, "get_feature_names_out"):
            return list(pre.get_feature_names_out())
        return None
    except Exception:
        return None


def plot_permutation_importance(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    out_path: Path,
    top_n: int = 20,
    scoring: str = "f1_macro",
    n_repeats: int = 5,
) -> None:
    feat_names = _safe_get_feature_names(pipeline)

    r = permutation_importance(
        pipeline,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=-1,
    )

    importances = r.importances_mean
    idx = np.argsort(importances)[::-1][:top_n]

    labels = [feat_names[i] if feat_names and i < len(feat_names) else str(i) for i in idx]
    values = importances[idx]

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.bar(range(len(values)), values)
    ax.set_title(f"Permutation Importance (Top {top_n})")
    ax.set_ylabel(f"Mean decrease in {scoring}")
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=70, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_regression_actual_vs_pred(y_true: pd.Series, y_pred: np.ndarray, out_path: Path) -> None:
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(y_true, y_pred, s=10)
    ax.set_title("Actual vs Predicted")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_regression_residuals(y_true: pd.Series, y_pred: np.ndarray, out_path: Path) -> None:
    residuals = y_true - y_pred
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(y_pred, residuals, s=10)
    ax.axhline(0.0, linewidth=1)
    ax.set_title("Residuals vs Predicted")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_explained_variance(reducer, out_path: Path) -> None:
    """
    Works for PCA or TruncatedSVD (both expose explained_variance_ratio_ when fitted).
    Saves two lines: per-component and cumulative.
    """
    fig = plt.figure()
    ax = fig.add_subplot(111)

    if reducer is None or not hasattr(reducer, "explained_variance_ratio_"):
        ax.text(0.5, 0.5, "No explained_variance_ratio_ available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return

    evr = np.array(reducer.explained_variance_ratio_, dtype=float)
    cum = np.cumsum(evr)

    ax.plot(range(1, len(evr) + 1), evr, marker="o", label="Per-component")
    ax.plot(range(1, len(evr) + 1), cum, marker="o", label="Cumulative")
    ax.set_title("Explained Variance")
    ax.set_xlabel("Component")
    ax.set_ylabel("Variance ratio")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def plot_group_metric_bars(metrics_df: pd.DataFrame, metric_col: str, out_path: Path) -> None:
    """Plot group-sliced metric bars (long-form metrics_df)."""
    # expects columns: group_feature, group_value, n, metric, value
    df = metrics_df[metrics_df["metric"] == metric_col].copy()
    if df.empty:
        return

    # Build combined label for plotting
    df["label"] = df["group_feature"].astype(str) + "=" + df["group_value"].astype(str)

    # Sort: for loss metrics smaller is better
    lower_is_better = {"rmse", "mae", "mse"}
    ascending = metric_col.lower().strip() in lower_is_better
    df = df.sort_values("value", ascending=ascending)

    plt.figure(figsize=(10, 6))
    plt.barh(df["label"].values, df["value"].values)
    plt.xlabel(metric_col)
    plt.title(f"{metric_col} by group")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
def plot_tpr_gap_heatmap(fairness_summary: Dict[str, Any], out_path: Optional[Path] = None) -> None:
    """
    Heatmap-style plot of equalized-odds gaps per class per sensitive feature.
    Uses fairness_summary_multiclass() output.
    """
    by_feat = fairness_summary.get("by_sensitive_feature", {}) or {}
    if not by_feat:
        return

    rows = []
    for feat, payload in by_feat.items():
        for g in payload.get("eo_gaps", []) or []:
            rows.append({"feature": feat, "class": g["class"], "gap": g["gap"]})

    if not rows:
        return

    df = pd.DataFrame(rows)
    pivot = df.pivot_table(index="feature", columns="class", values="gap", aggfunc="mean")

    fig = plt.figure(figsize=(10, max(3, 0.6 * len(pivot.index))))
    ax = fig.add_subplot(111)
    im = ax.imshow(pivot.values, aspect="auto")

    ax.set_title("Equalized Odds (TPR) gap by sensitive feature and class")
    ax.set_xlabel("Class")
    ax.set_ylabel("Sensitive feature")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(list(pivot.columns), rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(list(pivot.index))

    # annotate
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center")

    fig.colorbar(im)
    fig.tight_layout()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
    plt.close(fig)
def plot_group_metrics_heatmap(
    metrics_df: pd.DataFrame,
    *,
    metric_cols: List[str],
    out_path: Path,
    max_groups: int = 30,
) -> None:
    """Heatmap of group metrics (regression-friendly).

    Builds a table with rows = group_feature=group_value (top groups by n),
    columns = metric_cols, values = metric value.
    """
    if metrics_df is None or metrics_df.empty:
        return

    use = metrics_df[metrics_df["metric"].isin(metric_cols)].copy()
    if use.empty:
        return

    # pick top groups by n (use max n per label)
    use["label"] = use["group_feature"].astype(str) + "=" + use["group_value"].astype(str)
    n_by_label = (
        use.groupby("label")["n"]
        .max()
        .sort_values(ascending=False)
    )
    keep_labels = list(n_by_label.head(int(max_groups)).index)
    use = use[use["label"].isin(keep_labels)]

    piv = use.pivot_table(index="label", columns="metric", values="value", aggfunc="mean")

    # ensure column order
    piv = piv.reindex(columns=metric_cols)

    plt.figure(figsize=(10, max(4, 0.28 * len(piv))))
    plt.imshow(piv.values, aspect="auto")
    plt.yticks(range(len(piv.index)), piv.index.tolist())
    plt.xticks(range(len(piv.columns)), piv.columns.tolist(), rotation=30, ha="right")
    plt.colorbar(label="metric value")
    plt.title("Group metrics heatmap")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
