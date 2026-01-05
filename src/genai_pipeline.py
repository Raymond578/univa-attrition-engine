from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.genai_helpers import (
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_MAX_TOKENS,
    generate_eda_summary,
    generate_data_dictionary,
    generate_model_interpretation,
)

print("GENAI PIPELINE LOADED FROM:", __file__)

# Optional utilities (use if present)
try:
    from src.report_utils import build_schema_summary, build_numeric_stats  # type: ignore
except Exception:
    build_schema_summary = None  # type: ignore
    build_numeric_stats = None  # type: ignore

# --------------------------------------------------------------------------------------
# Dataclasses
# --------------------------------------------------------------------------------------
@dataclass
class GenAIOutputs:
    genai_dir: Path
    eda_summary_path: Optional[Path] = None
    data_dictionary_path: Optional[Path] = None
    model_interpretation_path: Optional[Path] = None
    bundle_path: Optional[Path] = None
    run_meta_path: Optional[Path] = None

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _categorical_value_counts_text(
    df: pd.DataFrame,
    cfg: Dict[str, Any],
    *,
    max_cols: int = 20,
    top_k: int = 5,
) -> str:
    """
    Build a compact categorical distribution section for prompts.
    Includes:
      - YAML categorical_raw columns (if present and exist in df)
      - object/category dtype columns
      - low-cardinality integer columns (<=30 unique)
    """
    target_col = _get_target_col(cfg)

    # Start with YAML categorical_raw (most semantically correct)
    feats = cfg.get("features", {}) or {}
    yaml_cat = [str(c) for c in (feats.get("categorical_raw") or [])]

    # Object/category columns
    obj_cat = list(df.select_dtypes(include=["object", "category"]).columns)

    # Low-cardinality ints (captures encoded categories)
    low_card_ints: List[str] = []
    for c in df.select_dtypes(include=["int64", "int32"]).columns:
        try:
            if df[c].nunique(dropna=True) <= 30:
                low_card_ints.append(str(c))
        except Exception:
            pass

    # Merge, de-dupe, remove target, keep only columns that exist
    candidates = list(dict.fromkeys(yaml_cat + obj_cat + low_card_ints))
    candidates = [c for c in candidates if c in df.columns and c != target_col]
    candidates = candidates[:max_cols]

    if not candidates:
        return "(No categorical distributions provided.)"

    lines: List[str] = []
    for c in candidates:
        try:
            vc = df[c].value_counts(dropna=False).head(top_k)
            lines.append(f"## {c}\n{vc.to_string()}")
        except Exception:
            continue

    return "\n\n".join(lines) if lines else "(No categorical distributions provided.)"

def _to_text(x: Any) -> str:
    """Ensure schema/stats are always plain text and preserve index labels when meaningful."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x

    # If it's a DataFrame, preserve index by converting it into a normal column
    if isinstance(x, pd.DataFrame):
        df = x.copy()
        # Many of our summary tables use the index for column names (feature names)
        # Convert index -> explicit column to avoid losing it in markdown.
        if df.index.name is None:
            df = df.reset_index().rename(columns={"index": "column"})
        else:
            df = df.reset_index().rename(columns={df.index.name: "column"})
        return df.to_markdown(index=False)

    # If it's a Series, preserve its index as well
    if isinstance(x, pd.Series):
        s = x.copy()
        df = s.reset_index()
        df.columns = ["key", "value"]
        return df.to_markdown(index=False)

    if hasattr(x, "to_markdown"):
        try:
            return x.to_markdown(index=False)
        except TypeError:
            return x.to_markdown()

    return str(x)

def _safe_json_dumps(obj: Any) -> str:
    try:
        return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        return str(obj)

def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()

def _sha256_file_head(path: Path, nbytes: int = 65536) -> str:
    """Hash first N bytes + file size + mtime to avoid reading huge files."""
    if not path.exists():
        return "missing"
    try:
        stat = path.stat()
        h = hashlib.sha256()
        h.update(str(stat.st_size).encode("utf-8"))
        h.update(str(int(stat.st_mtime)).encode("utf-8"))
        with open(path, "rb") as f:
            h.update(f.read(nbytes))
        return h.hexdigest()
    except Exception:
        return "unreadable"

def _get_target_col(cfg: Dict[str, Any]) -> str:
    # Prefer `prediction.target_column` (your current schema)
    pred = cfg.get("prediction", {}) or {}
    if pred.get("target_column"):
        return str(pred["target_column"])
    # Backward fallback if you also have target.column
    tgt = cfg.get("target", {}) or {}
    if tgt.get("column"):
        return str(tgt["column"])
    return "Target"

def _get_sep(cfg: Dict[str, Any]) -> str:
    return str((cfg.get("data", {}) or {}).get("sep", ";"))

def _safe_read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

def _safe_read_lines(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]

def _write_stub_md(path: Path, title: str, reason: str) -> None:
    content = f"# {title}\n\n⚠️ GenAI generation was skipped/failed.\n\n**Reason:** `{reason}`\n"
    path.write_text(content, encoding="utf-8")

def _call_with_retries(fn, *, tries: int = 3, base_sleep: float = 1.0) -> Any:
    last_err: Optional[Exception] = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            last_err = e
            time.sleep(base_sleep * (2**i))
    raise RuntimeError(f"GenAI call failed after {tries} tries: {repr(last_err)}")

def _cap_text(s: str, max_chars: int) -> str:
    s = str(s or "")
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + "\n\n...(truncated)\n"

def _cap_markdown_table_rows(md: str, *, max_rows: int) -> str:
    """
    Heuristic: keeps header + separator + first max_rows data rows
    for a markdown table string. If it doesn't look like a table, return as-is.
    """
    md = str(md or "")
    lines = md.splitlines()
    if len(lines) < 3:
        return md

    # Typical markdown table has:
    # line 0: header
    # line 1: separator (---|---)
    if "|" not in lines[0] or "-" not in lines[1]:
        return md

    header = lines[:2]
    body = lines[2:]
    if len(body) <= max_rows:
        return md

    return "\n".join(header + body[:max_rows] + ["", "...(truncated rows)..."])

def _trim_schema_df(schema_df: pd.DataFrame, *, top_n: int) -> pd.DataFrame:
    """Keep the most 'interesting' columns for schema: highest missingness first."""
    if schema_df.shape[0] <= top_n:
        return schema_df
    if "n_missing" in schema_df.columns:
        return schema_df.sort_values("n_missing", ascending=False).head(top_n)
    return schema_df.head(top_n)

def _trim_numeric_stats_df(stats_df: pd.DataFrame, *, max_cols: int) -> pd.DataFrame:
    """
    Numeric stats DF is already 'one row per numeric feature'.
    Keep the most informative features by std desc if possible.
    """
    if stats_df.shape[0] <= max_cols:
        return stats_df

    if "std" in stats_df.columns:
        return stats_df.sort_values("std", ascending=False).head(max_cols)

    return stats_df.head(max_cols)

def _fallback_schema_and_stats(
    df: pd.DataFrame,
    *,
    max_columns: int = 80,
    top_n: int = 30,
    max_numeric_cols: int = 30,
) -> tuple[str, str]:
    """
    Token-safe fallback schema/stats:
    - If many columns, show top missingness + basic types rather than full per-col table.
    - Numeric stats limited to top numeric columns by std (or first N).
    """
    n_rows, n_cols = df.shape

    # Basic schema table (always safe, but we may shorten it)
    rows = []
    for col in df.columns:
        s = df[col]
        ex = ""
        try:
            ex = str(s.dropna().iloc[0]) if s.dropna().shape[0] else ""
        except Exception:
            ex = ""
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "n_unique": int(s.nunique(dropna=True)),
                "n_missing": int(s.isna().sum()),
                "example": ex,
            }
        )
    schema_df = pd.DataFrame(rows)

    if n_cols > max_columns:
        # compress schema: keep top missingness + first few columns
        schema_df = schema_df.sort_values("n_missing", ascending=False)
        keep = schema_df.head(top_n)
        # Include a short "overview" header
        overview = [
            f"Dataset shape: {n_rows} rows × {n_cols} columns",
            f"Schema table truncated to top {top_n} columns by missingness.",
        ]
        schema_text = "\n".join(overview) + "\n\n" + keep.to_markdown(index=False)
    else:
        schema_text = f"Dataset shape: {n_rows} rows × {n_cols} columns\n\n" + schema_df.to_markdown(index=False)

    # Numeric stats (limit)
    num = df.select_dtypes(include=["int64", "float64", "int32", "float32"])
    if num.shape[1] == 0:
        numeric_stats_text = "(No numeric columns detected.)"
    else:
        # pick columns by std descending (more informative)
        try:
            stds = num.std(numeric_only=True).sort_values(ascending=False)
            pick = list(stds.index[:max_numeric_cols])
        except Exception:
            pick = list(num.columns[:max_numeric_cols])
        numeric_stats_text = num[pick].describe().T.to_markdown()

        if num.shape[1] > max_numeric_cols:
            numeric_stats_text = (
                f"(Numeric stats truncated to {max_numeric_cols} columns)\n\n" + numeric_stats_text
            )

    return str(schema_text), str(numeric_stats_text)

def _collect_run_artifacts(project_root: Path, cfg: Dict[str, Any], domain: str, run_id: str) -> Dict[str, Any]:
    """Collect artifacts saved by run_experiment.py for model interpretation."""
    mlops_cfg = cfg.get("mlops", {}) or {}
    models_root = Path(mlops_cfg.get("models_root", "models"))
    reports_root = Path(mlops_cfg.get("reports_root", "reports"))

    metrics_json = project_root / models_root / domain / run_id / "metrics.json"
    leaderboard_csv = project_root / reports_root / domain / run_id / "leaderboard.csv"
    fairness_json = project_root / reports_root / domain / run_id / "fairness" / "fairness_summary.json"
    selected_features_txt = project_root / reports_root / domain / run_id / "selected_features.txt"
    dq_json = project_root / reports_root / domain / run_id / "data_quality.json"

    context: Dict[str, Any] = {
        "domain": domain,
        "run_id": run_id,
        "task_type": "classification",
        "primary_metric": (cfg.get("metrics", {}) or {}).get("primary", "macro_f1"),
        "leaderboard": [],
        "classification_report": None,
        "top_features": [],
        "fairness_summary": None,
        "data_quality": None,
        # regression placeholders (won't harm)
        "rmse": None,
        "mae": None,
        "r2": None,
        "available_artifacts": [],
    }

    # data quality (optional)
    dq = _safe_read_json(dq_json)
    if isinstance(dq, dict):
        context["data_quality"] = dq
        context["available_artifacts"].append(str(dq_json))

    if leaderboard_csv.exists():
        context["available_artifacts"].append(str(leaderboard_csv))
        try:
            lb = pd.read_csv(leaderboard_csv)
            context["leaderboard"] = lb.to_dict(orient="records")
        except Exception:
            pass

    mj = _safe_read_json(metrics_json)
    if isinstance(mj, dict):
        context["available_artifacts"].append(str(metrics_json))
        context["classification_report"] = mj.get("classification_report")
        context["task_type"] = mj.get("task_type", context["task_type"])
        context["rmse"] = mj.get("rmse")
        context["mae"] = mj.get("mae")
        context["r2"] = mj.get("r2")

    fair = _safe_read_json(fairness_json)
    if isinstance(fair, dict):
        context["available_artifacts"].append(str(fairness_json))
        context["fairness_summary"] = fair

    if selected_features_txt.exists():
        context["available_artifacts"].append(str(selected_features_txt))
    context["top_features"] = _safe_read_lines(selected_features_txt)

    return context


def _make_cache_key(
    *,
    cfg: Dict[str, Any],
    config_path: str,
    raw_path: Path,
    domain: str,
    run_id: str,
    run_artifacts_context: Dict[str, Any],
) -> str:
    """
    Cache key that changes if:
    - dataset changes
    - config (genai-related) changes
    - run_id/domain changes
    - run artifacts (metrics/leaderboard/fairness) change
    """
    gen_cfg = cfg.get("genai", {}) or {}
    stable_cfg = {
        "config_path": config_path,
        "domain": domain,
        "run_id": run_id,
        "genai": {
            "enabled": gen_cfg.get("enabled", False),
            "generate": gen_cfg.get("generate"),
            "model": gen_cfg.get("model", DEFAULT_MODEL),
            "temperature": gen_cfg.get("temperature", DEFAULT_TEMPERATURE),
            "max_tokens": gen_cfg.get("max_tokens", DEFAULT_MAX_TOKENS),
            "max_columns": gen_cfg.get("max_columns", 80),
            "schema_top_n": gen_cfg.get("schema_top_n", 30),
            "max_numeric_cols": gen_cfg.get("max_numeric_cols", 30),
        },
        "raw_fingerprint": _sha256_file_head(raw_path),
        "artifacts_hint": {
            "task_type": run_artifacts_context.get("task_type"),
            "best_model": (run_artifacts_context.get("leaderboard") or [{}])[0].get("model")
            if isinstance(run_artifacts_context.get("leaderboard"), list)
            else None,
            "available_artifacts": run_artifacts_context.get("available_artifacts", []),
        },
    }
    return _sha256_text(_safe_json_dumps(stable_cfg))

def _load_cache(cache_path: Path) -> dict:
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

def _save_cache(cache_path: Path, payload: dict) -> None:
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------------------
def run_genai_for_run(
    *,
    project_root: Path,
    cfg: Dict[str, Any],
    config_path: str,
    domain: str,
    run_id: str,
    reports_dir: Path,
) -> GenAIOutputs:
    """
    Generate GenAI artifacts tied to a specific run.
    Writes to: <reports_dir>/genai/
    """
    genai_dir = reports_dir / "genai"
    genai_dir.mkdir(parents=True, exist_ok=True)
    out = GenAIOutputs(genai_dir=genai_dir)

    # Config knobs (safe defaults)
    gen_cfg = cfg.get("genai", {}) or {}
    gen_list = gen_cfg.get("generate") or ["eda_summary", "data_dictionary", "model_interpretation"]
    gen_list = [str(x).strip().lower() for x in gen_list]

    dry_run = bool(gen_cfg.get("dry_run", False))
    save_prompts = bool(gen_cfg.get("save_prompts", True))
    cache_enabled = bool(gen_cfg.get("cache", True))

    # model settings (override defaults if provided)
    model_name = str(gen_cfg.get("model", DEFAULT_MODEL))
    temperature = float(gen_cfg.get("temperature", DEFAULT_TEMPERATURE))
    max_tokens = int(gen_cfg.get("max_tokens", DEFAULT_MAX_TOKENS))

    max_columns = int(gen_cfg.get("max_columns", 80))
    schema_top_n = int(gen_cfg.get("schema_top_n", 30))
    max_numeric_cols = int(gen_cfg.get("max_numeric_cols", 30))

    # Paths
    raw_rel = cfg["paths"]["raw_data"]
    raw_path = Path(raw_rel) if Path(raw_rel).is_absolute() else (project_root / raw_rel)
    sep = _get_sep(cfg)
    target_col = _get_target_col(cfg)

    # Artifacts for interpretation + cache key
    ctx = _collect_run_artifacts(project_root, cfg, domain, run_id)
    cache_key = _make_cache_key(
        cfg=cfg,
        config_path=config_path,
        raw_path=raw_path,
        domain=domain,
        run_id=run_id,
        run_artifacts_context=ctx,
    )
    cache_path = genai_dir / ".genai_cache.json"
    cache = _load_cache(cache_path)

    # Save run metadata (audit trail)
    run_meta = {
        "domain": domain,
        "run_id": run_id,
        "config_path": config_path,
        "raw_path": str(raw_path),
        "raw_fingerprint": _sha256_file_head(raw_path),
        "sep": sep,
        "target_col": target_col,
        "generate": gen_list,
        "model": model_name,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "dry_run": dry_run,
        "cache_enabled": cache_enabled,
        "cache_key": cache_key,
        "timestamp_unix": int(time.time()),
        "available_run_artifacts": ctx.get("available_artifacts", []),
    }
    out.run_meta_path = genai_dir / "genai_run.json"
    out.run_meta_path.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    # Cache hit = skip all generation if key matches and outputs exist
    if cache_enabled and cache.get("cache_key") == cache_key:
        # Only mark outputs if they exist
        es = genai_dir / "eda_summary.md"
        dd = genai_dir / "data_dictionary.md"
        mi = genai_dir / "model_interpretation.md"
        bun = genai_dir / "genai_bundle.md"
        if es.exists():
            out.eda_summary_path = es
        if dd.exists():
            out.data_dictionary_path = dd
        if mi.exists():
            out.model_interpretation_path = mi
        if bun.exists():
            out.bundle_path = bun
        return out

    # --- Load dataset for EDA summary/dictionary ---
    df = pd.read_csv(raw_path, sep=sep)

    cat_counts_text = _categorical_value_counts_text(df, cfg, max_cols=20, top_k=5)
    cat_counts_text = _cap_text(cat_counts_text, max_chars=8000)

    if target_col in df.columns:
        target_counts_text = df[target_col].value_counts(dropna=False).to_string()
    else:
        target_counts_text = "(target distribution unavailable: target column not found)"

    # --- Schema + numeric stats (token-safe) ---
    n_cols_total = int(df.shape[1])
    n_num_total = int(df.select_dtypes(include=["int64", "float64", "int32", "float32"]).shape[1])

    # If the dataset is not "wide", DO NOT truncate schema/stats.
    # Only truncate when total columns exceed max_columns (the real token-safety trigger).
    wide_dataset = n_cols_total > max_columns

    eff_schema_top_n = schema_top_n if wide_dataset else n_cols_total
    eff_max_numeric_cols = max_numeric_cols if wide_dataset else n_num_total

    if build_schema_summary and build_numeric_stats:
        try:
            schema_df = build_schema_summary(df)
            stats_df = build_numeric_stats(df)

            # Only trim when wide_dataset=True
            if wide_dataset:
                schema_df = _trim_schema_df(schema_df, top_n=eff_schema_top_n)
                stats_df = _trim_numeric_stats_df(stats_df, max_cols=eff_max_numeric_cols)

            schema_text = _to_text(schema_df)
            numeric_stats_text = _to_text(stats_df)

        except Exception:
            schema_text, numeric_stats_text = _fallback_schema_and_stats(
                df,
                max_columns=max_columns,
                top_n=eff_schema_top_n,
                max_numeric_cols=eff_max_numeric_cols,
            )
    else:
        schema_text, numeric_stats_text = _fallback_schema_and_stats(
            df,
            max_columns=max_columns,
            top_n=eff_schema_top_n,
            max_numeric_cols=eff_max_numeric_cols,
        )

    # If we trimmed (wide dataset), apply row caps. Otherwise keep full tables.
    if wide_dataset:
        schema_text = _cap_markdown_table_rows(schema_text, max_rows=eff_schema_top_n)
        numeric_stats_text = _cap_markdown_table_rows(numeric_stats_text, max_rows=eff_max_numeric_cols)

    # Hard caps (universal safety; prevents accidental giant prompts)
    schema_text = _cap_text(schema_text, max_chars=20000)
    numeric_stats_text = _cap_text(numeric_stats_text, max_chars=20000)
    target_counts_text = _cap_text(str(target_counts_text), max_chars=3000)
    # --- Schema + numeric stats ---

    # --- Apply token controls even when report_utils exists ---
    schema_text = _cap_markdown_table_rows(schema_text, max_rows=schema_top_n)
    numeric_stats_text = _cap_markdown_table_rows(numeric_stats_text, max_rows=max_numeric_cols)

    # Hard caps (universal safety; prevents accidental giant prompts)
    schema_text = _cap_text(schema_text, max_chars=20000)
    numeric_stats_text = _cap_text(numeric_stats_text, max_chars=20000)
    target_counts_text = _cap_text(str(target_counts_text), max_chars=3000)

    # --- Optionally save prompts (rubric proof) ---
    prompts_dir = genai_dir / "prompts"
    if save_prompts:
        prompts_dir.mkdir(parents=True, exist_ok=True)

    # --- EDA summary ---
    if "eda_summary" in gen_list:
        out.eda_summary_path = genai_dir / "eda_summary.md"
        try:
            if dry_run:
                _write_stub_md(out.eda_summary_path, "LLM-Generated EDA Summary (Reviewed)", "dry_run=true")
            else:
                def _do():
                    return generate_eda_summary(
                        schema_text=schema_text,
                        numeric_stats_text=numeric_stats_text,
                        target_counts_text=str(target_counts_text),
                        cat_counts_text=str(cat_counts_text),
                        model=model_name,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                res = _call_with_retries(_do, tries=3, base_sleep=1.0)
                out.eda_summary_path.write_text(res.text, encoding="utf-8")
        except Exception as e:
            _write_stub_md(out.eda_summary_path, "LLM-Generated EDA Summary (Reviewed)", repr(e))

        if save_prompts:
            (prompts_dir / "eda_inputs.json").write_text(
                json.dumps(
                    {
                        "target_counts_text": str(target_counts_text)[:5000],
                        "schema_text_head": str(schema_text)[:8000],
                        "numeric_stats_text_head": str(numeric_stats_text)[:8000],
                        "cat_counts_text_head": str(cat_counts_text)[:8000],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    # --- Data dictionary ---
    if "data_dictionary" in gen_list:
        out.data_dictionary_path = genai_dir / "data_dictionary.md"
        try:
            if dry_run:
                _write_stub_md(out.data_dictionary_path, "LLM-Generated Data Dictionary (Reviewed)", "dry_run=true")
            else:
                def _do():
                    return generate_data_dictionary(
                        schema_text=schema_text,
                        numeric_stats_text=numeric_stats_text,
                        cat_counts_text=str(cat_counts_text),
                        model=model_name,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                res = _call_with_retries(_do, tries=3, base_sleep=1.0)
                out.data_dictionary_path.write_text(res.text, encoding="utf-8")
        except Exception as e:
            _write_stub_md(out.data_dictionary_path, "LLM-Generated Data Dictionary (Reviewed)", repr(e))

        if save_prompts:
            (prompts_dir / "dictionary_inputs.json").write_text(
                json.dumps(
                    {
                        "schema_text_head": str(schema_text)[:8000],
                        "numeric_stats_text_head": str(numeric_stats_text)[:8000],
                        "cat_counts_text_head": str(cat_counts_text)[:8000],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    # --- Model interpretation ---
    if "model_interpretation" in gen_list:
        out.model_interpretation_path = genai_dir / "model_interpretation.md"
        try:
            if dry_run:
                _write_stub_md(out.model_interpretation_path, "LLM-Generated Model Output Interpretation (Reviewed)", "dry_run=true")
            else:
                def _do():
                    # ensure context stays aligned with the exact run artifacts
                    ctx2 = _collect_run_artifacts(project_root, cfg, domain, run_id)
                    return generate_model_interpretation(
                        context=ctx2, 
                        model=model_name,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                res = _call_with_retries(_do, tries=3, base_sleep=1.0)
                out.model_interpretation_path.write_text(res.text, encoding="utf-8")
        except Exception as e:
            _write_stub_md(out.model_interpretation_path, "LLM-Generated Model Output Interpretation (Reviewed)", repr(e))

        if save_prompts:
            (prompts_dir / "interpretation_context.json").write_text(
                json.dumps(_collect_run_artifacts(project_root, cfg, domain, run_id), indent=2, default=str),
                encoding="utf-8",
            )

    # --- Bundle ---
    parts: List[str] = []
    parts.append(f"<!-- domain={domain} run_id={run_id} config={config_path} cache_key={cache_key} -->\n\n")
    if out.eda_summary_path and out.eda_summary_path.exists():
        parts.append(out.eda_summary_path.read_text(encoding="utf-8").strip() + "\n\n---\n\n")
    if out.data_dictionary_path and out.data_dictionary_path.exists():
        parts.append(out.data_dictionary_path.read_text(encoding="utf-8").strip() + "\n\n---\n\n")
    if out.model_interpretation_path and out.model_interpretation_path.exists():
        parts.append(out.model_interpretation_path.read_text(encoding="utf-8").strip() + "\n")

    out.bundle_path = genai_dir / "genai_bundle.md"
    out.bundle_path.write_text("".join(parts).strip() + "\n", encoding="utf-8")

    # Update cache
    if cache_enabled:
        cache_payload = {
            "cache_key": cache_key,
            "updated_unix": int(time.time()),
            "outputs": {
                "eda_summary": str(out.eda_summary_path) if out.eda_summary_path else None,
                "data_dictionary": str(out.data_dictionary_path) if out.data_dictionary_path else None,
                "model_interpretation": str(out.model_interpretation_path) if out.model_interpretation_path else None,
                "bundle": str(out.bundle_path) if out.bundle_path else None,
            },
        }
        _save_cache(cache_path, cache_payload)

    return out
