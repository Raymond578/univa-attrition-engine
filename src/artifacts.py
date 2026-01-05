from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import joblib
import yaml


@dataclass
class RunPaths:
    """Holds per-run folders and standard artifact locations.

    models_dir:  <project_root>/models/<domain>/<run_id>/
    reports_dir: <project_root>/reports/<domain>/<run_id>/
    """
    run_id: str
    domain: str
    models_dir: Path
    reports_dir: Path

    @property
    def model_path(self) -> Path:
        return self.models_dir / "model.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.models_dir / "metrics.json"

    @property
    def config_snapshot_path(self) -> Path:
        return self.models_dir / "config_snapshot.yaml"

    @property
    def data_fingerprint_path(self) -> Path:
        return self.models_dir / "data_fingerprint.json"

    @property
    def notes_path(self) -> Path:
        return self.models_dir / "notes.json"

    @property
    def run_manifest_path(self) -> Path:
        return self.models_dir / "run_manifest.json"

    @property
    def latest_dir(self) -> Path:
        # e.g., models/<domain>/latest/
        return self.models_dir.parent / "latest"


def make_run_id(domain: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_domain = domain.replace(" ", "_").replace("/", "_").lower()
    return f"{ts}_{safe_domain}"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_dir(p: Union[Path, str]) -> Path:
    """Ensure directory exists and return it as Path."""
    out = Path(p)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def write_yaml(path: Path, obj: Dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(obj, sort_keys=False), encoding="utf-8")


def build_run_paths(
    project_root: Path,
    domain: str,
    run_id: str,
    models_root: str = "models",
    reports_root: str = "reports",
) -> RunPaths:
    models_dir = project_root / models_root / domain / run_id
    reports_dir = project_root / reports_root / domain / run_id
    ensure_dir(models_dir)
    ensure_dir(reports_dir)
    return RunPaths(run_id=run_id, domain=domain, models_dir=models_dir, reports_dir=reports_dir)


def save_pipeline(run_paths: RunPaths, pipeline: Any) -> None:
    joblib.dump(pipeline, run_paths.model_path)


def save_latest_pointer(run_paths: RunPaths, pipeline: Any) -> None:
    """Convenience pointer: models/<domain>/latest/model.joblib + run_id.txt."""
    latest = ensure_dir(run_paths.latest_dir)
    joblib.dump(pipeline, latest / "model.joblib")
    (latest / "run_id.txt").write_text(run_paths.run_id, encoding="utf-8")


def save_config_snapshot(run_paths: RunPaths, cfg: Dict[str, Any]) -> None:
    write_yaml(run_paths.config_snapshot_path, cfg)


def save_data_fingerprint(
    run_paths: RunPaths,
    raw_data_path: Path,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    fp: Dict[str, Any] = {
        "raw_data_path": str(raw_data_path),
        "exists": raw_data_path.exists(),
        "file_size_bytes": raw_data_path.stat().st_size if raw_data_path.exists() else None,
        "sha256": sha256_file(raw_data_path) if raw_data_path.exists() else None,
        "saved_at": datetime.now().isoformat(),
    }
    if extra:
        fp.update(extra)
    write_json(run_paths.data_fingerprint_path, fp)


def save_metrics(run_paths: RunPaths, metrics: Dict[str, Any]) -> None:
    """Persist metrics to both models/ and reports/ for evidence collection."""
    write_json(run_paths.metrics_path, metrics)
    try:
        write_json(run_paths.reports_dir / "metrics.json", metrics)
    except Exception:
        pass


def save_notes(run_paths: RunPaths, notes: Dict[str, Any]) -> None:
    """Persist run notes to both models/ and reports/."""
    write_json(run_paths.notes_path, notes)
    try:
        write_json(run_paths.reports_dir / "notes.json", notes)
    except Exception:
        pass


def _git_head(project_root: Path) -> Optional[str]:
    """Best-effort git commit hash for provenance."""
    try:
        cp = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if cp.returncode == 0:
            return cp.stdout.strip() or None
    except Exception:
        pass
    return None


def save_run_manifest(
    run_paths: RunPaths,
    *,
    project_root: Path,
    config_path: Path,
    raw_data_path: Path,
    task_type: str,
    best_model: str,
    primary_metric: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write a minimal, non-breaking run manifest for MLOps provenance.

    Intended to be called in a try/except so failures never break training/eval.
    """
    manifest: Dict[str, Any] = {
        "run_id": run_paths.run_id,
        "domain": run_paths.domain,
        "task_type": task_type,
        "best_model": best_model,
        "primary_metric": primary_metric,
        "saved_at": datetime.now().isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_head(project_root),
        "paths": {
            "project_root": str(project_root),
            "config_path": str(config_path),
            "raw_data_path": str(raw_data_path),
            "models_dir": str(run_paths.models_dir),
            "reports_dir": str(run_paths.reports_dir),
        },
        "hashes": {
            "config_sha256": sha256_file(config_path) if config_path.exists() else None,
            "raw_data_sha256": sha256_file(raw_data_path) if raw_data_path.exists() else None,
        },
        "artifacts": {
            "model": str(run_paths.model_path) if run_paths.model_path.exists() else None,
            "metrics": str(run_paths.metrics_path) if run_paths.metrics_path.exists() else None,
            "config_snapshot": str(run_paths.config_snapshot_path) if run_paths.config_snapshot_path.exists() else None,
            "data_fingerprint": str(run_paths.data_fingerprint_path) if run_paths.data_fingerprint_path.exists() else None,
            "notes": str(run_paths.notes_path) if run_paths.notes_path.exists() else None,
        },
    }

    if extra:
        # shallow merge (keeps base manifest stable)
        manifest.update(extra)

    write_json(run_paths.run_manifest_path, manifest)
    try:
        write_json(run_paths.reports_dir / "run_manifest.json", manifest)
    except Exception:
        pass

    return run_paths.run_manifest_path
