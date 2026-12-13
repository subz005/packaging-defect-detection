"""Model evaluation artifact loader and dataset-quality helpers.

The dashboard reads only generated artifacts. It never invents or hardcodes model
accuracy. Run ``python scripts/evaluate_model.py`` (or the included notebook) to
refresh the values after retraining.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from .config import EVALUATION_DIR, PROJECT_ROOT, selected_class_names

METRICS_FILE = EVALUATION_DIR / "model_metrics.json"
DISTRIBUTION_FILE = EVALUATION_DIR / "dataset_distribution.json"


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def load_model_metrics() -> dict[str, Any]:
    default = {
        "status": "not_evaluated",
        "precision": 0.0,
        "recall": 0.0,
        "map50": 0.0,
        "map50_95": 0.0,
        "latency_ms": 0.0,
        "fps": 0.0,
        "split": "test",
        "model": "models/best.pt",
        "per_class": [],
        "artifacts": {},
        "note": "Run python scripts/evaluate_model.py to generate verified metrics.",
    }
    data = _read_json(METRICS_FILE, {})
    if not isinstance(data, dict):
        return default
    merged = dict(default)
    merged.update(data)
    merged["per_class"] = data.get("per_class", []) if isinstance(data.get("per_class", []), list) else []
    merged["artifacts"] = data.get("artifacts", {}) if isinstance(data.get("artifacts", {}), dict) else {}
    return merged


def load_dataset_distribution() -> dict[str, Any]:
    data = _read_json(DISTRIBUTION_FILE, {})
    return data if isinstance(data, dict) else {}


def imbalance_summary(split: str = "train") -> dict[str, Any]:
    dist = load_dataset_distribution().get(split, {})
    counts = dist.get("per_class", {}) if isinstance(dist, dict) else {}
    numeric = {str(k): int(v or 0) for k, v in counts.items()}
    nonzero = [v for v in numeric.values() if v > 0]
    if not nonzero:
        return {"split": split, "counts": numeric, "ratio": 0.0, "minority": [], "majority": [], "is_imbalanced": False}
    minimum, maximum = min(nonzero), max(nonzero)
    avg = mean(nonzero)
    minority = [k for k, v in numeric.items() if v < avg * 0.5]
    majority = [k for k, v in numeric.items() if v > avg * 1.5]
    ratio = round(maximum / max(minimum, 1), 2)
    return {
        "split": split,
        "counts": numeric,
        "minimum": minimum,
        "maximum": maximum,
        "mean": round(avg, 2),
        "ratio": ratio,
        "minority": minority,
        "majority": majority,
        "is_imbalanced": ratio >= 3.0,
    }


def class_rows_with_distribution() -> list[dict[str, Any]]:
    metrics = load_model_metrics()
    metric_map = {str(row.get("class_name")): row for row in metrics.get("per_class", [])}
    dist = load_dataset_distribution()
    rows = []
    for name in selected_class_names():
        row = {"class_name": name}
        row.update(metric_map.get(name, {}))
        for split in ("train", "val", "test"):
            row[f"{split}_instances"] = int(dist.get(split, {}).get("per_class", {}).get(name, 0) or 0)
        rows.append(row)
    return rows


def artifact_url_path(name: str) -> str | None:
    metrics = load_model_metrics()
    value = metrics.get("artifacts", {}).get(name)
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        try:
            path = path.relative_to(PROJECT_ROOT)
        except ValueError:
            return None
    return str(path).replace("\\", "/")
