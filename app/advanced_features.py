"""Advanced production-readiness features for the Packaging QC FYP.

All functions are deterministic and usable without cloud services. Optional SMTP
and LLM integrations are isolated in their own modules and fail gracefully.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import shutil
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from werkzeug.security import check_password_hash, generate_password_hash

from .config import (CONFIG_DIR, PROJECT_ROOT, REGISTRY_DIR, cost_profile_for_product, selected_class_names)
from .db import get_conn, init_db, query, query_one
from .model_metrics import load_dataset_distribution, load_model_metrics


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def init_advanced_db() -> None:
    init_db()
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS review_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                image_path TEXT NOT NULL,
                predicted_class TEXT DEFAULT '',
                confidence REAL DEFAULT 0,
                bbox_json TEXT DEFAULT '[]',
                product_type TEXT DEFAULT 'Unknown Product',
                status TEXT DEFAULT 'Pending',
                reviewer TEXT DEFAULT '',
                corrected_class TEXT DEFAULT '',
                notes TEXT DEFAULT '',
                reviewed_at TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS conveyor_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                batch_id TEXT DEFAULT '',
                product_type TEXT DEFAULT 'Unknown Product',
                decision TEXT NOT NULL,
                actuator_action TEXT NOT NULL,
                defect_count INTEGER DEFAULT 0,
                reason TEXT DEFAULT '',
                inference_ms REAL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                actor TEXT DEFAULT 'system',
                action TEXT NOT NULL,
                entity_type TEXT DEFAULT '',
                entity_id TEXT DEFAULT '',
                details_json TEXT DEFAULT '{}',
                checksum TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                version TEXT NOT NULL UNIQUE,
                model_path TEXT NOT NULL,
                metrics_json TEXT DEFAULT '{}',
                status TEXT DEFAULT 'candidate',
                notes TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT DEFAULT 'operator',
                active INTEGER DEFAULT 1,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.commit()
    _ensure_initial_model_registry()



def _ensure_initial_model_registry() -> None:
    """Register the shipped best.pt as the first production champion once."""
    active = PROJECT_ROOT / "models" / "best.pt"
    if not active.exists():
        return
    with get_conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM model_versions").fetchone()[0]
        if count:
            return
        metrics_path = PROJECT_ROOT / "artifacts" / "evaluation" / "model_metrics.json"
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}
        conn.execute(
            "INSERT INTO model_versions(ts,version,model_path,metrics_json,status,notes) VALUES(?,?,?,?,?,?)",
            (_now(), "v-initial-best", "models/best.pt", json.dumps(metrics), "production", "Initial model shipped with the FYP project"),
        )
        conn.commit()


def ensure_users() -> dict[str, str]:
    """Create or update the three built-in accounts from the environment.

    An account without a configured password gets a random one, so there is never a
    blank or publicly known password. Returns the passwords that were generated.
    """
    accounts = [
        (os.getenv("ADMIN_USERNAME") or "admin", os.getenv("ADMIN_PASSWORD"), "admin"),
        ("manager", os.getenv("MANAGER_PASSWORD"), "quality_manager"),
        ("operator", os.getenv("OPERATOR_PASSWORD"), "operator"),
    ]
    generated = {}
    for username, configured, role in accounts:
        row = query_one("SELECT password_hash FROM users WHERE username=?", (username,)) or {}
        stored = row.get("password_hash") or ""
        is_current_format = stored.startswith("scrypt:")
        if is_current_format and (not configured or check_password_hash(stored, configured)):
            continue
        password = configured or secrets.token_urlsafe(12)
        if not configured:
            generated[username] = password
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO users(username,password_hash,role,active,created_at) VALUES(?,?,?,1,?) "
                "ON CONFLICT(username) DO UPDATE SET password_hash=excluded.password_hash",
                (username, generate_password_hash(password), role, _now()),
            )
    return generated


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    row = query_one("SELECT id,username,role,active,password_hash FROM users WHERE username=?", (username.strip(),))
    if not password or not row or not row["active"] or not check_password_hash(row["password_hash"], password):
        return None
    return {"id": row["id"], "username": row["username"], "role": row["role"]}


def audit(action: str, entity_type: str = "", entity_id: Any = "", details: dict[str, Any] | None = None,
          actor: str = "system") -> int:
    init_advanced_db()
    payload = json.dumps(details or {}, sort_keys=True, default=str)
    previous = query_one("SELECT checksum FROM audit_log ORDER BY id DESC LIMIT 1") or {}
    checksum = hashlib.sha256(f"{previous.get('checksum','')}|{_now()}|{actor}|{action}|{entity_type}|{entity_id}|{payload}".encode()).hexdigest()
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO audit_log(ts,actor,action,entity_type,entity_id,details_json,checksum) VALUES(?,?,?,?,?,?,?)",
            (_now(), actor, action, entity_type, str(entity_id), payload, checksum),
        )
        conn.commit()
        return int(cur.lastrowid)


def audit_rows(limit: int = 200) -> list[dict[str, Any]]:
    return query("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (int(limit),))


def add_review_item(image_path: str, predicted_class: str, confidence: float, bbox: list[float] | None,
                    product_type: str = "Unknown Product", notes: str = "") -> int:
    init_advanced_db()
    image_path = str(image_path).replace("\\", "/")
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM review_queue WHERE image_path=? AND predicted_class=? AND status='Pending' ORDER BY id DESC LIMIT 1",
            (image_path, predicted_class),
        ).fetchone()
        if existing:
            return int(existing[0])
        cur = conn.execute(
            "INSERT INTO review_queue(ts,image_path,predicted_class,confidence,bbox_json,product_type,status,notes) VALUES(?,?,?,?,?,?,?,?)",
            (_now(), image_path, predicted_class, float(confidence), json.dumps(bbox or []), product_type, "Pending", notes),
        )
        conn.commit()
        item_id = int(cur.lastrowid)
    audit("review_item_created", "review_queue", item_id, {"class": predicted_class, "confidence": confidence})
    return item_id


def review_items(status: str = "", limit: int = 300) -> list[dict[str, Any]]:
    if status:
        return query("SELECT * FROM review_queue WHERE status=? ORDER BY id DESC LIMIT ?", (status, int(limit)))
    return query("SELECT * FROM review_queue ORDER BY id DESC LIMIT ?", (int(limit),))


def _append_approved_sample(row: dict[str, Any], corrected_class: str) -> str:
    """Copy an approved uncertain sample into an active-learning YOLO pool."""
    source = PROJECT_ROOT / row["image_path"] if not Path(row["image_path"]).is_absolute() else Path(row["image_path"])
    if not source.exists():
        return "Source image missing; metadata approval saved only."
    images_dir = PROJECT_ROOT / "active_learning" / "approved" / "images"
    labels_dir = PROJECT_ROOT / "active_learning" / "approved" / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    target = images_dir / f"review_{row['id']}_{source.name}"
    shutil.copy2(source, target)
    try:
        import cv2
        image = cv2.imread(str(source))
        h, w = image.shape[:2]
        bbox = json.loads(row.get("bbox_json") or "[]")
        class_id = selected_class_names().index(corrected_class)
        if len(bbox) == 4 and w > 0 and h > 0:
            x1, y1, x2, y2 = [float(x) for x in bbox]
            xc, yc = ((x1 + x2) / 2 / w), ((y1 + y2) / 2 / h)
            bw, bh = ((x2 - x1) / w), ((y2 - y1) / h)
            (labels_dir / f"{target.stem}.txt").write_text(
                f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8"
            )
            return f"Approved sample copied to {target.relative_to(PROJECT_ROOT)} with YOLO label."
    except Exception as exc:
        return f"Image copied, but label conversion failed: {exc}"
    return f"Approved image copied to {target.relative_to(PROJECT_ROOT)}; bounding box was unavailable."


def resolve_review_item(item_id: int, status: str, reviewer: str, corrected_class: str = "", notes: str = "") -> str:
    init_advanced_db()
    row = query_one("SELECT * FROM review_queue WHERE id=?", (int(item_id),))
    if not row:
        raise ValueError("Review item not found")
    status = status if status in {"Approved", "Rejected", "Pending"} else "Pending"
    result_note = ""
    if status == "Approved" and corrected_class in selected_class_names():
        result_note = _append_approved_sample(row, corrected_class)
    with get_conn() as conn:
        conn.execute(
            "UPDATE review_queue SET status=?,reviewer=?,corrected_class=?,notes=?,reviewed_at=? WHERE id=?",
            (status, reviewer, corrected_class, (notes + " " + result_note).strip(), _now(), int(item_id)),
        )
        conn.commit()
    audit("review_item_resolved", "review_queue", item_id, {"status": status, "corrected_class": corrected_class}, reviewer)
    return result_note


def record_conveyor_decision(result: dict[str, Any]) -> dict[str, Any]:
    init_advanced_db()
    status = str(result.get("status", "PASS")).upper()
    if status == "FAIL":
        decision, action = "FAIL", "DIVERT_TO_REJECT_BIN"
    elif status == "REVIEW":
        decision, action = "HOLD", "PAUSE_AND_ROUTE_TO_HUMAN_REVIEW"
    else:
        decision, action = "PASS", "CONTINUE_ON_MAIN_CONVEYOR"
    reason = ", ".join(sorted({str(d.get("defect_type", "")) for d in result.get("detections", []) if d.get("defect_type")}))
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO conveyor_events(ts,batch_id,product_type,decision,actuator_action,defect_count,reason,inference_ms) VALUES(?,?,?,?,?,?,?,?)",
            (_now(), result.get("batch_id", ""), result.get("product_type", "Unknown Product"), decision, action,
             int(result.get("defect_count", 0)), reason, float(result.get("inference_ms", 0))),
        )
        conn.commit()
        event_id = int(cur.lastrowid)
    audit("conveyor_decision", "conveyor_event", event_id, {"decision": decision, "action": action})
    return {"event_id": event_id, "decision": decision, "actuator_action": action}


def conveyor_events(limit: int = 200) -> list[dict[str, Any]]:
    return query("SELECT * FROM conveyor_events ORDER BY id DESC LIMIT ?", (int(limit),))


def save_cost_profile(product_type: str, values: dict[str, Any], actor: str = "admin") -> dict[str, float]:
    path = CONFIG_DIR / "cost_profiles.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    allowed = {"product_unit_cost", "transport_cost_per_defect", "petrol_cost_per_defect", "manpower_hourly_cost", "wasted_minutes_per_defect", "returned_product_loss"}
    clean = {}
    for key in allowed:
        if key in values:
            clean[key] = max(float(values[key]), 0.0)
    data[str(product_type)] = clean
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    audit("cost_profile_updated", "cost_profile", product_type, clean, actor)
    return cost_profile_for_product(product_type)


def save_class_thresholds(values: dict[str, Any], actor: str = "admin") -> dict[str, float]:
    path = CONFIG_DIR / "class_thresholds.json"
    clean = {}
    for class_name in selected_class_names():
        try:
            clean[class_name] = min(max(float(values.get(class_name, 0.35)), 0.01), 0.99)
        except (TypeError, ValueError):
            clean[class_name] = 0.35
    path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    audit("class_thresholds_updated", "configuration", "class_thresholds", clean, actor)
    return clean


def cost_trend(days: int = 30) -> list[dict[str, Any]]:
    return query(
        """SELECT date(ts) AS day, COUNT(*) AS inspected,
        SUM(CASE WHEN upper(status)='FAIL' THEN 1 ELSE 0 END) AS failed,
        ROUND(COALESCE(SUM(total_loss),0),2) AS loss
        FROM detections WHERE datetime(ts)>=datetime('now', ?) GROUP BY date(ts) ORDER BY day""",
        (f"-{int(days)} days",),
    )


def forecast_failure_rate(days_ahead: int = 7) -> dict[str, Any]:
    rows = query(
        """SELECT date(ts) AS day, COUNT(*) AS total,
        SUM(CASE WHEN upper(status)='FAIL' THEN 1 ELSE 0 END) AS failed
        FROM detections GROUP BY date(ts) ORDER BY day"""
    )
    series = [((r["failed"] or 0) / max(r["total"] or 0, 1)) * 100 for r in rows]
    if not series:
        return {"history": [], "forecast": [], "method": "linear trend", "note": "No inspection history available."}
    n = len(series)
    x_mean = (n - 1) / 2
    y_mean = mean(series)
    denom = sum((i - x_mean) ** 2 for i in range(n)) or 1
    slope = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(series)) / denom
    intercept = y_mean - slope * x_mean
    last_day = datetime.strptime(rows[-1]["day"], "%Y-%m-%d")
    forecast = []
    for step in range(1, days_ahead + 1):
        rate = min(max(intercept + slope * (n - 1 + step), 0), 100)
        forecast.append({"day": (last_day + timedelta(days=step)).strftime("%Y-%m-%d"), "failure_rate": round(rate, 2)})
    return {
        "history": [{"day": r["day"], "failure_rate": round(series[i], 2)} for i, r in enumerate(rows)],
        "forecast": forecast,
        "method": "least-squares linear trend",
        "note": "Decision-support estimate only; retrain with more history before operational use.",
    }


def spc_report() -> dict[str, Any]:
    rows = query(
        """SELECT COALESCE(NULLIF(batch_id,''),'UNBATCHED') AS batch_id, COUNT(*) AS total,
        SUM(CASE WHEN upper(status)='FAIL' THEN 1 ELSE 0 END) AS failed
        FROM detections GROUP BY COALESCE(NULLIF(batch_id,''),'UNBATCHED') ORDER BY MAX(id)"""
    )
    usl = float(os.getenv("DEFECT_RATE_USL", "0.05"))
    capability_note = "Cp/Cpk are a defect-rate capability proxy; dimensional processes require measured continuous specifications."
    if not rows:
        return {"points": [], "p_bar": 0, "ucl": 0, "lcl": 0, "out_of_control": [], "cp": 0, "cpk": 0, "usl": usl, "capability_note": capability_note}
    total_n = sum(int(r["total"] or 0) for r in rows)
    total_f = sum(int(r["failed"] or 0) for r in rows)
    p_bar = total_f / max(total_n, 1)
    points, out = [], []
    proportions = []
    for r in rows:
        n = max(int(r["total"] or 0), 1)
        p = int(r["failed"] or 0) / n
        sigma = math.sqrt(max(p_bar * (1 - p_bar) / n, 0))
        ucl, lcl = min(p_bar + 3 * sigma, 1), max(p_bar - 3 * sigma, 0)
        point = {"batch_id": r["batch_id"], "total": n, "failed": int(r["failed"] or 0), "p": round(p, 4), "ucl": round(ucl, 4), "lcl": round(lcl, 4)}
        points.append(point); proportions.append(p)
        if p > ucl or p < lcl:
            out.append(r["batch_id"])
    # Capability proxy for a one-sided defect-rate specification (default USL 5%).
    sigma_p = pstdev(proportions) if len(proportions) > 1 else 0.0
    cp = (usl / (6 * sigma_p)) if sigma_p > 0 else 0.0
    cpk = ((usl - mean(proportions)) / (3 * sigma_p)) if sigma_p > 0 else 0.0
    return {"points": points, "p_bar": round(p_bar, 4), "ucl": round(max(x["ucl"] for x in points), 4), "lcl": round(min(x["lcl"] for x in points), 4), "out_of_control": out, "cp": round(cp, 3), "cpk": round(cpk, 3), "usl": usl, "capability_note": capability_note}


def roi_report() -> dict[str, Any]:
    path = CONFIG_DIR / "roi_assumptions.json"
    try:
        a = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        a = {}
    manual_s = float(a.get("manual_seconds_per_item", 8))
    auto_s = float(load_model_metrics().get("latency_ms", 50) or 50) / 1000
    if auto_s <= 0: auto_s = float(a.get("automated_seconds_per_item", 0.05))
    items_day = int(a.get("items_per_day", 2000))
    days = int(a.get("working_days_per_year", 300))
    hourly = float(a.get("operator_hourly_cost", 180))
    annual_items = items_day * days
    hours_saved = max((manual_s - auto_s) * annual_items / 3600, 0)
    labour_saving = hours_saved * hourly
    historical_loss = query_one("SELECT COALESCE(SUM(total_loss),0) AS loss, COUNT(*) AS total FROM detections") or {}
    return {"annual_items": annual_items, "manual_seconds": manual_s, "automated_seconds": round(auto_s, 4), "hours_saved": round(hours_saved, 1), "estimated_labour_saving": round(labour_saving, 2), "recorded_defect_loss": round(float(historical_loss.get("loss", 0)), 2), "assumptions": a}


def drift_report(window: int = 100) -> dict[str, Any]:
    recent = query("SELECT defect_class,confidence FROM detections WHERE upper(status)='FAIL' ORDER BY id DESC LIMIT ?", (int(window),))
    baseline_dist = load_dataset_distribution().get("train", {}).get("per_class", {})
    baseline_total = sum(int(v or 0) for v in baseline_dist.values()) or 1
    recent_counts = Counter(str(r.get("defect_class") or "unknown") for r in recent)
    recent_total = sum(recent_counts.values()) or 1
    classes = sorted(set(baseline_dist) | set(recent_counts))
    total_variation = 0.5 * sum(abs((recent_counts.get(c, 0) / recent_total) - (int(baseline_dist.get(c, 0)) / baseline_total)) for c in classes)
    avg_conf = mean([float(r.get("confidence", 0)) for r in recent]) if recent else 0.0
    metrics = load_model_metrics()
    baseline_conf = float(metrics.get("precision", 0) or 0)
    confidence_shift = abs(avg_conf - baseline_conf) if baseline_conf else 0.0
    alert = total_variation >= 0.25 or confidence_shift >= 0.20
    return {"window": len(recent), "class_distribution_shift": round(total_variation, 4), "recent_average_confidence": round(avg_conf, 4), "baseline_reference": round(baseline_conf, 4), "confidence_shift": round(confidence_shift, 4), "alert": alert}


def register_model(model_path: str, metrics: dict[str, Any], notes: str = "", status: str = "candidate") -> dict[str, Any]:
    init_advanced_db()
    source = Path(model_path)
    version = datetime.now().strftime("v%Y%m%d_%H%M%S")
    target_dir = REGISTRY_DIR / version
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / source.name
    shutil.copy2(source, target)
    (target_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with get_conn() as conn:
        conn.execute("INSERT INTO model_versions(ts,version,model_path,metrics_json,status,notes) VALUES(?,?,?,?,?,?)",
                     (_now(), version, str(target.relative_to(PROJECT_ROOT)), json.dumps(metrics), status, notes))
        conn.commit()
    audit("model_registered", "model_version", version, {"status": status, "metrics": metrics})
    return {"version": version, "model_path": str(target.relative_to(PROJECT_ROOT)), "status": status}


def model_versions() -> list[dict[str, Any]]:
    rows = query("SELECT * FROM model_versions ORDER BY id DESC")
    for row in rows:
        try: row["metrics"] = json.loads(row.get("metrics_json") or "{}")
        except Exception: row["metrics"] = {}
    return rows


def promote_model(version: str, actor: str = "admin") -> str:
    row = query_one("SELECT * FROM model_versions WHERE version=?", (version,))
    if not row: raise ValueError("Model version not found")
    source = PROJECT_ROOT / row["model_path"]
    if not source.exists(): raise ValueError("Registered model file is missing")
    active = PROJECT_ROOT / "models" / "best.pt"
    backup = PROJECT_ROOT / "models" / f"best_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
    if active.exists(): shutil.copy2(active, backup)
    shutil.copy2(source, active)
    with get_conn() as conn:
        conn.execute("UPDATE model_versions SET status='archived' WHERE status='production'")
        conn.execute("UPDATE model_versions SET status='production' WHERE version=?", (version,))
        conn.commit()
    audit("model_promoted", "model_version", version, {"backup": str(backup.relative_to(PROJECT_ROOT))}, actor)
    return str(active.relative_to(PROJECT_ROOT))
