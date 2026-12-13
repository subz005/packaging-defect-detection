from pathlib import Path
import os
import re

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = PROJECT_ROOT / "uploads"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CAPTURE_DIR = PROJECT_ROOT / "captures"
EXPORT_DIR = PROJECT_ROOT / "exports"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
EVALUATION_DIR = ARTIFACT_DIR / "evaluation"
CONFIG_DIR = PROJECT_ROOT / "config"
REVIEW_DIR = PROJECT_ROOT / "active_learning" / "review_queue"
REGISTRY_DIR = PROJECT_ROOT / "model_registry"
for _p in [UPLOAD_DIR, OUTPUT_DIR, CAPTURE_DIR, EXPORT_DIR, ARTIFACT_DIR, EVALUATION_DIR, CONFIG_DIR, REVIEW_DIR, REGISTRY_DIR]:
    _p.mkdir(parents=True, exist_ok=True)

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "").strip()
ROBOFLOW_MODEL_ID = os.getenv("ROBOFLOW_MODEL_ID", "package-defect-detection-loin8/1").strip()
ROBOFLOW_API_URL = os.getenv("ROBOFLOW_API_URL", "https://serverless.roboflow.com").strip()
SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "packaging-qc-dev-secret")

SELECTED_CLASSES = {
    0: {"class_name": "bottle_label_defect", "product_type": "Water Bottle", "defect_type": "Bottle Label Defect", "severity": "major", "recommendation": "Check label dispenser alignment, adhesive quality, bottle surface dryness and sleeve pressure."},
    1: {"class_name": "biscuit_packet_damage", "product_type": "Biscuit Packet", "defect_type": "Biscuit Packet Damage", "severity": "major", "recommendation": "Reduce conveyor pressure, improve carton cushioning and verify packet sealing/handling station."},
    2: {"class_name": "carton_damage", "product_type": "Carton Box", "defect_type": "Carton Damage", "severity": "major", "recommendation": "Use stronger carton GSM, adjust stacking height and inspect pallet handling during dispatch."},
    3: {"class_name": "metal_defect", "product_type": "Metal Product", "defect_type": "Metal Surface Defect", "severity": "critical", "recommendation": "Review supplier surface quality, storage humidity and protective packaging around metal items."},
    4: {"class_name": "steel_defect", "product_type": "Steel Product", "defect_type": "Steel Surface Defect", "severity": "critical", "recommendation": "Add anti-rust packaging, moisture control and separation pads between steel units."},
    5: {"class_name": "wood_defect", "product_type": "Wood Product", "defect_type": "Wood Crack/Scratch", "severity": "major", "recommendation": "Improve edge protection, reduce impact during loading and control storage moisture."},
    6: {"class_name": "plastic_defect", "product_type": "Plastic Product", "defect_type": "Plastic Crack/Scratch", "severity": "major", "recommendation": "Improve molding checks, reduce compression load and add bubble/foam protection."},
    7: {"class_name": "paper_cardboard_defect", "product_type": "Paper/Cardboard Product", "defect_type": "Paper/Cardboard Damage", "severity": "minor", "recommendation": "Store in dry area, add corner guards and inspect bundle wrapping."},
}
CLASS_NAME_TO_INFO = {v["class_name"]: v for v in SELECTED_CLASSES.values()}

PRODUCT_OPTIONS = [
    "Water Bottle", "Biscuit Packet", "Carton Box", "Milk Carton", "Snack Box", "Medicine Box",
    "Metal Product", "Steel Product", "Wood Product", "Plastic Product", "Paper/Cardboard Product", "Unknown Product"
]

PRODUCT_PREFIXES = {
    "Water Bottle": "BOTTLE",
    "Biscuit Packet": "BISCUIT",
    "Carton Box": "CARTON",
    "Milk Carton": "MILK",
    "Snack Box": "SNACK",
    "Medicine Box": "MEDICINE",
    "Metal Product": "METAL",
    "Steel Product": "STEEL",
    "Wood Product": "WOOD",
    "Plastic Product": "PLASTIC",
    "Paper/Cardboard Product": "PAPER",
    "Unknown Product": "QC",
}

# Reasonable demo cost profiles. These are editable assumptions, not hidden AI guesses.
# They support viva explanation by linking each cost component to a business operation.
PRODUCT_COST_PROFILES = {
    "Water Bottle": {"product_unit_cost": 80.0, "transport_cost_per_defect": 30.0, "petrol_cost_per_defect": 20.0, "manpower_hourly_cost": 180.0, "wasted_minutes_per_defect": 6.0, "returned_product_loss": 80.0},
    "Biscuit Packet": {"product_unit_cost": 60.0, "transport_cost_per_defect": 25.0, "petrol_cost_per_defect": 18.0, "manpower_hourly_cost": 180.0, "wasted_minutes_per_defect": 5.0, "returned_product_loss": 60.0},
    "Carton Box": {"product_unit_cost": 120.0, "transport_cost_per_defect": 45.0, "petrol_cost_per_defect": 35.0, "manpower_hourly_cost": 180.0, "wasted_minutes_per_defect": 8.0, "returned_product_loss": 120.0},
    "Milk Carton": {"product_unit_cost": 95.0, "transport_cost_per_defect": 35.0, "petrol_cost_per_defect": 25.0, "manpower_hourly_cost": 180.0, "wasted_minutes_per_defect": 7.0, "returned_product_loss": 95.0},
    "Snack Box": {"product_unit_cost": 70.0, "transport_cost_per_defect": 28.0, "petrol_cost_per_defect": 20.0, "manpower_hourly_cost": 180.0, "wasted_minutes_per_defect": 6.0, "returned_product_loss": 70.0},
    "Medicine Box": {"product_unit_cost": 150.0, "transport_cost_per_defect": 55.0, "petrol_cost_per_defect": 40.0, "manpower_hourly_cost": 220.0, "wasted_minutes_per_defect": 10.0, "returned_product_loss": 150.0},
    "Metal Product": {"product_unit_cost": 250.0, "transport_cost_per_defect": 70.0, "petrol_cost_per_defect": 50.0, "manpower_hourly_cost": 250.0, "wasted_minutes_per_defect": 12.0, "returned_product_loss": 250.0},
    "Steel Product": {"product_unit_cost": 280.0, "transport_cost_per_defect": 75.0, "petrol_cost_per_defect": 55.0, "manpower_hourly_cost": 250.0, "wasted_minutes_per_defect": 12.0, "returned_product_loss": 280.0},
    "Wood Product": {"product_unit_cost": 180.0, "transport_cost_per_defect": 60.0, "petrol_cost_per_defect": 45.0, "manpower_hourly_cost": 220.0, "wasted_minutes_per_defect": 10.0, "returned_product_loss": 180.0},
    "Plastic Product": {"product_unit_cost": 100.0, "transport_cost_per_defect": 35.0, "petrol_cost_per_defect": 25.0, "manpower_hourly_cost": 180.0, "wasted_minutes_per_defect": 7.0, "returned_product_loss": 100.0},
    "Paper/Cardboard Product": {"product_unit_cost": 55.0, "transport_cost_per_defect": 22.0, "petrol_cost_per_defect": 15.0, "manpower_hourly_cost": 160.0, "wasted_minutes_per_defect": 5.0, "returned_product_loss": 55.0},
}

SEVERITY_SCORE = {"minor": 1, "major": 2, "critical": 3}
SEVERITY_COST_MULTIPLIER = {"minor": 0.55, "major": 1.0, "critical": 1.65}
DEFAULT_COSTS = {
    "product_unit_cost": 120.0,
    "transport_cost_per_defect": 45.0,
    "petrol_cost_per_defect": 35.0,
    "manpower_hourly_cost": 180.0,
    "wasted_minutes_per_defect": 8.0,
    "returned_product_loss": 120.0,
}

LOSS_FORMULA_TEXT = (
    "Total Loss = Product Scrap Loss + Return/Rework Loss + Transport Cost + Petrol/Delivery Cost + Manpower Time Waste. "
    "Product Scrap Loss = failed quantity × unit cost × severity multiplier. "
    "Return/Rework Loss = failed quantity × return/rework cost × severity multiplier. "
    "Transport and petrol costs are per-defective-unit handling assumptions because rejected items usually require segregation, return movement or re-delivery. "
    "Manpower Time Waste = (hourly labour cost ÷ 60) × wasted minutes per failed item × failed quantity × severity multiplier. "
    "Severity multipliers are Minor 0.55, Major 1.00 and Critical 1.65 to reflect higher rework, rejection and customer/recall risk for severe defects."
)


# Per-class thresholds reflect asymmetric manufacturing risk. Critical metal/steel
# defects intentionally use lower thresholds to reduce false negatives. Values can
# be edited from config/class_thresholds.json without changing Python code.
DEFAULT_CLASS_CONFIDENCE_THRESHOLDS = {
    "bottle_label_defect": 0.35,
    "biscuit_packet_damage": 0.35,
    "carton_damage": 0.32,
    "metal_defect": 0.20,
    "steel_defect": 0.20,
    "wood_defect": 0.32,
    "plastic_defect": 0.28,
    "paper_cardboard_defect": 0.40,
}
UNKNOWN_CONFIDENCE_FLOOR = 0.08

def _read_json_config(filename, default):
    import json
    path = CONFIG_DIR / filename
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else default
    except Exception:
        return default

def class_confidence_thresholds():
    saved = _read_json_config("class_thresholds.json", {})
    merged = dict(DEFAULT_CLASS_CONFIDENCE_THRESHOLDS)
    for key, value in saved.items():
        try:
            merged[str(key)] = min(max(float(value), 0.01), 0.99)
        except (TypeError, ValueError):
            continue
    return merged

def threshold_for_class(class_name, fallback=0.35):
    return float(class_confidence_thresholds().get(str(class_name), fallback))

DEFAULT_MODEL_CANDIDATES = [
    PROJECT_ROOT / "models" / "best.pt",
    PROJECT_ROOT / "runs" / "detect" / "packaging_qc_8class" / "weights" / "best.pt",
    PROJECT_ROOT / "runs" / "detect" / "runs" / "detect" / "packaging_qc_8class" / "weights" / "best.pt",
    PROJECT_ROOT / "runs" / "detect" / "train" / "weights" / "best.pt",
    PROJECT_ROOT / "yolov8n.pt",
]

def selected_class_names():
    return [SELECTED_CLASSES[i]["class_name"] for i in sorted(SELECTED_CLASSES)]

def product_prefix(product_type="Unknown Product"):
    product_type = product_type or "Unknown Product"
    if product_type in PRODUCT_PREFIXES:
        return PRODUCT_PREFIXES[product_type]
    clean = re.sub(r"[^A-Za-z0-9]+", "", product_type).upper()
    return (clean[:10] or "QC")

def cost_profile_for_product(product_type="Unknown Product"):
    merged = dict(DEFAULT_COSTS)
    merged.update(PRODUCT_COST_PROFILES.get(product_type or "Unknown Product", {}))
    # UI-edited profiles are persisted as JSON so training notebooks, Flask and
    # command-line tools all use the same calibrated factory assumptions.
    overrides = _read_json_config("cost_profiles.json", {})
    profile = overrides.get(product_type or "Unknown Product", {}) if isinstance(overrides, dict) else {}
    if isinstance(profile, dict):
        merged.update({k: v for k, v in profile.items() if k in merged})
    return merged

def resolve_project_path(path_value):
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path

def find_model_path():
    env_model = os.getenv("PACKAGING_QC_MODEL", "").strip()
    if env_model:
        env_path = resolve_project_path(env_model)
        if env_path.exists():
            return env_path
    for path in DEFAULT_MODEL_CANDIDATES:
        if path.exists():
            return path
    candidates = sorted((PROJECT_ROOT / "runs").glob("**/weights/best.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    return candidates[0] if candidates else DEFAULT_MODEL_CANDIDATES[0]

def info_for_class(class_name, product_hint="Unknown Product"):
    clean = str(class_name or "").strip()
    if clean in CLASS_NAME_TO_INFO:
        return dict(CLASS_NAME_TO_INFO[clean])
    if clean.lower() in ["defected", "defect", "package_defect", "packaging_defect"]:
        return {"class_name": clean, "product_type": product_hint or "Unknown Product", "defect_type": "Package Defect", "severity": "major", "recommendation": "Collect more real camera examples so the automatic model can separate label, print, seal and material defects."}
    if clean.lower() in ["non_defected", "non-defected", "normal", "ok", "good"]:
        return {"class_name": clean, "product_type": product_hint or "Unknown Product", "defect_type": "No Defect", "severity": "minor", "recommendation": "Product appears acceptable based on the selected model."}
    return {"class_name": clean or "unknown", "product_type": product_hint or "Unknown Product", "defect_type": (clean or "unknown").replace("_", " ").title(), "severity": "minor", "recommendation": "Collect more real camera examples and retrain for stronger classification."}

def choose_engine(product_type="Unknown Product", source_type="live_camera"):
    """Hide model complexity from workers. The app chooses the most suitable backend automatically."""
    source = (source_type or "").lower()
    if source in {"video", "live_camera", "browser_camera", "server_camera"}:
        return "local"
    if ROBOFLOW_API_KEY and product_type in {"Water Bottle", "Carton Box", "Biscuit Packet", "Medicine Box"}:
        return "hybrid"
    return "local"

def calculate_loss(quantity=1, severity="major", product_type="Unknown Product", **costs):
    q = max(int(quantity or 1), 1)
    merged = cost_profile_for_product(product_type)
    merged.update({k: v for k, v in costs.items() if v not in [None, ""]})
    severity_key = str(severity or "major").lower()
    mult = SEVERITY_COST_MULTIPLIER.get(severity_key, 1.0)
    product_unit_cost = float(merged["product_unit_cost"])
    transport = float(merged["transport_cost_per_defect"])
    petrol = float(merged["petrol_cost_per_defect"])
    manpower_hourly = float(merged["manpower_hourly_cost"])
    wasted_minutes = float(merged["wasted_minutes_per_defect"])
    returned_product_loss = float(merged.get("returned_product_loss", product_unit_cost))
    product_loss = product_unit_cost * q * mult
    return_rework_loss = returned_product_loss * q * mult
    transport_cost = transport * q * mult
    petrol_cost = petrol * q * mult
    manpower_waste = (manpower_hourly / 60.0) * wasted_minutes * q * mult
    total_loss = product_loss + return_rework_loss + transport_cost + petrol_cost + manpower_waste
    return {
        "transport_cost": round(transport_cost, 2),
        "petrol_cost": round(petrol_cost, 2),
        "manpower_waste": round(manpower_waste, 2),
        "time_waste_cost": round(manpower_waste, 2),
        "returned_product_loss": round(return_rework_loss, 2),
        "product_loss": round(product_loss, 2),
        "total_loss": round(total_loss, 2),
        "severity_multiplier": mult,
        "formula": LOSS_FORMULA_TEXT,
    }
