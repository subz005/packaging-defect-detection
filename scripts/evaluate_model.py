#!/usr/bin/env python3
"""Evaluate the production YOLO model on a held-out split and publish dashboard artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

NAMES = [
    "bottle_label_defect", "biscuit_packet_damage", "carton_damage", "metal_defect",
    "steel_defect", "wood_defect", "plastic_defect", "paper_cardboard_defect",
]
ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "artifacts" / "evaluation"


def count_split(split: str) -> dict:
    labels = ROOT / "dataset" / "labels" / split
    counts, images, backgrounds = Counter(), 0, 0
    for label in labels.glob("*.txt"):
        images += 1
        lines = [x.strip() for x in label.read_text(errors="ignore").splitlines() if x.strip()]
        if not lines:
            backgrounds += 1
        for line in lines:
            try:
                counts[int(line.split()[0])] += 1
            except (ValueError, IndexError):
                continue
    return {"images": images, "backgrounds": backgrounds, "instances": sum(counts.values()),
            "per_class": {NAMES[i]: counts[i] for i in range(len(NAMES))}}


def publish_distribution() -> dict:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    distribution = {split: count_split(split) for split in ("train", "val", "test")}
    (EVAL_DIR / "dataset_distribution.json").write_text(json.dumps(distribution, indent=2), encoding="utf-8")
    try:
        import matplotlib.pyplot as plt
        train = distribution["train"]["per_class"]
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(list(train), list(train.values()))
        ax.set_title("Training Dataset Class Distribution")
        ax.set_ylabel("Annotated instances")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(EVAL_DIR / "dataset_class_distribution.png", dpi=180)
        plt.close(fig)
    except Exception as exc:
        print(f"Distribution plot skipped: {exc}")
    return distribution


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/best.pt")
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from ultralytics import YOLO
    distribution = publish_distribution()
    model_path = ROOT / args.model
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")
    model = YOLO(str(model_path))
    result = model.val(data=str(ROOT / args.data), split=args.split, imgsz=args.imgsz, batch=args.batch,
                       device=args.device, plots=True, project=str(EVAL_DIR), name=f"{args.split}_set", exist_ok=True)
    names = [model.names[i] for i in sorted(model.names)]
    p, r, ap50, ap = map(list, (result.box.p, result.box.r, result.box.ap50, result.box.ap))
    rows = []
    for i, class_name in enumerate(names):
        rows.append({
            "class_id": i, "class_name": class_name,
            "precision": float(p[i]) if i < len(p) else 0.0,
            "recall": float(r[i]) if i < len(r) else 0.0,
            "map50": float(ap50[i]) if i < len(ap50) else 0.0,
            "map50_95": float(ap[i]) if i < len(ap) else 0.0,
            "train_instances": distribution["train"]["per_class"].get(class_name, 0),
            "val_instances": distribution["val"]["per_class"].get(class_name, 0),
            "test_instances": distribution["test"]["per_class"].get(class_name, 0),
        })
    speed = {k: float(v) for k, v in result.speed.items()}
    latency = speed.get("preprocess", 0) + speed.get("inference", 0) + speed.get("postprocess", 0)
    run_dir = EVAL_DIR / f"{args.split}_set"
    metrics = {
        "status": "evaluated", "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "model": str(Path(args.model)), "split": args.split, "device": args.device,
        "test_images": distribution[args.split]["images"], "test_instances": distribution[args.split]["instances"],
        "precision": float(result.box.mp), "recall": float(result.box.mr),
        "map50": float(result.box.map50), "map50_95": float(result.box.map),
        "latency_ms": latency, "inference_only_ms": speed.get("inference", 0),
        "fps": (1000.0 / latency) if latency else 0.0, "speed": speed, "per_class": rows,
        "artifacts": {
            "confusion_matrix": str((run_dir / "confusion_matrix.png").relative_to(ROOT)),
            "confusion_matrix_normalized": str((run_dir / "confusion_matrix_normalized.png").relative_to(ROOT)),
            "pr_curve": str((run_dir / "BoxPR_curve.png").relative_to(ROOT)),
            "f1_curve": str((run_dir / "BoxF1_curve.png").relative_to(ROOT)),
            "precision_curve": str((run_dir / "BoxP_curve.png").relative_to(ROOT)),
            "recall_curve": str((run_dir / "BoxR_curve.png").relative_to(ROOT)),
            "dataset_distribution": "artifacts/evaluation/dataset_class_distribution.png",
        },
        "note": "Verified on a held-out dataset split. Re-run the speed benchmark on final deployment hardware.",
    }
    (EVAL_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (EVAL_DIR / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
