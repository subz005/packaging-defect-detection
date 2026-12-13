"""
train_transfer_updated.py

YOLOv8 transfer-learning training script for Packaging QC 8-class dataset.

Recommended usage:
python train_transfer_updated.py --data data.yaml --model yolov8n.pt --epochs 80 --imgsz 640 --batch 8 --freeze 10 --device cpu

After training, the script automatically copies the final weights to:
models/best.pt
models/last.pt

The dashboard uses models/best.pt by default.
"""

import argparse
import shutil
import sys
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: ultralytics is not installed.")
    print("Install it using:")
    print("python -m pip install ultralytics")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_project_path(path_value: str | Path) -> Path:
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 model for Packaging QC 8-class defect detection"
    )

    parser.add_argument("--data", type=str, default="data.yaml", help="Path to YOLO data.yaml file")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model path/name, e.g. yolov8n.pt or previous best.pt")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--freeze", type=int, default=10, help="Number of early model layers to freeze for transfer learning")
    parser.add_argument("--name", type=str, default="packaging_qc_8class", help="Training run name")
    parser.add_argument("--project", type=str, default="runs/detect", help="Folder where training results will be saved")
    parser.add_argument("--device", type=str, default=None, help="Device to use: 0 for GPU, cpu for CPU. Leave empty for auto")
    parser.add_argument("--workers", type=int, default=0, help="Number of dataloader workers. Use 0 on Windows to avoid multiprocessing issues")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    return parser.parse_args()


def latest_best_under(path: Path) -> Path | None:
    candidates = sorted(
        path.glob("**/weights/best.pt"),
        key=lambda p: p.stat().st_mtime if p.exists() else 0,
        reverse=True,
    )
    return candidates[0] if candidates else None


def main():
    args = parse_args()

    data_path = resolve_project_path(args.data)
    model_arg = args.model
    model_path_candidate = resolve_project_path(args.model)
    if model_path_candidate.exists():
        model_arg = str(model_path_candidate)

    project_path = resolve_project_path(args.project)
    project_path.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        print(f"ERROR: data.yaml not found at: {data_path.resolve()}")
        print("Make sure you are running this command inside the project folder or pass --data with the correct path.")
        sys.exit(1)

    print("=" * 70)
    print("Packaging QC 8-Class YOLOv8 Transfer Learning Training")
    print("=" * 70)
    print(f"Project root     : {PROJECT_ROOT}")
    print(f"Data file        : {data_path.resolve()}")
    print(f"Base model       : {model_arg}")
    print(f"Epochs           : {args.epochs}")
    print(f"Image size       : {args.imgsz}")
    print(f"Batch size       : {args.batch}")
    print(f"Frozen layers    : {args.freeze}")
    print(f"Run name         : {args.name}")
    print(f"Project folder   : {project_path.resolve()}")
    print("=" * 70)

    model = YOLO(model_arg)

    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "freeze": args.freeze,
        "project": str(project_path),
        "name": args.name,
        "patience": args.patience,
        "workers": args.workers,
        "exist_ok": True,
        "pretrained": True,
        "verbose": True,
    }

    if args.device is not None:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)

    save_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", project_path / args.name))
    best_model_path = save_dir / "weights" / "best.pt"
    last_model_path = save_dir / "weights" / "last.pt"

    if not best_model_path.exists():
        found = latest_best_under(project_path)
        if found is not None:
            best_model_path = found
            last_candidate = found.parent / "last.pt"
            if last_candidate.exists():
                last_model_path = last_candidate

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    deployed_best = models_dir / "best.pt"
    deployed_last = models_dir / "last.pt"

    print("")
    print("=" * 70)
    print("Training completed.")
    print("=" * 70)

    if best_model_path.exists():
        shutil.copy2(best_model_path, deployed_best)
        print(f"Best model saved at       : {best_model_path.resolve()}")
        print(f"Dashboard model deployed  : {deployed_best.resolve()}")
    else:
        print("WARNING: best.pt was not found. Check the runs/detect folder manually.")

    if last_model_path.exists():
        shutil.copy2(last_model_path, deployed_last)
        print(f"Last model saved at       : {last_model_path.resolve()}")
        print(f"Last model deployed       : {deployed_last.resolve()}")

    info_path = models_dir / "MODEL_INFO.txt"
    info_path.write_text(
        "Packaging QC 8-class trained model\n"
        f"Best model: {deployed_best if deployed_best.exists() else 'not copied'}\n"
        f"Original best: {best_model_path}\n"
        f"Original last: {last_model_path}\n"
        f"Data: {data_path}\n"
        f"Base model: {model_arg}\n"
        f"Epochs: {args.epochs}\n"
        f"Image size: {args.imgsz}\n"
        f"Batch: {args.batch}\n"
        f"Freeze: {args.freeze}\n",
        encoding="utf-8",
    )

    print("")
    print("Use models/best.pt in dashboard for detection.")
    print("=" * 70)

    return results


if __name__ == "__main__":
    main()
