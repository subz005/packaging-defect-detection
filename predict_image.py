"""
predict_image.py

Simple command-line test for the trained Packaging QC 8-class model.

Usage:
python predict_image.py --source path/to/image.jpg
python predict_image.py --source dataset/images/test --conf 0.45
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

from app.config import find_model_path


def main():
    parser = argparse.ArgumentParser(description="Run Packaging QC detection on an image/folder/video.")
    parser.add_argument("--source", required=True, help="Image, folder, video, webcam index, or stream URL")
    parser.add_argument("--model", default=str(find_model_path()), help="Model path; default auto-detects models/best.pt")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
    parser.add_argument("--save", action="store_true", default=True, help="Save annotated output")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    print(f"Model loaded: {model_path.resolve()}")
    print(f"Classes: {model.names}")

    results = model.predict(source=args.source, conf=args.conf, save=args.save, verbose=True)
    print("\nPrediction completed.")
    if results:
        print("Output folder:", results[0].save_dir)


if __name__ == "__main__":
    main()
