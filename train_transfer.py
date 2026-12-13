"""Transfer-learning training script for the upgraded 8-class Packaging QC model.

Usage:
    python train_transfer.py --data data.yaml --model yolov8n.pt --epochs 50 --imgsz 640 --freeze 10

Important:
- Put your dataset back in dataset/images/train, dataset/images/val and labels folders.
- data.yaml must contain the 8 selected class names.
- freeze=10 locks early feature-extraction layers; the later YOLO head/classification layers are trained.
"""
import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--freeze", type=int, default=10, help="Number of early layers to freeze/lock")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="packaging_qc_8class")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        freeze=args.freeze,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )
    print("Training complete. Use the generated best.pt in the dashboard model path.")


if __name__ == "__main__":
    main()
