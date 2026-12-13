#!/usr/bin/env python3
"""Fine-tune YOLO with stronger augmentation for under-represented classes."""
from pathlib import Path
from ultralytics import YOLO
ROOT=Path(__file__).resolve().parents[1]
model=YOLO(str(ROOT/'models/best.pt'))
model.train(data=str(ROOT/'data.yaml'), epochs=80, imgsz=640, batch=16, patience=15,
            project=str(ROOT/'runs/detect'), name='balanced_retrain', exist_ok=True,
            degrees=5.0, translate=0.10, scale=0.35, fliplr=0.5, hsv_h=0.015, hsv_s=0.5,
            hsv_v=0.35, mosaic=0.6, mixup=0.1, copy_paste=0.05)
