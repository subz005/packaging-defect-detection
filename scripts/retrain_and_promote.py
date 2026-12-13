#!/usr/bin/env python3
"""Champion–challenger retraining with fixed-test evaluation and safe promotion.

This script is intentionally run manually or by the optional scheduler. It never
replaces the production model unless the challenger improves mAP@0.5:0.95.
"""
from __future__ import annotations
import json, shutil, sys
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ultralytics import YOLO
from app.advanced_features import init_advanced_db, register_model, promote_model


def main():
    init_advanced_db()
    current_metrics_file=ROOT/'artifacts/evaluation/model_metrics.json'
    current=json.loads(current_metrics_file.read_text()) if current_metrics_file.exists() else {'map50_95':0}
    name=f"challenger_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    model=YOLO(str(ROOT/'models/best.pt'))
    train=model.train(data=str(ROOT/'data.yaml'),epochs=40,imgsz=640,batch=16,patience=10,
                      project=str(ROOT/'runs/detect'),name=name,exist_ok=True,
                      mosaic=0.6,mixup=0.1,copy_paste=0.05,degrees=5,translate=0.1,scale=0.35,fliplr=0.5)
    best=Path(train.save_dir)/'weights'/'best.pt'
    challenger=YOLO(str(best))
    result=challenger.val(data=str(ROOT/'data.yaml'),split='test',imgsz=640,batch=8,plots=True,
                          project=str(ROOT/'artifacts/evaluation'),name=name,exist_ok=True)
    metrics={'precision':float(result.box.mp),'recall':float(result.box.mr),'map50':float(result.box.map50),'map50_95':float(result.box.map)}
    status='candidate'
    registered=register_model(str(best),metrics,notes='Automated champion–challenger retraining',status=status)
    if metrics['map50_95'] > float(current.get('map50_95',0)):
        promote_model(registered['version'],actor='retraining_pipeline')
        print(f"Promoted {registered['version']}: {metrics['map50_95']:.4f} > {current.get('map50_95',0):.4f}")
    else:
        print(f"Kept current champion: challenger {metrics['map50_95']:.4f} <= {current.get('map50_95',0):.4f}")

if __name__=='__main__': main()
