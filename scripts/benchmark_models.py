#!/usr/bin/env python3
"""Empirically benchmark YOLO/RT-DETR-compatible weights on the same test set."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from ultralytics import YOLO, RTDETR
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('models', nargs='+'); ap.add_argument('--device',default='cpu'); args=ap.parse_args()
    rows=[]
    for value in args.models:
        path=Path(value); path=path if path.is_absolute() else ROOT/path
        if not path.exists():
            rows.append({'model':str(path),'status':'missing'}); continue
        cls=RTDETR if 'rtdetr' in path.name.lower() else YOLO
        model=cls(str(path)); r=model.val(data=str(ROOT/'data.yaml'),split='test',imgsz=640,batch=8,device=args.device,verbose=False)
        latency=sum(float(r.speed.get(k,0)) for k in ('preprocess','inference','postprocess'))
        rows.append({'model':str(path.relative_to(ROOT)),'status':'ok','precision':float(r.box.mp),'recall':float(r.box.mr),'map50':float(r.box.map50),'map50_95':float(r.box.map),'latency_ms':latency,'fps':1000/latency if latency else 0})
    out=ROOT/'artifacts/evaluation/model_benchmark.json'; out.write_text(json.dumps(rows,indent=2))
    with out.with_suffix('.csv').open('w',newline='') as f:
        keys=sorted({k for row in rows for k in row}); w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(json.dumps(rows,indent=2))
if __name__=='__main__': main()
