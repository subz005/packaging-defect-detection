#!/usr/bin/env python3
"""Create targeted augmented copies for minority YOLO classes.

The original dataset is never overwritten. Augmented image/label pairs are saved
under dataset_balanced/ so class balancing remains auditable and reversible.
"""
from __future__ import annotations
import argparse, random, shutil
from collections import Counter, defaultdict
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]


def parse_labels(labels_dir: Path):
    by_class, counts = defaultdict(list), Counter()
    for p in labels_dir.glob("*.txt"):
        lines = [x.strip() for x in p.read_text(errors="ignore").splitlines() if x.strip()]
        classes = set()
        for line in lines:
            try:
                cid = int(line.split()[0]); counts[cid] += 1; classes.add(cid)
            except Exception: pass
        for cid in classes: by_class[cid].append(p)
    return by_class, counts


def flip_labels(lines):
    out=[]
    for line in lines:
        parts=line.split()
        if len(parts)>=5:
            parts[1]=f"{1-float(parts[1]):.6f}"
        out.append(" ".join(parts))
    return out


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--target", type=int, default=750); ap.add_argument("--seed", type=int, default=42)
    args=ap.parse_args(); random.seed(args.seed)
    src_i=ROOT/'dataset/images/train'; src_l=ROOT/'dataset/labels/train'
    dst_i=ROOT/'dataset_balanced/images/train'; dst_l=ROOT/'dataset_balanced/labels/train'
    dst_i.mkdir(parents=True,exist_ok=True); dst_l.mkdir(parents=True,exist_ok=True)
    for p in src_i.iterdir():
        if p.is_file(): shutil.copy2(p,dst_i/p.name)
    for p in src_l.glob('*.txt'): shutil.copy2(p,dst_l/p.name)
    by_class, counts=parse_labels(src_l)
    for cid, current in sorted(counts.items()):
        needed=max(args.target-current,0)
        candidates=by_class.get(cid,[])
        for n in range(needed):
            if not candidates: break
            label=random.choice(candidates); image=next((src_i/(label.stem+ext) for ext in ['.jpg','.jpeg','.png','.PNG'] if (src_i/(label.stem+ext)).exists()),None)
            if image is None: continue
            arr=cv2.imread(str(image));
            if arr is None: continue
            flipped=cv2.flip(arr,1); alpha=random.uniform(0.85,1.15); beta=random.randint(-12,12); flipped=cv2.convertScaleAbs(flipped,alpha=alpha,beta=beta)
            stem=f"aug_c{cid}_{n:05d}_{label.stem}"
            cv2.imwrite(str(dst_i/f"{stem}.jpg"),flipped)
            lines=[x.strip() for x in label.read_text().splitlines() if x.strip()]
            (dst_l/f"{stem}.txt").write_text("\n".join(flip_labels(lines))+"\n")
    print(f"Balanced copy prepared at {ROOT/'dataset_balanced'}")

if __name__=='__main__': main()
