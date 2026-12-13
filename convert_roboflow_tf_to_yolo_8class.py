"""Convert a Roboflow TensorFlow CSV export to this project's YOLO format.

Example:
    python convert_roboflow_tf_to_yolo_8class.py --source "steel defect.v7i.tensorflow" --class-id 4 --class-name steel_defect

Expected source structure:
    train/_annotations.csv + images
    valid/_annotations.csv + images
    test/_annotations.csv + images
"""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, csv, shutil

SPLITS = [('train','train'), ('valid','val'), ('test','test')]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True, help='Extracted Roboflow TensorFlow folder')
    ap.add_argument('--dataset', default='dataset')
    ap.add_argument('--class-id', type=int, required=True)
    ap.add_argument('--class-name', required=True)
    ap.add_argument('--prefix', default='imported')
    args = ap.parse_args()
    src = Path(args.source)
    dst = Path(args.dataset)
    counts = Counter()
    for src_split, dst_split in SPLITS:
        ann = src/src_split/'_annotations.csv'
        if not ann.exists():
            continue
        (dst/'images'/dst_split).mkdir(parents=True, exist_ok=True)
        (dst/'labels'/dst_split).mkdir(parents=True, exist_ok=True)
        rows_by_file = defaultdict(list)
        with open(ann, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                w, h = float(r['width']), float(r['height'])
                xmin, ymin = float(r['xmin']), float(r['ymin'])
                xmax, ymax = float(r['xmax']), float(r['ymax'])
                xmin, xmax = max(0, xmin), min(w, xmax)
                ymin, ymax = max(0, ymin), min(h, ymax)
                if xmax <= xmin or ymax <= ymin:
                    continue
                xc = ((xmin + xmax) / 2) / w
                yc = ((ymin + ymax) / 2) / h
                bw = (xmax - xmin) / w
                bh = (ymax - ymin) / h
                rows_by_file[r['filename']].append(f"{args.class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        for filename, lines in rows_by_file.items():
            img = src/src_split/filename
            if not img.exists():
                continue
            out_name = f"{args.class_name}__{args.prefix}__{filename}"
            out_img = dst/'images'/dst_split/out_name
            out_lbl = dst/'labels'/dst_split/(Path(out_name).stem + '.txt')
            shutil.copy2(img, out_img)
            out_lbl.write_text('\n'.join(lines) + '\n')
            counts[dst_split] += 1
    print('Imported images:', dict(counts))

if __name__ == '__main__':
    main()
