"""Quick dataset validator for YOLO folder structure and labels."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse

IMG_EXTS={'.jpg','.jpeg','.png','.bmp','.webp'}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset', default='dataset')
    parser.add_argument('--nc', type=int, default=8)
    args=parser.parse_args()
    base=Path(args.dataset)
    counts=defaultdict(Counter)
    bad=[]
    for split in ['train','val','test']:
        imgdir=base/'images'/split
        lbldir=base/'labels'/split
        imgs=list(imgdir.glob('*')) if imgdir.exists() else []
        imgs=[p for p in imgs if p.suffix.lower() in IMG_EXTS]
        counts[split]['images']=len(imgs)
        for img in imgs:
            lbl=lbldir/(img.stem+'.txt')
            if not lbl.exists():
                bad.append(f'Missing label: {lbl}')
                continue
            txt=lbl.read_text(errors='ignore').strip()
            if not txt:
                counts[split]['background_empty_labels']+=1
                continue
            for line in txt.splitlines():
                parts=line.split()
                if len(parts)!=5:
                    bad.append(f'Bad label columns {lbl}: {line}')
                    continue
                try:
                    cid=int(float(parts[0]))
                    vals=[float(x) for x in parts[1:]]
                    if cid<0 or cid>=args.nc or any(v<0 or v>1 for v in vals):
                        bad.append(f'Out of range {lbl}: {line}')
                    counts[split][f'class_{cid}_objects']+=1
                except Exception:
                    bad.append(f'Bad label values {lbl}: {line}')
    print('DATASET SUMMARY')
    for split,c in counts.items():
        print(split, dict(c))
    if bad:
        print('\nWARNINGS / ERRORS:')
        for b in bad[:100]: print('-', b)
        print(f'Total issues: {len(bad)}')
    else:
        print('\nNo structural label issues found.')

if __name__=='__main__': main()
