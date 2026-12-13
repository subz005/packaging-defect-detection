"""Reduce/remap a larger YOLO dataset, for example 16 classes, into the selected 8 project classes.

Edit ORIGINAL_TO_SELECTED according to your original dataset labels, then run:
    python reduce_dataset_classes.py --src dataset_16 --dst dataset

Expected YOLO structure:
    images/train, images/val, labels/train, labels/val
"""
from pathlib import Path
import argparse
import shutil

# TODO: adjust these mappings according to your original 16-class dataset IDs.
# Key = original class ID, Value = new selected 8-class ID.
ORIGINAL_TO_SELECTED = {
    0: 0,  # scratched/missing bottle label
    1: 1,  # damaged biscuit packet
    2: 2,  # dented/dirty carton box
    3: 3,  # metal defect
    4: 4,  # steel defect
    5: 5,  # wood defect
    6: 6,  # plastic defect
    7: 7,  # paper/cardboard defect
    # 8..15 can be ignored or mapped above if needed
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def remap_label_file(src_label: Path, dst_label: Path) -> bool:
    kept = []
    for line in src_label.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        old_id = int(float(parts[0]))
        if old_id not in ORIGINAL_TO_SELECTED:
            continue
        parts[0] = str(ORIGINAL_TO_SELECTED[old_id])
        kept.append(" ".join(parts))
    if kept:
        dst_label.parent.mkdir(parents=True, exist_ok=True)
        dst_label.write_text("\n".join(kept) + "\n")
        return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Source dataset path")
    parser.add_argument("--dst", default="dataset", help="Output reduced dataset path")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    copied = 0

    for split in ["train", "val", "test"]:
        label_dir = src / "labels" / split
        image_dir = src / "images" / split
        if not label_dir.exists() or not image_dir.exists():
            continue
        for label_file in label_dir.glob("*.txt"):
            dst_label = dst / "labels" / split / label_file.name
            if remap_label_file(label_file, dst_label):
                stem = label_file.stem
                for ext in IMAGE_EXTS:
                    img = image_dir / f"{stem}{ext}"
                    if img.exists():
                        dst_img = dst / "images" / split / img.name
                        dst_img.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(img, dst_img)
                        copied += 1
                        break
    print(f"Reduced dataset created at {dst}. Images copied: {copied}")


if __name__ == "__main__":
    main()
