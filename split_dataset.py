import random
import shutil
from pathlib import Path

# ====== SETTINGS ======
SOURCE_DIR = Path("archive")   # <-- change this to your extracted folder name
OUT_DIR    = Path("dataset")       # output folder
SPLIT      = (0.7, 0.2, 0.1)       # train/val/test
SEED       = 42

IMG_EXTS = {".jpg", ".jpeg", ".png"}

# ======================
def make_dirs(base: Path):
    for part in ["train", "val", "test"]:
        (base / "images" / part).mkdir(parents=True, exist_ok=True)
        (base / "labels" / part).mkdir(parents=True, exist_ok=True)

def find_images(src: Path):
    imgs = []
    for p in src.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            imgs.append(p)
    return sorted(imgs)

def label_for_image(img_path: Path):
    # YOLO label has same basename, .txt extension
    return img_path.with_suffix(".txt")

def copy_pair(img_path: Path, lbl_path: Path, out_base: Path, split_name: str):
    dst_img = out_base / "images" / split_name / img_path.name
    dst_lbl = out_base / "labels" / split_name / lbl_path.name
    shutil.copy2(img_path, dst_img)
    shutil.copy2(lbl_path, dst_lbl)

def main():
    if not SOURCE_DIR.exists():
        raise SystemExit(f"[ERROR] SOURCE_DIR not found: {SOURCE_DIR.resolve()}")

    make_dirs(OUT_DIR)

    images = find_images(SOURCE_DIR)
    print(f"[INFO] Found {len(images)} images in {SOURCE_DIR.resolve()}")

    # Keep only images that have a matching YOLO label
    pairs = []
    missing_labels = 0

    for img in images:
        lbl = label_for_image(img)
        if lbl.exists():
            pairs.append((img, lbl))
        else:
            missing_labels += 1

    print(f"[INFO] Pairs with labels: {len(pairs)}")
    if missing_labels:
        print(f"[WARN] Images missing labels: {missing_labels} (skipped)")

    if len(pairs) < 10:
        print("[WARN] Very small dataset. Splitting still works, but training may be weak.")

    # Shuffle
    random.seed(SEED)
    random.shuffle(pairs)

    n = len(pairs)
    n_train = int(n * SPLIT[0])
    n_val   = int(n * SPLIT[1])
    n_test  = n - n_train - n_val

    train_pairs = pairs[:n_train]
    val_pairs   = pairs[n_train:n_train + n_val]
    test_pairs  = pairs[n_train + n_val:]

    print(f"[INFO] Split counts -> train: {len(train_pairs)}, val: {len(val_pairs)}, test: {len(test_pairs)}")

    # Copy files
    for img, lbl in train_pairs:
        copy_pair(img, lbl, OUT_DIR, "train")
    for img, lbl in val_pairs:
        copy_pair(img, lbl, OUT_DIR, "val")
    for img, lbl in test_pairs:
        copy_pair(img, lbl, OUT_DIR, "test")

    print(f"[DONE] Output saved to: {OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
