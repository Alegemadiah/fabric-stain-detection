import os
import random
import shutil
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJECT_ROOT, "extracted_data")
OUT_DIR = os.path.join(PROJECT_ROOT, "dataset")
TRAIN_RATIO = 0.8
SEED = 42
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_pairs(category):
    img_dir = os.path.join(RAW_DIR, "images", category)
    ann_dir = os.path.join(RAW_DIR, "annotations", category)
    pairs = []
    if not os.path.exists(img_dir):
        return pairs

    for fname in os.listdir(img_dir):
        stem, ext = os.path.splitext(fname)
        if ext.lower() not in IMG_EXTS:
            continue
        img_path = os.path.join(img_dir, fname)
        txt_path = os.path.join(ann_dir, f"{stem}.txt")
        pairs.append((img_path, txt_path if os.path.exists(txt_path) else None, stem, ext))
    return pairs


def copy_split(pairs, split_name):
    img_out = os.path.join(OUT_DIR, "images", split_name)
    lbl_out = os.path.join(OUT_DIR, "labels", split_name)
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    for img_path, txt_path, stem, ext in pairs:
        shutil.copy2(img_path, os.path.join(img_out, f"{stem}{ext}"))
        dst_lbl = os.path.join(lbl_out, f"{stem}.txt")
        if txt_path:
            shutil.copy2(txt_path, dst_lbl)
        else:
            open(dst_lbl, "w").close()


def prepare():
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)

    random.seed(SEED)
    stain_pairs = collect_pairs("stain")
    clean_pairs = collect_pairs("defect_free")

    random.shuffle(stain_pairs)
    random.shuffle(clean_pairs)

    s_idx = int(len(stain_pairs) * TRAIN_RATIO)
    c_idx = int(len(clean_pairs) * TRAIN_RATIO)

    train_pairs = stain_pairs[:s_idx] + clean_pairs[:c_idx]
    val_pairs = stain_pairs[s_idx:] + clean_pairs[c_idx:]

    copy_split(train_pairs, "train")
    copy_split(val_pairs, "val")

    yaml_path = os.path.join(OUT_DIR, "data.yaml")
    yaml_content = {
        "path": OUT_DIR,
        "train": "images/train",
        "val": "images/val",
        "names": {0: "stain"},
    }
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    print(f"Prepared dataset at: {OUT_DIR}")
    print(f"Train images: {len(train_pairs)} | Val images: {len(val_pairs)}")
    print(f"YAML created at: {yaml_path}")


if __name__ == "__main__":
    prepare()