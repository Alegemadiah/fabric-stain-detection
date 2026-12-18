import os
import glob
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO
from config import DATASET_ROOT, BEST_MODEL_PATH, IMG_SIZE


def predict(conf=0.30, max_images=6, save_output=True):
    assert os.path.exists(BEST_MODEL_PATH), f"Model not found at {BEST_MODEL_PATH}"

    test_dir = os.path.join(DATASET_ROOT, "images", "test")
    if not os.path.exists(test_dir):
        test_dir = os.path.join(DATASET_ROOT, "images", "val")

    image_paths = glob.glob(os.path.join(test_dir, "*.*"))[:max_images]
    if not image_paths:
        print(f"No images found in {test_dir}")
        return

    model = YOLO(BEST_MODEL_PATH)
    preds = model.predict(
        source=image_paths,
        imgsz=IMG_SIZE,
        conf=conf,
        iou=0.45,
        augment=True,
        agnostic_nms=True,
        device=0,
        save=save_output,
    )

    cols = 3
    rows = (len(preds) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten() if len(preds) > 1 else [axes]

    for ax, r in zip(axes, preds):
        img_bgr = r.plot()
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.axis("off")

    for ax in axes[len(preds):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    predict()