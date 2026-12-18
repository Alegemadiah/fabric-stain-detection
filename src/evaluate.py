import os
import torch
from ultralytics import YOLO
from config import prepare_data_yaml, BEST_MODEL_PATH, IMG_SIZE


def evaluate():
    assert torch.cuda.is_available(), "CUDA is not available."
    assert os.path.exists(BEST_MODEL_PATH), f"Model not found at {BEST_MODEL_PATH}"

    yaml_path = prepare_data_yaml()
    model = YOLO(BEST_MODEL_PATH)

    metrics = model.val(
        data=yaml_path,
        imgsz=IMG_SIZE,
        batch=8,
        device=0,
        augment=True,
        iou=0.5,
        conf=0.001,
        plots=True,
    )

    print(f"mAP@50: {metrics.box.map50:.4f}")
    print(f"mAP@50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")


if __name__ == "__main__":
    evaluate()