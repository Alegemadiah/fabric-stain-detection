import torch
from ultralytics import YOLO
from config import (
    prepare_data_yaml,
    DEFAULT_MODEL,
    IMG_SIZE,
    RUNS_DIR,
    EXPERIMENT_NAME,
)


def train():
    assert torch.cuda.is_available(), "CUDA is not available. Install PyTorch with CUDA support."
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")

    yaml_path = prepare_data_yaml()
    model = YOLO(DEFAULT_MODEL)

    model.train(
        data=yaml_path,
        epochs=120,
        patience=25,
        imgsz=IMG_SIZE,
        batch=8,
        device=0,
        workers=2,
        amp=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,
        warmup_epochs=5,
        mosaic=1.0,
        close_mosaic=15,
        mixup=0.15,
        copy_paste=0.1,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.5,
        project=RUNS_DIR,
        name=EXPERIMENT_NAME,
        exist_ok=True,
        save=True,
        plots=True,
    )


if __name__ == "__main__":
    train()