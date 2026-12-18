import os
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = os.path.join(PROJECT_ROOT, "dataset")
YAML_PATH = os.path.join(DATASET_ROOT, "data.yaml")
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs", "detect")
EXPERIMENT_NAME = "fabric_stain_yolo11m"
BEST_MODEL_PATH = os.path.join(RUNS_DIR, EXPERIMENT_NAME, "weights", "best.pt")
DEFAULT_MODEL = "yolo11m.pt"
IMG_SIZE = 960


def prepare_data_yaml():
    assert os.path.exists(YAML_PATH), f"data.yaml not found at {YAML_PATH}. Run src/prepare_data.py first."
    with open(YAML_PATH, "r") as f:
        data_cfg = yaml.safe_load(f)

    data_cfg["path"] = DATASET_ROOT
    data_cfg["train"] = "images/train"
    data_cfg["val"] = "images/val"

    with open(YAML_PATH, "w") as f:
        yaml.dump(data_cfg, f, default_flow_style=False)

    return YAML_PATH