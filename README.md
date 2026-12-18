# Fabric Stain Detection (YOLO11m)

Automated fabric stain detection system trained using **Ultralytics YOLO11m** at `960x960` resolution.

## Dataset
This project uses the [Fabric Stain Dataset](https://www.kaggle.com/datasets/priemshpathirana/fabric-stain-dataset) from Kaggle.
- **Train split:** 328 images (54 background images)
- **Validation split:** 91 images (14 background images, 183 instances)
- **Classes:** 1 (`stain`)

## Model & Training Configuration
- **Architecture:** `yolo11m.pt` (20.0M parameters, 67.8 GFLOPs)
- **Image Size:** `960 x 960`
- **Epochs:** 120 (`close_mosaic=15`, `patience=25`)
- **Optimizer:** `AdamW` (`lr0=0.001`, `lrf=0.01`, `weight_decay=0.0005`, `cos_lr=True`)
- **Batch Size:** 8
- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8GB)

## Validation Results (`best.pt`)
| Metric | Value |
| :--- | :---: |
| **Precision (B)** | `0.787` |
| **Recall (B)** | `0.689` |
| **mAP50** | `0.768` |
| **mAP50-95** | `0.423` |
| **Model Size** | `40.6 MB` |
| **Inference Speed** | `18.7 ms / image` (~53 FPS) |

## Training & Evaluation Curves
### Training Progress
![Training Results](results/results.svg)

### Confusion Matrix (Normalized)
![Confusion Matrix](results/confusion_matrix_normalized.svg)

### Precision-Recall & F1 Curves
| Precision-Recall Curve | F1-Confidence Curve |
| :---: | :---: |
| ![PR Curve](results/BoxPR_curve.svg) | ![F1 Curve](results/BoxF1_curve.svg) |

## Sample Predictions
### Validation Dataset Predictions
![Validation Batch Prediction](results/val_batch0_pred.jpg)

### Custom Test Samples (Real-World Images)
| Sample 1 | Sample 2 |
| :---: | :---: |
| <img src="samples/sample1.jpg" height="280" alt="Sample 1" /> | <img src="samples/sample2.jpg" height="280" alt="Sample 2" /> |
| **Sample 3** | **Sample 4** |
| <img src="samples/sample3.jpg" height="280" alt="Sample 3" /> | <img src="samples/sample4.jpg" height="280" alt="Sample 4" /> |
## Model Weights
You can download the trained `best.pt` weights (40.6 MB) from the [v1.0 Release](https://github.com/Alegemadiah/fabric-stain-detection/releases/tag/v1.0) and place it inside the `weights/` directory.
## Quick Start (Inference)
1. Clone the repository:
~~~bash
git clone https://github.com/Alegemadiah/fabric-stain-detection.git
cd fabric-stain-detection
~~~
2. Install dependencies:
~~~bash
pip install -r requirements.txt
~~~
3. Run prediction on your own images:
~~~bash
yolo detect predict model=weights/best.pt source=path/to/images imgsz=960 conf=0.25 save=True
~~~

## Author
- **GitHub:** [@Alegemadiah](https://github.com/Alegemadiah)
- **Telegram:** [@Alegemadiah](https://t.me/alegemadiah)
