<div align="center">

# 🏎️⚽ SportVision AI — Computer Vision Model Training

**Domain-specific YOLO11 object detection and instance segmentation for sports analytics.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/YOLO11-111F68)
![ONNX](https://img.shields.io/badge/ONNX-005CED?logo=onnx&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

[Live application](https://open-cv-sports-analysis.vercel.app/) · [Application repository](https://github.com/AnuragG-007/openCV-Sports-Analysis) · [Training notebook](sports-cv.ipynb) · [Model evaluation](#model-evaluation)

</div>

## Overview

SportVision AI is a sports analytics computer vision system that detects and segments objects in football and Formula 1 imagery. This repository contains the **model development, training, validation and ONNX export pipeline** behind the deployed application.

Instead of relying on a single generic detector, the project fine-tunes two pretrained YOLO11 architectures for the visual requirements of each sport:

- **Football:** instance segmentation of players, goalkeepers, referees and the ball, with bounding boxes and pixel-level masks.
- **Formula 1:** bounding-box detection of cars across ten constructor/team classes.

The focus is on measuring model quality, preserving experiment artifacts and preparing trained models for an independent inference service. The FastAPI backend, OpenCV postprocessing and Next.js frontend are maintained in the [separate application repository](https://github.com/AnuragG-007/openCV-Sports-Analysis).

## Model evaluation

| Model | Task | Epochs | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11x-seg | Football — boxes | 60 | **95.88%** | **92.01%** | **94.69%** | 68.79% |
| YOLO11x-seg | Football — masks | 60 | 83.51% | 80.32% | 80.17% | 45.62% |
| YOLO11l | Formula 1 — boxes | 50 | 88.39% | 88.35% | **93.49%** | **77.27%** |

These are **final-epoch validation metrics**, calculated directly from the committed training CSVs and rounded to two decimal places. They are not independent test-set results or necessarily the metrics of the exported best checkpoints. mAP@50 uses an IoU threshold of 0.50; mAP@50–95 averages AP across IoU thresholds from 0.50 to 0.95.

## Training architecture

```mermaid
flowchart TD
    A["Versioned Roboflow datasets"] --> B["YOLO-format images and annotations"]
    B --> C["Football: YOLO11x-seg"]
    B --> D["Formula 1: YOLO11l"]
    C --> E["Fine-tuning: AdamW, augmentation, AMP"]
    D --> F["Fine-tuning: AdamW, augmentation, AMP"]
    E --> G["Validation and checkpoint selection"]
    F --> G
    G --> H["CSV logs, curves, confusion matrices"]
    G --> I["Best PyTorch checkpoints"]
    I --> J["Dynamic FP32 ONNX export"]
    J --> K["SportVision application: ONNX Runtime, FastAPI, OpenCV"]
```

### Datasets and classes

| Dataset | Version | Annotation type | Classes |
| --- | ---: | --- | --- |
| Football Scouting | 5 | Instance segmentation | Ball, goalkeeper, player, referee |
| F1 Detection 2025 | 6 | Bounding boxes | Alpine, Aston Martin, Ferrari, Haas, McLaren, Mercedes, Racing Bulls, Red Bull, Sauber, Williams |

Both datasets are acquired through Roboflow using the workspace, project and version identifiers in the notebook. Dataset access and usage remain subject to their respective permissions and terms.

### Training configuration

| Hyperparameter | Football | Formula 1 |
| --- | --- | --- |
| Pretrained checkpoint | `yolo11x-seg.pt` | `yolo11l.pt` |
| Epochs | 60 | 50 |
| Image size | 640 × 640 | 640 × 640 |
| Batch size | 8 | 16 |
| Optimizer | AdamW | AdamW |
| Initial learning rate | 0.001 | 0.01 |
| Warmup epochs | 5 | 3 |
| Early-stopping patience | 20 | 20 |
| Mixed precision (AMP) | Enabled | Enabled |
| Dataset caching | Enabled | Enabled |
| Mosaic / mixup | 1.0 / 0.1 | 0.8 / 0.05 |

The notebook also configures geometric and color augmentations, validation and checkpoint saving. Separate segmentation and detection objectives allow the two models to specialize in their respective output requirements. CUDA cache cleanup is performed between training runs.

## Football — instance segmentation

The football model learns both object localization and instance-level masks for four classes.

### Training and validation losses

![Football training and validation losses over 60 epochs](Results/football/1football_results.png)

### Bounding-box and mask metrics

![Football precision, recall and mAP curves for bounding boxes and masks](Results/football/2football_results.png)

### Normalized confusion matrix

<div align="center">
  <img src="Results/football/confusion_matrix_normalized.png" alt="Football normalized confusion matrix" width="720">
</div>

**Observations:** Bounding-box mAP@50 reaches 94.69% at the final epoch. Mask mAP@50 is lower at 80.17%, and the stricter mask mAP@50–95 of 45.62% highlights room for improving precise boundaries, particularly on difficult or partially visible objects. The confusion matrix also shows goalkeeper-to-player confusion and unmatched background detections.

[View raw football training metrics](Results/football/football_results.csv)

## Formula 1 — object detection

The F1 model learns to localize cars and distinguish ten teams by their visual appearance.

### Training and validation curves

![Formula 1 detection training losses and validation performance over 50 epochs](Results/f1/f1_results.png)

### Normalized confusion matrix

<div align="center">
  <img src="Results/f1/confusion_matrix_normalized.png" alt="Formula 1 normalized confusion matrix" width="720">
</div>

**Observations:** The model reaches 93.49% mAP@50 and 77.27% mAP@50–95 at the final epoch. The confusion matrix shows stronger recognition for several teams, while Haas exhibits more confusion and missed detections. Class imbalance, visually similar liveries and background false positives are useful targets for future error analysis.

[View raw Formula 1 training metrics](Results/f1/f1_results.csv)

## ONNX export and deployment

After training, the notebook reloads each run's `best.pt` checkpoint and exports it to ONNX:

- Nominal image size: 640 pixels
- Dynamic input dimensions
- FP32 weights (`half=False`)
- Separate exported models for each sport

Expected output artifacts:

```text
production_sports_weights/
├── football_production_core.onnx
└── f1_production_core.onnx
```

The companion application uses these models with ONNX Runtime, implements input preparation and prediction postprocessing with OpenCV and NumPy, and serves annotated images and video through FastAPI.

## Getting started

The training notebook is designed for a GPU-enabled Kaggle environment.

1. Open or import [sports-cv.ipynb](sports-cv.ipynb) into Kaggle.
2. Enable a CUDA GPU accelerator and internet access.
3. Add your Roboflow API key to Kaggle Secrets with the name `ROBOFLOW_KEY`. Do not commit actual API credentials.
4. Confirm you have access to both dataset versions.
5. Execute the notebook cells in order to install dependencies, acquire datasets, fine-tune the models and export checkpoints to ONNX.
6. Inspect the generated validation metrics and plots.

Training data and model weights are not bundled in this repository. For local execution, adapt the Kaggle-specific paths and credential retrieval. Exact numerical reproducibility can depend on library versions, hardware, randomness and dataset availability.

## Repository structure

```text
sportsvision-cv-training/
├── sports-cv.ipynb
├── Results/
│   ├── football/
│   │   ├── 1football_results.png
│   │   ├── 2football_results.png
│   │   ├── confusion_matrix_normalized.png
│   │   └── football_results.csv
│   └── f1/
│       ├── f1_results.png
│       ├── confusion_matrix_normalized.png
│       └── f1_results.csv
├── LICENSE
└── README.md
```

## Further improvements

- Evaluate on held-out matches and races to measure generalization beyond validation.
- Investigate small-object detection, occlusion and precise mask boundaries.
- Analyze per-class errors and improve representation of difficult or underrepresented F1 classes.
- Benchmark ONNX inference latency and memory consumption on CPU and GPU.

## License

The repository is distributed under the [MIT License](LICENSE). External datasets, model weights and dependencies retain their own licensing terms.
