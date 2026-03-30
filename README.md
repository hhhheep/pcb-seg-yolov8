# PCB Component Instance Segmentation

> YOLOv8m-seg trained on a 25-class PCB component dataset with stratified 70/15/15 train/val/test split.

![Training Summary](docs/training_summary.png)

---

## Overview

This project fine-tunes **YOLOv8m-seg** (Ultralytics 8.4.31) to perform **instance segmentation** of electronic components on printed circuit boards (PCBs). Given an image of a PCB, the model detects and draws precise polygon masks around each component, classified into one of 25 categories.

**Key highlights:**
- 25 PCB component classes (resistors, capacitors, ICs, connectors, etc.)
- Polygon-level instance masks, not just bounding boxes
- Stratified re-split to fix severe class imbalance in the original dataset
- Trained on dual NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM each)

---

## Results

Evaluated on the held-out **test set** (2,435 images, never seen during training).

| Metric | Score |
|--------|-------|
| **Mask mAP50** | **0.741** |
| **Mask mAP50-95** | **0.554** |
| Box mAP50 | 0.750 |
| Box mAP50-95 | 0.617 |
| Mask Precision | 0.825 |
| Mask Recall | 0.696 |
| Best Epoch | 57 / 100 |
| Inference Speed | 5.0 ms / image |

### Per-class Test Results

| Class | Instances | Box mAP50 | Mask mAP50 | Mask mAP50-95 |
|-------|----------:|----------:|-----------:|--------------:|
| BTN   |        87 |     0.881 |      0.863 |         0.722 |
| C     |      2799 |     0.910 |      0.891 |         0.563 |
| CR    |       116 |     0.835 |      0.837 |         0.609 |
| CRA   |        36 |     0.633 |      0.619 |         0.438 |
| D     |       190 |     0.896 |      0.897 |         0.654 |
| F     |        55 |     0.552 |      0.547 |         0.387 |
| FB    |        75 |     0.340 |      0.344 |         0.268 |
| IC    |       154 |     0.847 |      0.862 |         0.646 |
| J     |       511 |     0.760 |      0.750 |         0.608 |
| JP    |        17 |     0.935 |      0.935 |         0.655 |
| L     |       280 |     0.860 |      0.856 |         0.639 |
| LED   |        43 |     0.443 |      0.443 |         0.239 |
| M     |       104 |     0.745 |      0.745 |         0.680 |
| P     |       240 |     0.855 |      0.852 |         0.761 |
| Q     |       573 |     0.552 |      0.548 |         0.391 |
| QA    |        79 |     0.696 |      0.704 |         0.612 |
| R     |      3025 |     0.893 |      0.874 |         0.531 |
| RA    |       162 |     0.894 |      0.869 |         0.570 |
| RN    |       148 |     0.882 |      0.858 |         0.647 |
| S     |        33 |     0.980 |      0.980 |         0.827 |
| SW    |        45 |     0.889 |      0.889 |         0.761 |
| T     |       198 |     0.515 |      0.476 |         0.369 |
| TP    |       147 |     0.897 |      0.897 |         0.600 |
| U     |      1164 |     0.749 |      0.688 |         0.520 |
| V     |       319 |     0.311 |      0.286 |         0.157 |

---

## Visualizations

### Inference on Test Set

![Visualization 1](docs/vis_01.png)
![Visualization 2](docs/vis_02.png)
![Visualization 3](docs/vis_03.png)
![Visualization 4](docs/vis_04.png)

### Validation Predictions vs Ground Truth

| Predictions | Ground Truth |
|-------------|--------------|
| ![Pred 0](docs/val_pred_0.jpg) | ![GT 0](docs/val_gt_0.jpg) |
| ![Pred 1](docs/val_pred_1.jpg) | |

### Training Batch Sample

![Train Batch](docs/train_batch.jpg)

### Class Label Distribution

![Labels](docs/labels.jpg)

### Mask PR Curve

![Mask PR Curve](docs/mask_pr_curve.png)

### Confusion Matrix

![Confusion Matrix](docs/confusion_matrix.png)

---

## Dataset

**Source:** [PCB Seg v2 — Roboflow Universe](https://universe.roboflow.com/m-6binj/pcb-seg/dataset/2)
**License:** CC BY 4.0

The original Roboflow split had severe class distribution mismatch (e.g. class R occupied 31.9% of train but only 1.9% of val; class Q was the opposite). A stratified re-split was applied before training.

| Split | Images | Annotations |
|-------|--------|-------------|
| Train | 11,411 | 49,091 |
| Val   |  2,430 | 11,348 |
| Test  |  2,435 | 10,600 |
| **Total** | **16,276** | **71,039** |

### 25 Component Classes

| ID | Class | Description |
|----|-------|-------------|
| 0  | BTN   | Button |
| 1  | C     | Capacitor |
| 2  | CR    | Crystal |
| 3  | CRA   | Crystal Array |
| 4  | D     | Diode |
| 5  | F     | Fuse |
| 6  | FB    | Ferrite Bead |
| 7  | IC    | Integrated Circuit |
| 8  | J     | Connector |
| 9  | JP    | Jumper |
| 10 | L     | Inductor |
| 11 | LED   | LED |
| 12 | M     | Motor / Module |
| 13 | P     | Pad |
| 14 | Q     | Transistor |
| 15 | QA    | Transistor Array |
| 16 | R     | Resistor |
| 17 | RA    | Resistor Array |
| 18 | RN    | Resistor Network |
| 19 | S     | Switch |
| 20 | SW    | Switch |
| 21 | T     | Transformer |
| 22 | TP    | Test Point |
| 23 | U     | IC / Module |
| 24 | V     | Voltage Regulator |

---

## Model

| Item | Detail |
|------|--------|
| Architecture | YOLOv8m-seg |
| Pretrained | COCO (official Ultralytics weights) |
| Input size | 640 × 640 |
| Parameters | ~27M |
| Optimizer | AdamW |
| LR | 0.001 → 0.00001 (cosine decay) |
| Epochs | 100 (early stop at 78) |
| Batch | AutoBatch (~96 GB VRAM) |
| AMP | ✅ |
| `overlap_mask` | False (better for dense overlapping components) |
| `copy_paste` | 0.3 (helps minority classes) |

---

## Project Structure

```
yolo_demo/
├── PCB_Seg_v2i_yolov8/
│   ├── train_new/          # 11,411 images
│   ├── val_new/            # 2,430 images
│   ├── test_new/           # 2,435 images
│   ├── data_new.yaml       # dataset config
│   └── resplit.py          # stratified re-split script
├── runs/
│   └── pcb_seg_m2/
│       ├── weights/
│       │   ├── best.pt     # best checkpoint (epoch 57)
│       │   └── last.pt
│       └── results.csv
├── docs/                   # figures for this README
├── train_pcb_seg.py        # training script
└── make_summary_plot.py    # visualization script
```

---

## Quick Start

### Environment

```bash
conda create -n pcb_yolo python=3.10 -y
conda activate pcb_yolo
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
cd ultralytics
pip install -e ".[dev]"
pip install pandas matplotlib
```

### Train

```bash
conda activate pcb_yolo
cd /ssd3/fan/yolo_demo
python train_pcb_seg.py
```

### Inference

```python
import sys
sys.path = [p for p in sys.path if p and not p.endswith("yolo_demo")]

from ultralytics import YOLO

model = YOLO("runs/pcb_seg_m2/weights/best.pt")
results = model.predict("path/to/pcb_image.jpg", conf=0.25)
results[0].show()
```

### Evaluate on Test Set

```python
model.val(
    data="PCB_Seg_v2i_yolov8/data_new.yaml",
    split="test",
    device=0,
)
```

---

## References

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [PCB Seg Dataset — Roboflow](https://universe.roboflow.com/m-6binj/pcb-seg/dataset/2)
