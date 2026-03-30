"""
YOLOv8 Segmentation Training Script for PCB Dataset
"""

import sys
# Remove current dir from sys.path to avoid shadowing the installed ultralytics
sys.path = [p for p in sys.path if p and not p.endswith("yolo_demo")]

from ultralytics import YOLO

# ── Config ────────────────────────────────────────────────────────────────────
DATA_YAML  = "/ssd3/fan/yolo_demo/PCB_Seg_v2i_yolov8/data_new.yaml"
MODEL      = "yolov8m-seg.pt"   # n / s / m / l / x
PROJECT    = "/ssd3/fan/yolo_demo/runs"
EXP_NAME   = "pcb_seg_m"

# ── Train ─────────────────────────────────────────────────────────────────────
model = YOLO(MODEL)

model.train(
    data        = DATA_YAML,
    epochs      = 100,
    imgsz       = 640,
    batch       = -1,           # AutoBatch：自動依 GPU 記憶體決定 batch size
    device      = 0,             # 單 GPU

    # 輸出路徑
    project     = PROJECT,
    name        = EXP_NAME,
    exist_ok    = False,

    # Segmentation
    overlap_mask = False,       # PCB 元件密集重疊，關閉 mask merge
    mask_ratio   = 4,

    # Optimizer
    optimizer    = "AdamW",
    lr0          = 0.001,
    lrf          = 0.01,
    weight_decay = 0.0005,
    warmup_epochs= 3,

    # Augmentation
    mosaic       = 1.0,
    copy_paste   = 0.3,         # 少數類別（BTN/JP/CRA）有效
    degrees      = 5.0,         # PCB 不需要大角度旋轉
    fliplr       = 0.5,
    flipud       = 0.0,

    # Other
    patience     = 20,
    seed         = 42,
    workers      = 8,
    amp          = True,        # 混合精度，節省顯存
)

# ── Final evaluation on test set ──────────────────────────────────────────────
print("\n=== Test Set Evaluation ===")
best_weights = model.trainer.best  # 直接從 trainer 取得 best.pt 實際路徑
best_model = YOLO(best_weights)
best_model.val(
    data   = DATA_YAML,
    split  = "test",
    device = 0,
)
