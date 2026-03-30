"""
Generate a clean training summary figure for GitHub README.
"""
import sys
sys.path = [p for p in sys.path if p and not p.endswith("yolo_demo")]

import os
import shutil
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

RUNS_DIR = "/ssd3/fan/yolo_demo/runs/pcb_seg_m2"
DOCS_DIR = "/ssd3/fan/yolo_demo/docs"
os.makedirs(DOCS_DIR, exist_ok=True)

# ── Load results ──────────────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(RUNS_DIR, "results.csv"))
df.columns = df.columns.str.strip()
epochs = df["epoch"]

# ── Plot ──────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor("#0d1117")
gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35)

STYLE = dict(linewidth=2)
COLORS = {"train": "#58a6ff", "val": "#f78166", "map": "#3fb950", "map95": "#d2a8ff"}
GRID  = dict(color="#21262d", linewidth=0.8)

def ax_style(ax, title):
    ax.set_facecolor("#161b22")
    ax.set_title(title, color="white", fontsize=11, pad=8)
    ax.tick_params(colors="#8b949e", labelsize=8)
    ax.spines[:].set_color("#21262d")
    ax.grid(**GRID)
    ax.legend(fontsize=8, facecolor="#161b22", edgecolor="#21262d",
              labelcolor="white", loc="upper right")

# 1. Box Loss
ax = fig.add_subplot(gs[0, 0])
ax.plot(epochs, df["train/box_loss"], color=COLORS["train"], label="train", **STYLE)
ax.plot(epochs, df["val/box_loss"],   color=COLORS["val"],   label="val",   **STYLE)
ax_style(ax, "Box Loss")

# 2. Seg Loss
ax = fig.add_subplot(gs[0, 1])
ax.plot(epochs, df["train/seg_loss"], color=COLORS["train"], label="train", **STYLE)
ax.plot(epochs, df["val/seg_loss"],   color=COLORS["val"],   label="val",   **STYLE)
ax_style(ax, "Seg Loss")

# 3. Cls Loss
ax = fig.add_subplot(gs[0, 2])
ax.plot(epochs, df["train/cls_loss"], color=COLORS["train"], label="train", **STYLE)
ax.plot(epochs, df["val/cls_loss"],   color=COLORS["val"],   label="val",   **STYLE)
ax_style(ax, "Cls Loss")

# 4. DFL Loss
ax = fig.add_subplot(gs[0, 3])
ax.plot(epochs, df["train/dfl_loss"], color=COLORS["train"], label="train", **STYLE)
ax.plot(epochs, df["val/dfl_loss"],   color=COLORS["val"],   label="val",   **STYLE)
ax_style(ax, "DFL Loss")

# 5. Box mAP
ax = fig.add_subplot(gs[1, 0])
ax.plot(epochs, df["metrics/mAP50(B)"],    color=COLORS["map"],   label="mAP50",    **STYLE)
ax.plot(epochs, df["metrics/mAP50-95(B)"], color=COLORS["map95"], label="mAP50-95", **STYLE)
ax_style(ax, "Box mAP")

# 6. Mask mAP
ax = fig.add_subplot(gs[1, 1])
ax.plot(epochs, df["metrics/mAP50(M)"],    color=COLORS["map"],   label="mAP50",    **STYLE)
ax.plot(epochs, df["metrics/mAP50-95(M)"], color=COLORS["map95"], label="mAP50-95", **STYLE)
ax_style(ax, "Mask mAP")

# 7. Precision & Recall (Mask)
ax = fig.add_subplot(gs[1, 2])
ax.plot(epochs, df["metrics/precision(M)"], color="#ffa657", label="Precision", **STYLE)
ax.plot(epochs, df["metrics/recall(M)"],    color="#79c0ff", label="Recall",    **STYLE)
ax_style(ax, "Mask Precision / Recall")

# 8. Best metrics text card
ax = fig.add_subplot(gs[1, 3])
ax.set_facecolor("#161b22")
ax.spines[:].set_color("#21262d")
ax.set_xticks([]); ax.set_yticks([])

best_idx  = df["metrics/mAP50(M)"].idxmax()
best_ep   = int(df.loc[best_idx, "epoch"])
bmAP50B   = df.loc[best_idx, "metrics/mAP50(B)"]
bmAP9595B = df.loc[best_idx, "metrics/mAP50-95(B)"]
bmAP50M   = df.loc[best_idx, "metrics/mAP50(M)"]
bmAP9595M = df.loc[best_idx, "metrics/mAP50-95(M)"]
bPrec     = df.loc[best_idx, "metrics/precision(M)"]
bRecall   = df.loc[best_idx, "metrics/recall(M)"]

lines = [
    ("Best Epoch",        f"{best_ep}"),
    ("Box  mAP50",        f"{bmAP50B:.3f}"),
    ("Box  mAP50-95",     f"{bmAP9595B:.3f}"),
    ("Mask mAP50",        f"{bmAP50M:.3f}"),
    ("Mask mAP50-95",     f"{bmAP9595M:.3f}"),
    ("Mask Precision",    f"{bPrec:.3f}"),
    ("Mask Recall",       f"{bRecall:.3f}"),
]
for i, (k, v) in enumerate(lines):
    y = 0.88 - i * 0.13
    ax.text(0.08, y, k, color="#8b949e", fontsize=9.5, transform=ax.transAxes)
    ax.text(0.92, y, v, color="#3fb950", fontsize=9.5, fontweight="bold",
            transform=ax.transAxes, ha="right")
ax.set_title("Best Checkpoint", color="white", fontsize=11, pad=8)

# Title
fig.suptitle("YOLOv8m-seg  ·  PCB Component Segmentation  ·  Training Summary",
             color="white", fontsize=14, y=0.98)

out = os.path.join(DOCS_DIR, "training_summary.png")
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Saved: {out}")

# ── Copy key images to docs/ ──────────────────────────────────────────────────
copies = {
    "results.png":              "results.png",
    "confusion_matrix_normalized.png": "confusion_matrix.png",
    "val_batch0_pred.jpg":      "val_pred_0.jpg",
    "val_batch1_pred.jpg":      "val_pred_1.jpg",
    "val_batch0_labels.jpg":    "val_gt_0.jpg",
    "train_batch0.jpg":         "train_batch.jpg",
    "MaskPR_curve.png":         "mask_pr_curve.png",
    "labels.jpg":               "labels.jpg",
}
for src, dst in copies.items():
    s = os.path.join(RUNS_DIR, src)
    d = os.path.join(DOCS_DIR, dst)
    if os.path.exists(s):
        shutil.copy2(s, d)
        print(f"Copied: {dst}")

print("\nAll assets ready in docs/")
