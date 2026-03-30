"""
Generate side-by-side (original | segmentation mask) visualization panels.
Picks images with a good variety of components and instance counts.
"""
import sys
sys.path = [p for p in sys.path if p and not p.endswith("yolo_demo")]

import os
import random
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

from ultralytics import YOLO

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH  = "/ssd3/fan/yolo_demo/runs/pcb_seg_m2/weights/best.pt"
IMG_DIR     = "/ssd3/fan/yolo_demo/PCB_Seg_v2i_yolov8/test_new/images"
DOCS_DIR    = "/ssd3/fan/yolo_demo/docs"
CONF        = 0.35
NUM_PANELS  = 4   # number of panels to generate
SEED        = 7

NAMES = ['BTN','C','CR','CRA','D','F','FB','IC','J','JP','L','LED','M','P',
         'Q','QA','R','RA','RN','S','SW','T','TP','U','V']

os.makedirs(DOCS_DIR, exist_ok=True)
random.seed(SEED)

model = YOLO(MODEL_PATH)

# ── Pick images with many detections (more visually interesting) ──────────────
all_imgs = list(Path(IMG_DIR).glob("*.jpg"))
random.shuffle(all_imgs)

# quick pre-filter: pick images that give ≥8 detections
selected = []
for img_path in all_imgs:
    if len(selected) >= NUM_PANELS:
        break
    res = model.predict(str(img_path), conf=CONF, verbose=False)[0]
    if res.masks is not None and len(res.masks) >= 8:
        selected.append((img_path, res))

print(f"Selected {len(selected)} images")

# ── Colour palette (one per class) ───────────────────────────────────────────
rng = np.random.RandomState(42)
PALETTE = (rng.rand(len(NAMES), 3) * 0.7 + 0.3)  # avoid too-dark colours

def draw_masks(img_bgr, result, alpha=0.62):
    """Draw filled coloured masks + thick contours + label text."""
    vis = img_bgr.copy()
    h, w = img_bgr.shape[:2]

    boxes = result.boxes
    masks = result.masks
    if masks is None:
        return vis

    # --- build a combined mask layer then blend once ---
    mask_layer = vis.copy().astype(np.float32)

    for mask_data, box in zip(masks.data, boxes):
        cls   = int(box.cls[0])
        color = (PALETTE[cls] * 255).astype(np.uint8)  # RGB
        color_bgr = color[::-1].tolist()               # BGR for cv2

        m = mask_data.cpu().numpy()
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        m = (m > 0.5).astype(np.uint8)

        # solid fill
        mask_layer[m == 1] = color_bgr

    # blend: original + coloured masks
    vis = cv2.addWeighted(mask_layer.astype(np.uint8), alpha,
                          vis, 1 - alpha, 0)

    # --- draw contours and labels on top (fully opaque) ---
    for mask_data, box in zip(masks.data, boxes):
        cls   = int(box.cls[0])
        conf  = float(box.conf[0])
        color = (PALETTE[cls] * 255).astype(np.uint8)
        color_bgr = color[::-1].tolist()

        m = mask_data.cpu().numpy()
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        m = (m > 0.5).astype(np.uint8)

        # thick white contour then coloured inner contour
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (255, 255, 255), 3)
        cv2.drawContours(vis, contours, -1, color_bgr, 2)

        # label pill
        x1, y1 = int(box.xyxy[0][0]), int(box.xyxy[0][1])
        label = f"{NAMES[cls]} {conf:.2f}"
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        pad = 3
        cv2.rectangle(vis, (x1, y1 - th - pad * 2 - bl),
                      (x1 + tw + pad * 2, y1), color_bgr, -1)
        cv2.putText(vis, label, (x1 + pad, y1 - pad - bl + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return vis


# ── Build legend patches ──────────────────────────────────────────────────────
def make_legend(ax, classes_seen):
    patches = [mpatches.Patch(color=PALETTE[c], label=NAMES[c]) for c in sorted(classes_seen)]
    ax.legend(handles=patches, loc="upper right", fontsize=6.5,
              facecolor="#1c1c1c", edgecolor="#444", labelcolor="white",
              ncol=2, borderpad=0.5, handlelength=1.2)


# ── Render panels ─────────────────────────────────────────────────────────────
for idx, (img_path, result) in enumerate(selected):
    img_bgr = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    vis_bgr = draw_masks(img_bgr, result)
    vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)

    classes_seen = set(int(b.cls[0]) for b in result.boxes)
    n_det = len(result.boxes)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0d1117")

    for ax in axes:
        ax.set_facecolor("#0d1117")
        ax.axis("off")

    axes[0].imshow(img_rgb)
    axes[0].set_title("Original", color="white", fontsize=13, pad=8)

    axes[1].imshow(vis_rgb)
    axes[1].set_title(f"Segmentation  ({n_det} instances)", color="white", fontsize=13, pad=8)
    make_legend(axes[1], classes_seen)

    fig.suptitle(f"PCB Component Segmentation — {img_path.name[:40]}",
                 color="#8b949e", fontsize=9, y=0.02)

    plt.tight_layout(pad=0.5)
    out = os.path.join(DOCS_DIR, f"vis_{idx+1:02d}.png")
    plt.savefig(out, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {out}  ({n_det} detections)")

print("\nDone.")
