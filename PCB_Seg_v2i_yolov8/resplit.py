"""
Re-split PCB Seg dataset into train/val/test with stratified 70/15/15 ratio.
- Groups augmented images by original image ID to prevent data leakage.
- Preserves class distribution across all three splits.
- Outputs new directories: train_new/, val_new/, test_new/ and data_new.yaml
"""

import os
import re
import shutil
import random
import collections
from pathlib import Path

SEED = 42
RATIOS = (0.70, 0.15, 0.15)
NAMES = ['BTN','C','CR','CRA','D','F','FB','IC','J','JP','L','LED','M','P',
         'Q','QA','R','RA','RN','S','SW','T','TP','U','V']
BASE_DIR = Path(__file__).parent
SPLITS_SRC = ['train', 'valid']

# ── 1. Collect all (image, label) pairs from existing splits ──────────────────
all_pairs = []  # list of (image_path, label_path)
for split in SPLITS_SRC:
    img_dir = BASE_DIR / split / 'images'
    lbl_dir = BASE_DIR / split / 'labels'
    for img_file in sorted(img_dir.iterdir()):
        stem = img_file.stem
        lbl_file = lbl_dir / (stem + '.txt')
        if lbl_file.exists():
            all_pairs.append((img_file, lbl_file))

print(f"Total pairs collected: {len(all_pairs)}")

# ── 2. Group by original image ID (part before .rf.) to avoid data leakage ───
# e.g. "train_image_0_png" and "val_image_0_png" both map to "image_0"
def original_id(path: Path) -> str:
    name = path.stem  # e.g. train_image_0_png.rf.abc123
    # strip split prefix (train_ / val_) and .rf.<hash>
    name = re.sub(r'^(train|val)_', '', name)
    name = re.sub(r'\.rf\.[0-9a-f]+$', '', name)
    return name

groups = collections.defaultdict(list)
for pair in all_pairs:
    oid = original_id(pair[0])
    groups[oid].append(pair)

group_ids = sorted(groups.keys())
print(f"Unique original images: {len(group_ids)}")

# ── 3. Assign dominant class label to each group for stratification ───────────
def dominant_class(pairs):
    cc = collections.Counter()
    for _, lbl in pairs:
        with open(lbl) as f:
            for line in f:
                line = line.strip()
                if line:
                    cc[int(line.split()[0])] += 1
    return cc.most_common(1)[0][0] if cc else -1  # -1 = background-only

group_class = {gid: dominant_class(groups[gid]) for gid in group_ids}

# ── 4. Stratified split ───────────────────────────────────────────────────────
random.seed(SEED)

# Bucket groups by dominant class
buckets = collections.defaultdict(list)
for gid in group_ids:
    buckets[group_class[gid]].append(gid)

train_ids, val_ids, test_ids = [], [], []
for cls, ids in buckets.items():
    random.shuffle(ids)
    n = len(ids)
    n_train = max(1, round(n * RATIOS[0]))
    n_val   = max(1, round(n * RATIOS[1]))
    train_ids.extend(ids[:n_train])
    val_ids.extend(ids[n_train:n_train + n_val])
    test_ids.extend(ids[n_train + n_val:])

print(f"Groups → train:{len(train_ids)}  val:{len(val_ids)}  test:{len(test_ids)}")

# ── 5. Copy files to new split directories ────────────────────────────────────
def copy_split(ids, split_name):
    img_out = BASE_DIR / split_name / 'images'
    lbl_out = BASE_DIR / split_name / 'labels'
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    count = 0
    for gid in ids:
        for img_path, lbl_path in groups[gid]:
            shutil.copy2(img_path, img_out / img_path.name)
            shutil.copy2(lbl_path, lbl_out / lbl_path.name)
            count += 1
    return count

n_train = copy_split(train_ids, 'train_new')
n_val   = copy_split(val_ids,   'val_new')
n_test  = copy_split(test_ids,  'test_new')
print(f"Images copied → train:{n_train}  val:{n_val}  test:{n_test}  total:{n_train+n_val+n_test}")

# ── 6. Write data_new.yaml ────────────────────────────────────────────────────
yaml_content = f"""train: ../train_new/images
val:   ../val_new/images
test:  ../test_new/images

nc: {len(NAMES)}
names: {NAMES}

roboflow:
  workspace: m-6binj
  project: pcb-seg
  version: 2
  license: CC BY 4.0
"""
(BASE_DIR / 'data_new.yaml').write_text(yaml_content)
print("Wrote data_new.yaml")

# ── 7. Verify class distribution ──────────────────────────────────────────────
def count_classes(split_name):
    cc = collections.Counter()
    lbl_dir = BASE_DIR / split_name / 'labels'
    for f in lbl_dir.iterdir():
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    cc[int(line.split()[0])] += 1
    return cc

print("\n=== Class distribution verification ===")
ccs = {s: count_classes(s) for s in ['train_new', 'val_new', 'test_new']}
totals = {s: sum(c.values()) for s, c in ccs.items()}
grand = sum(totals.values())

header = f"{'ID':<4} {'Name':<6} {'Train':>8} {'Val':>8} {'Test':>8} {'T%':>6} {'V%':>6} {'Te%':>6}"
print(header)
print('-' * 58)
for i in range(len(NAMES)):
    t  = ccs['train_new'].get(i, 0)
    v  = ccs['val_new'].get(i, 0)
    te = ccs['test_new'].get(i, 0)
    tot = t + v + te
    if tot == 0:
        continue
    print(f"{i:<4} {NAMES[i]:<6} {t:>8} {v:>8} {te:>8} "
          f"{t/tot*100:>5.1f}% {v/tot*100:>5.1f}% {te/tot*100:>5.1f}%")

print(f"\nTotal annotations: train={totals['train_new']} val={totals['val_new']} test={totals['test_new']}")
print("Done.")
