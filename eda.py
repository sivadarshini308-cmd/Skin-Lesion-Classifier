# src/eda.py
# Purpose: Phase 2 - class distribution, sample images, image size check.

import os
import random
from collections import Counter

import cv2
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import OUTPUT_DIR, CLASS_CODES, CLASS_NAMES, RANDOM_SEED
from src.data_utils import load_metadata

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = load_metadata()

# ---------------------------------------------------------------
# PART 1: Class distribution
# ---------------------------------------------------------------
counts = df["dx"].value_counts().reindex(CLASS_CODES)
percent = (counts / len(df) * 100).round(1)

print("Images per class:")
for code in CLASS_CODES:
    print(f"  {code:6s} {counts[code]:5d}  ({percent[code]}%)")

ratio = counts.max() / counts.min()
print(f"\nLargest class: {counts.idxmax()} ({counts.max()})")
print(f"Smallest class: {counts.idxmin()} ({counts.min()})")
print(f"Imbalance ratio (largest / smallest): {ratio:.1f} : 1")
print(f"Accuracy of a model that always predicts 'nv': {percent['nv']}%")

# Bar chart
plt.figure(figsize=(9, 5))
ax = sns.barplot(x=counts.index.str.upper(), y=counts.values, hue=counts.index.str.upper(),
                 palette="viridis", legend=False)
for i, code in enumerate(CLASS_CODES):
    ax.text(i, counts[code] + 60, f"{counts[code]}\n({percent[code]}%)",
            ha="center", fontsize=9)
plt.title("HAM10000 - Number of Images per Class")
plt.xlabel("Class")
plt.ylabel("Number of images")
plt.ylim(0, counts.max() * 1.15)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution.png"), dpi=150)
plt.close()
print("\nSaved: outputs/class_distribution.png")

# ---------------------------------------------------------------
# PART 2: Sample images (4 random images from each class)
# ---------------------------------------------------------------
IMAGES_PER_CLASS = 4
fig, axes = plt.subplots(len(CLASS_CODES), IMAGES_PER_CLASS, figsize=(10, 18))

for row, code in enumerate(CLASS_CODES):
    samples = df[df["dx"] == code].sample(IMAGES_PER_CLASS, random_state=RANDOM_SEED)
    for col, (_, record) in enumerate(samples.iterrows()):
        img = cv2.imread(record["path"])            # OpenCV loads as BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # convert to RGB for matplotlib
        axes[row, col].imshow(img)
        axes[row, col].axis("off")
        if col == 0:
            axes[row, col].set_title(CLASS_NAMES[code], loc="left", fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sample_images.png"), dpi=120)
plt.close()
print("Saved: outputs/sample_images.png")

# ---------------------------------------------------------------
# PART 3: Check original image sizes (using 300 random images)
# ---------------------------------------------------------------
random.seed(RANDOM_SEED)
check_paths = random.sample(list(df["path"]), 300)
sizes = Counter()
for p in check_paths:
    img = cv2.imread(p)
    sizes[img.shape] += 1

print("\nOriginal image shapes (height, width, channels) in 300 random images:")
for shape, n in sizes.most_common():
    print(f"  {shape}: {n} images")
print("We will resize all images to 224 x 224 x 3 in a later phase.")

# ---------------------------------------------------------------
# PART 4: Other useful facts
# ---------------------------------------------------------------
print("\nImages per lesion (some lesions have several photos):")
print(df.groupby("lesion_id").size().value_counts().sort_index().to_string())