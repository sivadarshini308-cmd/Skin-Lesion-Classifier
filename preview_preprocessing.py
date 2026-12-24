# src/preview_preprocessing.py
# Purpose: compare hair masks (old v1, previous v2, new v3) and check the color step.

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.config import OUTPUT_DIR, RANDOM_SEED
from src.data_utils import load_metadata
from src.preprocessing import remove_hair, shades_of_gray, resize_image

os.makedirs(OUTPUT_DIR, exist_ok=True)
df = load_metadata()


def old_mask(img_bgr):
    """First version (v1): low threshold, no shape filtering. For comparison only."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    blurred = cv2.GaussianBlur(blackhat, (3, 3), 0)
    _, mask = cv2.threshold(blurred, 10, 255, cv2.THRESH_BINARY)
    return mask


# Measure 150 random images with all three versions
sample = df.sample(150, random_state=RANDOM_SEED).reset_index(drop=True)
v1_frac, v2_frac, v3_frac = [], [], []
for path in sample["path"]:
    img = cv2.imread(path)
    v1_frac.append((old_mask(img) > 0).mean())
    _, m2 = remove_hair(img, remove_thick=False)   # previous version (no thick-region removal)
    v2_frac.append((m2 > 0).mean())
    _, m3 = remove_hair(img)                       # new version
    v3_frac.append((m3 > 0).mean())
v1_frac, v2_frac, v3_frac = map(np.array, (v1_frac, v2_frac, v3_frac))

print("Share of the image flagged as hair (150 random images):")
for name, arr in [("v1 (first)   ", v1_frac), ("v2 (previous)", v2_frac), ("v3 (new)     ", v3_frac)]:
    print(f"  {name}: average {arr.mean()*100:.1f}%,  images above 10%: {(arr > 0.10).sum()}")

# Choose 6 images: 2 where v1 was worst, 3 where v2 found the most "hair", 1 other
idx_v1 = list(np.argsort(v1_frac)[-2:])
idx_v2 = [i for i in np.argsort(v2_frac)[::-1] if i not in idx_v1][:3]
idx_other = [i for i in range(len(sample)) if i not in idx_v1 + idx_v2][:1]
chosen = idx_v1 + idx_v2 + idx_other

titles = ["1. Original", "2. v1 mask (first)", "3. v2 mask (previous)",
          "4. v3 mask (NEW)", "5. Hair removed (v3)", "6. Color normalized 224x224"]
fig, axes = plt.subplots(len(chosen), 6, figsize=(20, 3.4 * len(chosen)))

for row, i in enumerate(chosen):
    original = cv2.imread(sample.loc[i, "path"])
    _, mask_v2 = remove_hair(original, remove_thick=False)
    no_hair, mask_v3 = remove_hair(original)
    final = resize_image(shades_of_gray(no_hair))

    images = [
        cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
        old_mask(original),
        mask_v2,
        mask_v3,
        cv2.cvtColor(no_hair, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(final, cv2.COLOR_BGR2RGB),
    ]
    for col, im in enumerate(images):
        axes[row, col].imshow(im, cmap="gray" if col in (1, 2, 3) else None)
        axes[row, col].axis("off")
        if row == 0:
            axes[row, col].set_title(titles[col])

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "preprocessing_preview.png"), dpi=90)
plt.close()
print("Saved: outputs/preprocessing_preview.png")