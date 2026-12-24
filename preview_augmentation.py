import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import SPLIT_CSV, OUTPUT_DIR, CLASS_CODES, CLASS_TO_INDEX
from src.dataset import load_image, build_augmentation, make_dataset

df = pd.read_csv(SPLIT_CSV)

# Check 1: numeric labels match the class order in config.py
print("Labels match config:", (df["dx"].map(CLASS_TO_INDEX) == df["label"]).all())

# Check 2: validation images are the same every time (no augmentation)
val_ds = make_dataset(df[df["split"] == "val"], training=False)
first, _ = next(iter(val_ds))
second, _ = next(iter(val_ds))
print("Validation unchanged:", np.allclose(first, second))
print("Batch shape:", first.shape)

# Check 3: show one training image and 7 augmented versions
row = df[df["split"] == "train"].iloc[0]
image, _ = load_image(row["proc_path"], row["label"])
augment = build_augmentation()

plt.figure(figsize=(12, 6))
for i in range(8):
    shown = image if i == 0 else augment(image[None], training=True)[0]
    plt.subplot(2, 4, i + 1)
    plt.imshow(np.clip(np.array(shown), 0, 255).astype("uint8"))
    plt.title("Original" if i == 0 else f"Augmented {i}")
    plt.axis("off")

plt.suptitle(CLASS_CODES[row["label"]])
plt.savefig(os.path.join(OUTPUT_DIR, "augmentation_preview.png"), bbox_inches="tight")
print("Saved outputs/augmentation_preview.png")