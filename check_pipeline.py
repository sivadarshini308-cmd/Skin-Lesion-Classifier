# src/check_pipeline.py
# Purpose: verify the data pipeline and show what augmentation looks like.

import os
import math
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from src.config import SPLIT_CSV, OUTPUT_DIR, BATCH_SIZE
from src.dataset import make_dataset, build_augmentation, load_image

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(SPLIT_CSV)
train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "val"]
test_df = df[df["split"] == "test"]

train_ds = make_dataset(train_df, training=True)
val_ds = make_dataset(val_df, training=False)
test_ds = make_dataset(test_df, training=False)

# 1. Look at one training batch
x, y = next(iter(train_ds))
print("Training batch images shape:", x.shape)
print("Training batch labels shape:", y.shape)
print("Image dtype:", x.dtype)
print(f"Pixel range after preprocess_input: {x.numpy().min():.1f} to {x.numpy().max():.1f}")
print("Labels in this batch:", y.numpy().tolist())

# 2. Steps per epoch
for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
    print(f"{name:5s}: {len(d)} images -> {math.ceil(len(d) / BATCH_SIZE)} batches of {BATCH_SIZE}")

# 3. Validation must NOT change between passes (no augmentation, no shuffle)
a = next(iter(val_ds))
b = next(iter(val_ds))
same = np.allclose(a[0].numpy(), b[0].numpy()) and np.array_equal(a[1].numpy(), b[1].numpy())
print("Validation batch identical on two passes (expected True):", same)

# 4. Augmentation picture: 1 original + 11 augmented copies of one melanoma image
row = train_df[train_df["dx"] == "mel"].iloc[0]
img, _ = load_image(row["proc_path"], 0)
batch = tf.repeat(tf.expand_dims(img, 0), 11, axis=0)
augmented = tf.clip_by_value(build_augmentation()(batch, training=True), 0, 255).numpy().astype("uint8")

fig, axes = plt.subplots(2, 6, figsize=(14, 5))
shown = [img.numpy().astype("uint8")] + list(augmented)
for i, ax in enumerate(axes.ravel()):
    ax.imshow(shown[i])
    ax.axis("off")
    ax.set_title("Original" if i == 0 else f"Augmented {i}", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "augmentation_preview.png"), dpi=120)
plt.close()
print("Saved: outputs/augmentation_preview.png")