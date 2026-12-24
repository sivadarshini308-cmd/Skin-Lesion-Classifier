# src/class_weights.py
# Purpose: calculate class weights from the TRAINING set only.

import os
import json
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from src.config import SPLIT_CSV, CLASS_WEIGHTS_PATH, CLASS_CODES, MODEL_DIR

df = pd.read_csv(SPLIT_CSV)
train = df[df["split"] == "train"]

classes = np.arange(len(CLASS_CODES))
# "balanced" formula: weight = total_images / (number_of_classes * images_in_class)
weights = compute_class_weight("balanced", classes=classes, y=train["label"].values)
class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

print("Training images per class and their weights:")
for i, code in enumerate(CLASS_CODES):
    n = (train["label"] == i).sum()
    print(f"  {i} {code:6s} images: {n:5d}   weight: {class_weights[i]:.3f}")

os.makedirs(MODEL_DIR, exist_ok=True)
with open(CLASS_WEIGHTS_PATH, "w") as f:
    json.dump(class_weights, f, indent=2)
print("\nSaved:", CLASS_WEIGHTS_PATH)