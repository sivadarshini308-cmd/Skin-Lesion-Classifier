import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from src.config import SPLIT_CSV, CLASS_WEIGHTS_PATH, CLASS_CODES

df = pd.read_csv(SPLIT_CSV)
train = df[df["split"] == "train"]

# Calculate the expected weights from training images only
weights = compute_class_weight("balanced", classes=np.arange(7), y=train["label"])

print("Index  Class   Train images  Expected weight")
for i, code in enumerate(CLASS_CODES):
    count = (train["label"] == i).sum()
    print(f"{i:<6} {code:<7} {count:<13} {weights[i]:.4f}")

# Show what your earlier script saved
print("\nSaved file:")
with open(CLASS_WEIGHTS_PATH) as f:
    print(f.read())