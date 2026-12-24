# src/split_data.py
# Purpose: create the 70/15/15 split (stratified by class, grouped by lesion).

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (PROCESSED_DIR, OUTPUT_DIR, SPLIT_CSV, CLASS_CODES,
                        CLASS_TO_INDEX, RANDOM_SEED)
from src.data_utils import load_metadata

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = load_metadata().reset_index(drop=True)

# Safety check: every lesion must have exactly one diagnosis
mixed = (df.groupby("lesion_id")["dx"].nunique() > 1).sum()
print("Lesions with more than one diagnosis (expected 0):", mixed)

# Number labels: akiec=0, bcc=1, bkl=2, df=3, mel=4, nv=5, vasc=6
df["label"] = df["dx"].map(CLASS_TO_INDEX)

# Path to the PREPROCESSED image
df["proc_path"] = df["image_id"].apply(lambda i: os.path.join(PROCESSED_DIR, i + ".png"))

# Cut the data into 20 folds (~5% each), keeping each lesion's photos together
sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=RANDOM_SEED)
df["fold"] = -1
for fold, (_, idx) in enumerate(sgkf.split(df, df["label"], groups=df["lesion_id"])):
    df.loc[idx, "fold"] = fold

# 3 folds -> test (15%), 3 folds -> validation (15%), 14 folds -> train (70%)
df["split"] = "train"
df.loc[df["fold"] < 3, "split"] = "test"
df.loc[(df["fold"] >= 3) & (df["fold"] < 6), "split"] = "val"

# ---- Report ----
print("\nImages per split:")
sizes = df["split"].value_counts()[["train", "val", "test"]]
for name, n in sizes.items():
    print(f"  {name:5s} {n:5d}  ({n / len(df) * 100:.1f}%)")

table = pd.crosstab(df["dx"], df["split"])[["train", "val", "test"]].reindex(CLASS_CODES)
print("\nImages per class in each split:")
print(table)

print("\nClass share inside each split (%):")
print((table / table.sum() * 100).round(1))

# Leakage check: no lesion may appear in two splits
lesions = {s: set(df.loc[df["split"] == s, "lesion_id"]) for s in ["train", "val", "test"]}
print("\nLesions shared between splits (expected 0, 0, 0):")
print("  train & val :", len(lesions["train"] & lesions["val"]))
print("  train & test:", len(lesions["train"] & lesions["test"]))
print("  val & test  :", len(lesions["val"] & lesions["test"]))

# Save the split table
df[["image_id", "lesion_id", "dx", "label", "proc_path", "split"]].to_csv(SPLIT_CSV, index=False)
print("\nSaved:", SPLIT_CSV)

# Chart for your report
ax = table.plot(kind="bar", figsize=(9, 5), color=["#2a9d8f", "#e9c46a", "#e76f51"])
ax.set_title("Images per class in Train / Validation / Test")
ax.set_xlabel("Class")
ax.set_ylabel("Number of images")
ax.set_yscale("log")  # log scale so the small classes are visible
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "split_distribution.png"), dpi=150)
plt.close()
print("Saved: outputs/split_distribution.png")