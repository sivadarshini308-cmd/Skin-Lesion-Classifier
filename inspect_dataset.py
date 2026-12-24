# src/inspect_dataset.py
# Purpose: look at the metadata and confirm images match the labels.

import os
import pandas as pd

DATASET_DIR = "dataset"

# 1. Find the metadata file (works with or without the .csv extension)
candidates = ["HAM10000_metadata.csv", "HAM10000_metadata"]
CSV_PATH = None
for name in candidates:
    path = os.path.join(DATASET_DIR, name)
    if os.path.exists(path):
        CSV_PATH = path
        break

if CSV_PATH is None:
    raise FileNotFoundError("Metadata file not found inside the dataset folder.")

print("Using metadata file:", CSV_PATH)

# sep=None lets pandas detect whether the file uses commas or tabs
df = pd.read_csv(CSV_PATH, sep=None, engine="python")

print("\nShape (rows, columns):", df.shape)
print("Columns:", list(df.columns))
print("\nFirst 5 rows:")
print(df.head())

# 2. Check for missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# 3. Count images per class
print("\nImages per class (dx column):")
print(df["dx"].value_counts())

# 4. Find where each image file is stored
image_folders = [
    os.path.join(DATASET_DIR, "HAM10000_images_part_1"),
    os.path.join(DATASET_DIR, "HAM10000_images_part_2"),
]

image_paths = {}
for folder in image_folders:
    if os.path.exists(folder):
        for filename in os.listdir(folder):
            if filename.lower().endswith(".jpg"):
                image_id = os.path.splitext(filename)[0]
                image_paths[image_id] = os.path.join(folder, filename)
    else:
        print("WARNING: folder not found ->", folder)

print("\nTotal image files found:", len(image_paths))

# 5. Check every row in the CSV has an image file
df["path"] = df["image_id"].map(image_paths)
print("Rows with no image file:", df["path"].isnull().sum())
print("Unique lesions (lesion_id):", df["lesion_id"].nunique())