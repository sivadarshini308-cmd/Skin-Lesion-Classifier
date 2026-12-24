# src/data_utils.py
# Purpose: load the metadata table and attach the image file path to each row.

import os
import pandas as pd
from src.config import DATASET_DIR, IMAGE_FOLDERS, CLASS_NAMES


def load_metadata():
    """Return a DataFrame with one row per image, including its file path."""
    # Find the metadata file (with or without .csv extension)
    csv_path = None
    for name in ["HAM10000_metadata.csv", "HAM10000_metadata"]:
        candidate = os.path.join(DATASET_DIR, name)
        if os.path.exists(candidate):
            csv_path = candidate
            break
    if csv_path is None:
        raise FileNotFoundError("Metadata file not found in the dataset folder.")

    df = pd.read_csv(csv_path, sep=None, engine="python")

    # Build a dictionary: image_id -> full file path
    image_paths = {}
    for folder in IMAGE_FOLDERS:
        for filename in os.listdir(folder):
            if filename.lower().endswith(".jpg"):
                image_id = os.path.splitext(filename)[0]
                image_paths[image_id] = os.path.join(folder, filename)

    df["path"] = df["image_id"].map(image_paths)
    df["label_name"] = df["dx"].map(CLASS_NAMES)
    return df