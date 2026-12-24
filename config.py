# src/config.py
# Purpose: one place for all paths and settings used across the project.

import os

# Project root folder (the folder that contains "src", "dataset", etc.)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
PROCESSED_DIR = os.path.join(DATASET_DIR, "processed")

IMAGE_FOLDERS = [
    os.path.join(DATASET_DIR, "HAM10000_images_part_1"),
    os.path.join(DATASET_DIR, "HAM10000_images_part_2"),
]

# The 7 classes, in a fixed (alphabetical) order.
# We will always use this same order for labels and confusion matrices.
CLASS_CODES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_NAMES = {
    "akiec": "Actinic Keratosis (AKIEC)",
    "bcc": "Basal Cell Carcinoma (BCC)",
    "bkl": "Benign Keratosis (BKL)",
    "df": "Dermatofibroma (DF)",
    "mel": "Melanoma (MEL)",
    "nv": "Melanocytic Nevus (NV)",
    "vasc": "Vascular Lesion (VASC)",
}

IMG_SIZE = 224
RANDOM_SEED = 42

SPLIT_CSV = os.path.join(DATASET_DIR, "splits.csv")
CLASS_WEIGHTS_PATH = os.path.join(MODEL_DIR, "class_weights.json")
BATCH_SIZE = 32
CLASS_TO_INDEX = {code: i for i, code in enumerate(CLASS_CODES)}