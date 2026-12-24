# src/verify_processed.py
# Purpose: confirm every processed image exists and has shape (224, 224, 3).

import cv2
from src.data_utils import load_metadata
from src.config import PROCESSED_DIR
import os

df = load_metadata()
missing = 0
bad_shape = 0

for image_id in df["image_id"]:
    path = os.path.join(PROCESSED_DIR, image_id + ".png")
    if not os.path.exists(path):
        missing += 1
        continue
    img = cv2.imread(path)
    if img is None or img.shape != (224, 224, 3):
        bad_shape += 1

print("Images expected:", len(df))
print("Missing files  :", missing)
print("Wrong shape    :", bad_shape)
print("PASS" if missing == 0 and bad_shape == 0 else "PROBLEM - send me this output")