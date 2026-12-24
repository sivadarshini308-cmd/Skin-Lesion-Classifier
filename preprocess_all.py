# src/preprocess_all.py
# Purpose: apply the full preprocessing pipeline to all images, using several CPU cores.

import os
import time
from multiprocessing import Pool, cpu_count

import cv2

from src.config import PROCESSED_DIR
from src.data_utils import load_metadata
from src.preprocessing import preprocess_image


def process_one(paths):
    """Process a single image. Runs inside a worker process."""
    cv2.setNumThreads(1)  # each worker uses one thread, so workers don't fight each other
    source_path, out_path = paths
    if os.path.exists(out_path):
        return "skipped"
    img = cv2.imread(source_path)
    if img is None:
        return "unreadable"
    cv2.imwrite(out_path, preprocess_image(img))
    return "done"


if __name__ == "__main__":
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df = load_metadata()

    jobs = [
        (row["path"], os.path.join(PROCESSED_DIR, row["image_id"] + ".png"))
        for _, row in df.iterrows()
    ]

    workers = max(1, cpu_count() - 2)   # leave 2 cores free so your PC stays usable
    print(f"Processing {len(jobs)} images with {workers} workers...")

    start = time.time()
    results = {"done": 0, "skipped": 0, "unreadable": 0}

    with Pool(workers) as pool:
        for i, status in enumerate(pool.imap_unordered(process_one, jobs, chunksize=20), start=1):
            results[status] += 1
            if i % 1000 == 0:
                print(f"{i}/{len(jobs)} images checked  ({time.time() - start:.0f} seconds)")

    print("\nFinished.")
    print("Newly processed :", results["done"])
    print("Skipped         :", results["skipped"])
    print("Unreadable      :", results["unreadable"])
    print("Files in folder :", len(os.listdir(PROCESSED_DIR)))
    print(f"Total time: {(time.time() - start) / 60:.1f} minutes")