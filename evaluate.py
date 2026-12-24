# src/evaluate.py
# Purpose: evaluate a saved model (accuracy, precision, recall, F1, confusion matrix).
# Usage:  python -m src.evaluate --model models/baseline_cnn.keras --split val --name baseline_cnn

import os
import json
import argparse

import numpy as np
import pandas as pd
import keras
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             balanced_accuracy_score, precision_recall_fscore_support)

from src.config import SPLIT_CSV, OUTPUT_DIR, CLASS_CODES
from src.dataset import make_dataset
from src.plots import plot_confusion_matrix


def evaluate_model(model, df, name, split):
    labels_upper = [c.upper() for c in CLASS_CODES]

    ds = make_dataset(df, training=False)           # no shuffle, no augmentation
    probs = model.predict(ds, verbose=1)
    y_true = df["label"].values
    y_pred = probs.argmax(axis=1)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    nv_share = (y_true == CLASS_CODES.index("nv")).mean()

    print(f"\n===== {name} on the {split} set ({len(df)} images) =====")
    print(f"Accuracy               : {acc:.3f}   (always predicting NV would give {nv_share:.3f})")
    print(f"Balanced accuracy      : {bal_acc:.3f}   (average recall over the 7 classes)")
    print(f"Macro precision        : {p:.3f}")
    print(f"Macro recall           : {r:.3f}")
    print(f"Macro F1-score         : {f1:.3f}")
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, target_names=labels_upper, digits=3, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_CODES))))
    print("Confusion matrix (rows = true class, columns = predicted class):")
    print(pd.DataFrame(cm, index=labels_upper, columns=labels_upper))

    # Save results
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plot_confusion_matrix(cm, labels_upper, f"{name} ({split})",
                          os.path.join(OUTPUT_DIR, f"{name}_{split}_confusion_matrix.png"))
    results = {
        "accuracy": acc, "balanced_accuracy": bal_acc,
        "macro_precision": p, "macro_recall": r, "macro_f1": f1,
        "per_class": classification_report(y_true, y_pred, target_names=labels_upper,
                                           output_dict=True, zero_division=0),
    }
    with open(os.path.join(OUTPUT_DIR, f"{name}_{split}_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: outputs/{name}_{split}_confusion_matrix.png")
    print(f"Saved: outputs/{name}_{split}_metrics.json")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    data = pd.read_csv(SPLIT_CSV)
    subset = data[data["split"] == args.split]
    evaluate_model(keras.models.load_model(args.model), subset, args.name, args.split)