# src/train_cnn.py
# Purpose: train the baseline CNN.
# Usage:  python -m src.train_cnn --epochs 25

import os
import json
import time
import argparse

import pandas as pd
import keras
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger

from src.config import SPLIT_CSV, MODEL_DIR, OUTPUT_DIR, CLASS_WEIGHTS_PATH, RANDOM_SEED
from src.dataset import make_dataset
from src.models import build_baseline_cnn
from src.plots import plot_history

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=25)
args = parser.parse_args()

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
keras.utils.set_random_seed(RANDOM_SEED)   # makes results repeatable

# 1. Data
df = pd.read_csv(SPLIT_CSV)
train_ds = make_dataset(df[df["split"] == "train"], training=True)
val_ds = make_dataset(df[df["split"] == "val"], training=False)

with open(CLASS_WEIGHTS_PATH) as f:
    class_weights = {int(k): v for k, v in json.load(f).items()}
print("Class weights:", class_weights)

# 2. Model
model = build_baseline_cnn()
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# Save the model summary as text (useful for your report)
with open(os.path.join(OUTPUT_DIR, "baseline_cnn_summary.txt"), "w", encoding="utf-8") as f:
    model.summary(print_fn=lambda line: f.write(line + "\n"))

# 3. Callbacks
best_path = os.path.join(MODEL_DIR, "baseline_cnn_best.keras")
history_csv = os.path.join(OUTPUT_DIR, "baseline_cnn_history.csv")
callbacks = [
    ModelCheckpoint(best_path, monitor="val_loss", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
    CSVLogger(history_csv),
]

# 4. Train
start = time.time()
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=args.epochs,
    class_weight=class_weights,
    callbacks=callbacks,
)
print(f"\nTraining time: {(time.time() - start) / 60:.1f} minutes")

# 5. Save final model (best weights, because of restore_best_weights) and curves
model.save(os.path.join(MODEL_DIR, "baseline_cnn.keras"))
plot_history(history_csv, "Baseline CNN", os.path.join(OUTPUT_DIR, "baseline_cnn_curves.png"))
print("Saved: models/baseline_cnn.keras")
print("Saved: outputs/baseline_cnn_curves.png")