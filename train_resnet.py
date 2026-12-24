import json
import sys
import time

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from keras import Model, callbacks, layers, models, optimizers
from keras.applications import ResNet50

from src.config import *
from src.dataset import make_dataset

stage = sys.argv[1]   # "time", "head" or "finetune"

df = pd.read_csv(SPLIT_CSV)
train_ds = make_dataset(df[df["split"] == "train"], training=True)
val_ds = make_dataset(df[df["split"] == "val"], training=False)
with open(CLASS_WEIGHTS_PATH) as f:
    class_weights = {int(k): v for k, v in json.load(f).items()}

if stage in ("time", "head"):
    base = ResNet50(weights="imagenet", include_top=False,
                    input_shape=(IMG_SIZE, IMG_SIZE, 3))
    for layer in base.layers:
        layer.trainable = False              # freeze ResNet50

    x = layers.GlobalAveragePooling2D()(base.output)  # summarize features
    x = layers.Dropout(0.4)(x)                        # reduce overfitting
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(7, activation="softmax")(x)    # 7 classes
    model = Model(base.input, out)
    rate, epochs, name = 1e-3, 10, "resnet50_head"
else:
    model = models.load_model(f"{MODEL_DIR}/resnet50_head.keras")
    end = model.layers.index(model.get_layer("conv5_block3_out")) + 1
    for i, layer in enumerate(model.layers[:end]):
        # last 40 ResNet layers, but BatchNorm stays frozen
        layer.trainable = (i >= end - 40 and
                           not isinstance(layer, layers.BatchNormalization))
    rate, epochs, name = 1e-5, 10, "resnet50_finetuned"

model.compile(optimizer=optimizers.Adam(rate),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])

if stage == "time":
    model.fit(train_ds.take(5), verbose=0)          # warm-up
    start = time.time()
    model.fit(train_ds.skip(5).take(10))
    per_batch = (time.time() - start) / 10
    print(f"Rough training time per epoch: {per_batch * len(train_ds) / 60:.0f} minutes")
    sys.exit()

history = model.fit(
    train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weights,
    callbacks=[
        callbacks.ModelCheckpoint(f"{MODEL_DIR}/{name}.keras", save_best_only=True),
        callbacks.EarlyStopping(patience=4),
        callbacks.ReduceLROnPlateau(patience=2, factor=0.3),
        callbacks.CSVLogger(f"{OUTPUT_DIR}/{name}_history.csv"),
    ])

# Accuracy and loss curves
plt.figure(figsize=(10, 4))
for i, metric in enumerate(["accuracy", "loss"], 1):
    plt.subplot(1, 2, i)
    plt.plot(history.history[metric], label="train")
    plt.plot(history.history["val_" + metric], label="validation")
    plt.title(metric)
    plt.xlabel("epoch")
    plt.legend()
plt.savefig(f"{OUTPUT_DIR}/{name}_curves.png", bbox_inches="tight")