# src/dataset.py
# Purpose: build the tf.data pipelines (loading, augmentation, ResNet50 preprocessing).

import os
import tensorflow as tf
from keras import layers, Sequential
from keras.applications.resnet50 import preprocess_input

from src.config import IMG_SIZE, BATCH_SIZE, RANDOM_SEED, PROCESSED_DIR

AUTOTUNE = tf.data.AUTOTUNE


def load_image(path, label):
    """Read one saved PNG as an RGB float image with values 0-255."""
    data = tf.io.read_file(path)
    img = tf.image.decode_png(data, channels=3)     # RGB order
    img = tf.cast(img, tf.float32)
    img.set_shape([IMG_SIZE, IMG_SIZE, 3])
    return img, label


def build_augmentation():
    """Random changes applied to TRAINING images only.
    Lesions have no 'correct' direction, so flips and rotations are safe."""
    return Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),            # up to about +/- 54 degrees
        layers.RandomZoom(0.15),                # zoom in/out up to 15%
        layers.RandomTranslation(0.1, 0.1),     # shift up to 10%
        layers.RandomBrightness(0.15),          # small brightness change
        layers.RandomContrast(0.15),            # small contrast change
    ], name="augmentation")


def make_dataset(df, training, batch_size=BATCH_SIZE, preprocess=True):
    """Turn a table of (proc_path, label) into batches for the model.
    training=True  -> shuffle + augmentation
    training=False -> no shuffle, no augmentation (validation / test)
    preprocess=True -> apply ResNet50 preprocess_input"""
    paths = df["proc_path"].astype(str).tolist()
    labels = df["label"].values.astype("int32")

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=RANDOM_SEED, reshuffle_each_iteration=True)

    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size)

    if training:
        augment = build_augmentation()
        ds = ds.map(
            lambda x, y: (tf.clip_by_value(augment(x, training=True), 0.0, 255.0), y),
            num_parallel_calls=AUTOTUNE,
        )

    if preprocess:
        ds = ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=AUTOTUNE)

    return ds.prefetch(AUTOTUNE)