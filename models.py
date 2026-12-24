# src/models.py
# Purpose: model definitions. (The ResNet50 model will be added here in a later phase.)

from keras import layers, Model, Input
from src.config import IMG_SIZE, CLASS_CODES

NUM_CLASSES = len(CLASS_CODES)


def conv_block(x, filters, dropout):
    """One convolutional block: Conv -> BatchNorm -> ReLU -> MaxPool -> Dropout."""
    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(dropout)(x)
    return x


def build_baseline_cnn():
    """Baseline CNN with four convolutional blocks."""
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # Bring preprocess_input values (about -124..+152) down to about -1..+1
    x = layers.Rescaling(1.0 / 128)(inputs)

    x = conv_block(x, 32, 0.10)    # Block 1
    x = conv_block(x, 64, 0.15)    # Block 2
    x = conv_block(x, 128, 0.20)   # Block 3
    x = conv_block(x, 256, 0.25)   # Block 4

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return Model(inputs, outputs, name="baseline_cnn")