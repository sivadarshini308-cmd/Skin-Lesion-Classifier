# src/check_finetune_layers.py
# Purpose: show exactly which layers fine-tuning will unfreeze (no training happens here).

from collections import Counter
import numpy as np
import keras
from keras import layers

from src.config import MODEL_DIR

model = keras.models.load_model(f"{MODEL_DIR}/resnet50_head.keras")

# Same logic as the fine-tune stage in train_resnet.py
end = model.layers.index(model.get_layer("conv5_block3_out")) + 1
for i, layer in enumerate(model.layers[:end]):
    layer.trainable = (i >= end - 40 and not isinstance(layer, layers.BatchNormalization))

print("Total layers in model     :", len(model.layers))
print("Index of conv5_block3_out :", end - 1)

window = model.layers[end - 40:end]
print("\nThe last 40 ResNet50 layers (the fine-tuning window):")
print("  first layer in window :", window[0].name)
print("  last layer in window  :", window[-1].name)
print("  layer types in window :", dict(Counter(type(l).__name__ for l in window)))

trainable_resnet = [l for l in model.layers[:end] if l.trainable]
print("\nResNet50 layers set to trainable:", len(trainable_resnet))
print("(BatchNorm layers stay frozen on purpose)")

trainable_params = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
print(f"\nTrainable parameters : {trainable_params:,}")
print(f"Total parameters     : {model.count_params():,}")