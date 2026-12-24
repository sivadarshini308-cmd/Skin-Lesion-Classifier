import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import Model, models
from keras.applications.resnet50 import preprocess_input

from src.config import SPLIT_CSV, MODEL_DIR, OUTPUT_DIR, CLASS_CODES
from src.dataset import load_image, make_dataset


def make_gradcam(model, image):
    """image: RGB, 224x224, values 0-255. Returns overlay, class, confidence."""
    grad_model = Model(model.inputs,
                       [model.get_layer("conv5_block3_out").output, model.output])
    x = preprocess_input(np.array(image, dtype="float32")[None])  # works on a copy
    x = tf.convert_to_tensor(x)

    with tf.GradientTape() as tape:
        tape.watch(x)
        features, probs = grad_model(x, training=False)
        index = int(tf.argmax(probs[0]))
        score = probs[:, index]

    # How important each feature map is for the predicted class
    grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    heat = tf.reduce_sum(features[0] * weights[0], axis=-1)
    heat = tf.maximum(heat, 0)                      # keep positive influence
    heat = heat / (tf.reduce_max(heat) + 1e-8)      # scale to 0-1

    # Enlarge the heatmap, color it and blend it with the image
    heat = cv2.resize(heat.numpy(), (224, 224))
    color = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    original = np.array(image).astype("uint8")
    overlay = cv2.addWeighted(original, 0.6, color, 0.4, 0)
    return overlay, index, float(probs[0, index])


if __name__ == "__main__":
    model = models.load_model(f"{MODEL_DIR}/resnet50_finetuned.keras")
    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"].reset_index(drop=True)
    preds = model.predict(make_dataset(test, training=False)).argmax(axis=1)

    # One correct example per class, plus one missed melanoma
    cases = []
    for i in range(len(CLASS_CODES)):
        hits = np.where((test["label"] == i) & (preds == i))[0]
        if len(hits):
            cases.append(hits[0])
    mel = CLASS_CODES.index("mel")
    cases.append(np.where((test["label"] == mel) & (preds != mel))[0][0])

    plt.figure(figsize=(14, 14))
    for n, row in enumerate(cases):
        image, _ = load_image(test.loc[row, "proc_path"], 0)
        overlay, index, confidence = make_gradcam(model, image)

        plt.subplot(4, 4, 2 * n + 1)
        plt.imshow(np.array(image).astype("uint8"))
        plt.title(f"True: {test.loc[row, 'dx']}")
        plt.axis("off")

        plt.subplot(4, 4, 2 * n + 2)
        plt.imshow(overlay)
        plt.title(f"Predicted: {CLASS_CODES[index]} ({confidence:.0%})")
        plt.axis("off")

    plt.savefig(f"{OUTPUT_DIR}/gradcam_examples.png", bbox_inches="tight")
    print("Saved outputs/gradcam_examples.png")