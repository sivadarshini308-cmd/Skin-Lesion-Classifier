import base64
import os
import time
import uuid
from datetime import datetime

import cv2
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, send_from_directory
from keras import models
from keras.applications.resnet50 import preprocess_input
from werkzeug.utils import secure_filename

from src.config import CLASS_NAMES, MODEL_DIR, REPORT_DIR
from src.gradcam import make_gradcam

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024   # 50 MB per upload

# Load the model once, when the app starts
print("Loading model...", flush=True)
pipeline = joblib.load(os.path.join(MODEL_DIR, "preprocessing_pipeline.joblib"))
model = models.load_model(os.path.join(MODEL_DIR, pipeline["model_file"]))
os.makedirs(REPORT_DIR, exist_ok=True)

# Run one dummy prediction and heatmap now, so the first real one is faster
blank = np.zeros((224, 224, 3), dtype="uint8")
make_gradcam(model, blank)
model(preprocess_input(blank.astype("float32")[None]), training=False)
print("Model ready.", flush=True)


def show_time(step, start):
    """Print how long a step took."""
    print(f"{step}: {time.time() - start:.1f} s", flush=True)


def to_data_uri(rgb):
    """Turn an image into text that the web page can display."""
    png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1]
    return "data:image/png;base64," + base64.b64encode(png).decode()


def predict(file, with_heatmap):
    data = np.frombuffer(file.read(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if bgr is None:
        return None                                   # not a readable image
    print(f"Received {file.filename}, size {bgr.shape}", flush=True)

    # Same preprocessing as training
    start = time.time()
    rgb = cv2.cvtColor(pipeline["preprocess"](bgr), cv2.COLOR_BGR2RGB)
    show_time("Preprocessing", start)

    start = time.time()
    x = preprocess_input(rgb.astype("float32")[None])
    probs = model(x, training=False).numpy()[0]
    best = int(probs.argmax())
    show_time("Prediction", start)

    row = {"file": secure_filename(file.filename),
           "prediction": CLASS_NAMES[pipeline["classes"][best]],
           "score_percent": round(float(probs[best]) * 100, 1)}
    for code, p in zip(pipeline["classes"], probs):
        row[code + "_percent"] = round(float(p) * 100, 1)

    images = None
    if with_heatmap:
        start = time.time()
        images = (to_data_uri(rgb), to_data_uri(make_gradcam(model, rgb)[0]))
        show_time("Heatmap", start)
    return row, images


@app.route("/", methods=["GET", "POST"])
def home():
    rows, images, report, skipped = [], None, None, []
    if request.method == "POST":
        files = [f for f in request.files.getlist("images") if f.filename]
        for file in files:
            result = predict(file, with_heatmap=len(files) == 1)
            if result is None:
                skipped.append(file.filename)
                continue
            rows.append(result[0])
            images = result[1]
        if rows:
            # Create the downloadable screening report
            report = f"report_{uuid.uuid4().hex[:8]}.csv"
            table = pd.DataFrame(rows)
            table["created"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            table["note"] = "Educational project only. Not a medical diagnosis."
            table.to_csv(os.path.join(REPORT_DIR, report), index=False)
    return render_template("index.html", rows=rows, images=images,
                           report=report, skipped=skipped)


@app.route("/download/<name>")
def download(name):
    return send_from_directory(REPORT_DIR, name, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=False)