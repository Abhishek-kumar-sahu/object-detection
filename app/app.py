import os
import json
import numpy as np
import cv2
from flask import Flask, render_template, request, url_for
import tensorflow as tf

UPLOAD_FOLDER = "static/uploads"
MODEL_PATH = "model/best_model.keras"
CLASSES_PATH = "model/classes.json"
THRESHOLD = 60.0  # confidence threshold %

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model and class mapping
model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASSES_PATH, "r") as f:
    class_indices = json.load(f)
classes = {v: k for k, v in class_indices.items()}  # reverse mapping

IMG_SIZE = 224

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


def prepare_image(filepath):
    img = cv2.imread(filepath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img


@app.route("/", methods=["GET", "POST"])
def index():
    prediction, confidence, img_url = None, None, None

    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            return render_template("index.html", prediction="⚠️ No file selected")

        # Save uploaded file
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)
        img_url = url_for("static", filename=f"uploads/{file.filename}")

        print("✅ Saved file at:", filepath)
        print("✅ Serving at URL:", img_url)

        # Predict
        img_array = prepare_image(filepath)
        preds = model.predict(img_array)[0]
        class_idx = int(np.argmax(preds))
        confidence = round(float(np.max(preds)) * 100, 2)

        if confidence < THRESHOLD:
            prediction = "❌ Image cannot be recognized"
            confidence = None
        else:
            prediction = classes[class_idx]

    return render_template("index.html",
                           prediction=prediction,
                           confidence=confidence,
                           img_url=img_url)


if __name__ == "__main__":
    app.run(debug=True)
