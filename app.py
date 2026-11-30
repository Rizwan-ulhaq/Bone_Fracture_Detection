"""Flask interface for single X-ray fracture prediction."""
import io

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image

from bonefracture.predict import get_model
from bonefracture.preprocessing import preprocess_array

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "xray" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    data = request.files["xray"].read()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "The uploaded file is not a readable image"}), 400
    model = get_model()
    if model is None:
        return jsonify({"label": "model_not_trained",
                        "note": "Train the model first, then restart the app."})
    batch = preprocess_array(image)
    prob = float(model.predict(batch).ravel()[0])
    label = "fractured" if prob >= 0.5 else "normal"
    confidence = prob if label == "fractured" else 1.0 - prob
    return jsonify({"label": label, "confidence": round(confidence, 4),
                    "fracture_probability": round(prob, 4)})


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": get_model() is not None})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
