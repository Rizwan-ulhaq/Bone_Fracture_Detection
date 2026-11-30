"""Single-image prediction used by the Flask app and the CLI."""
from pathlib import Path

import numpy as np

from .config import DEFAULT
from .preprocessing import load_xray

_model = None


def get_model(model_path=DEFAULT.model_path):
    global _model
    if _model is None:
        if not Path(model_path).exists():
            return None
        from tensorflow import keras
        _model = keras.models.load_model(model_path)
    return _model


def predict_image(path, model_path=DEFAULT.model_path) -> dict:
    model = get_model(model_path)
    image = load_xray(path)
    if model is None:
        return {"label": "model_not_trained", "confidence": None,
                "note": "Train the model first: python -m bonefracture.train"}
    prob = float(model.predict(image[np.newaxis, ...]).ravel()[0])
    label = "fractured" if prob >= 0.5 else "normal"
    confidence = prob if label == "fractured" else 1.0 - prob
    return {"label": label, "confidence": round(confidence, 4), "fracture_probability": round(prob, 4)}
