"""
Flask app for ML prediction API.
"""
import math
import os

import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "model.pkl")
MODEL = None


def load_model():
    global MODEL
    if MODEL is not None:
        return MODEL
    if os.path.isfile(MODEL_PATH):
        MODEL = joblib.load(MODEL_PATH)
        return MODEL
    return None


def mock_predict(features: np.ndarray) -> float:
    """Deterministic mock when no model is loaded."""
    return float(np.clip(np.sum(features), 0, 1))


def _prediction_to_class(pred) -> int:
    """Normalize model output to integer class 0 or 1."""
    v = float(np.asarray(pred).reshape(-1)[0])
    return int(round(v))


def validate_request(data):
    """Validate request body. Returns (features_array, None) or (None, error_response)."""
    if data is None:
        return None, (
            {
                "ok": False,
                "error": "Envie um corpo JSON válido com variance, skewness, curtosis e entropy.",
            },
            400,
        )

    if not isinstance(data, dict):
        return None, (
            {"ok": False, "error": "O corpo da requisição deve ser um objeto JSON."},
            400,
        )

    required = ("variance", "skewness", "curtosis", "entropy")
    for key in required:
        if key not in data:
            return None, (
                {"ok": False, "error": f"Campo obrigatório ausente: {key}."},
                400,
            )

    try:
        features = [
            float(data["variance"]),
            float(data["skewness"]),
            float(data["curtosis"]),
            float(data["entropy"]),
        ]
    except (TypeError, ValueError):
        return None, (
            {
                "ok": False,
                "error": "Todos os valores devem ser números válidos (variance, skewness, curtosis, entropy).",
            },
            400,
        )

    for x in features:
        if math.isnan(x) or math.isinf(x):
            return None, (
                {
                    "ok": False,
                    "error": "Valores numéricos não podem ser infinitos nem NaN.",
                },
                400,
            )

    return np.array(features).reshape(1, 4), None


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": True})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    features, err = validate_request(data)
    if err is not None:
        return jsonify(err[0]), err[1]

    model = load_model()
    if model is None:
        pred = _prediction_to_class(mock_predict(features))
        pred = int(np.clip(pred, 0, 1))
        return jsonify({"prediction": pred, "ok": True, "model_loaded": False})

    raw = model.predict(features)[0]
    pred = _prediction_to_class(raw)
    pred = int(np.clip(pred, 0, 1))
    return jsonify({"prediction": pred, "ok": True, "model_loaded": True})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
