"""
Fake Review Detector — Flask REST API
POST /predict  { "review": "<text>" }  ->  { "prediction": "fake"|"genuine", "confidence": float }
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import re

app = Flask(__name__)
CORS(app)  # allow the React frontend (different port) to call this API

vectorizer = joblib.load("vectorizer.joblib")
model = joblib.load("model.joblib")


def clean_text(text: str) -> str:
    """Light normalization matching training-time preprocessing."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    review = data.get("review", "").strip()

    if not review:
        return jsonify({"error": "Field 'review' is required and cannot be empty."}), 400

    if len(review.split()) < 3:
        return jsonify({"error": "Review is too short for a reliable prediction (min ~3 words)."}), 400

    cleaned = clean_text(review)
    X = vectorizer.transform([cleaned])

    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    confidence = float(max(proba))

    label = "fake" if pred == 1 else "genuine"

    return jsonify({
        "prediction": label,
        "confidence": round(confidence, 4),
        "probabilities": {
            "genuine": round(float(proba[0]), 4),
            "fake": round(float(proba[1]), 4),
        }
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
