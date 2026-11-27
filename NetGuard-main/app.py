
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load trained model and configuration
saved_data = joblib.load("model.pkl")

model = saved_data["model"]
features = saved_data["features"]
THRESHOLD = saved_data["threshold"]

print("Model Loaded Successfully!")
print("Prediction Threshold:", THRESHOLD)


# Home Route
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Network Intrusion Detection API is running!",
        "status": "Online",
        "threshold": THRESHOLD
    })


# Predict Network Traffic
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not isinstance(data, dict) or not data:
            return jsonify({
                "error": "Please provide valid JSON input"
            }), 400

        # Convert input into DataFrame
        input_data = pd.DataFrame([data])

        # Check missing features
        missing = set(features) - set(input_data.columns)

        if missing:
            return jsonify({
                "error": "Missing features",
                "missing_features": sorted(missing)
            }), 400

        # Arrange features in correct order
        input_data = input_data[features]

        # Get attack probability
        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        # Apply selected threshold
        prediction = int(probability >= THRESHOLD)

        result = "Attack" if prediction == 1 else "Normal"

        return jsonify({
            "prediction": result,
            "label": prediction,
            "attack_probability": round(probability, 4),
            "threshold": THRESHOLD
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


# Run Flask Server
if __name__ == "__main__":
    app.run(debug=True, port=5000)
