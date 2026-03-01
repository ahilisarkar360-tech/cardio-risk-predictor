
from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("heart_model.pkl", "rb"))

@app.route("/")
def home():
    return "Heart Disease API Running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json["features"]
        data_array = np.array(data).reshape(1, -1)

        prediction = model.predict(data_array)

        if prediction[0] == 1:
            result = "High Risk of Heart Disease"
        else:
            result = "Low Risk of Heart Disease"

        return jsonify({"prediction": result})

    except Exception as e:
        return jsonify({"error": str(e)})

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
