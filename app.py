from flask import Flask, request, render_template, jsonify
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        income = data["income"]
        house_age = data["house_age"]
        rooms = data["rooms"]
        bedrooms = data["bedrooms"]
        population = data["population"]

        features = np.array([[income, house_age, rooms, bedrooms, population]])

        prediction = model.predict(features)[0]

        return jsonify({
            "predicted_price": float(prediction)
        })

    except Exception as e:
        return jsonify({"error": str(e)})
import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
