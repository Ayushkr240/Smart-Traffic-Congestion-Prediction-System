from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

from flask import render_template

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["features"]
    data = np.array(data).reshape(1, -1)

    result = model.predict(data)[0]

    levels = {0: "Low", 1: "Medium", 2: "High"}

    return jsonify({"Predicted Traffic Level": levels[result]})

if __name__ == "__main__":
    app.run(debug=True)
