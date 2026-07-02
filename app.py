from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

MODEL_PATH = "RandomForestRegressor.pkl"
MODEL = None

FEATURE_ORDER = [
    "name",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
    "age",
    "km_per_year",
    "power_per_torque",
    "power_efficiency",
    "torque_per_seat",
]


def load_model():
    global MODEL
    with open(MODEL_PATH, "rb") as f:
        MODEL = pickle.load(f)


def map_fuel(value):
    value = str(value).strip().lower()
    if value in {"diesel"}:
        return 1
    if value in {"petrol"}:
        return 2
    if value in {"cng"}:
        return 3
    return 4


def map_seller(value):
    value = str(value).strip().lower()
    if value in {"individual"}:
        return 1
    if value in {"dealer"}:
        return 2
    return 3


def map_transmission(value):
    value = str(value).strip().lower()
    return 1 if value == "manual" else 2


def map_owner(value):
    value = str(value).strip().lower()
    if value in {"first owner"}:
        return 1
    if value in {"second owner"}:
        return 2
    if value in {"third owner"}:
        return 3
    return 4


def clean_numeric(series):
    return pd.to_numeric(series.astype(str).str.split().str[0], errors="coerce")


def preprocess_input(form_data):
    row = pd.DataFrame([form_data])

    row["name"] = row["name"].astype(str).str.split().str[:2].str.join(" ")
    row["fuel"] = row["fuel"].apply(map_fuel)
    row["seller_type"] = row["seller_type"].apply(map_seller)
    row["transmission"] = row["transmission"].apply(map_transmission)
    row["owner"] = row["owner"].apply(map_owner)

    row["year"] = pd.to_numeric(row["year"], errors="coerce")
    row["km_driven"] = pd.to_numeric(row["km_driven"], errors="coerce")
    row["seats"] = pd.to_numeric(row["seats"], errors="coerce")

    row["engine"] = clean_numeric(row["engine"])
    row["mileage"] = clean_numeric(row["mileage"])
    row["max_power"] = clean_numeric(row["max_power"])

    torque_raw = row["torque"].astype(str).str.extract(r"(\d+\.?\d*)")
    row["torque"] = pd.to_numeric(torque_raw[0], errors="coerce")

    current_year = 2026
    row["age"] = current_year - row["year"]
    row["km_per_year"] = row["km_driven"] / row["age"].replace(0, 1)
    row["power_per_torque"] = row["max_power"] / row["torque"].replace(0, 1)
    row["power_efficiency"] = row["mileage"] / row["max_power"].replace(0, 1)
    row["torque_per_seat"] = row["torque"].replace(0, 1) / row["seats"].replace(0, 1)

    row = row[FEATURE_ORDER]
    return row


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        form_data = {
            "name": request.form.get("name", ""),
            "year": request.form.get("year", 0),
            "km_driven": request.form.get("km_driven", 0),
            "fuel": request.form.get("fuel", "Petrol"),
            "seller_type": request.form.get("seller_type", "Individual"),
            "transmission": request.form.get("transmission", "Manual"),
            "owner": request.form.get("owner", "First Owner"),
            "mileage": request.form.get("mileage", "0"),
            "engine": request.form.get("engine", "0"),
            "max_power": request.form.get("max_power", "0"),
            "torque": request.form.get("torque", "0"),
            "seats": request.form.get("seats", 5),
        }

        try:
            features = preprocess_input(form_data)
            pred = float(MODEL.predict(features)[0])
            prediction = int(round(pred))
        except Exception as exc:
            error = f"Prediction failed: {exc}"

    return render_template("index.html", prediction=prediction, error=error)


if __name__ == "__main__":
    load_model()
    app.run(debug=True, host="0.0.0.0", port=5000)
