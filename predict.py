
import numpy as np
import joblib
import json
import tensorflow as tf

model = tf.keras.models.load_model(
    "anomaly_model.keras"
)

scaler = joblib.load("scaler.pkl")

with open("config.json", "r") as file:
    config = json.load(file)

features = config["features"]
threshold = config["threshold"]

def predict_anomaly(data):

    if not isinstance(data, dict):
        raise ValueError("Giriş sözlük formatında olmalıdır.")

    missing = [
        feature for feature in features
        if feature not in data
    ]

    if missing:
        raise ValueError(f"Eksik sensör: {missing}")

    values = []

    for feature in features:
        value = data[feature]

        if isinstance(value, bool):
            raise ValueError("Sensör değerleri sayısal olmalıdır.")

        value = float(value)

        if not np.isfinite(value):
            raise ValueError("Geçersiz sensör değeri.")

        values.append(value)

    if all(value == 0 for value in values):
        raise ValueError("Bütün sensör değerleri sıfır.")

    if values[3] < 0:
        raise ValueError("Motor devri negatif olamaz.")

    input_data = np.array(values).reshape(1, -1)

    scaled_data = scaler.transform(input_data)

    reconstruction = model.predict(
        scaled_data,
        verbose=0
    )

    error = np.mean(
        np.square(scaled_data - reconstruction)
    )

    status = (
        "ANOMALİ"
        if error > threshold
        else "NORMAL"
    )

    return {
        "status": status,
        "error": float(error),
        "threshold": float(threshold)
    }


if __name__ == "__main__":

    sample = {
        "Temperature": 45,
        "Vibration": 0.5,
        "Pressure": 3.5,
        "Motor_RPM": 1400,
        "Current": 10,
        "Working_Hours": 8
    }

    print(predict_anomaly(sample))
