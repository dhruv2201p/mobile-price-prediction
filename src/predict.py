import pandas as pd
import pickle

# Load model
with open("data/best_xgboost_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load feature columns
with open("data/feature_columns.pkl", "rb") as file:
    feature_columns = pickle.load(file)


def predict_price(input_data):

    input_df = pd.DataFrame([input_data])

    # One-hot encode
    input_df = pd.get_dummies(input_df)

    # Match training columns
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict
    prediction = model.predict(input_df)

    return prediction[0]


# Example
mobile = {

    "brand": "Samsung",

    "model": "Galaxy A55",

    "storage": 256,

    "ram": 8,

    "Screen Size": 6.6,

    "battery_capacity": 5000,

    "front_camera": 32,

    "back_camera": 50,

    "Android_version": 14,

    "5G": 1,

    "NFC": 1,

    "IR_Blaster": 0,

    "Fingerprint": 1,

    "Fast_charging": 1,

    "refresh_rate": 120,

    "processor_brand": "Exynos",

    "processor_name": "1480",

    "processor_core": "Octa Core"
}

price = predict_price(mobile)

print(f"Predicted Price: ₹{price:,.2f}")