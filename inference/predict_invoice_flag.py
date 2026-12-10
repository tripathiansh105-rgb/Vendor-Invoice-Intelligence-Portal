import joblib
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "invoice_flagging" / "models"
MODEL_PATH = MODEL_DIR / "invoice_flagging_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
FEATURES_PATH = MODEL_DIR / "feature_names.pkl"

# Load trained model artifacts
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
FEATURES = joblib.load(FEATURES_PATH)


def predict_invoice_flag(invoice_data):

    # Convert input data into DataFrame
    input_df = pd.DataFrame([invoice_data])
    if "Freight" not in input_df.columns and "freight" in input_df.columns:
        input_df["Freight"] = input_df.pop("freight")

    # Check missing features
    missing_features = set(FEATURES) - set(input_df.columns)

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    # Arrange features in training order
    input_df = input_df[FEATURES]

    input_scaled = scaler.transform(input_df)

    # Predict invoice flag
    prediction = model.predict(input_scaled)[0]

    # Predict probability
    probabilities = model.predict_proba(input_scaled)[0]

    risk_probability = probabilities[
        list(model.classes_).index(1)
    ] * 100

    # Generate output
    if prediction == 1:
        result = "Risky Invoice"
    else:
        result = "Normal Invoice"

    return {
        "invoice_flag": int(prediction),
        "prediction": result,
        "risk_probability": round(risk_probability, 2)
    }


# Test inference
if __name__ == "__main__":

    sample_invoice = {
        "invoice_quantity": 100,
        "invoice_dollars": 1500,
        "freight": 100,
        "days_po_to_invoice": 5,
        "days_to_pay": 30,
        "total_brands": 3,
        "total_item_quantity": 100,
        "total_item_dollars": 1500,
        "avg_receiving_delay": 4
    }

    result = predict_invoice_flag(sample_invoice)

    print("\n========== INVOICE RISK PREDICTION ==========")
    print("Invoice Flag:", result["invoice_flag"])
    print("Prediction:", result["prediction"])
    print("Risk Probability:", result["risk_probability"], "%")