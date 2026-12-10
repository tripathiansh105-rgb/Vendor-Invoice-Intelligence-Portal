import joblib
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "freight_cost_prediction" / "models" / "predict_freight_model.pkl"

model = joblib.load(MODEL_PATH)


def predict_freight_cost(input_data):
    input_df = pd.DataFrame(input_data)
    predictions = model.predict(input_df[["Dollars"]])

    return pd.DataFrame({"Predicted_Freight": predictions})
