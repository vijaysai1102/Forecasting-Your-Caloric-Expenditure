"""Load trained model and predict caloric expenditure."""

import joblib
import pandas as pd
from pathlib import Path

from config import MODEL_PATH, FEATURE_NAMES_PATH, EXPECTED_FEATURES
from data_loader import preprocess


def load_artifacts():
    """Load model and feature names + label encoder."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train.py first."
        )
    model = joblib.load(MODEL_PATH)
    meta = joblib.load(FEATURE_NAMES_PATH)
    return model, meta["feature_names"], meta["label_encoder"]


def predict_calories(
    Gender,
    Age,
    Height,
    Weight,
    Duration,
    Heart_Rate,
    Body_Temp,
    model=None,
    label_encoder=None,
):
    """
    Predict calories burnt for a single sample.
    Gender: 'Male' or 'Female'
    Age: years, Height: cm, Weight: kg
    Duration: minutes, Heart_Rate: bpm, Body_Temp: Celsius
    """
    if model is None or label_encoder is None:
        model, _, label_encoder = load_artifacts()

    df = pd.DataFrame([{
        "Gender": Gender,
        "Age": Age,
        "Height": Height,
        "Weight": Weight,
        "Duration": Duration,
        "Heart_Rate": Heart_Rate,
        "Body_Temp": Body_Temp,
    }])
    X, _, _ = preprocess(df, fit_encoder=label_encoder)
    return float(model.predict(X)[0])


def predict_from_csv(csv_path: Path, output_path: Path = None):
    """Load CSV (with feature columns, optional Calories column), predict, return DataFrame with predictions."""
    model, feature_names, label_encoder = load_artifacts()
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    missing = set(EXPECTED_FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}. Need: {EXPECTED_FEATURES}")
    X, _, _ = preprocess(df, fit_encoder=label_encoder)
    pred = model.predict(X)
    df["Calories_Predicted"] = pred
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"Predictions saved to {output_path}")
    return df


if __name__ == "__main__":
    # Example single prediction
    model, _, le = load_artifacts()
    cal = predict_calories(
        Gender="Male", Age=25, Height=175, Weight=70,
        Duration=30, Heart_Rate=120, Body_Temp=38.5,
        model=model, label_encoder=le,
    )
    print(f"Predicted calories burnt: {cal:.2f}")
