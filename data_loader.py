"""Load and preprocess data for Calories Burnt Prediction."""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import EXPECTED_FEATURES, TARGET_COLUMN, RANDOM_STATE, TEST_SIZE


def load_data(path: Path):
    """Load CSV and validate required columns."""
    df = pd.read_csv(path)
    # Normalize column names (strip spaces, match case)
    df.columns = df.columns.str.strip()
    required = set(EXPECTED_FEATURES) | {TARGET_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}. Expected: {EXPECTED_FEATURES + [TARGET_COLUMN]}")
    return df


def preprocess(df: pd.DataFrame, fit_encoder: LabelEncoder = None):
    """
    Encode Gender and return X, y. If fit_encoder is None, fit a new one.
    Returns (X, y, label_encoder).
    """
    df = df.copy()
    # Encode Gender: Male=1, Female=0 (or whatever order)
    if fit_encoder is None:
        le = LabelEncoder()
        df["Gender_encoded"] = le.fit_transform(df["Gender"].astype(str))
    else:
        le = fit_encoder
        # Handle unseen labels at predict time
        df["Gender_encoded"] = df["Gender"].astype(str).map(
            lambda x: le.transform([x])[0] if x in le.classes_ else -1
        )
        # Fallback: use most frequent class if -1
        if (df["Gender_encoded"] == -1).any():
            df.loc[df["Gender_encoded"] == -1, "Gender_encoded"] = 0

    feature_cols = [c for c in EXPECTED_FEATURES if c != "Gender"] + ["Gender_encoded"]
    # Ensure order: Age, Height, Weight, Duration, Heart_Rate, Body_Temp, Gender_encoded
    ordered = ["Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp", "Gender_encoded"]
    X = df[[c for c in ordered if c in df.columns]]
    if TARGET_COLUMN in df.columns:
        y = df[TARGET_COLUMN]
        return X, y, le
    return X, None, le


def get_train_test_split(data_path: Path, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Load data, preprocess, and return X_train, X_test, y_train, y_test, label_encoder, feature_names."""
    df = load_data(data_path)
    X, y, le = preprocess(df)
    feature_names = list(X.columns)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, le, feature_names
