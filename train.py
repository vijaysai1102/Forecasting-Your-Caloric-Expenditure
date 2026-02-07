"""Training pipeline: load data, train XGBoost, save model and metrics."""

import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split

from config import (
    DEFAULT_DATA_PATH,
    MODEL_PATH,
    FEATURE_NAMES_PATH,
    RESULTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    VALIDATION_SPLIT,
)
from data_loader import get_train_test_split
from model import train_model, evaluate


def run_training(data_path: Path = None, save_metrics: bool = True):
    """Train model and save to MODEL_DIR. Returns trained model and metrics."""
    data_path = data_path or DEFAULT_DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(
            f"Data not found at {data_path}. "
            "Run: python generate_sample_data.py to create sample data, or place your CSV there."
        )

    X_train, X_test, y_train, y_test, label_encoder, feature_names = get_train_test_split(
        data_path, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Validation split from training set
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=VALIDATION_SPLIT, random_state=RANDOM_STATE
    )

    model = train_model(X_tr, y_tr, X_val=X_val, y_val=y_val)

    metrics_train = evaluate(model, X_train, y_train)
    metrics_test = evaluate(model, X_test, y_test)

    # Save model and artifacts
    joblib.dump(model, MODEL_PATH)
    joblib.dump({"feature_names": feature_names, "label_encoder": label_encoder}, FEATURE_NAMES_PATH)

    if save_metrics:
        metrics_path = RESULTS_DIR / "training_metrics.txt"
        with open(metrics_path, "w") as f:
            f.write("Calories Burnt Prediction - Training Results\n")
            f.write("=" * 50 + "\n")
            f.write(f"Train - MAE: {metrics_train['MAE']:.4f}, RMSE: {metrics_train['RMSE']:.4f}, R2: {metrics_train['R2']:.4f}\n")
            f.write(f"Test  - MAE: {metrics_test['MAE']:.4f}, RMSE: {metrics_test['RMSE']:.4f}, R2: {metrics_test['R2']:.4f}\n")
        print(f"Metrics saved to {metrics_path}")

    print("Training complete.")
    print(f"Train R2: {metrics_train['R2']:.4f}, Test R2: {metrics_test['R2']:.4f}")
    print(f"Model saved to {MODEL_PATH}")

    return model, {"train": metrics_train, "test": metrics_test}


if __name__ == "__main__":
    run_training()
