"""Configuration for the Calories Burnt Prediction model."""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Data
DEFAULT_DATA_PATH = DATA_DIR / "calories_data.csv"
SAMPLE_DATA_PATH = DATA_DIR / "calories_sample.csv"

# Model
MODEL_PATH = MODEL_DIR / "xgboost_calories_model.joblib"
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.joblib"

# Training
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SPLIT = 0.1  # of training data

# XGBoost defaults (can be overridden)
XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# Expected CSV columns (order flexible; these are used for validation)
EXPECTED_FEATURES = [
    "Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"
]
TARGET_COLUMN = "Calories"
