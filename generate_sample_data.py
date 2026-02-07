"""Generate sample dataset for Calories Burnt Prediction (for demo/training)."""

import pandas as pd
import numpy as np
from pathlib import Path

from config import DATA_DIR, SAMPLE_DATA_PATH, RANDOM_STATE, EXPECTED_FEATURES, TARGET_COLUMN


def generate_sample_data(n_samples: int = 1500, output_path: Path = None):
    """
    Create a realistic sample dataset. Calories are correlated with
    Duration, Weight, Heart_Rate, and Body_Temp for demo purposes.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    output_path = output_path or SAMPLE_DATA_PATH

    n = n_samples
    Gender = rng.choice(["Male", "Female"], size=n)
    Age = rng.integers(18, 60, size=n)
    Height = rng.uniform(155, 195, size=n).round(1)
    Weight = rng.uniform(50, 100, size=n).round(1)
    Duration = rng.uniform(15, 60, size=n).round(1)
    Heart_Rate = rng.integers(80, 160, size=n)
    Body_Temp = rng.uniform(36.5, 39.5, size=n).round(1)

    # Synthetic target: higher duration, weight, heart rate, body temp -> more calories
    base = 50
    calories = (
        base
        + 2.5 * Duration
        + 0.8 * Weight
        + 0.3 * Heart_Rate
        + 5 * (Body_Temp - 36.5)
        + (Age * 0.1)
        + (np.where(Gender == "Male", 10, 0))
        + rng.normal(0, 15, size=n)
    )
    calories = np.clip(calories, 50, 450).round(2)

    df = pd.DataFrame({
        "Gender": Gender,
        "Age": Age,
        "Height": Height,
        "Weight": Weight,
        "Duration": Duration,
        "Heart_Rate": Heart_Rate,
        "Body_Temp": Body_Temp,
        TARGET_COLUMN: calories,
    })

    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} samples at {output_path}")
    return df


if __name__ == "__main__":
    generate_sample_data()
