# Burn Potential: Forecasting Your Caloric Expenditure

A **Calories Burnt Prediction** model using **XGBoost Regression** to estimate individual caloric expenditure from exercise and user attributes.

## Features

- **XGBoost Regression** for accurate caloric expenditure estimation
- **Inputs**: Gender, Age, Height, Weight, Duration (min), Heart Rate (bpm), Body Temp (°C)
- **Output**: Predicted calories burned
- Train on your own CSV or use generated sample data
- Save/load model and run single or batch predictions

## Project structure

```
Forecasting Your Caloric Expenditure/
├── config.py              # Paths and model config
├── data_loader.py         # Load and preprocess data
├── model.py               # XGBoost build and train
├── train.py               # Training pipeline
├── predict.py             # Prediction (single + CSV)
├── generate_sample_data.py # Sample dataset generator
├── main.py                # CLI entry point
├── requirements.txt
├── data/                  # Put your CSV here (or use generated)
├── models/                # Saved model and artifacts
└── results/               # Training metrics
```

## Setup

1. **Create a virtual environment (recommended)**

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

## Running the project

### Option A: Use sample data (quick start)

1. **Generate sample data** (creates `data/calories_sample.csv`):

   ```bash
   python main.py generate
   ```

2. **Train the model**:

   ```bash
   python main.py train --data data/calories_sample.csv
   ```

3. **Run a prediction**:

   ```bash
   python main.py predict
   ```

   This prints predicted calories for a single example (Male, 25, 175 cm, 70 kg, 30 min, 120 bpm, 38.5 °C).

### Option B: Use your own data

Your CSV must have these columns (order can vary):

- `Gender` (e.g. Male / Female)
- `Age` (years)
- `Height` (cm)
- `Weight` (kg)
- `Duration` (minutes of exercise)
- `Heart_Rate` (bpm)
- `Body_Temp` (Celsius)
- `Calories` (target to predict)

1. Place the file in `data/` (e.g. `data/calories_data.csv`).
2. Train:

   ```bash
   python main.py train --data data/your_file.csv
   ```

3. Predict from CSV (optional):

   ```bash
   python main.py predict --csv data/new_samples.csv --out results/predictions.csv
   ```

### Commands summary

| Command | Description |
|--------|-------------|
| `python main.py generate` | Generate sample dataset |
| `python main.py train [--data path]` | Train XGBoost model |
| `python main.py predict` | Single example prediction |
| `python main.py predict --csv path [--out path]` | Batch predict from CSV |

## Programmatic use

```python
from predict import predict_calories, load_artifacts

# After training once
model, _, le = load_artifacts()
cal = predict_calories("Female", 30, 165, 60, 45, 130, 38.0, model=model, label_encoder=le)
print(f"Predicted calories: {cal:.2f}")
```

## Requirements

- Python 3.8+
- See `requirements.txt` for packages (numpy, pandas, scikit-learn, xgboost, etc.)

## License

Use and modify as needed for your project.
