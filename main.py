"""
Burn Potential: Forecasting Your Caloric Expenditure
Main entry point — train model or run prediction.
"""

import argparse
from pathlib import Path

from config import DEFAULT_DATA_PATH, SAMPLE_DATA_PATH


def main():
    parser = argparse.ArgumentParser(
        description="Calories Burnt Prediction - Train or predict with XGBoost."
    )
    sub = parser.add_subparsers(dest="command", help="Command")

    # Train
    p_train = sub.add_parser("train", help="Train the XGBoost model")
    p_train.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to CSV (default: data/calories_sample.csv if it exists, else data/calories_data.csv)",
    )
    p_train.add_argument("--no-metrics", action="store_true", help="Do not save metrics file")

    # Predict
    p_predict = sub.add_parser("predict", help="Predict calories for one or more samples")
    p_predict.add_argument("--csv", type=Path, help="CSV with feature columns; predictions added and optionally saved")
    p_predict.add_argument("--out", type=Path, help="Output CSV path when using --csv")
    p_predict.add_argument("--gender", type=str, help="Gender (Male or Female, case-insensitive)")
    p_predict.add_argument("--age", type=float, help="Age (years)")
    p_predict.add_argument("--height", type=float, help="Height (cm)")
    p_predict.add_argument("--weight", type=float, help="Weight (kg)")
    p_predict.add_argument("--duration", type=float, help="Exercise duration (minutes)")
    p_predict.add_argument("--heart-rate", type=float, help="Heart rate (bpm)")
    p_predict.add_argument("--body-temp", type=float, help="Body temperature (°C)")

    # Generate sample data
    p_gen = sub.add_parser("generate", help="Generate sample dataset for training")
    p_gen.add_argument("-n", "--samples", type=int, default=1500, help="Number of samples")
    p_gen.add_argument("--out", type=Path, default=SAMPLE_DATA_PATH, help="Output CSV path")

    args = parser.parse_args()

    if args.command == "train":
        from train import run_training
        data_path = args.data or (SAMPLE_DATA_PATH if SAMPLE_DATA_PATH.exists() else DEFAULT_DATA_PATH)
        run_training(data_path=data_path, save_metrics=not args.no_metrics)

    elif args.command == "predict":
        from predict import load_artifacts, predict_calories, predict_from_csv
        try:
            if args.csv:
                predict_from_csv(args.csv, output_path=args.out)
            else:
                defaults = {"gender": "Male", "age": 25, "height": 175, "weight": 70,
                            "duration": 30, "heart_rate": 120, "body_temp": 38.5}
                gender = args.gender if args.gender is not None else defaults["gender"]
                if gender is not None:
                    g = str(gender).strip().lower()
                    if g in ("male", "female"):
                        gender = "Male" if g == "male" else "Female"
                    else:
                        parser.error(f"--gender must be Male or Female (got: {args.gender!r})")
                age = args.age if args.age is not None else defaults["age"]
                height = args.height if args.height is not None else defaults["height"]
                weight = args.weight if args.weight is not None else defaults["weight"]
                duration = args.duration if args.duration is not None else defaults["duration"]
                heart_rate = args.heart_rate if args.heart_rate is not None else defaults["heart_rate"]
                body_temp = args.body_temp if args.body_temp is not None else defaults["body_temp"]
                model, _, le = load_artifacts()
                cal = predict_calories(
                    gender, age, height, weight, duration, heart_rate, body_temp,
                    model=model, label_encoder=le,
                )
                print(f"Predicted calories burnt: {cal:.2f}")
        except FileNotFoundError as e:
            print(f"Error: {e}")
            print("Run from the project folder and train first: python main.py generate && python main.py train")
            raise SystemExit(1)

    elif args.command == "generate":
        from generate_sample_data import generate_sample_data
        generate_sample_data(n_samples=args.samples, output_path=args.out)

    else:
        parser.print_help()
        print("\n--- Quick start ---")
        print("1. python main.py generate          # create sample data")
        print("2. python main.py train --data data/calories_sample.csv")
        print("3. python main.py predict           # single example prediction")


if __name__ == "__main__":
    main()
