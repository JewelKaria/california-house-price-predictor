
import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd

MODEL_PATH = Path(__file__).parent / "outputs" / "model.pkl"
if not MODEL_PATH.exists():
    MODEL_PATH = Path(__file__).parent / "model.pkl"

# name, description, default value 
FEATURES = [
    ("MedInc",     "Median income in the area (in $10,000, e.g. 5 = $50,000)", 3.5),
    ("HouseAge",   "Median house age (years)",                                  29),
    ("AveRooms",   "Average rooms per household",                               5.2),
    ("AveBedrms",  "Average bedrooms per household",                            1.05),
    ("Population", "Population of the area",                                    1166),
    ("AveOccup",   "Average people per household",                              2.8),
    ("Latitude",   "Latitude (California: 32.5 - 42.0)",                        34.26),
    ("Longitude",  "Longitude (California: -124.4 - -114.3)",                   -118.49),
]


def ask(name, desc, default):
    while True:
        raw = input(f"{name:<11} {desc} [{default}]: ").strip()
        if raw == "":
            return float(default)
        try:
            return float(raw)
        except ValueError:
            print("  Please enter a number.")


def main():
    parser = argparse.ArgumentParser(description="California house price predictor")
    parser.add_argument("--demo", action="store_true", help="use default values without prompting")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        sys.exit("model.pkl not found - run the notebook first to train and save the model.")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    print("=== California House Price Predictor ===")
    if args.demo:
        values = {n: float(d) for n, _, d in FEATURES}
    else:
        print("Enter the block-group details (press Enter to keep the default).\n")
        values = {n: ask(n, desc, d) for n, desc, d in FEATURES}

    X = pd.DataFrame([values])[[n for n, _, _ in FEATURES]]
    price = model.predict(X)[0] * 100_000
    print(f"\nPredicted median house value: ${max(price, 0):,.0f}")
    if price < 0:
        print("(The linear model produced a negative value for these inputs - treat the result with caution.)")


if __name__ == "__main__":
    main()
