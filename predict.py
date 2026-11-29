"""Predict overall survival after radical radiotherapy for non-small cell lung cancer.

    python predict.py --input patients.csv
    python predict.py --input patients.csv --curves curves.csv

One row per patient. See example_patients.csv and the README for the columns and units.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import survival_model as sm

WEIGHTS = Path(__file__).resolve().parent / "model/deepsurv_nsclc.pt"
MONTHS = {6: 180, 12: 360, 24: 720, 36: 1080, 60: 1800}          # months: days on the model's time grid


def main():
    parser = argparse.ArgumentParser(description="Predict overall survival for NSCLC radiotherapy patients.")
    parser.add_argument("--input", required=True, type=Path, help="CSV file, one row per patient")
    parser.add_argument("--output", default="predictions.csv", type=Path, help="results spreadsheet")
    parser.add_argument("--curves", type=Path, help="also save each patient's survival curve to this CSV")
    parser.add_argument("--weights", default=WEIGHTS, type=Path)
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"{args.input} does not exist.")
    table = pd.read_csv(args.input, encoding="utf-8-sig")
    table.columns = table.columns.str.strip()
    if table.empty:
        raise SystemExit("The input file has no patients.")
    problems = sm.check_values(table)
    if problems:
        raise SystemExit("Please correct the input file:\n  " + "\n  ".join(problems))

    saved = torch.load(args.weights, map_location="cpu", weights_only=True)
    days = np.array(saved["time_grid_days"])
    curves = []
    for fold in saved["folds"]:
        network = sm.build_network()
        network.load_state_dict(fold["state_dict"])
        x = sm.prepare(table, fold["mean"], fold["scale"])
        curves.append(sm.survival_curves(network, x, fold["baseline_hazard"]))
    survival = np.mean(curves, axis=0)                             # average of the ten networks

    identifiers = table["patient_id"] if "patient_id" in table.columns else pd.Series(range(1, len(table) + 1))
    results = pd.DataFrame({"patient_id": identifiers})
    for months, day in MONTHS.items():
        results[f"survival_{months}_months"] = survival[:, np.searchsorted(days, day)].round(4)
    below = survival <= 0.5
    results["median_survival_days"] = [str(days[row.argmax()]) if row.any() else f">{days[-1]}" for row in below]

    for path in (args.output, args.curves):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    if args.curves:
        curve_table = pd.DataFrame(survival.T.round(4), columns=[str(i) for i in identifiers])
        curve_table.insert(0, "days", days)
        curve_table.to_csv(args.curves, index=False)
        print(f"Saved survival curves to {args.curves}")
    print(results.head(20).to_string(index=False))
    print(f"Saved {len(results)} result(s) to {args.output}")


if __name__ == "__main__":
    main()
