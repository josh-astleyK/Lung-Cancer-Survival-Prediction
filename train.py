"""Train the DeepSurv model with 10-fold Monte-Carlo cross-validation (70:10:20).

    python train.py --data patients.csv --out model/deepsurv_nsclc.pt

The saved file holds the ten networks, their input scaling and a baseline hazard sampled every 30 days.
It contains no patient-level rows. You only need this script to train on your own data.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchtuples as tt
from pycox.evaluation import EvalSurv
from pycox.models import CoxPH

import survival_model as sm

TIME_GRID = np.arange(0, 1801, 30)                  # days; about five years
# (test seed, validation seed) of the ten splits recorded from the original study runs
SPLITS = [(4, 5), (6, 15), (10, 19), (15, 24), (40, 42), (47, 57), (54, 64), (70, 75), (76, 86), (77, 87)]


def split(data, test_seed, val_seed):
    test = data.sample(frac=0.2, random_state=test_seed)
    train = data.drop(test.index)
    val = train.sample(frac=0.1, random_state=val_seed)
    return train.drop(val.index), val, test


def train_fold(data, seed, val_seed, batch_size, epochs):
    np.random.seed(1234)
    torch.manual_seed(123)
    train, val, test = split(data, seed, val_seed)
    mean = train[sm.CONTINUOUS].mean().to_numpy()
    scale = train[sm.CONTINUOUS].std(ddof=0).to_numpy()
    arrays = {name: sm.prepare(part, mean, scale).numpy() for name, part in
              (("train", train), ("val", val), ("test", test))}
    target = lambda part: (part["Time"].to_numpy("float32"), part["Event"].to_numpy("float32"))

    network = sm.build_network()
    model = CoxPH(network, tt.optim.Adam)
    finder = model.lr_finder(arrays["train"], target(train), batch_size, tolerance=10)
    model.optimizer.set_lr(finder.get_best_lr() * 0.1)
    model.fit(arrays["train"], target(train), batch_size, epochs, [tt.callbacks.EarlyStopping()], False,
              val_data=(arrays["val"], target(val)), val_batch_size=batch_size)
    hazard = model.compute_baseline_hazards()

    surv = model.predict_surv_df(arrays["test"])
    durations, events = target(test)
    evaluation = EvalSurv(surv, durations, events, censor_surv="km")
    grid = np.linspace(durations.min(), durations.max(), 100)
    scores = {"c_index": float(evaluation.concordance_td()),
              "ibs": float(evaluation.integrated_brier_score(grid))}

    # sample the cumulative baseline hazard on the fixed time grid
    cumulative = hazard.cumsum()
    position = np.searchsorted(cumulative.index.to_numpy(), TIME_GRID, side="right") - 1
    sampled = np.where(position >= 0, cumulative.to_numpy()[np.clip(position, 0, None)], 0.0)

    # check that the saved form reproduces the library's predictions at the grid times
    network.cpu()
    ours = sm.survival_curves(network, torch.from_numpy(arrays["test"]), sampled)
    reference = np.stack([np.where(position >= 0, surv.to_numpy()[np.clip(position, 0, None), i], 1.0)
                          for i in range(surv.shape[1])])
    if np.abs(ours - reference).max() > 1e-4:
        raise RuntimeError("saved model does not reproduce the trained model")

    saved = {"state_dict": {key: value.clone() for key, value in network.state_dict().items()},
             "mean": mean.tolist(), "scale": scale.tolist(), "baseline_hazard": sampled.tolist()}
    return saved, scores, (len(train), len(val), len(test))


def main():
    parser = argparse.ArgumentParser(description="Train the DeepSurv overall survival model.")
    parser.add_argument("--data", required=True, type=Path, help="CSV with the ten input columns, Time (days) and Event")
    parser.add_argument("--out", default=Path("model/deepsurv_nsclc.pt"), type=Path)
    parser.add_argument("--folds", type=int, default=10, help="number of splits to use, up to 10")
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.folds <= len(SPLITS):
        parser.error(f"--folds must be between 1 and {len(SPLITS)}")

    data = pd.read_csv(args.data)
    problems = sm.check_values(data)
    problems += [f"missing column: {name}" for name in ("Time", "Event") if name not in data.columns]
    if problems:
        raise SystemExit("\n".join(problems))
    data = data[sm.FEATURES + ["Time", "Event"]].drop_duplicates().reset_index(drop=True)

    folds, scores = [], []
    out = args.out.resolve()
    with tempfile.TemporaryDirectory() as work:           # early stopping writes temporary files
        import os
        start = os.getcwd()
        os.chdir(work)
        try:
            for fold, (test_seed, val_seed) in enumerate(SPLITS[:args.folds], 1):
                saved, result, sizes = train_fold(data, test_seed, val_seed, args.batch_size, args.epochs)
                folds.append(saved)
                scores.append(result)
                print(f"fold {fold}/{args.folds}  train/val/test {sizes}  "
                      f"test C-index {result['c_index']:.3f}  test IBS {result['ibs']:.3f}", flush=True)
        finally:
            os.chdir(start)

    summary = {}
    for key in ("c_index", "ibs"):
        values = np.array([s[key] for s in scores])
        half = 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")
        summary[key] = {"mean": round(float(values.mean()), 4), "ci95_half_width": round(float(half), 4),
                        "min": round(float(values.min()), 4), "max": round(float(values.max()), 4)}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": sm.FEATURES, "time_grid_days": TIME_GRID.tolist(), "folds": folds,
                "cross_validation": summary, "patients": len(data)}, out)
    print(json.dumps(summary, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
