"""Network, input columns and survival calculation shared by train.py and predict.py."""
import numpy as np
import pandas as pd
import torch

# order in which the columns enter the network
CONTINUOUS = ["Age", "nlr_pretreatment", "PTV_Volume", "heartmeandose", "lungsmeandose",
              "oesophagusmeandose", "Spinalcord_MeanDose"]          # standardised
CATEGORICAL = ["Sex", "Stage", "Chemo"]
ALLOWED = {"Sex": (1, 2), "Stage": (1, 2, 3, 4), "Chemo": (0, 1)}
FEATURES = CONTINUOUS + CATEGORICAL


def build_network():
    layers = []
    for inputs, outputs in ((len(FEATURES), 32), (32, 16)):
        layers += [torch.nn.Linear(inputs, outputs), torch.nn.LeakyReLU(),
                   torch.nn.BatchNorm1d(outputs), torch.nn.Dropout(0.1)]
    return torch.nn.Sequential(*layers, torch.nn.Linear(16, 1))


def check_values(table):
    """Return a list of problems found in the input columns (empty if there are none)."""
    missing = [name for name in FEATURES if name not in table.columns]
    if missing:
        return ["missing column(s): " + ", ".join(missing)]
    problems = []
    for name in FEATURES:
        values = pd.to_numeric(table[name], errors="coerce")
        bad = ~np.isfinite(values)
        if name in ALLOWED:
            bad |= ~values.isin(ALLOWED[name])
        elif name != "Age":
            bad |= values < 0
        if bad.any():
            rows = ", ".join(str(i + 2) for i in np.flatnonzero(bad.to_numpy())[:5])     # spreadsheet row numbers
            expected = f"one of {ALLOWED[name]}" if name in ALLOWED else "a number"
            problems.append(f"{name} must be {expected} (check row(s) {rows})")
    return problems


def prepare(table, mean, scale):
    """Standardise the continuous columns and code stage I-IV as 0-3."""
    continuous = (table[CONTINUOUS].to_numpy(float) - np.asarray(mean)) / np.asarray(scale)
    categorical = table[CATEGORICAL].to_numpy(float)
    categorical[:, CATEGORICAL.index("Stage")] -= 1
    return torch.tensor(np.hstack([continuous, categorical]), dtype=torch.float32)


def survival_curves(network, x, baseline_hazard):
    """Survival probability (patients x time points) of one network."""
    network.eval()
    with torch.no_grad():
        relative_risk = np.exp(network(x).numpy().astype(float))            # (patients, 1)
    return np.exp(-relative_risk * np.asarray(baseline_hazard)[None, :])
