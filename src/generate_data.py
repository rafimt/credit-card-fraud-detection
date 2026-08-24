"""
Generate a realistic synthetic credit-card transaction dataset.

The schema matches the well-known Kaggle "Credit Card Fraud Detection" dataset
(mlg-ulb/creditcardfraud):

    Time, V1..V28, Amount, Class

- V1..V28 stand in for PCA-anonymized features.
- Fraud (Class == 1) is a tiny minority (~0.17%), exactly like the real data.
- A handful of the V-components and Amount carry signal so that models can
  learn something realistic (not perfectly separable, not pure noise).

To use the REAL data instead, download creditcard.csv from
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and drop it into
the data/ folder. The notebook works with either file unchanged.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

N_TOTAL = 284_807      # same size as the real dataset
N_FRAUD = 492          # same fraud count as the real dataset -> 0.172%
N_LEGIT = N_TOTAL - N_FRAUD
SECONDS_IN_2_DAYS = 172_792


def _make_v_features(n, shift_map):
    """28 approximately-standard-normal components, some shifted for a class."""
    V = RNG.standard_normal((n, 28))
    for idx, shift in shift_map.items():
        V[:, idx] += shift
    return V


def generate(path="data/creditcard.csv"):
    # --- Legitimate transactions ---------------------------------------
    V_legit = _make_v_features(N_LEGIT, shift_map={})
    # amounts: log-normal, most transactions small, a long tail of large ones
    amt_legit = np.round(RNG.lognormal(mean=3.0, sigma=1.2, size=N_LEGIT), 2)
    # legit transactions spread fairly evenly across the two days
    time_legit = RNG.integers(0, SECONDS_IN_2_DAYS, size=N_LEGIT)

    # --- Fraudulent transactions ---------------------------------------
    # push several components away from the legit cloud to create signal
    fraud_shifts = {0: -3.2, 1: 2.6, 2: -2.4, 3: 2.1, 9: -1.8,
                    10: 1.7, 13: -2.0, 16: 1.5}
    V_fraud = _make_v_features(N_FRAUD, shift_map=fraud_shifts)
    # frauds skew toward smaller "card-testing" amounts, with some big hits
    amt_fraud = np.round(RNG.lognormal(mean=2.2, sigma=1.4, size=N_FRAUD), 2)
    # frauds cluster more in the low-traffic night hours
    time_fraud = RNG.integers(0, SECONDS_IN_2_DAYS, size=N_FRAUD)
    night = RNG.random(N_FRAUD) < 0.55
    time_fraud[night] = RNG.integers(0, 6 * 3600, size=night.sum())

    # --- Assemble ------------------------------------------------------
    V = np.vstack([V_legit, V_fraud])
    time = np.concatenate([time_legit, time_fraud])
    amount = np.concatenate([amt_legit, amt_fraud])
    label = np.concatenate([np.zeros(N_LEGIT, int), np.ones(N_FRAUD, int)])

    cols = {"Time": time}
    for i in range(28):
        cols[f"V{i + 1}"] = np.round(V[:, i], 6)
    cols["Amount"] = amount
    cols["Class"] = label

    df = pd.DataFrame(cols)
    # shuffle so fraud rows are not all at the bottom, then sort by Time
    df = df.sample(frac=1.0, random_state=42).sort_values("Time").reset_index(drop=True)
    df.to_csv(path, index=False)

    print(f"Wrote {path}")
    print(f"  rows      : {len(df):,}")
    print(f"  fraud     : {int(df.Class.sum()):,} ({df.Class.mean() * 100:.3f}%)")
    print(f"  columns   : {df.shape[1]}")
    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    generate()
