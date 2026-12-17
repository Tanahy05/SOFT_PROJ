"""
Data preparation for the room-temperature neural network.

Goal: predict the living-room temperature T2 30 minutes ahead.
The data has one row every 10 minutes, so 30 minutes = 3 rows ahead.

Inputs for one sample (16 numbers), all known at time t:
    - T2 for the last hour   : 6 values (t-50min ... t)
    - RH_2 for the last hour : 6 values (living-room humidity)
    - T_out at time t        : outdoor temperature
    - lights at time t       : lighting energy, a rough "someone is home" signal
    - hour of day as sin and cos (so 23:50 and 00:00 end up close together)

Target: the CHANGE in T2 over the next 30 minutes, T2(t+30min) - T2(t).
Predicting the change instead of the temperature itself is easier for a small
network; the predicted temperature is simply T2(t) + predicted change.

Steps:
    1. load_data          read the CSV
    2. split_chronological cut the rows into train / validation / test by time
    3. make_windows       turn each part into (inputs, target) samples
    4. Scaler             standardise using the TRAINING data only
    5. prepare_data       does all of the above in one call
"""
import os

import numpy as np
import pandas as pd

# ---- settings (change here) ----
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "energydata_complete.csv")
LAGS = 6        # how many past rows to use: 6 x 10 min = 1 hour
HORIZON = 3     # how many rows ahead to predict: 3 x 10 min = 30 minutes
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15  # the rest (0.15) is the test set

FEATURE_NAMES = ([f"T2(t-{10 * k}min)" for k in range(LAGS - 1, -1, -1)]
                 + [f"RH_2(t-{10 * k}min)" for k in range(LAGS - 1, -1, -1)]
                 + ["T_out", "lights", "hour_sin", "hour_cos"])


def load_data(path=DATA_PATH):
    """Read the CSV, parse the date column and keep only the columns we need."""
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df[["date", "T2", "RH_2", "T_out", "lights"]]


def split_chronological(df, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC):
    """
    Split the rows by time: first 70% = train, next 15% = validation, last 15% = test.
    No shuffling, so the model is always tested on a period it has never seen
    (just like in real life, where we predict the future from the past).
    """
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = df.iloc[:n_train]
    val = df.iloc[n_train:n_train + n_val]
    test = df.iloc[n_train + n_val:]
    return train, val, test


def make_windows(df, lags=LAGS, horizon=HORIZON):
    """
    Slide a window over the rows and build one sample per time step t.

    Returns
        X       : (n_samples, 16) inputs
        y       : (n_samples, 1)  target = T2(t + horizon) - T2(t)
        T2_now  : (n_samples, 1)  T2(t), needed to turn the change back into a temperature
        times   : the timestamp t of each sample (for plotting)
    """
    T2 = df["T2"].to_numpy()
    RH2 = df["RH_2"].to_numpy()
    T_out = df["T_out"].to_numpy()
    lights = df["lights"].to_numpy()
    dates = df["date"]
    hour = (dates.dt.hour + dates.dt.minute / 60.0).to_numpy()

    X, y, T2_now, times = [], [], [], []
    # t must have `lags` rows behind it and `horizon` rows in front of it
    for t in range(lags - 1, len(df) - horizon):
        past = slice(t - lags + 1, t + 1)          # rows t-5 ... t
        row = np.concatenate([
            T2[past],
            RH2[past],
            [T_out[t], lights[t],
             np.sin(2 * np.pi * hour[t] / 24), np.cos(2 * np.pi * hour[t] / 24)],
        ])
        X.append(row)
        y.append(T2[t + horizon] - T2[t])
        T2_now.append(T2[t])
        times.append(dates.iloc[t])

    return (np.array(X), np.array(y).reshape(-1, 1),
            np.array(T2_now).reshape(-1, 1), np.array(times))


class Scaler:
    """
    Standardisation: x_scaled = (x - mean) / std.
    fit() learns mean and std from the TRAINING data only; the same numbers are
    then used for validation and test, so no information leaks from the future.
    """

    def fit(self, data):
        self.mean = data.mean(axis=0)
        self.std = data.std(axis=0)
        self.std[self.std == 0] = 1.0   # avoid dividing by zero for a constant column
        return self

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return data * self.std + self.mean

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


def prepare_data(path=DATA_PATH):
    """
    Run the whole pipeline and return a dict with everything training needs:
        X_train, y_train, X_val, y_val, X_test, y_test   (scaled)
        T2now_val, T2now_test, times_test                (for converting back / plots)
        x_scaler, y_scaler                               (fitted on training data)
    """
    df = load_data(path)
    train_df, val_df, test_df = split_chronological(df)

    X_tr, y_tr, _, _ = make_windows(train_df)
    X_va, y_va, T2_va, _ = make_windows(val_df)
    X_te, y_te, T2_te, times_te = make_windows(test_df)

    x_scaler = Scaler().fit(X_tr)
    y_scaler = Scaler().fit(y_tr)

    return {
        "X_train": x_scaler.transform(X_tr), "y_train": y_scaler.transform(y_tr),
        "X_val": x_scaler.transform(X_va), "y_val": y_scaler.transform(y_va),
        "X_test": x_scaler.transform(X_te), "y_test": y_scaler.transform(y_te),
        "T2now_val": T2_va, "T2now_test": T2_te, "times_test": times_te,
        "x_scaler": x_scaler, "y_scaler": y_scaler,
        "periods": {name: (str(d["date"].iloc[0]), str(d["date"].iloc[-1]))
                    for name, d in (("train", train_df), ("val", val_df), ("test", test_df))},
    }


if __name__ == "__main__":
    data = prepare_data()
    for name in ("train", "val", "test"):
        start, end = data["periods"][name]
        print(f"{name:5s}: {data['X_' + name].shape[0]:6d} samples   {start} -> {end}")
    print("inputs per sample:", data["X_train"].shape[1])
    print("features:", FEATURE_NAMES)
