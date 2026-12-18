"""
Part 2 - Hybrid system: neural network -> fuzzy controller (sequential integration).

For every 10-minute step of the test period:
    1. build the 16 inputs from the last hour of sensor readings
    2. the neural network predicts the temperature 30 minutes ahead
    3. the fuzzy controller compares that prediction with the target temperature
       (and the current humidity) and decides the HVAC level and label
    4. the on/off rule decides what the unit does: HEAT, COOL or OFF

Run:   python hybrid.py      (needs model.json, made by train_nn.py)

Output:
    prints a sanity check, a summary and a few example decisions
    hybrid_results.csv   one row per time step with every value used and decided
"""
import json
import os

import numpy as np
import pandas as pd

from nn import NeuralNetwork
from data_prep import load_data, split_chronological, make_windows, FEATURE_NAMES
from fuzzy_controller import control

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.json")
RESULTS_PATH = os.path.join(HERE, "hybrid_results.csv")

TARGET_TEMP = 22.0   # the temperature the user wants (degrees C)

# On/off rule (hysteresis): switch ON only when the fuzzy level reaches 25,
# switch OFF only when it drops below 10. Between 10 and 25 keep doing what
# we did before. Without this the unit flickers on and off every 10 minutes
# when the level sits near the border between OFF and LOW.
SWITCH_ON_LEVEL = 25.0
SWITCH_OFF_LEVEL = 10.0

# Positions of the "now" values inside the 16 inputs (see FEATURE_NAMES in data_prep.py)
T2_NOW = FEATURE_NAMES.index("T2(t-0min)")
RH2_NOW = FEATURE_NAMES.index("RH_2(t-0min)")


# ---------------------------------------------------------------------------
# Step A: load the trained network and the scaler numbers saved with it
# ---------------------------------------------------------------------------

def load_model(path=MODEL_PATH):
    """
    Return (net, scalers).
    scalers holds the mean and std that train_nn.py used, taken from the same
    file, so the inputs here are scaled exactly like during training.
    """
    net = NeuralNetwork.load(path)
    with open(path) as f:
        info = json.load(f)
    scalers = {
        "x_mean": np.array(info["x_scaler"]["mean"]),
        "x_std": np.array(info["x_scaler"]["std"]),
        "y_mean": np.array(info["y_scaler"]["mean"]),
        "y_std": np.array(info["y_scaler"]["std"]),
    }
    return net, scalers


# ---------------------------------------------------------------------------
# Step B: neural network -> predicted temperature in degrees C
# ---------------------------------------------------------------------------

def predict_temperature(net, scalers, X_raw):
    """
    X_raw : (n, 16) unscaled inputs, built like data_prep.make_windows.
    Returns (n,) predicted temperature 30 minutes ahead, in degrees C.

    The network was trained on SCALED inputs and a SCALED temperature CHANGE,
    so we must:  scale inputs -> predict -> unscale output -> add T2(now).
    """
    X_scaled = (X_raw - scalers["x_mean"]) / scalers["x_std"]
    change_scaled = net.predict(X_scaled)[:, 0]
    change = change_scaled * scalers["y_std"][0] + scalers["y_mean"][0]   # degrees C
    T2_now = X_raw[:, T2_NOW]
    return T2_now + change


# ---------------------------------------------------------------------------
# Step C: the on/off rule
# ---------------------------------------------------------------------------

def on_off_rule(previous_mode, level, predicted_temp, target_temp):
    """
    Decide what the unit actually does: "HEAT", "COOL" or "OFF".
    previous_mode : what the unit did in the last step
    The direction comes from the sign of the error, like in the fuzzy controller.
    """
    direction = "COOL" if predicted_temp > target_temp else "HEAT"
    if previous_mode == "OFF":
        # off: switch on only for a clear need
        return direction if level >= SWITCH_ON_LEVEL else "OFF"
    # on: switch off when the need is small, or when the direction flips
    if level < SWITCH_OFF_LEVEL or direction != previous_mode:
        return "OFF"
    return previous_mode


# ---------------------------------------------------------------------------
# Step D: one full hybrid decision (NN + fuzzy + on/off rule) for one time step
# ---------------------------------------------------------------------------

def decide(net, scalers, x_raw, target_temp=TARGET_TEMP, previous_mode="OFF"):
    """
    x_raw : the 16 unscaled inputs for ONE time step.
    previous_mode : what the unit did in the last step ("OFF" for the first step).
    Returns (predicted_temp, level, label, mode)
        level, label : the fuzzy controller's output
        mode         : what the unit does after the on/off rule
    Can be reused by anything that has the last hour of readings (e.g. a simulation).
    """
    x_raw = np.asarray(x_raw, dtype=float).reshape(1, -1)
    predicted_temp = float(predict_temperature(net, scalers, x_raw)[0])
    humidity_now = float(x_raw[0, RH2_NOW])
    level, label, _ = control(predicted_temp, target_temp, humidity_now)
    mode = on_off_rule(previous_mode, level, predicted_temp, target_temp)
    return predicted_temp, level, label, mode


# ---------------------------------------------------------------------------
# Run the whole chain on the test period
# ---------------------------------------------------------------------------

def run_on_test_period(target_temp=TARGET_TEMP):
    """Run NN + fuzzy on every test-period step. Returns a DataFrame, one row per step."""
    net, scalers = load_model()

    # Same split and same windows as in training; we only use the test part,
    # which the network never saw.
    _, _, test_df = split_chronological(load_data())
    X_raw, y_change, T2_now, times = make_windows(test_df)

    # NN for all steps at once (faster), then fuzzy + on/off rule step by step
    predicted = predict_temperature(net, scalers, X_raw)
    humidity = X_raw[:, RH2_NOW]
    decisions, mode = [], "OFF"
    for p, h in zip(predicted, humidity):
        level, label, _ = control(p, target_temp, h)
        mode = on_off_rule(mode, level, p, target_temp)
        decisions.append((level, label, mode))

    return pd.DataFrame({
        "time": times,
        "T2_now": T2_now[:, 0],
        "predicted_T2_30min": predicted,
        "actual_T2_30min": T2_now[:, 0] + y_change[:, 0],
        "humidity": humidity,
        "target": target_temp,
        "level": [d[0] for d in decisions],
        "label": [d[1] for d in decisions],
        "mode": [d[2] for d in decisions],
    })


def main():
    results = run_on_test_period()
    start, end = results["time"].iloc[0], results["time"].iloc[-1]
    print(f"Hybrid NN -> fuzzy on the test period: {len(results)} steps, {start} -> {end}")
    print(f"target temperature: {TARGET_TEMP} C\n")

    # Sanity check: the NN error must match train_nn.py (MAE 0.149 C).
    # If it does not, the scaling or the "add T2(now)" step is wrong.
    mae = np.mean(np.abs(results["predicted_T2_30min"] - results["actual_T2_30min"]))
    print(f"sanity check - NN MAE on these steps: {mae:.3f} C (train_nn.py reported 0.149 C)\n")

    print("What the unit did (after the on/off rule):")
    for mode, n in results["mode"].value_counts().items():
        print(f"  {mode:4s}: {n:5d} steps ({100 * n / len(results):5.1f} %)")
    switches = (results["mode"] != results["mode"].shift()).sum() - 1
    print(f"mode switches: {switches}")
    on = results["mode"] != "OFF"
    print(f"average fuzzy level while on: {results.loc[on, 'level'].mean():.1f} %\n")

    # A readable sample: one step every 2 hours on the first test day
    print("Example decisions (first test day, every 2 hours):")
    print("  time              T2 now  predicted  humidity   level  label   mode")
    for _, r in results.iloc[:24 * 6:12].iterrows():
        print(f"  {r['time']:%Y-%m-%d %H:%M}  {r['T2_now']:6.2f}  {r['predicted_T2_30min']:9.2f}"
              f"  {r['humidity']:7.1f} %  {r['level']:6.1f}  {r['label']:6s}  {r['mode']}")

    results.to_csv(RESULTS_PATH, index=False, float_format="%.3f")
    print(f"\nsaved {os.path.basename(RESULTS_PATH)}")


if __name__ == "__main__":
    main()
