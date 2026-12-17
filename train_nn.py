"""
Train the from-scratch NeuralNetwork to predict the living-room temperature
30 minutes ahead, and compare it with the simple "temperature stays the same"
baseline.

Run:   python train_nn.py

Outputs (written next to this file):
    model.json             the best network + the scaler numbers needed to use it
    loss_curve.png         training and validation loss per epoch
    pred_vs_actual.png     predicted vs real temperature on the test period
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")            # save plots to files, no window needed
import matplotlib.pyplot as plt

from nn import NeuralNetwork
from data_prep import prepare_data, FEATURE_NAMES, HORIZON

HERE = os.path.dirname(os.path.abspath(__file__))

# A few hyperparameter settings to try. The one with the lowest validation
# error is kept. Hidden layers use tanh, the output layer is linear (regression).
CONFIGS = [
    {"hidden": [8],      "learning_rate": 0.01,  "batch_size": 32},
    {"hidden": [16],     "learning_rate": 0.01,  "batch_size": 32},
    {"hidden": [16, 8],  "learning_rate": 0.01,  "batch_size": 32},
    {"hidden": [32, 16], "learning_rate": 0.005, "batch_size": 32},
]
MAX_EPOCHS = 100
PATIENCE = 15        # stop if validation loss has not improved for this many epochs
SEED = 42


def to_celsius(y_scaled, T2_now, y_scaler):
    """Network output (scaled change) -> predicted temperature in degrees C."""
    change = y_scaler.inverse_transform(y_scaled)
    return T2_now + change


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def train_with_early_stopping(net, data):
    """
    Train one epoch at a time. After each epoch check the validation loss and
    remember the weights of the best epoch. Stop early when validation stops
    improving, then put the best weights back.
    Returns (train_losses, val_losses).
    """
    train_losses, val_losses = [], []
    best_val, best_weights, bad_epochs = np.inf, None, 0
    net.epochs = 1                                   # train() runs one epoch per call

    for epoch in range(1, MAX_EPOCHS + 1):
        net.train(data["X_train"], data["y_train"], verbose=False)
        train_losses.append(net.history[-1])
        val_loss = net.evaluate(data["X_val"], data["y_val"])["mse"]
        val_losses.append(val_loss)

        if val_loss < best_val:
            best_val, bad_epochs = val_loss, 0
            best_weights = [(layer.W.copy(), layer.b.copy()) for layer in net.layers]
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break

    for layer, (W, b) in zip(net.layers, best_weights):   # restore best epoch
        layer.W, layer.b = W, b
    net.epochs = epoch
    return train_losses, val_losses


def run_config(cfg, data):
    """Build, train and score one hyperparameter setting on the validation set."""
    n_inputs = data["X_train"].shape[1]
    sizes = [n_inputs] + cfg["hidden"] + [1]
    acts = ["tanh"] * len(cfg["hidden"]) + ["linear"]
    net = NeuralNetwork(sizes, acts, learning_rate=cfg["learning_rate"],
                        batch_size=cfg["batch_size"], loss="mse", seed=SEED)
    train_losses, val_losses = train_with_early_stopping(net, data)

    pred_val = to_celsius(net.predict(data["X_val"]), data["T2now_val"], data["y_scaler"])
    true_val = to_celsius(data["y_val"], data["T2now_val"], data["y_scaler"])
    return net, train_losses, val_losses, mae(true_val, pred_val)


def save_model(net, data, path):
    """Save the network, then add the scaler numbers so the model can be reused later."""
    net.save(path)
    with open(path) as f:
        model = json.load(f)
    model["features"] = FEATURE_NAMES
    model["target"] = f"T2(t+{10 * HORIZON}min) - T2(t)"
    model["x_scaler"] = data["x_scaler"].to_dict()
    model["y_scaler"] = data["y_scaler"].to_dict()
    with open(path, "w") as f:
        json.dump(model, f)


def plot_loss(train_losses, val_losses, path):
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(train_losses) + 1), train_losses, label="training")
    plt.plot(range(1, len(val_losses) + 1), val_losses, label="validation")
    plt.xlabel("epoch")
    plt.ylabel("MSE (scaled)")
    plt.title("Loss curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_predictions(times, true, pred, persist, path, n_days=3):
    """Plot the first few days of the test period so the curves are readable."""
    n = min(len(times), n_days * 24 * 6)        # 6 rows per hour
    plt.figure(figsize=(10, 4))
    plt.plot(times[:n], true[:n, 0], label="actual T2 (t+30 min)", linewidth=2)
    plt.plot(times[:n], pred[:n, 0], label="neural network", linewidth=1.2)
    plt.plot(times[:n], persist[:n, 0], label="baseline (stays the same)", linewidth=1, linestyle="--")
    plt.xlabel("time")
    plt.ylabel("temperature (°C)")
    plt.title(f"Predicted vs actual living-room temperature (first {n_days} test days)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def main():
    data = prepare_data()
    print("samples  train/val/test:", len(data["X_train"]), len(data["X_val"]), len(data["X_test"]))

    # ---- 1. try each setting, keep the one with the lowest validation MAE ----
    best = None
    for cfg in CONFIGS:
        net, tr, va, val_mae = run_config(cfg, data)
        print(f"hidden={str(cfg['hidden']):9s} lr={cfg['learning_rate']:<6} "
              f"epochs={net.epochs:3d}  validation MAE = {val_mae:.4f} °C")
        if best is None or val_mae < best[3]:
            best = (net, tr, va, val_mae, cfg)
    net, train_losses, val_losses, _, cfg = best
    print("\nbest setting:", cfg)
    net.summary()

    # ---- 2. score the best network ONCE on the test period ----
    true = to_celsius(data["y_test"], data["T2now_test"], data["y_scaler"])
    pred = to_celsius(net.predict(data["X_test"]), data["T2now_test"], data["y_scaler"])
    persist = data["T2now_test"]          # baseline: in 30 min it is the same as now

    print("\nTest period results (°C):")
    print(f"  neural network : MAE = {mae(true, pred):.4f}   RMSE = {rmse(true, pred):.4f}")
    print(f"  baseline       : MAE = {mae(true, persist):.4f}   RMSE = {rmse(true, persist):.4f}")
    gain = 100 * (1 - mae(true, pred) / mae(true, persist))
    print(f"  the network's MAE is {gain:.1f}% lower than the baseline")

    # ---- 3. save the model and the plots ----
    save_model(net, data, os.path.join(HERE, "model.json"))
    plot_loss(train_losses, val_losses, os.path.join(HERE, "loss_curve.png"))
    plot_predictions(data["times_test"], true, pred, persist, os.path.join(HERE, "pred_vs_actual.png"))
    print("\nsaved model.json, loss_curve.png, pred_vs_actual.png")


if __name__ == "__main__":
    main()
