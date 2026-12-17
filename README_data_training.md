# Data preparation and training

## How to run
From the `soft_computing_project` folder (needs `numpy`, `pandas`, `matplotlib`):

```
pip install numpy pandas matplotlib
python data_prep.py     # optional: prints the split sizes and the 16 input names
python train_nn.py      # trains, prints results, writes model.json and two PNG plots
```
Training takes about 10 seconds.

## The task
Predict the **living-room temperature (T2) 30 minutes ahead**. The data has one row every
10 minutes, so 30 minutes = 3 rows ahead.

**Inputs (16 numbers per sample)**: the last hour of T2 (6 values), the last hour of the
living-room humidity RH_2 (6 values), the outdoor temperature T_out, the `lights` energy
(a rough "someone is home" signal), and the hour of day written as sin and cos (so 23:50 and
00:00 are close together for the network).

**Target**: the *change* in temperature over the next 30 minutes, T2(t+30) − T2(t).
The predicted temperature is then T2(now) + predicted change. A small network learns the
change much more easily than the full temperature, because the change is small and centred on 0.

## data_prep.py, function by function
| Function | What it does, in plain words |
|---|---|
| `load_data()` | Reads the CSV, turns the `date` text into real dates, sorts by time, keeps only T2, RH_2, T_out, lights. |
| `split_chronological()` | Cuts the rows by time: first 70% training, next 15% validation, last 15% test. No shuffling, so we always test on a future period the network never saw. |
| `make_windows()` | Slides a 1-hour window over the rows. For each time t it builds the 16 inputs and the target change 30 min later. It also returns T2(t) (to turn the change back into °C) and the timestamp (for plots). Windows are built separately inside each part, so no sample uses rows from another part. |
| `Scaler` | Standardisation: `(x − mean) / std`. `fit()` learns mean and std **from the training data only**; `transform()` applies them to train, validation and test; `inverse_transform()` undoes it. Using only training statistics avoids "peeking" at the future. |
| `prepare_data()` | Runs all of the above and returns the scaled arrays, the two scalers, and the extra info needed for plots. |

Settings at the top of the file: `LAGS = 6` (1 hour of history), `HORIZON = 3` (30 min ahead),
`TRAIN_FRAC`, `VAL_FRAC`.

## train_nn.py, function by function
| Function | What it does |
|---|---|
| `CONFIGS` | The hyperparameter settings we try (hidden layer sizes, learning rate, batch size). Hidden layers use tanh, the output layer is **linear** because this is regression. |
| `train_with_early_stopping()` | Trains one epoch at a time with the existing `NeuralNetwork.train()`. After every epoch it measures the validation loss and remembers the best weights. If validation has not improved for 15 epochs it stops, then puts the best weights back. This prevents overfitting. |
| `run_config()` | Builds one network for one setting, trains it and returns its validation MAE in °C. |
| `to_celsius()` | Converts the network's scaled output back to a temperature: undo the scaling to get the change, then add T2(now). |
| `mae()`, `rmse()` | Error in °C. MAE = average absolute error. RMSE = square root of the average squared error (punishes big misses more). |
| `save_model()` | Calls `net.save("model.json")`, then adds the input names and the scaler numbers to the same file, so the model can be reused later (e.g. by the fuzzy controller) without retraining. `NeuralNetwork.load()` still works on this file because it ignores the extra keys. |
| `plot_loss()` | Saves `loss_curve.png`: training and validation loss per epoch. |
| `plot_predictions()` | Saves `pred_vs_actual.png`: actual vs predicted temperature for the first 3 test days, with the baseline. |
| `main()` | 1) tries every setting and keeps the one with the lowest **validation** error, 2) scores that network **once** on the test period and compares it with the baseline, 3) saves the model and plots. |

**Baseline ("persistence")**: predict that in 30 minutes the temperature is the same as now.
Any useful model must beat this.

## Results (test period 7 to 27 May 2016, 2,953 samples)
| Model | MAE (°C) | RMSE (°C) |
|---|---|---|
| Neural network 16 → 8 (tanh) → 1 (linear) | **0.149** | **0.269** |
| Baseline: temperature stays the same | 0.190 | 0.342 |

The network's error is about **21% lower** than the baseline.

Hyperparameter search (validation MAE, °C): [8] → 0.1138 (chosen), [16, 8] → 0.1141,
[32, 16] → 0.1152, [16] → 0.1165. They are all very close, so the smallest network was kept.

**Why is the validation loss higher than the training loss in the plot?** The validation and
test periods are late spring, when the sun heats the room faster and the temperature jumps more
than in winter (the training months). Bigger jumps mean bigger errors for every model, including
the baseline. It is not a sign of overfitting: the validation curve goes down and flattens,
it does not rise.

## Using the saved model
```python
import json, numpy as np
from nn import NeuralNetwork
net = NeuralNetwork.load("model.json")
info = json.load(open("model.json"))
x = (np.array(inputs_16) - info["x_scaler"]["mean"]) / info["x_scaler"]["std"]
change = net.predict(x) * info["y_scaler"]["std"] + info["y_scaler"]["mean"]
T2_in_30_min = T2_now + change
```
