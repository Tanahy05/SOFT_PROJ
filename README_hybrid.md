# Hybrid system: neural network → fuzzy controller

## How to run
```
python hybrid.py     # needs model.json (from train_nn.py); takes a few seconds
```
It prints a sanity check, what the unit did, and example decisions. It also writes `hybrid_results.csv`, with one row per 10-minute step.

## What it does
This is **sequential integration**: the output of the neural network is the input of the fuzzy controller.

```
last hour of readings ──► neural network ──► predicted temp in 30 min ──► fuzzy controller ──► on/off rule ──► HEAT / COOL / OFF
  (16 inputs)                                                 target temp + humidity ──┘        (level, label)
```

For every step of the **test period** (7–27 May 2016, which the network never saw during training):
1. Build the 16 inputs with `data_prep.make_windows`, exactly as in training.
2. Scale them with the **saved** training mean and std from `model.json`.
3. The network predicts the scaled temperature **change**. Undo the scaling, then add T2(now) to get the predicted temperature in °C.
4. Call `control(predicted_temp, TARGET_TEMP, humidity_now)`. This gives the fuzzy **level** (0–100) and **label** (OFF/LOW/MEDIUM/HIGH).
5. The **on/off rule** decides what the unit actually does: HEAT, COOL or OFF.

## The on/off rule (hysteresis)
- **When the unit is off**, it switches on only when the fuzzy level reaches **25**. That is a clear need for heating or cooling.
- **When the unit is on**, it switches off only when the level drops below **10**, or when the direction flips (heat ↔ cool).
- **Between 10 and 25**, it keeps doing what it did in the last step. While on, it runs at the fuzzy level.
- **The direction** (HEAT or COOL) comes from the sign of predicted − target, just as in the fuzzy controller.

Ordinary thermostats use the same trick. Without it, the unit flickered on and off almost every 10 minutes whenever the level sat near the border between OFF and LOW. The simulation counted 856 mode switches without the rule and 248 with it.

The two numbers, `SWITCH_ON_LEVEL = 25` and `SWITCH_OFF_LEVEL = 10`, are at the top of `hybrid.py`. They were chosen on the validation period (see `README_comparison.md`).

Because of this rule, `label` and `mode` can disagree in the CSV. For example, if the level drops to 12 while the unit is heating, the label is OFF but the unit keeps heating at 12 % until the level falls below 10.

## hybrid.py, function by function
| Function | What it does |
|---|---|
| `load_model()` | Loads the network with `NeuralNetwork.load` and reads the scaler mean and std stored in the same `model.json`. |
| `predict_temperature()` | Steps 2 and 3 above, for many rows at once. Returns the predicted temperature in °C. |
| `on_off_rule()` | Step 5. Needs what the unit did in the last step. |
| `decide()` | One complete decision (NN + fuzzy + on/off rule) for **one** time step. Returns `(predicted_temp, level, label, mode)`. `compare.py` reuses it. |
| `run_on_test_period()` | Runs the chain on every test step and returns a table with: time, T2 now, predicted and actual T2 in 30 min, humidity, target, level, label and mode. |
| `main()` | Prints the results and saves `hybrid_results.csv`. |

`TARGET_TEMP = 22.0` °C is set at the top of the file. Indoor temperatures in the test period range from 20.2 to 29.9 °C, so 22 °C produces both heating and cooling.

## Sanity check
The NN error that `hybrid.py` prints must equal the test MAE from `train_nn.py` (**0.149 °C**). If it doesn't, the scaling or the "add T2(now)" step is wrong. Forgetting to add T2(now) is the most likely bug.

## Results (target 22 °C, 2,953 steps)
| What the unit did | Share of steps |
|---|---|
| COOL | 65.0 % |
| OFF | 25.2 % |
| HEAT | 9.8 % |

There were 55 mode switches over the 20 days, and the average fuzzy level while on was 56.6 %. Example from the first test day:
- **Early morning:** the room is about 21.5 °C, close to 22 °C, so the decision is **OFF**.
- **09:30:** the sun pushes the room to 27.5 °C, so the decision is **HIGH COOL** with a level of about 73. Rule R5 (HOT → HIGH) fires, and rule R6 (HOT and DRY → MEDIUM) pulls the level down a little because the air is dry (32 %).
- **Evening:** the room cools down, and the level steps down through **MEDIUM** and **LOW** to **OFF**.

**Note:** these are recommendations on the real recorded temperatures. The real house did not follow them, so this run cannot measure comfort or energy saved. The simulated-room comparison against a simple thermostat does that (`compare.py`, `README_comparison.md`).
