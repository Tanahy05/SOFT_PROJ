# Comparison: NN + fuzzy vs a simple thermostat

## How to run
```
python compare.py     # needs model.json (from train_nn.py); takes about 40 seconds
```
It prints a results table for the validation period and one for the test period, and it saves `plots/compare_day.png`.

## Why a simulated room?
The dataset has **no HVAC on/off log**, so we cannot see what the real heating did, and we cannot test a controller on the real house. Instead, each controller runs a small **simulated room** that is driven by real recorded data. **All results below come from this simulation, not from the real house.**

Two periods are used:
- **Validation** (16 April – 7 May 2016) was used to choose the controller changes described below.
- **Test** (7–27 May 2016) was used only as the final check.

## The room model
One step is 10 minutes (`DT` = 1/6 hour):

```
T[t+1] = T[t] + DT * ( (T_out[t] - T[t]) / TAU   +   gain[t]   +   K * u[t] )
                       heat exchange with outside    sun, people    our HVAC
```

- `u` is the HVAC power: **+1 is full heating, −1 is full cooling, and 0 is off**.
- `gain[t]` is calculated from the real recording so that, with `u = 0`, the simulated room follows the **real room exactly**. The script checks this every run, and the gap is 0. Each controller therefore acts on top of what really happened that day: the same sun and the same outdoor temperature.
- `TAU = 40` hours is how slowly the room follows the outside temperature. I estimated it from the data: on test-period nights, the real room cools at about (T2 − T_out) / 42 °C per hour. That's slow, as expected for a low-energy house.
- `K = 4` °C per hour is the temperature change at full power. 99 % of the real 10-minute warm-ups are slower than 3.6 °C/h, so full power can beat almost any sun warming.

## The controllers
| Controller | How it decides |
|---|---|
| **no HVAC (real room)** | Never switches on. This is only a reference, and it equals the real recording. |
| **thermostat** | Looks only at the temperature **now**. More than 1 °C too cold → full heating. More than 1 °C too hot → full cooling. Otherwise off. |
| **NN + fuzzy** | Our system, using `decide()` from `hybrid.py`. The NN predicts the temperature **30 minutes ahead**, the fuzzy controller chooses the level, and the on/off rule chooses HEAT, COOL or OFF. While on, `u = level / 100`: positive for HEAT, negative for COOL. |

One important detail: the network's temperature inputs come from the **simulated** room, not the real one. The other inputs (humidity, T_out, lights and time) are real.

## compare.py, function by function
| Function | What it does |
|---|---|
| `real_gains()` | Calculates `gain[t]` from the real T2 by solving the room equation with `u = 0`. |
| `room_step()` | The room equation: the temperature 10 minutes later. |
| `no_hvac()`, `thermostat()`, `make_nn_fuzzy()` | The three controllers. Each takes the 16 inputs and returns `(u, mode)`. `make_nn_fuzzy` remembers the last mode, which the on/off rule needs. |
| `load_period()` | Loads the real data for `"val"` or `"test"`, plus the 16-input windows. |
| `simulate()` | Runs one controller step by step over a period. Every controller starts from the same real temperature. |
| `score()` | Calculates the four comparison numbers. |
| `run_period()` | Runs all three controllers on one period and prints the table. |
| `plot_day()` | Saves `plots/compare_day.png`: temperature (top) and HVAC power (bottom) for 8 May 2016. |

## What we changed after the first comparison
The first version of our system had two weaknesses compared with the thermostat:
- It cooled too weakly on sunny mornings. Under the old rule "WARM and DRY/NORMAL → LOW", the room reached about 25 °C.
- It switched mode 856 times, against the thermostat's 236. The unit flickered on and off when the fuzzy level sat near the border between OFF and LOW.

We fixed both, looking only at the **validation** period:
1. **New cooling rules** in `fuzzy_controller.py`: WARM → MEDIUM, HOT → HIGH, and HOT and DRY → also MEDIUM. See `README_fuzzy.md`.
2. **An on/off rule** in `hybrid.py`: switch on when the level reaches 25, and switch off when it drops below 10. See `README_hybrid.md`.

## Results (target 22 °C, comfort band ±1 °C)
`Energy` is the sum of |u| × DT, which is the number of hours at full power. `Mode switches` counts every change between OFF, HEAT and COOL.

**Validation period** (2,952 steps; used to choose the changes)
| | no HVAC (real room) | thermostat | NN + fuzzy |
|---|---|---|---|
| Average distance from target (°C) | 2.21 | 0.64 | **0.62** |
| Time outside ±1 °C (%) | 76.5 | 7.4 | **4.4** |
| Energy (full-power hours) | 0 | 36.2 | 36.3 |
| Mode switches | 0 | 346 | **304** |

**Test period** (2,953 steps; final check, not used for any choice)
| | no HVAC (real room) | thermostat | NN + fuzzy |
|---|---|---|---|
| Average distance from target (°C) | 1.94 | 0.59 | **0.58** |
| Time outside ±1 °C (%) | 65.5 | 5.4 | **3.9** |
| Energy (full-power hours) | 0 | 26.3 | 26.5 |
| Mode switches | 0 | 236 | 248 |

The first version scored 0.55 °C, 7.0 %, 27.4 full-power hours and 856 switches on the test period.

## What the results mean (honestly)
- **Both controllers keep the room far more comfortable than doing nothing.** Without HVAC, the room is outside the comfort band 65–76 % of the time, mostly because the sun pushes it up to 30 °C.
- **NN + fuzzy spends less time outside the comfort band:** 3.9 % against 5.4 % on test, and 4.4 % against 7.4 % on validation. It uses the same energy and switches mode about as often.
- **The gain comes mostly from the gradual levels.** Our system holds the room near 21.5 °C with gentle power instead of bouncing between full power and off at the edge of the band.
- **The 30-minute prediction adds only a little.** Over 30 minutes the temperature changes little, so the prediction is close to the current temperature.
- **The thermostat is still better at the very start of strong sun.** On 8 May, our room peaks at about 24.3 °C and the thermostat's at about 23.6 °C, because the thermostat jumps straight to full power.

## Limitations
- **The room model is simplified:** one room, one time constant, and an HVAC of fixed strength.
- **`gain[t]` includes whatever heating the real house used**, so the "no HVAC" line is the real room, not an unheated room.
- **The numbers depend on the settings.** Changing `TAU`, `K`, `TARGET_TEMP` or the on/off levels changes the results, so report the values used.
- **The controller changes were chosen with this same simulation** (on the validation period). The test period is a fair check of them, but only inside this simulated room.
