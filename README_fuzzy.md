# Part 2: Fuzzy HVAC controller (Mamdani)

The neural network predicts the room temperature 30 minutes ahead. The fuzzy controller takes that
prediction, the temperature the user wants, and the current humidity, and decides how hard the HVAC
unit should work. This is the **sequential** integration: NN → fuzzy.

```
sensor readings → NN → predicted temperature ─┐
                         target temperature ──┼→ fuzzy controller → level 0..100, OFF/LOW/MEDIUM/HIGH, HEAT/COOL
                               humidity (%) ──┘
```

The fuzzy part is written by hand with NumPy only (about 100 lines without comments), so we can explain
every line. The project rules allow a fuzzy library, but a library would hide the steps we need to explain.

## Files

| File | What it contains |
|---|---|
| `fuzzy_controller.py` | membership shapes, fuzzy sets, the 6 rules, the inference steps, `control()` and `explain()` |
| `test_fuzzy.py` | scenario tests, monotonic test, smoothness test, saves the plots |
| `plots/membership_functions.png` | all fuzzy sets |
| `plots/control_surface.png` | output level for every error and humidity |

## How to run

From the `soft_computing_project` folder (needs `numpy` and `matplotlib`):

```
python test_fuzzy.py        # runs all checks, saves plots, ends with ALL TESTS PASSED
python fuzzy_controller.py  # prints three worked examples step by step
```

Use it in code:

```python
from fuzzy_controller import control, explain

level, label, mode = control(predicted_temp=24.5, target_temp=22.0, humidity=60)
print(level, label, mode)          # about 66, MEDIUM, COOL
explain(24.5, 22.0, 60)            # prints memberships, fired rules and the result
```

## Heating or cooling?

The fuzzy system decides **how strong** the HVAC works (0 to 100). The **mode** comes from the sign of the error:

- error > 0 (room will be too hot) → **COOL**
- error < 0 (room will be too cold) → **HEAT**
- label OFF → mode **OFF**

We chose this over a signed output (-100 heat … +100 cool) because the output then matches the design
exactly (OFF, LOW, MEDIUM, HIGH), and the rules stay short. The sign is a yes/no fact, so it does not need fuzzy logic.

## Variables and membership functions

### Input 1: temperature error = predicted − target (°C, range −5 to +5)

| Set | Shape | Points | Meaning |
|---|---|---|---|
| COLD | trapezoid | −5, −5, −3.5, −2 | 3.5 °C or more below target |
| COOL | triangle | −3.5, −2, −0.5 | a bit below target, most typical at −2 |
| COMFORTABLE | trapezoid | −1, −0.5, 0.5, 1 | fully comfortable within ±0.5 °C, fades out by ±1 °C |
| WARM | triangle | 0.5, 2, 3.5 | a bit above target, most typical at +2 |
| HOT | trapezoid | 2, 3.5, 5, 5 | 3.5 °C or more above target |

Errors outside −5..+5 are clipped to the edge (−7 is treated as −5, still fully COLD).

### Input 2: relative humidity (%, range 0 to 100)

| Set | Shape | Points |
|---|---|---|
| DRY | trapezoid | 0, 0, 30, 40 |
| NORMAL | triangle | 30, 45, 65 |
| HUMID | trapezoid | 45, 65, 100, 100 |

In our dataset the living-room humidity (RH_2) is mostly 38 to 43 %, so it is usually NORMAL.

### Output: HVAC level (%, range 0 to 100)

| Set | Shape | Points |
|---|---|---|
| OFF | trapezoid | 0, 0, 5, 15 |
| LOW | triangle | 5, 25, 45 |
| MEDIUM | triangle | 35, 55, 75 |
| HIGH | trapezoid | 65, 85, 100, 100 |

**Shapes.** A triangle `(a, b, c)` is 0 at a, rises to 1 at b, falls to 0 at c. A trapezoid `(a, b, c, d)`
is 0 at a, rises to 1 at b, stays 1 until c, falls to 0 at d. When a = b (or c = d) that side is open, so the
set covers everything beyond the edge. Neighbouring sets overlap, so a value can be partly in two sets
(for example +3 °C is 0.33 WARM and 0.67 HOT). That overlap is what makes the output change gradually.

## The rules, in plain words

| # | IF error is | AND humidity is | THEN level is | Why |
|---|---|---|---|---|
| R1 | COMFORTABLE | (any) | OFF | the room will be fine, save energy |
| R2 | COOL | (any) | LOW | a little cold, heat gently |
| R3 | COLD | (any) | HIGH | very cold, heat strongly |
| R4 | WARM | (any) | MEDIUM | a little warm; the sun warms the room fast, so LOW is not enough |
| R5 | HOT | (any) | HIGH | very hot, cool strongly |
| R6 | HOT | DRY | MEDIUM | dry heat feels less bad; together with R5 the level lands between MEDIUM and HIGH |

Humidity is used only when the room is very hot. At +4 °C, dry air (20 %) gives about 73 (HIGH) and normal or
humid air gives about 87 (HIGH). Heating does not change humidity much, so we kept heating rules simple.

**Changed after the comparison.** The first version had 7 rules: WARM and DRY/NORMAL → LOW, WARM and HUMID → MEDIUM,
HOT and DRY → MEDIUM, HOT and NORMAL/HUMID → HIGH. In the simulated room (see `README_comparison.md`) that cooled
too weakly on sunny mornings, which are also dry. The new rules were chosen on the validation period, and the test
period was used only to check them. We tried "WARM and HUMID → HIGH" too, but it failed the monotonic and smoothness
tests, so humidity now only matters when the room is very hot.

## How one decision is made (the 5 Mamdani steps)

Example: predicted 25 °C, target 22 °C, humidity 70 % (this is what `explain(25, 22, 70)` prints).

1. **Fuzzification.** error = +3 °C → WARM 0.33, HOT 0.67. Humidity 70 % → HUMID 1.0.
2. **Rule evaluation.** AND = min, OR = max.
   - R4: WARM = **0.33** → MEDIUM
   - R5: HOT = **0.67** → HIGH
   - R6: HOT AND DRY = min(0.67, 0) = 0, because 70 % is not dry at all.
   - All other rules have strength 0.
3. **Implication (min).** The MEDIUM triangle is cut flat at height 0.33, the HIGH trapezoid at 0.67.
4. **Aggregation (max).** The two cut shapes are joined into one shape (at each x take the higher one).
5. **Defuzzification (centroid).** The balance point of that shape: `level = Σ x·μ(x) / Σ μ(x)` over x = 0..100.
   Result: **74.5**. It belongs most to HIGH, and the error is positive, so the answer is **74.5, HIGH, COOL**.

Note: with centroid the output never reaches exactly 0 or 100. When only R1 fires the level is about 5
(the centre of the OFF shape), and when only HIGH fires it is about 87. That is normal for centroid; the
label OFF means the unit is off.

## Tests (`test_fuzzy.py`)

1. **Scenarios** with target 22 °C: on target and 0.4 °C above → OFF; −1.5 °C → LOW HEAT; −4 °C → HIGH HEAT;
   +1.5 °C normal or humid air → MEDIUM COOL; +4 °C dry → HIGH COOL (level about 73); +4 °C humid → HIGH COOL (about 87).
2. **Monotonic**: a bigger error (hot or cold side) never gives less power, at 20, 45 and 75 % humidity.
3. **Smoothness**: stepping the error by 0.05 °C or humidity by 1 % never moves the level by more than 8 points
   (the biggest jump is about 6). A crisp if/else thermostat would jump from 0 straight to 100.

## How to tune it

All numbers are at the top of `fuzzy_controller.py`: change the points in `ERROR_SETS`, `HUMIDITY_SETS`,
`LEVEL_SETS`, or add a line to `RULES`, for example `("COLD", ["HUMID"], "HIGH")`. Then run `python test_fuzzy.py`
and look at `plots/control_surface.png` to see the effect.
