"""
Part 2 - Fuzzy logic: a small Mamdani fuzzy controller for the HVAC unit.

It is written by hand with NumPy only (no fuzzy library), so every step can be
read and explained:

    1. Fuzzification  : turn crisp inputs into membership degrees (0..1)
    2. Rule evaluation: AND = min, OR = max
    3. Implication    : cut (clip) each rule's output set at the rule's strength (min)
    4. Aggregation    : join all clipped output sets with max
    5. Defuzzification: centroid (centre of gravity) of the joined shape -> one number

Inputs
    error    = predicted_temp - target_temp   (degrees C, used range -5 .. +5)
               negative -> room will be too cold, positive -> room will be too hot
    humidity = relative humidity               (percent, 0 .. 100)

Output
    level    = how hard the HVAC unit works    (0 .. 100 %)
               labels OFF, LOW, MEDIUM, HIGH

Heating or cooling?
    The fuzzy system decides HOW STRONG the HVAC works (0..100).
    The MODE is decided by the sign of the error, which is the obvious part:
        error > 0 (too hot)  -> COOL
        error < 0 (too cold) -> HEAT
    Keeping the two apart keeps the output simple (0..100 with four labels)
    and keeps the rules short.

Main function
    control(predicted_temp, target_temp, humidity) -> (level, label, mode)
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. Membership function shapes
# ---------------------------------------------------------------------------

def trimf(x, a, b, c):
    """Triangle: 0 at a, rises to 1 at b, falls back to 0 at c."""
    x = np.asarray(x, dtype=float)
    left = (x - a) / (b - a) if b != a else (x >= a).astype(float)
    right = (c - x) / (c - b) if c != b else (x <= c).astype(float)
    return np.clip(np.minimum(left, right), 0.0, 1.0)


def trapmf(x, a, b, c, d):
    """Trapezoid: 0 at a, rises to 1 at b, stays 1 until c, falls to 0 at d.
    If a == b (or c == d) that side is vertical, so the set is 'open' at that end."""
    x = np.asarray(x, dtype=float)
    left = (x - a) / (b - a) if b != a else (x >= a).astype(float)
    right = (d - x) / (d - c) if d != c else (x <= d).astype(float)
    return np.clip(np.minimum(np.minimum(left, 1.0), right), 0.0, 1.0)


# ---------------------------------------------------------------------------
# 2. Linguistic variables: ranges and fuzzy sets
#    Each set is (shape function, parameters). Change numbers here to tune.
# ---------------------------------------------------------------------------

ERROR_RANGE = (-5.0, 5.0)        # degrees C
HUMIDITY_RANGE = (0.0, 100.0)    # percent
LEVEL_RANGE = (0.0, 100.0)       # percent of HVAC power

ERROR_SETS = {
    "COLD":        (trapmf, (-5, -5, -3.5, -2)),  # 3.5 C or more below target
    "COOL":        (trimf,  (-3.5, -2, -0.5)),    # a bit below target (peak at -2 C)
    "COMFORTABLE": (trapmf, (-1, -0.5, 0.5, 1)),  # within 0.5 C fully comfortable, fades out by 1 C
    "WARM":        (trimf,  (0.5, 2, 3.5)),       # a bit above target (peak at +2 C)
    "HOT":         (trapmf, (2, 3.5, 5, 5)),      # 3.5 C or more above target
}

HUMIDITY_SETS = {
    "DRY":    (trapmf, (0, 0, 30, 40)),
    "NORMAL": (trimf,  (30, 45, 65)),
    "HUMID":  (trapmf, (45, 65, 100, 100)),
}

LEVEL_SETS = {
    "OFF":    (trapmf, (0, 0, 5, 15)),
    "LOW":    (trimf,  (5, 25, 45)),
    "MEDIUM": (trimf,  (35, 55, 75)),
    "HIGH":   (trapmf, (65, 85, 100, 100)),
}


# ---------------------------------------------------------------------------
# 3. Rule base (IF ... THEN ...)
#    Each rule: (error set, list of allowed humidity sets or None, output set)
#    A list of humidity sets means "humidity is A OR B" (OR = max).
#    None means humidity does not matter for this rule.
#    The error part and the humidity part are joined with AND (= min).
# ---------------------------------------------------------------------------

RULES = [
    # R1: temperature is fine -> switch off (save energy)
    ("COMFORTABLE", None,                "OFF"),
    # R2: a little cold -> heat gently
    ("COOL",        None,                "LOW"),
    # R3: very cold -> heat strongly
    ("COLD",        None,                "HIGH"),
    # R4: a little warm and the air is not humid -> cool gently
    ("WARM",        ["DRY", "NORMAL"],   "LOW"),
    # R5: a little warm and humid (feels hotter, AC also removes moisture) -> cool more
    ("WARM",        ["HUMID"],           "MEDIUM"),
    # R6: very hot but dry (dry heat feels less bad) -> medium cooling
    ("HOT",         ["DRY"],             "MEDIUM"),
    # R7: very hot and normal or humid air -> cool strongly
    ("HOT",         ["NORMAL", "HUMID"], "HIGH"),
]


# ---------------------------------------------------------------------------
# 4. The inference steps
# ---------------------------------------------------------------------------

def fuzzify(value, sets):
    """Return {set name: membership degree} for one crisp value."""
    return {name: float(func(value, *params)) for name, (func, params) in sets.items()}


def evaluate_rules(error_degrees, humidity_degrees):
    """Return a list of (output set, firing strength) for every rule."""
    results = []
    for error_set, humidity_sets, output_set in RULES:
        strength = error_degrees[error_set]
        if humidity_sets is not None:
            humidity_part = max(humidity_degrees[h] for h in humidity_sets)   # OR = max
            strength = min(strength, humidity_part)                          # AND = min
        results.append((output_set, strength))
    return results


# Points of the output universe used to draw shapes and compute the centroid.
LEVEL_X = np.linspace(LEVEL_RANGE[0], LEVEL_RANGE[1], 1001)


def aggregate(rule_results):
    """Clip each rule's output set at its strength (min) and join them (max)."""
    combined = np.zeros_like(LEVEL_X)
    for output_set, strength in rule_results:
        func, params = LEVEL_SETS[output_set]
        clipped = np.minimum(strength, func(LEVEL_X, *params))   # implication = min
        combined = np.maximum(combined, clipped)                   # aggregation = max
    return combined


def defuzzify(combined):
    """Centroid: the x position where the combined shape would balance."""
    area = combined.sum()
    if area == 0:            # no rule fired (cannot happen inside the ranges)
        return 0.0
    return float((LEVEL_X * combined).sum() / area)


def level_label(level):
    """Name of the output set the crisp level belongs to most."""
    degrees = fuzzify(level, LEVEL_SETS)
    return max(degrees, key=degrees.get)


# ---------------------------------------------------------------------------
# 5. Public function
# ---------------------------------------------------------------------------

def control(predicted_temp, target_temp, humidity=45.0):
    """
    Decide the HVAC action.

    predicted_temp : temperature the neural network predicts (C)
    target_temp    : temperature the user wants (C)
    humidity       : current relative humidity (%), default 45 (normal)

    Returns (level, label, mode)
        level : 0..100, how hard the unit should work
        label : "OFF", "LOW", "MEDIUM" or "HIGH"
        mode  : "HEAT", "COOL" or "OFF"
    """
    error = predicted_temp - target_temp
    # keep inputs inside the ranges the sets are defined on
    error = float(np.clip(error, *ERROR_RANGE))
    humidity = float(np.clip(humidity, *HUMIDITY_RANGE))

    error_degrees = fuzzify(error, ERROR_SETS)
    humidity_degrees = fuzzify(humidity, HUMIDITY_SETS)
    rule_results = evaluate_rules(error_degrees, humidity_degrees)
    level = defuzzify(aggregate(rule_results))
    label = level_label(level)

    if label == "OFF":
        mode = "OFF"
    elif error > 0:
        mode = "COOL"
    else:
        mode = "HEAT"
    return level, label, mode


def explain(predicted_temp, target_temp, humidity=45.0):
    """Print every step for one input (useful in the discussion / report)."""
    error = float(np.clip(predicted_temp - target_temp, *ERROR_RANGE))
    hum = float(np.clip(humidity, *HUMIDITY_RANGE))
    e_deg = fuzzify(error, ERROR_SETS)
    h_deg = fuzzify(hum, HUMIDITY_SETS)
    print(f"error = {predicted_temp} - {target_temp} = {error:+.2f} C, humidity = {hum:.0f} %")
    print("  error memberships   :", {k: round(v, 2) for k, v in e_deg.items() if v > 0})
    print("  humidity memberships:", {k: round(v, 2) for k, v in h_deg.items() if v > 0})
    for i, ((e_set, h_sets, out), (_, s)) in enumerate(zip(RULES, evaluate_rules(e_deg, h_deg)), 1):
        if s > 0:
            cond = f"error is {e_set}" + (f" AND humidity is {' or '.join(h_sets)}" if h_sets else "")
            print(f"  R{i}: IF {cond} THEN {out}  -> strength {s:.2f}")
    level, label, mode = control(predicted_temp, target_temp, humidity)
    print(f"  result: level {level:.1f} -> {label}, mode {mode}")


if __name__ == "__main__":
    explain(26.0, 22.0, 70)
    explain(21.0, 22.0, 40)
    explain(22.2, 22.0, 40)
