"""
Tests and plots for the fuzzy HVAC controller.

Run from the soft_computing_project folder:
    python test_fuzzy.py

It checks hot, cold and comfortable scenarios, checks that the output changes
smoothly, and saves PNG plots in the plots/ folder.
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")            # draw to files, no window needed
import matplotlib.pyplot as plt

from fuzzy_controller import (control, explain, ERROR_SETS, HUMIDITY_SETS, LEVEL_SETS,
                              ERROR_RANGE, HUMIDITY_RANGE, LEVEL_RANGE)

PLOT_DIR = "plots"
TARGET = 22.0                    # target temperature used in the tests


# ---------------------------------------------------------------------------
# 1. Scenario tests: (name, predicted temp, humidity, expected label, expected mode)
# ---------------------------------------------------------------------------

SCENARIOS = [
    ("comfortable, exactly on target",   22.0, 45, "OFF",    "OFF"),
    ("comfortable, 0.4 C above",         22.4, 45, "OFF",    "OFF"),
    ("slightly cold (-1.5 C)",           20.5, 45, "LOW",    "HEAT"),
    ("very cold (-4 C)",                 18.0, 45, "HIGH",   "HEAT"),
    ("slightly hot (+1.5 C), normal air", 23.5, 45, "MEDIUM", "COOL"),
    ("slightly hot (+1.5 C), humid air", 23.5, 75, "MEDIUM", "COOL"),
    ("very hot (+4 C), dry air",         26.0, 20, "HIGH",   "COOL"),
    ("very hot (+4 C), humid air",       26.0, 75, "HIGH",   "COOL"),
]


def test_scenarios():
    print("Scenario tests (target = 22 C)")
    failures = 0
    for name, temp, hum, want_label, want_mode in SCENARIOS:
        level, label, mode = control(temp, TARGET, hum)
        ok = (label == want_label and mode == want_mode)
        failures += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:36s} -> level {level:5.1f}  {label:6s} {mode}"
              + ("" if ok else f"   (expected {want_label} {want_mode})"))
    return failures


def test_symmetry_and_order():
    """More error (in either direction) must never give less power."""
    print("Monotonic test: bigger error -> equal or more power")
    errors = np.linspace(0, 5, 101)
    failures = 0
    for hum in (20, 45, 75):
        hot = [control(TARGET + e, TARGET, hum)[0] for e in errors]
        cold = [control(TARGET - e, TARGET, hum)[0] for e in errors]
        for name, levels in (("hot side", hot), ("cold side", cold)):
            ok = np.all(np.diff(levels) >= -1e-6)
            failures += not ok
            print(f"  [{'PASS' if ok else 'FAIL'}] humidity {hum:3d} %, {name}")
    return failures


def test_smoothness(max_jump=8.0):
    """A small change in input (0.05 C or 1 % humidity) must not make the level jump.
    (A crisp if/else controller would jump straight from 0 to 100 here.)"""
    print(f"Smoothness test: no jump bigger than {max_jump} per small input step")
    failures = 0
    errors = np.arange(-5, 5.0001, 0.05)
    for hum in (20, 45, 75):
        levels = np.array([control(TARGET + e, TARGET, hum)[0] for e in errors])
        jump = np.abs(np.diff(levels)).max()
        ok = jump <= max_jump
        failures += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] along error, humidity {hum:3d} %: biggest jump {jump:.2f}")
    hums = np.arange(0, 100.0001, 1.0)
    for e in (1.5, 4.0):
        levels = np.array([control(TARGET + e, TARGET, h)[0] for h in hums])
        jump = np.abs(np.diff(levels)).max()
        ok = jump <= max_jump
        failures += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] along humidity, error {e:+.1f} C: biggest jump {jump:.2f}")
    return failures


# ---------------------------------------------------------------------------
# 2. Plots
# ---------------------------------------------------------------------------

def plot_memberships():
    fig, axes = plt.subplots(3, 1, figsize=(8, 9))
    for ax, sets, (lo, hi), title in [
        (axes[0], ERROR_SETS, ERROR_RANGE, "Input 1: temperature error (predicted - target), C"),
        (axes[1], HUMIDITY_SETS, HUMIDITY_RANGE, "Input 2: relative humidity, %"),
        (axes[2], LEVEL_SETS, LEVEL_RANGE, "Output: HVAC level, %"),
    ]:
        x = np.linspace(lo, hi, 501)
        for name, (func, params) in sets.items():
            ax.plot(x, func(x, *params), linewidth=2, label=name)
        ax.set_title(title)
        ax.set_ylabel("membership")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(loc="center right", fontsize=8)
    fig.tight_layout()
    path = os.path.join(PLOT_DIR, "membership_functions.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_surface():
    errors = np.linspace(-5, 5, 61)
    hums = np.linspace(0, 100, 51)
    E, H = np.meshgrid(errors, hums)
    L = np.array([[control(TARGET + e, TARGET, h)[0] for e in errors] for h in hums])

    fig = plt.figure(figsize=(12, 5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.plot_surface(E, H, L, cmap="viridis", edgecolor="none")
    ax3d.set_xlabel("error (C)")
    ax3d.set_ylabel("humidity (%)")
    ax3d.set_zlabel("HVAC level (%)")
    ax3d.set_title("Control surface")

    ax2 = fig.add_subplot(1, 2, 2)
    for hum in (20, 45, 75):
        ax2.plot(errors, [control(TARGET + e, TARGET, hum)[0] for e in errors], label=f"humidity {hum} %")
    ax2.axvspan(-5, 0, color="tab:red", alpha=0.06)
    ax2.axvspan(0, 5, color="tab:blue", alpha=0.06)
    ax2.text(-4.8, 95, "HEAT", color="tab:red")
    ax2.text(4.0, 95, "COOL", color="tab:blue")
    ax2.set_xlabel("error = predicted - target (C)")
    ax2.set_ylabel("HVAC level (%)")
    ax2.set_ylim(0, 100)
    ax2.set_title("Slices of the surface")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    path = os.path.join(PLOT_DIR, "control_surface.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


if __name__ == "__main__":
    os.makedirs(PLOT_DIR, exist_ok=True)
    failures = test_scenarios()
    failures += test_symmetry_and_order()
    failures += test_smoothness()
    print("Saved", plot_memberships())
    print("Saved", plot_surface())
    print("\nStep-by-step example:")
    explain(25.0, TARGET, 70)
    print("\nALL TESTS PASSED" if failures == 0 else f"\n{failures} TEST(S) FAILED")
