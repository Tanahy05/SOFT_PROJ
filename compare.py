"""
Part 2 - Testing and evaluation: our NN + fuzzy controller vs a simple thermostat.

The dataset has no HVAC on/off log, so we cannot see what the real heating did.
Instead we use a small SIMULATED room, driven by real recorded data
(the validation and test periods), and let each controller run it.

Room model (one step = 10 minutes):

    T[t+1] = T[t] + dt * ( (T_out[t] - T[t]) / TAU    heat lost to / gained from outside
                           + gain[t]                   sun, people, devices (from real data)
                           + K * u[t] )                our HVAC

    u = HVAC power, from -1 (full cooling) to +1 (full heating), 0 = off

gain[t] is computed from the real recording so that with the HVAC off (u = 0)
the simulated room follows the real room exactly. So each controller acts on
top of what really happened in the house.

Run:   python compare.py      (needs model.json, made by train_nn.py)

Output:
    prints a results table for each period (validation, then test) for:
        no HVAC (the real room), thermostat, NN + fuzzy
    plots/compare_day.png   temperature and HVAC power over one test day
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")            # save plots to files, no window needed
import matplotlib.pyplot as plt

from data_prep import load_data, split_chronological, make_windows, LAGS
from hybrid import load_model, decide, TARGET_TEMP, T2_NOW

HERE = os.path.dirname(os.path.abspath(__file__))
PLOT_PATH = os.path.join(HERE, "plots", "compare_day.png")

# ---- simulation settings (change here) ----
DT = 10 / 60          # one step = 10 minutes, in hours
TAU = 40.0            # hours. How slowly the room follows the outside temperature.
                      # Estimated from the data: on test-period nights the real room
                      # cools at about (T2 - T_out) / 42 degrees per hour.
K = 4.0               # degrees C per hour at full HVAC power. 99% of the real
                      # 10-minute warm-ups are slower than 3.6 C/h, so full power
                      # can beat almost any sun warming.
COMFORT_BAND = 1.0    # within +-1 C of the target counts as comfortable
PLOT_DAY = "2016-05-08"

# The first LAGS inputs are the T2 history, oldest first (see FEATURE_NAMES in data_prep.py)
T2_COLS = slice(0, LAGS)


# ---------------------------------------------------------------------------
# The room
# ---------------------------------------------------------------------------

def real_gains(T2, T_out):
    """
    The extra warming (sun, people, devices) the real room got at each step,
    in degrees C per hour. Found by solving the room equation with u = 0
    for gain, using the real T2.
    """
    return (T2[1:] - T2[:-1]) / DT - (T_out[:-1] - T2[:-1]) / TAU


def room_step(T, T_out, gain, u):
    """Temperature 10 minutes later."""
    return T + DT * ((T_out - T) / TAU + gain + K * u)


# ---------------------------------------------------------------------------
# The controllers. Each takes the 16 unscaled inputs (last hour of readings)
# and returns (u, mode).
# ---------------------------------------------------------------------------

def no_hvac(x_raw):
    """Reference: never switch on. The simulated room is then the real room."""
    return 0.0, "OFF"


def thermostat(x_raw):
    """
    Fixed-threshold baseline: look only at the temperature NOW.
    More than 1 C too cold -> full heating; more than 1 C too hot -> full cooling;
    otherwise off.
    """
    error = x_raw[T2_NOW] - TARGET_TEMP
    if error < -1.0:
        return 1.0, "HEAT"
    if error > 1.0:
        return -1.0, "COOL"
    return 0.0, "OFF"


def make_nn_fuzzy():
    """
    Our hybrid system: the NN predicts 30 min ahead, the fuzzy controller picks
    the level, the on/off rule picks the mode. It remembers its last mode,
    because the on/off rule needs it.
    """
    net, scalers = load_model()
    last = {"mode": "OFF"}

    def nn_fuzzy(x_raw):
        _, level, _, mode = decide(net, scalers, x_raw, TARGET_TEMP, last["mode"])
        last["mode"] = mode
        sign = {"HEAT": 1.0, "COOL": -1.0, "OFF": 0.0}[mode]
        return sign * level / 100, mode

    return nn_fuzzy


# ---------------------------------------------------------------------------
# Running one controller on the simulated room
# ---------------------------------------------------------------------------

def load_period(name):
    """
    Real data for one period ("val" or "test"), plus the 16-input windows
    used by the controllers. The on/off rule settings were chosen on "val";
    "test" is the final check.
    """
    train_df, val_df, test_df = split_chronological(load_data())
    df = {"val": val_df, "test": test_df}[name]
    X_real, _, _, times = make_windows(df)
    T2 = df["T2"].to_numpy()
    T_out = df["T_out"].to_numpy()
    return {"X_real": X_real, "times": times, "T2": T2, "T_out": T_out,
            "gain": real_gains(T2, T_out)}


def simulate(controller, data):
    """
    Run the room for every test step with the given controller.
    All controllers start from the same real temperatures.
    Returns (temperature, u, mode), one value per step.
    """
    T_sim = data["T2"].astype(float)          # first hour = real readings (same start)
    n_steps = len(data["X_real"])
    temps, powers, modes = [], [], []

    for i in range(n_steps):
        t = i + LAGS - 1                      # row in the test data that step i is "now"

        # Same inputs as the real data, except the temperature history,
        # which must come from the SIMULATED room.
        x = data["X_real"][i].copy()
        x[T2_COLS] = T_sim[t - LAGS + 1:t + 1]

        u, mode = controller(x)
        T_sim[t + 1] = room_step(T_sim[t], data["T_out"][t], data["gain"][t], u)

        temps.append(T_sim[t])
        powers.append(u)
        modes.append(mode)

    return np.array(temps), np.array(powers), modes


def score(temps, powers, modes):
    """The four numbers we compare the controllers on."""
    distance = np.abs(temps - TARGET_TEMP)
    switches = sum(1 for a, b in zip(modes[:-1], modes[1:]) if a != b)
    return {
        "avg distance from target (C)": distance.mean(),
        "time outside +-1 C (%)": 100 * np.mean(distance > COMFORT_BAND),
        "energy (full-power hours)": np.sum(np.abs(powers)) * DT,
        "mode switches": switches,
    }


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_day(times, runs, path, day=PLOT_DAY):
    """Temperature (top) and HVAC power (bottom) for one day, all controllers."""
    day_mask = np.array([str(t)[:10] == day for t in times])
    t = times[day_mask]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    top.axhspan(TARGET_TEMP - COMFORT_BAND, TARGET_TEMP + COMFORT_BAND,
                color="green", alpha=0.1, label=f"comfort band ({TARGET_TEMP} +- {COMFORT_BAND} C)")
    colors = {"no HVAC (real room)": "gray", "thermostat": "tab:orange", "NN + fuzzy": "tab:blue"}
    for name, (temps, powers, _) in runs.items():
        style = "--" if name == "no HVAC (real room)" else "-"
        top.plot(t, temps[day_mask], style, color=colors[name], label=name)
        if name != "no HVAC (real room)":
            bottom.plot(t, powers[day_mask], color=colors[name], label=name)

    top.set_ylabel("room temperature (°C)")
    top.set_title(f"Simulated room on {day}")
    top.legend(fontsize=8)
    top.grid(alpha=0.3)
    bottom.axhline(0, color="black", linewidth=0.8)
    bottom.set_ylabel("HVAC power u\n(+ heat, - cool)")
    bottom.set_xlabel("time")
    bottom.legend(fontsize=8)
    bottom.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_period(name):
    """Run all three controllers on one period, print the table, return the runs."""
    data = load_period(name)
    controllers = {
        "no HVAC (real room)": no_hvac,
        "thermostat": thermostat,
        "NN + fuzzy": make_nn_fuzzy(),
    }
    runs = {ctl_name: simulate(ctl, data) for ctl_name, ctl in controllers.items()}

    # Sanity check: with the HVAC off the simulated room must equal the real room.
    real = data["T2"][LAGS - 1:LAGS - 1 + len(data["X_real"])]
    gap = np.max(np.abs(runs["no HVAC (real room)"][0] - real))

    start, end = str(data["times"][0])[:10], str(data["times"][-1])[:10]
    print(f"=== {name} period ({start} -> {end}), {len(data['X_real'])} steps of 10 min ===")
    print(f"sanity check - no-HVAC simulation vs real room, largest gap: {gap:.1e} C")
    scores = {ctl_name: score(*run) for ctl_name, run in runs.items()}
    print(f"{'':30s}" + "".join(f"{ctl_name:>22s}" for ctl_name in scores))
    for m in scores["thermostat"]:
        print(f"{m:30s}" + "".join(f"{s[m]:22.2f}" if isinstance(s[m], float) else f"{s[m]:22d}"
                                   for s in scores.values()))
    print()
    return data, runs


def main():
    print(f"Simulated room, target {TARGET_TEMP} C, TAU = {TAU} h, "
          f"K = {K} C/h at full power, comfort band +-{COMFORT_BAND} C\n")
    run_period("val")
    data, runs = run_period("test")
    plot_day(data["times"], runs, PLOT_PATH)
    print(f"saved plots/{os.path.basename(PLOT_PATH)}")


if __name__ == "__main__":
    main()
