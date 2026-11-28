from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ftquad.experiments.common import FIGURES, load_json  # noqa: E402
from ftquad.experiments.demos import load_log  # noqa: E402

NMPC, GEO, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
REF, MUTED, GRID, AXIS = "#898781", "#52514e", "#e1e0d9", "#c3c2b7"
CRITICAL, INK, SURFACE = "#d03b3b", "#0b0b0b", "#fcfcfb"
ROTORS = (NMPC, GEO, AQUA, YELLOW)
CTRL_COLOR = {"nmpc": NMPC, "geometric": GEO}
CTRL_LABEL = {"nmpc": "NMPC", "geometric": "Geometric SE(3)"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "lines.linewidth": 2.0,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 160, "axes.axisbelow": True,
})


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _event(ax: plt.Axes, t: float, label: str, color: str = CRITICAL, top: float = 0.97) -> None:
    ax.axvline(t, color=color, lw=1.2, ls=(0, (4, 3)))
    ax.text(t, top, f" {label}", transform=ax.get_xaxis_transform(), color=MUTED, fontsize=8.5,
            va="top")


def eskf_consistency() -> Path:
    r = load_json("eskf_consistency")
    t = np.asarray(r["t"])
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.2), sharex=False)
    panels = (
        ("nees", t, r["nees_bounds"], 15,
         f"NEES, 15 states (mean {r['nees_mean']:.1f}; {100 * r['nees_inside']:.0f}% of "
         "samples inside the 95% band)"),
        ("nis_pos", np.arange(len(r["nis_pos"])) / 50.0, r["nis_bounds"], 3,
         f"NIS, position fixes (mean {r['nis_pos_mean']:.2f}; "
         f"{100 * r['nis_pos_inside']:.0f}% inside)"),
        ("nis_mag", np.arange(len(r["nis_mag"])) / 100.0, r["nis_bounds"], 3,
         f"NIS, magnetometer (mean {r['nis_mag_mean']:.2f}; "
         f"{100 * r['nis_mag_inside']:.0f}% inside)"),
    )
    for ax, (key, tt, band, dof, title) in zip(axes, panels, strict=True):
        ax.axhspan(band[0], band[1], color=NMPC, alpha=0.12, lw=0)
        ax.axhline(dof, color=AXIS, lw=1)
        ax.plot(tt, r[key], color=NMPC, lw=1.0)
        ax.set_title(title)
        ax.set_ylim(dof * 0.6, dof * 1.4)
        ax.set_xlim(0, tt[-1])
    axes[0].text(0.995, 0.93, "shaded: 95% chi-square band for the run average",
                 transform=axes[0].transAxes, ha="right", va="top", fontsize=8.5, color=MUTED)
    axes[-1].set_xlabel("time [s]")
    fig.suptitle(f"ESKF consistency over {r['runs']} Monte Carlo runs "
                 f"(figure-eight at {r['speed']:g} m/s, wind and turbulence)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "eskf_consistency")


def margins_bode() -> Path:
    r = load_json("margins")
    w = np.asarray(r["w"])
    shown = ("x", "z", "pitch", "yaw")
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex="col")
    for col, name in enumerate(shown):
        c = r["channels"][name]
        mag, ph = np.asarray(c["mag_db"]), np.asarray(c["phase_deg"])
        ph = ph - 360.0 * np.round((ph[0] + 180.0) / 360.0)
        am, ap = axes[0, col], axes[1, col]
        am.semilogx(w, mag, color=NMPC)
        am.axhline(0, color=AXIS, lw=1)
        ap.semilogx(w, ph, color=NMPC)
        ap.axhline(-180, color=AXIS, lw=1)
        wc, wp = c["gain_crossover"], c["phase_crossover"]
        for ax in (am, ap):
            ax.axvline(wc, color=MUTED, lw=0.9, ls=(0, (2, 2)))
            ax.axvline(wp, color=MUTED, lw=0.9, ls=(0, (2, 2)))
        am.set_title(f"{name} loop")
        am.text(0.97, 0.95, f"GM {c['gain_margin_db']:.1f} dB\nPM {c['phase_margin_deg']:.1f}°",
                transform=am.transAxes, ha="right", va="top", fontsize=9)
        am.set_ylim(-80, 80)
        ap.set_ylim(-420, -60)
        ap.set_yticks([-360, -270, -180, -90])
        ap.set_xlabel("frequency [rad/s]")
        ap.set_xlim(w[0], w[-1])
    axes[0, 0].set_ylabel("|L| [dB]")
    axes[1, 0].set_ylabel("phase [deg]")
    fig.suptitle("Loop-at-a-time open-loop frequency responses at hover (other five loops "
                 "closed; y and roll mirror x and pitch)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "margins_bode")


def margins_validation() -> Path:
    r = load_json("margins")
    sweep = r["delay_sweep"]
    sub = r["subsystems"][sweep["subsystem"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
    a.axhline(0, color=AXIS, lw=1)
    a.plot(1e3 * np.asarray(sweep["delays_fine"]), sweep["predicted_rate"], color=NMPC,
           label="linear prediction, ln|z| / Ts of the oscillatory mode")
    a.plot(1e3 * np.asarray(sweep["delays"]), sweep["sim_rate"], "o", ms=8, mfc=SURFACE,
           mec=GEO, mew=2, label="nonlinear simulation (envelope fit)")
    a.axvline(1e3 * sub["delay_margin_predicted"], color=MUTED, lw=1, ls=(0, (4, 3)))
    a.text(1e3 * sub["delay_margin_predicted"], 0.04,
           f" predicted margin {1e3 * sub['delay_margin_predicted']:.1f} ms\n"
           f" simulated onset {1e3 * sub['delay_margin_sim']:.1f} ms",
           transform=a.get_xaxis_transform(), fontsize=9, color=MUTED)
    a.set_xlabel("delay added to the controller output [ms]")
    a.set_ylabel("growth rate of the oscillation [1/s]")
    a.set_title(f"Delay margin, {sweep['subsystem']} loop (pitch / x)")
    a.legend(loc="upper left")

    names = list(r["channels"])
    pred = [r["channels"][n]["gain_margin_exact_db"] for n in names]
    sim = [r["channels"][n]["gain_margin_sim_db"] for n in names]
    y = np.arange(len(names))
    b.barh(y + 0.19, pred, height=0.34, color=NMPC, label="predicted")
    b.barh(y - 0.19, sim, height=0.34, color=GEO, label="simulated onset")
    for yi, p, s in zip(y, pred, sim, strict=True):
        b.text(max(p, s) + 0.6, yi, f"{p:.2f} / {s:.2f} dB", va="center", fontsize=8.5,
               color=MUTED)
    b.set_yticks(y, names)
    b.invert_yaxis()
    b.set_xlim(0, max(pred) + 13)
    b.set_xlabel("gain margin [dB]")
    b.set_title("Gain margin per loop")
    b.grid(axis="y", visible=False)
    b.legend(loc="upper right")
    fig.tight_layout()
    return _save(fig, "margins_validation")


def benchmark_figure_eight() -> Path:
    rows = load_json("benchmark")["rows"]
    conditions = (("nominal", "Nominal"), ("wind", "Wind 4.5 m/s + turbulence"),
                  ("mismatch", "Mass +20%, drag +50%"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (cond, title) in zip(axes, conditions, strict=True):
        for ctrl in ("geometric", "nmpc"):
            for fb, ls in (("ekf", "-"), ("truth", (0, (3, 2)))):
                sel = sorted((float(r["traj"].split("-")[1]), r["rmse"]) for r in rows
                             if r["traj"].startswith("fig8") and r["condition"] == cond
                             and r["controller"] == ctrl and r["feedback"] == fb)
                v, e = zip(*sel, strict=True)
                ax.plot(v, 100 * np.asarray(e), ls=ls, color=CTRL_COLOR[ctrl], marker="o",
                        ms=5 if fb == "ekf" else 0,
                        label=f"{CTRL_LABEL[ctrl]}, {'EKF' if fb == 'ekf' else 'true-state'} "
                              "feedback")
                if fb == "ekf":
                    ax.annotate(f"{100 * e[-1]:.0f} cm", (v[-1], 100 * e[-1]),
                                textcoords="offset points", xytext=(6, -3), fontsize=9)
        ax.set_title(title)
        ax.set_xlabel("peak speed on the figure-eight [m/s]")
        ax.set_xlim(3.5, 13.6)
    top = 100 * max(r["rmse"] for r in rows if r["traj"].startswith("fig8"))
    axes[0].set_ylim(0, 1.08 * top)
    axes[0].set_ylabel("position RMSE [cm]")
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, "benchmark_figure_eight")


def race_lap() -> Path:
    logs = {"geometric": load_log("race_geometric"), "nmpc": load_log("race_nmpc")}
    ref = logs["nmpc"]["ref_p"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    a.plot(ref[:, 0], ref[:, 1], color=REF, lw=1.2, ls=(0, (4, 2)), label="reference")
    for ctrl, log in logs.items():
        a.plot(log["x"][:, 0], log["x"][:, 1], color=CTRL_COLOR[ctrl], label=CTRL_LABEL[ctrl])
    from ftquad.trajectory.library import RACE_GATES
    a.plot(RACE_GATES[:, 0], RACE_GATES[:, 1], "s", ms=7, mfc=SURFACE, mec=INK, mew=1.5,
           label="gates")
    a.set_aspect("equal")
    a.set_xlabel("x [m]")
    a.set_ylabel("y [m]")
    a.set_title("Race lap, top view (EKF feedback, nominal conditions)")
    a.legend(loc="upper center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.14))
    for ctrl, log in logs.items():
        err = np.linalg.norm(log["x"][:, 0:3] - log["ref_p"], axis=1)
        rmse = np.sqrt(np.mean(err**2))
        b.plot(log["t"], 100 * err, color=CTRL_COLOR[ctrl],
               label=f"{CTRL_LABEL[ctrl]}: RMSE {100 * rmse:.0f} cm, max {100 * err.max():.0f} cm")
    speed = np.linalg.norm(logs["nmpc"]["x"][:, 3:6], axis=1)
    b.set_title(f"Position error (peak {speed.max():.1f} m/s, "
                f"{logs['nmpc']['g_load'].max():.1f} g)")
    b.set_xlabel("time [s]")
    b.set_ylabel("position error [cm]")
    b.set_ylim(0, None)
    b.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, "race_lap")


def nmpc_timing() -> Path:
    r = load_json("nmpc_timing")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    bins = np.logspace(np.log10(0.05), np.log10(max(12.0, r["all"]["max"] * 1.1)), 70)
    ax.hist(r["samples_race_ms"], bins=bins, color=NMPC, alpha=0.9, label="race lap")
    ax.hist(r["samples_failure_ms"], bins=bins, color=GEO, alpha=0.75,
            label="after a rotor failure")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for value, label in ((r["modelled_delay_ms"], "modelled delay"),
                         (r["control_period_ms"], "control period")):
        ax.axvline(value, color=MUTED, lw=1.2, ls=(0, (4, 3)))
        ax.text(value, 0.97, f" {label}\n {value:g} ms", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8.5, color=MUTED)
    a = r["all"]
    ax.set_title(f"NMPC solve time per control step: mean {a['mean']:.2f} ms, "
                 f"p99 {a['p99']:.2f} ms, max {a['max']:.2f} ms (n = {a['n']})")
    ax.set_xlabel("wall time of one RTI step, including reference lookup [ms]")
    ax.set_ylabel("control steps")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9))
    fig.tight_layout()
    return _save(fig, "nmpc_timing")


def relaxed_hover() -> Path:
    r = load_json("relaxed_hover")
    rho = np.asarray(r["rho"])
    d, s = r["design"], r["simulated"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 3.9))
    a.plot(rho, r["spin"], color=NMPC)
    a.axhline(r["gyro_range"], color=CRITICAL, lw=1.2, ls=(0, (4, 3)))
    a.text(rho[-1], r["gyro_range"] + 0.5, "gyro range, 2000 deg/s", ha="right", fontsize=8.5,
           color=MUTED)
    a.set_ylabel("spin rate |w| [rad/s]")
    a.set_title("Spin rate")
    b.plot(rho, r["tilt_deg"], color=NMPC)
    b.set_ylabel("primary-axis tilt from thrust axis [deg]")
    b.set_title("Tilt of the spin axis")
    c.plot(rho, r["thrust_adjacent"], color=NMPC, label="adjacent rotors (each)")
    c.plot(rho, r["thrust_opposite"], color=GEO, label="opposite rotor")
    c.set_ylabel("rotor thrust [N]")
    c.set_title("Rotor thrusts")
    c.legend(loc="center right", fontsize=8.5)
    for ax, key, offset in ((a, "spin", (14, 12)), (b, "tilt_deg", (16, -46))):
        ax.plot(d["rho"], d[key], "o", ms=9, mfc=SURFACE, mec=INK, mew=1.8)
        ax.annotate(f"design point\npredicted {d[key]:.1f}\nNMPC in sim {s[key]:.1f}",
                    (d["rho"], d[key]), textcoords="offset points", xytext=offset, fontsize=8.5)
    for ax in (a, b, c):
        ax.set_xlabel("rho = opposite-rotor thrust / adjacent-rotor thrust")
        ax.set_xlim(0, rho[-1])
    fig.suptitle("Relaxed hover after losing one rotor (truth-model equilibrium)", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "relaxed_hover")


def _failure_panels(name: str, title: str, window: tuple[float, float]) -> Path:
    log = load_log(name)
    t, tf, td = log["t"], float(log["fail_time"]), float(log["detect_time"])
    m = (t >= tf + window[0]) & (t <= tf + window[1])
    tt = t[m] - tf
    fig, axes = plt.subplots(4, 1, figsize=(9.5, 9), sharex=True)
    err = np.linalg.norm(log["x"][:, 0:3] - log["ref_p"], axis=1)
    est = np.linalg.norm(log["x"][:, 0:3] - log["est_p"], axis=1)
    axes[0].plot(tt, 100 * err[m], color=NMPC, label="deviation from reference")
    axes[0].plot(tt, 100 * est[m], color=GEO, label="EKF position error")
    axes[0].set_ylabel("[cm]")
    axes[0].set_title("Position")
    axes[0].legend(loc="upper right", fontsize=8.5)
    for i, lab in enumerate(("p (roll)", "q (pitch)", "r (yaw)")):
        axes[1].plot(tt, log["x"][m, 10 + i], color=ROTORS[i], label=lab)
    axes[1].set_ylabel("[rad/s]")
    axes[1].set_title("Body rates")
    axes[1].legend(loc="center right", fontsize=8.5)
    rotor = int(log["fail_rotor"])
    for i in range(4):
        axes[2].plot(tt, log["thrust"][m, i], color=ROTORS[i], lw=1.6,
                     label=f"rotor {i}" + (" (lost)" if i == rotor else ""))
    axes[2].set_ylabel("[N]")
    axes[2].set_title("Rotor thrusts")
    axes[2].legend(loc="upper right", ncol=4, fontsize=8.5)
    for i in range(4):
        axes[3].plot(tt, log["fdi_deficit"][m, i], color=ROTORS[i], lw=1.6)
    axes[3].set_ylabel("[N]")
    axes[3].set_title("FDI: single-fault thrust-deficit estimate per rotor (frozen once declared)")
    axes[3].set_xlabel("time since failure [s]")
    for ax in axes:
        ax.axvline(0.0, color=CRITICAL, lw=1.2, ls=(0, (4, 3)))
        ax.axvline(td - tf, color=MUTED, lw=1.0, ls=(0, (2, 2)))
        ax.set_xlim(window)
    axes[0].text(0.0, 0.97, " rotor lost", transform=axes[0].get_xaxis_transform(), va="top",
                 fontsize=8.5, color=MUTED, ha="right")
    axes[0].text(td - tf, 0.80, f" declared after {1e3 * (td - tf):.0f} ms",
                 transform=axes[0].get_xaxis_transform(), va="top", fontsize=8.5, color=MUTED)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, name)


def failure_hover() -> Path:
    return _failure_panels("hover_failure", "Rotor failure in hover: detection, recovery and "
                           "position hold while spinning", (-0.3, 3.0))


def failure_speed() -> Path:
    log = load_log("speed_failure")
    t, tf = log["t"], float(log["fail_time"])
    i0 = int(np.searchsorted(t, tf))
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
    a.plot(log["x"][:i0, 0], log["x"][:i0, 1], color=NMPC, label="four rotors")
    a.plot(log["x"][i0:, 0], log["x"][i0:, 1], color=GEO, label="three rotors, spinning")
    a.plot(log["ref_p"][i0:, 0], log["ref_p"][i0:, 1], color=REF, lw=1.2, ls=(0, (4, 2)),
           label="stop / return reference")
    a.plot(*log["x"][i0, 0:2], "X", ms=11, color=CRITICAL)
    a.annotate("rotor lost", log["x"][i0, 0:2], textcoords="offset points", xytext=(10, 8),
               fontsize=9)
    a.plot(*log["x"][-1, 0:2], "v", ms=9, mfc=SURFACE, mec=INK, mew=1.6)
    a.annotate("touchdown", log["x"][-1, 0:2], textcoords="offset points", xytext=(10, -12),
               fontsize=9)
    a.set_aspect("equal")
    a.set_xlabel("x [m]")
    a.set_ylabel("y [m]")
    a.set_title("Top view")
    a.legend(loc="upper center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.16))
    speed = np.linalg.norm(log["x"][:, 3:6], axis=1)
    b.plot(t, speed, color=NMPC, label="speed [m/s]")
    b.plot(t, log["x"][:, 2], color=AQUA, label="altitude [m]")
    b.plot(t, np.abs(log["x"][:, 12]) / 10.0, color=YELLOW, label="|yaw rate| / 10 [rad/s]")
    b.axvline(tf, color=CRITICAL, lw=1.2, ls=(0, (4, 3)))
    b.text(tf, 0.97, " rotor lost", transform=b.get_xaxis_transform(), va="top", fontsize=8.5,
           color=MUTED)
    b.set_xlabel("time [s]")
    b.set_title(f"Failure at {speed[i0]:.1f} m/s, stop, return and land")
    b.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, "failure_speed")


def failure_monte_carlo() -> Path:
    r = load_json("failure_monte_carlo")
    rows, s = r["rows"], r["summary"]
    ok = np.array([x["landed"] for x in rows])
    speed = np.array([x["speed_at_failure"] for x in rows])
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.3))
    delays = 1e3 * np.array([x["detection_delay"] for x in rows
                             if x["detection_delay"] is not None])
    a.hist(np.clip(delays, 0, 100), bins=np.arange(0, 104, 4), color=NMPC)
    a.set_xlabel("detection delay [ms] (last bin: 100 ms and above)")
    a.set_ylabel("cases")
    d = s["detection_delay_ms"]
    a.set_title(f"FDI delay: median {d['p50']:.0f} ms, p99 {d['p99']:.0f} ms")

    tilt = np.array([x["tilt_at_failure"] for x in rows])
    b.scatter(speed[ok], tilt[ok], s=14, color=NMPC, alpha=0.7, lw=0,
              label=f"recovered and landed ({ok.sum()})")
    b.scatter(speed[~ok], tilt[~ok], s=46, marker="X", color=CRITICAL, lw=0,
              label=f"ground strike ({(~ok).sum()})")
    b.set_xlabel("speed at failure [m/s]")
    b.set_ylabel("tilt at failure [deg]")
    b.set_title(f"Outcome of {s['runs']} random failures")
    b.legend(loc="upper left", fontsize=8.5)

    labels = [f"{lo}-{hi}" for lo, hi in (x["range"] for x in r["by_speed"])]
    rate = [100 * x["landed"] / x["n"] for x in r["by_speed"]]
    bars = c.bar(labels, rate, color=NMPC, width=0.62)
    for bar, x in zip(bars, r["by_speed"], strict=True):
        c.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
               f"{x['landed']}/{x['n']}", ha="center", fontsize=9)
    c.set_ylim(0, 112)
    c.set_xlabel("speed at failure [m/s]")
    c.set_ylabel("landed safely [%]")
    c.set_title(f"Success by speed (overall {100 * s['success_rate']:.1f}%)")
    c.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, "failure_monte_carlo")


FIGURE_BUILDERS = (eskf_consistency, margins_bode, margins_validation, benchmark_figure_eight,
                   race_lap, nmpc_timing, relaxed_hover, failure_hover, failure_speed,
                   failure_monte_carlo)


def make_all() -> list[Path]:
    return [build() for build in FIGURE_BUILDERS]
