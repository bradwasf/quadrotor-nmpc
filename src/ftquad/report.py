from __future__ import annotations

from pathlib import Path

from ftquad.experiments.common import ROOT, load_json

DOC = ROOT / "docs" / "results.md"
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def _table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def _cm(x: float) -> str:
    return f"{100 * x:.1f}"


def _bench(rows: list[dict], traj: str, cond: str, ctrl: str, fb: str) -> dict:
    return next(r for r in rows if r["traj"] == traj and r["condition"] == cond
                and r["controller"] == ctrl and r["feedback"] == fb)


def headline() -> str:
    b, mc, fa = load_json("benchmark"), load_json("failure_monte_carlo"), load_json(
        "fdi_false_alarms")
    t, m, e, d = (load_json("nmpc_timing"), load_json("margins"), load_json("eskf_consistency"),
                  load_json("demos"))
    s = mc["summary"]
    race_n = _bench(b["rows"], "race", "nominal", "nmpc", "ekf")
    race_g = _bench(b["rows"], "race", "nominal", "geometric", "ekf")
    lon = m["subsystems"]["longitudinal"]
    low = [x for x in mc["by_speed"] if x["range"][1] <= 8]
    high = [x for x in mc["by_speed"] if x["range"][0] >= 8]
    gm_err = max(abs(c["gain_margin_error_db"]) for c in m["channels"].values())
    rows = [
        ["Race lap, 8 gates, EKF feedback",
         f"peak {d['race_nmpc']['v_max']:.1f} m/s, {d['race_nmpc']['g_max']:.1f} g; position "
         f"RMSE **{_cm(race_n['rmse'])} cm** (NMPC) vs {_cm(race_g['rmse'])} cm (geometric)"],
        ["NMPC solve time (100 Hz loop)",
         f"mean **{t['all']['mean']:.2f} ms**, p99 {t['all']['p99']:.2f} ms, max "
         f"{t['all']['max']:.2f} ms over {t['all']['n']} steps"],
        ["Rotor-failure Monte Carlo",
         f"**{s['landed']} / {s['runs']}** ({100 * s['success_rate']:.1f}%) recovered and "
         f"landed; {sum(x['landed'] for x in low)} / {sum(x['n'] for x in low)} below 8 m/s, "
         f"{sum(x['landed'] for x in high)} / {sum(x['n'] for x in high)} at 8 to "
         f"{s['max_speed_at_failure']:.0f} m/s"],
        ["Fault detection without RPM feedback",
         f"{s['isolated']} / {s['runs']} correct rotor; delay median "
         f"**{s['detection_delay_ms']['p50']:.0f} ms**, p99 {s['detection_delay_ms']['p99']:.0f} "
         f"ms; {fa['false_alarms']} false alarms in {60 * fa['flight_hours']:.0f} min of "
         "turbulent, mismatched flight"],
        ["Hover failure demo",
         f"max deviation {_cm(d['hover_failure']['max_deviation'])} cm, altitude loss "
         f"{_cm(d['hover_failure']['altitude_loss'])} cm, touchdown at "
         f"{d['hover_failure']['touchdown_speed']:.2f} m/s"],
        ["Analysis vs simulation",
         f"predicted delay margin {1e3 * lon['delay_margin_predicted']:.1f} ms, instability "
         f"onset in nonlinear sim {1e3 * lon['delay_margin_sim']:.1f} ms "
         f"({abs(lon['error_pct']):.1f}% apart); six gain margins within {gm_err:.2f} dB"],
        ["ESKF consistency",
         f"NEES {e['nees_mean']:.1f} (ideal 15), NIS {e['nis_pos_mean']:.2f} / "
         f"{e['nis_mag_mean']:.2f} (ideal 3) over {e['runs']} runs; position RMSE "
         f"{_cm(e['pos_rmse'])} cm"],
    ]
    return _table(["Result", "Measured"], rows) + "\n\n" + _monte_carlo_note(mc)


def _monte_carlo_note(mc: dict) -> str:
    rows = mc["rows"]
    lost = [r for r in rows if not r["landed"]]
    if not lost:
        return "Every Monte Carlo case was recovered."
    tilt = [r["tilt_at_failure"] for r in lost]
    safe = int(min(tilt) // 10 * 10)
    below = [r for r in rows if r["tilt_at_failure"] < safe]
    return (f"Where the Monte Carlo losses are: all {len(below)} failures at less than "
            f"{safe} deg of bank were recovered. Each of the {len(lost)} losses is a ground "
            f"strike {min(r['duration'] for r in lost):.1f} to "
            f"{max(r['duration'] for r in lost):.1f} s after a failure at "
            f"{min(tilt):.0f} to {max(tilt):.0f} deg of bank and "
            f"{min(r['speed_at_failure'] for r in lost):.1f} to "
            f"{max(r['speed_at_failure'] for r in lost):.1f} m/s, flying 2 to 3 m above the "
            "ground.")


def _benchmark_section(b: dict) -> str:
    rows = b["rows"]
    trajs = [f"fig8-{v:g}" for v in b["fig8_speeds"]] + ["race"]
    label = {"nominal": "nominal", "wind": "wind + turbulence", "mismatch": "mass +20%, drag +50%"}
    parts = []
    for fb, title in (("ekf", "Closed loop on the EKF estimate (headline)"),
                      ("truth", "Closed loop on the true state (control error only)")):
        table = []
        for traj in trajs:
            for cond in ("nominal", "wind", "mismatch"):
                g, n = (_bench(rows, traj, cond, c, fb) for c in ("geometric", "nmpc"))
                name = "race lap" if traj == "race" else f"figure-8, {traj.split('-')[1]} m/s"
                table.append([
                    name, label[cond],
                    f"{_cm(g['rmse'])} / **{_cm(n['rmse'])}**",
                    f"{_cm(g['max_err'])} / {_cm(n['max_err'])}",
                    f"{g['effort']:.0f} / {n['effort']:.0f}",
                    f"{100 * g['sat_frac']:.1f} / {100 * n['sat_frac']:.1f}",
                    f"{_cm(n['est_rmse'])}" if fb == "ekf" else "0",
                    ("geometric crashed" if g["crashed"] else "") + (
                        " NMPC crashed" if n["crashed"] else ""),
                ])
        parts.append(f"### {title}\n\nEach cell is geometric / NMPC.\n\n" + _table(
            ["Trajectory", "Condition", "RMSE [cm]", "Max error [cm]", "Effort [N²]",
             "Saturated [%]", "EKF RMSE [cm]", "Notes"], table))
    return "\n\n".join(parts)


def results_markdown() -> str:
    e, m, b, t = (load_json("eskf_consistency"), load_json("margins"), load_json("benchmark"),
                  load_json("nmpc_timing"))
    rh, mc, fa, d = (load_json("relaxed_hover"), load_json("failure_monte_carlo"),
                     load_json("fdi_false_alarms"), load_json("demos"))
    s = mc["summary"]
    out = ["# Results", "",
           "Generated by `uv run ftquad report` from the JSON files in `results/`. Every number "
           "below is what the experiment commands in the README last produced on the machine "
           "that ran them; nothing here is typed by hand.", "",
           "## Headline", "", headline(), ""]

    out += ["## 1. Estimator consistency", "",
            f"{e['runs']} Monte Carlo runs of a figure-eight at {e['speed']:g} m/s with mean wind "
            "and Dryden turbulence, closed loop on the estimate. NEES uses the full 15-state "
            "error; the band is the two-sided 95% chi-square interval for the average over "
            "runs.", "",
            _table(["Statistic", "Mean", "Ideal", "95% band", "Samples inside band"], [
                ["NEES (15 states)", f"{e['nees_mean']:.2f}", 15,
                 f"{e['nees_bounds'][0]:.2f} to {e['nees_bounds'][1]:.2f}",
                 f"{100 * e['nees_inside']:.1f}%"],
                ["NIS, position", f"{e['nis_pos_mean']:.3f}", 3,
                 f"{e['nis_bounds'][0]:.2f} to {e['nis_bounds'][1]:.2f}",
                 f"{100 * e['nis_pos_inside']:.1f}%"],
                ["NIS, magnetometer", f"{e['nis_mag_mean']:.3f}", 3,
                 f"{e['nis_bounds'][0]:.2f} to {e['nis_bounds'][1]:.2f}",
                 f"{100 * e['nis_mag_inside']:.1f}%"],
            ]), "",
            f"Position estimate RMSE: {_cm(e['pos_rmse'])} cm. A mean NEES slightly below 15 "
            "means the filter is marginally conservative.", "",
            "![ESKF consistency](figures/eskf_consistency.png)", ""]

    chan = m["channels"]
    out += ["## 2. Stability margins of the baseline and analysis-to-simulation cross-check", "",
            f"Geometric controller at {m['ctrl_rate']:g} Hz with {1e3 * m['compute_delay']:g} ms "
            "computation delay, linearised truth model at hover (motor lag, rotor drag and "
            "rotor spin-up torque included), exact zero-order hold. Loop-at-a-time: one channel "
            "broken, the other five closed. The simulated gain margin is the channel gain "
            "factor at which a small perturbation starts to grow in the full nonlinear "
            "simulation, found by bisection.", "",
            _table(["Loop", "Gain margin [dB]", "Phase margin [deg]", "Crossover [rad/s]",
                    "Delay margin PM/wc [ms]", "Sim gain margin [dB]", "Difference [dB]"],
                   [[n, f"{c['gain_margin_db']:.2f}", f"{c['phase_margin_deg']:.1f}",
                     f"{c['gain_crossover']:.2f}", f"{1e3 * c['delay_margin']:.1f}",
                     f"{c['gain_margin_sim_db']:.2f}", f"{c['gain_margin_error_db']:+.3f}"]
                    for n, c in chan.items()]), "",
            "Delay added to the whole controller output (all channels at once):", "",
            _table(["Subsystem", "Predicted delay margin [ms]", "Onset in nonlinear sim [ms]",
                    "Difference"],
                   [[n, f"{1e3 * v['delay_margin_predicted']:.2f}",
                     f"{1e3 * v['delay_margin_sim']:.2f}" if "delay_margin_sim" in v
                     else "not testable (pitch/roll go unstable first)",
                     f"{v['error_ms']:+.2f} ms ({v['error_pct']:+.2f}%)" if "error_ms" in v
                     else ""] for n, v in m["subsystems"].items()]), "",
            f"The delay sweep resolution is the {1e3 * m['sim_dt']:g} ms simulation step used "
            "for this experiment.", "",
            "![Bode plots](figures/margins_bode.png)", "",
            "![Margin validation](figures/margins_validation.png)", ""]

    a = t["all"]
    out += ["## 3. NMPC real-time performance", "",
            f"Horizon {t['horizon']} nodes x {1e3 * t['node_dt']:g} ms, control period "
            f"{t['control_period_ms']:g} ms, at most {t['max_ipm']} interior-point iterations "
            f"per step. Measured in a single process on `{t['machine']}` while other jobs were "
            "running on the machine; the time includes reference lookup, warm-start shift and "
            "the Python-to-C call.", "",
            _table(["Segment", "Steps", "Mean [ms]", "Median [ms]", "p99 [ms]", "p99.9 [ms]",
                    "Max [ms]"],
                   [[name, x["n"], f"{x['mean']:.3f}", f"{x['p50']:.3f}", f"{x['p99']:.3f}",
                     f"{x['p999']:.3f}", f"{x['max']:.3f}"]
                    for name, x in (("race lap", t["race_lap"]),
                                    ("after rotor failure", t["after_failure"]), ("all", a))]),
            "",
            f"The simulation applies every NMPC command {t['modelled_delay_ms']:g} ms after the "
            "state it was computed from, and the controller compensates by predicting the "
            f"state over that delay. {100 * t['over_modelled_delay']:.3f}% of the measured "
            f"solves took longer than the modelled delay and {100 * t['over_period']:.3f}% "
            "longer than the control period. Interior-point iterations after a failure: mean "
            f"{t['ipm_iterations_after_failure']['mean']:.1f}, max "
            f"{t['ipm_iterations_after_failure']['max']}.", "",
            "![Solve time](figures/nmpc_timing.png)", ""]
    try:
        c = load_json("c_harness")
        out += ["Stand-alone C harness (generated model + `rti.c`, no Python), "
                f"{c['iterations']} RTI steps per case:", "",
                _table(["Case", "Mean [us]", "Max [us]"],
                       [[k, f"{v['mean_us']:.1f}", f"{v['max_us']:.1f}"]
                        for k, v in c["cases"].items()]), ""]
    except FileNotFoundError:
        pass

    out += ["## 4. NMPC vs geometric control", "",
            "Both controllers use the same disturbance observer, the same reference and the "
            "same vehicle model. Effort is the time average of the sum of squared rotor "
            "thrusts; saturated is the share of time any rotor command sits on a limit. The "
            f"race lap peaks at {d['race_nmpc']['v_max']:.1f} m/s and "
            f"{d['race_nmpc']['g_max']:.2f} g (NMPC run, EKF feedback).", "",
            _benchmark_section(b), "",
            "![Figure-eight benchmark](figures/benchmark_figure_eight.png)", "",
            "![Race lap](figures/race_lap.png)", ""]

    ds, sim = rh["design"], rh["simulated"]
    out += ["## 5. Rotor failure", "", "### Relaxed hover: prediction vs closed-loop NMPC", "",
            _table(["Quantity", "Relaxed-hover solution, rho = " + f"{ds['rho']:g}",
                    "NMPC in simulation (time average)"], [
                ["Body rates p, q, r [rad/s]",
                 ", ".join(f"{x:.2f}" for x in ds["rates"]),
                 ", ".join(f"{x:.2f}" for x in sim["rates"])],
                ["Spin rate [rad/s]", f"{ds['spin']:.2f}", f"{sim['spin']:.2f}"],
                ["Thrust-axis tilt from vertical [deg]", f"{ds['tilt_deg']:.2f}",
                 f"{sim['tilt_deg']:.2f}"],
                ["Rotor thrusts [N]", ", ".join(f"{x:.2f}" for x in ds["thrusts"]),
                 ", ".join(f"{x:.2f}" for x in sim["thrusts"])],
            ]), "",
            "![Relaxed hover](figures/relaxed_hover.png)", "",
            "### Demonstrations", "",
            _table(["Demo", "Speed at failure [m/s]", "Detection [ms]", "Max deviation [m]",
                    "Altitude loss [m]", "Max rate [rad/s]", "EKF position error max [cm]",
                    "Outcome"],
                   [[name, f"{x['speed_at_failure']:.1f}", f"{1e3 * x['detection_delay']:.0f}",
                     f"{x['max_deviation']:.2f}", f"{x['altitude_loss']:.2f}",
                     f"{x['max_rate']:.1f}", _cm(x["est_pos_err_max"]),
                     f"landed at {x['touchdown_speed']:.2f} m/s, {_cm(x['touchdown_offset'])} cm "
                     "from the pad" if x["landed"] else
                     f"hit the ground at {x['touchdown_speed']:.1f} m/s after "
                     f"{x['duration']:.1f} s"]
                    for name, x in (("Hover, fault-tolerant NMPC", d["hover_failure"]),
                                    ("Figure-eight, fault-tolerant NMPC", d["speed_failure"]),
                                    ("Hover, geometric baseline (no reconfiguration)",
                                     d["hover_failure_baseline"]))]), "",
            "![Hover failure](figures/hover_failure.png)", "",
            "![High-speed failure](figures/failure_speed.png)", "",
            f"### Monte Carlo, {s['runs']} random failures", "",
            "Random rotor, failure time, trajectory (15% hover, 65% figure-eight at 2 to 12 "
            "m/s, 20% race lap), mean wind 0 to 8 m/s in a random direction and turbulence "
            "W20 0 to 10 m/s. Full pipeline: ESKF, IMU-only FDI, NMPC reconfiguration, stop, "
            "return and landing. Success means touching down on the pad at under 1 m/s.", "",
            _table(["Metric", "Value"], [
                ["Recovered and landed", f"{s['landed']} / {s['runs']} "
                                         f"({100 * s['success_rate']:.1f}%)"],
                ["Failure detected / correct rotor isolated",
                 f"{s['detected']} / {s['isolated']} of {s['runs']}"],
                ["Detection delay, median / mean / p99 / max [ms]",
                 " / ".join(f"{s['detection_delay_ms'][k]:.0f}"
                            for k in ("p50", "mean", "p99", "max"))],
                ["Altitude loss in the first 3 s (landed runs), median / p95 / max [m]",
                 " / ".join(f"{s['altitude_loss_m'][k]:.2f}" for k in ("p50", "p95", "max"))],
                ["Max deviation from the reference (landed), median / p95 / max [m]",
                 " / ".join(f"{s['max_deviation_m'][k]:.2f}" for k in ("p50", "p95", "max"))],
                ["Touchdown speed, median / max [m/s]",
                 f"{s['touchdown_speed']['p50']:.2f} / {s['touchdown_speed']['max']:.2f}"],
                ["Touchdown offset from the pad, median / max [cm]",
                 f"{_cm(s['touchdown_offset_m']['p50'])} / {_cm(s['touchdown_offset_m']['max'])}"],
                ["Peak body rate (landed), median / max [rad/s]",
                 f"{s['max_rate']['p50']:.1f} / {s['max_rate']['max']:.1f}"],
                ["Runs in which the gyro clipped at some point", s["gyro_saturated_runs"]],
                ["EKF position error max (landed), median / p95 / max [cm]",
                 " / ".join(_cm(s["est_pos_err_max_m"][k]) for k in ("p50", "p95", "max"))],
                ["EKF attitude error max (landed), median / p95 / max [deg]",
                 " / ".join(f"{s['est_att_err_max_deg'][k]:.1f}" for k in ("p50", "p95", "max"))],
                ["QP solves rejected and restarted (all runs)", s["qp_failures"]],
            ]), "",
            _table(["Speed at failure [m/s]", "Cases", "Landed", "Median max deviation [m]"],
                   [[f"{x['range'][0]} to {x['range'][1]}", x["n"], x["landed"],
                     f"{x['median_deviation']:.2f}"] for x in mc["by_speed"]]), ""]
    bins = ((0, 30), (30, 50), (50, 60), (60, 70), (70, 91))
    by_tilt = []
    for lo, hi in bins:
        sel = [r for r in mc["rows"] if lo <= r["tilt_at_failure"] < hi]
        if sel:
            by_tilt.append([f"{lo} to {min(hi, 90)}", len(sel), sum(r["landed"] for r in sel)])
    out += [_table(["Bank angle at failure [deg]", "Cases", "Landed"], by_tilt), "",
            _monte_carlo_note(mc) + " The vehicle loses most of its vertical force for the "
            "few hundred milliseconds it takes to re-orient the thrust axis, and at that "
            "height there is nothing left to absorb it.", ""]
    out += ["![Failure Monte Carlo](figures/failure_monte_carlo.png)", "",
            "### False alarms", "",
            f"{fa['runs']} failure-free NMPC flights (figure-eight at 4 to 12 m/s or the race "
            "lap) with mean wind 2 to 10 m/s, turbulence W20 5 to 15 m/s, and a truth model "
            "whose mass (0.85 to 1.2x), drag (0.6 to 1.6x) and inertia (0.85 to 1.15x) differ "
            f"from the detector's model: **{fa['false_alarms']} false alarms in "
            f"{60 * fa['flight_hours']:.1f} minutes** of flight"
            + (f" (one-sided 95% upper bound {fa['rate_upper_95_per_hour']:.1f} per flight "
               "hour)" if fa["rate_upper_95_per_hour"] else "")
            + f". The longest run of consecutive positive tests was {fa['max_consecutive_hits']} "
            f"samples; {fa['persistence_samples_needed']} are needed to declare a failure. "
            f"{fa['crashed']} of these flights crashed.", ""]
    return "\n".join(out)


def write_results() -> Path:
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(results_markdown())
    if README.exists() and START in README.read_text():
        text = README.read_text()
        head, rest = text.split(START, 1)
        tail = rest.split(END, 1)[1]
        README.write_text(f"{head}{START}\n{headline()}\n{END}{tail}")
    return DOC
