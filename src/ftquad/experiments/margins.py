from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ftquad.analysis.margins import CHANNELS, SUBSYSTEMS, HoverLoop, subsystem_of
from ftquad.control.geometric import GeometricController, GeometricGains
from ftquad.experiments.common import parallel_map, save_json
from ftquad.params import QuadParams
from ftquad.rotations import quat_log
from ftquad.sim import SimConfig, run
from ftquad.trajectory.library import hover

SIM_DT = 1e-4
CTRL_RATE = 500.0
COMPUTE_DELAY = 0.001
PERTURBATION = 1e-4
DURATION = 8.0
_PROBE = {"longitudinal": 1, "lateral": 0, "yaw": 2, "heave": None}
VALIDATED = ("longitudinal", "lateral")
SWEEP_SUBSYSTEM = "longitudinal"


def _simulate(subsystem: str, extra_delay: float, gain_scale: tuple[float, ...]
              ) -> tuple[np.ndarray, np.ndarray, bool]:
    ref = hover((0.0, 0.0, 50.0), DURATION)
    ctrl = GeometricController(QuadParams(), ref, rate=CTRL_RATE, compute_delay=COMPUTE_DELAY,
                               loop_gain=gain_scale)
    axis = _PROBE[subsystem]
    tilt, offset = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    if axis is None:
        offset[2] = PERTURBATION
    else:
        tilt[axis] = PERTURBATION
    cfg = SimConfig(duration=DURATION, dt=SIM_DT, use_estimator=False, fdi="none",
                    extra_delay=extra_delay, initial_tilt=tuple(tilt),
                    initial_offset=tuple(offset), log_every=20, stop_on_ground=False)
    log = run(cfg, ctrl, ref)
    if axis is None:
        sig = log.x[:, 2] - 50.0
    else:
        sig = np.array([quat_log(q)[axis] for q in log.x[:, 6:10]])
    return log.t, sig, log.crashed


def growth_rate(subsystem: str, extra_delay: float, gain_scale: tuple[float, ...]) -> float:
    t, sig, crashed = _simulate(subsystem, extra_delay, gain_scale)
    early = (t > 0.25 * DURATION) & (t <= 0.5 * DURATION)
    late = t > 0.75 * DURATION
    if crashed or late.sum() < 10:
        return np.inf
    a = np.sqrt(np.mean((sig[early] - sig[early].mean()) ** 2))
    b = np.sqrt(np.mean((sig[late] - sig[late].mean()) ** 2))
    if not np.isfinite(b) or b > 2.0 * PERTURBATION:
        return np.inf
    if a < 1e-12:
        return -np.inf
    return float(np.log(b / a) / (0.5 * DURATION))


def fitted_growth_rate(job: tuple[str, float]) -> float:
    subsystem, extra_delay = job
    t, sig, _ = _simulate(subsystem, extra_delay, (1.0,) * 6)
    window = 0.4
    centres, levels = [], []
    for start in np.arange(1.0, t[-1] - window, window / 2):
        m = (t >= start) & (t < start + window)
        rms = np.sqrt(np.mean((sig[m] - sig[m].mean()) ** 2))
        if 1e-11 < rms < 30 * PERTURBATION:
            centres.append(start + window / 2)
            levels.append(np.log(rms))
    if len(centres) < 4:
        return float("nan")
    return float(np.polyfit(centres, levels, 1)[0])


def _delay_onset(subsystem: str) -> dict:
    ones = (1.0,) * 6
    lo, hi = 0, 4000
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if growth_rate(subsystem, mid * SIM_DT, ones) < 0 else (lo, mid)
    return {"stable": lo * SIM_DT, "unstable": hi * SIM_DT}


def _gain_onset(channel: int) -> dict:
    lo, hi = 1.0, 300.0
    while hi / lo > 1.004:
        mid = float(np.sqrt(lo * hi))
        scale = [1.0] * 6
        scale[channel] = mid
        stable = growth_rate(subsystem_of(CHANNELS[channel]), 0.0, tuple(scale)) < 0
        lo, hi = (mid, hi) if stable else (lo, mid)
    return {"stable": lo, "unstable": hi}


def _onset(job: tuple[str, object]) -> dict:
    kind, key = job
    return _delay_onset(key) if kind == "delay" else _gain_onset(key)


def run_experiment() -> dict:
    params, gains = QuadParams(), GeometricGains()
    loop = HoverLoop(params, gains, 1.0 / CTRL_RATE, COMPUTE_DELAY)
    w = np.logspace(-1, np.log10(0.98 * np.pi * CTRL_RATE), 700)
    jobs = [("delay", s) for s in VALIDATED] + [("gain", c) for c in range(6)]
    onsets = parallel_map(_onset, jobs)
    result: dict = {"w": w, "channels": {}, "subsystems": {}, "sim_dt": SIM_DT,
                    "ctrl_rate": CTRL_RATE, "compute_delay": COMPUTE_DELAY,
                    "gains": asdict(gains)}
    for name in SUBSYSTEMS:
        predicted = loop.loop_delay_margin(name)
        entry = {"delay_margin_predicted": predicted}
        if name in VALIDATED:
            on = onsets[VALIDATED.index(name)]
            sim = 0.5 * (on["stable"] + on["unstable"])
            entry |= {"delay_margin_sim": sim, "sim_onset": on,
                      "error_ms": 1e3 * (sim - predicted),
                      "error_pct": 100 * (sim - predicted) / predicted}
        result["subsystems"][name] = entry
    for c, name in enumerate(CHANNELS):
        m = loop.margins(c)
        L = loop.loop_at_a_time(c, w)
        on = onsets[len(VALIDATED) + c]
        sim_gm = 20 * np.log10(np.sqrt(on["stable"] * on["unstable"]))
        result["channels"][name] = {
            **asdict(m),
            "mag_db": 20 * np.log10(np.abs(L)),
            "phase_deg": np.degrees(np.unwrap(np.angle(L))),
            "sim_gain_onset": on, "gain_margin_sim_db": sim_gm,
            "gain_margin_error_db": sim_gm - m.gain_margin_exact_db,
        }
    name = SWEEP_SUBSYSTEM
    centre = result["subsystems"][name]["delay_margin_predicted"]
    delays = centre + 1e-3 * np.array([-12.0, -8.0, -5.0, -3.0, -1.5, 0.0, 1.5, 3.0, 5.0, 8.0])
    delays = np.round(delays / SIM_DT) * SIM_DT
    fine = np.linspace(delays[0], delays[-1], 60)
    result["delay_sweep"] = {
        "subsystem": name, "delays": delays,
        "sim_rate": parallel_map(fitted_growth_rate, [(name, float(d)) for d in delays]),
        "delays_fine": fine,
        "predicted_rate": [np.log(loop.closed_loop_radius(name, extra_delay=float(d),
                                                         oscillatory=True))
                           * CTRL_RATE for d in fine],
    }
    save_json("margins", result)
    return result
