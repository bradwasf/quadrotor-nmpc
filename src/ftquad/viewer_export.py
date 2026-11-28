from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ftquad.experiments.common import ROOT
from ftquad.experiments.demos import load_log
from ftquad.params import QuadParams
from ftquad.trajectory.library import RACE_GATES, race_lap

OUT = ROOT / "viewer" / "data" / "scenarios.json"
STEP = 2


def _flat(a: np.ndarray, digits: int) -> list:
    return np.round(np.asarray(a, dtype=float), digits).ravel().tolist()


def _track(name: str, label: str, color: str) -> dict:
    log = load_log(name)
    s = slice(None, None, STEP)
    t = log["t"][s]
    x = log["x"][s]
    fail = float(log["fail_time"])
    detect = float(log["detect_time"])
    status = np.zeros(len(t), dtype=int)
    if np.isfinite(fail):
        status[t >= fail] = 1
    if np.isfinite(detect):
        status[t >= detect] = 2
    return {
        "label": label, "color": color, "n": len(t), "dt": float(t[1] - t[0]),
        "p": _flat(x[:, 0:3], 3), "q": _flat(x[:, 6:10], 4),
        "ref": _flat(log["ref_p"][s], 3),
        "thrust": _flat(log["thrust"][s], 2),
        "speed": _flat(np.linalg.norm(x[:, 3:6], axis=1), 2),
        "g": _flat(log["g_load"][s], 2),
        "spin": _flat(np.linalg.norm(x[:, 10:13], axis=1), 1),
        "err": _flat(np.linalg.norm(x[:, 0:3] - log["ref_p"][s], axis=1), 3),
        "estErr": _flat(np.linalg.norm(x[:, 0:3] - log["est_p"][s], axis=1), 3),
        "fdi": status.tolist(),
        "failRotor": int(log["fail_rotor"]) if np.isfinite(fail) else -1,
        "failTime": fail if np.isfinite(fail) else None,
        "detectTime": detect if np.isfinite(detect) else None,
        "crashed": bool(log["crashed"]),
    }


def export_all() -> Path:
    blue, orange = "#3987e5", "#e8703a"
    lap = race_lap(13.0)
    gates = np.column_stack([RACE_GATES, lap.gates[:, 3]])
    scenarios = [
        {
            "id": "race", "title": "Race lap: NMPC vs geometric",
            "blurb": "13 m/s, 3.3 g lap through eight gates on the EKF estimate. "
                     "Ghost: geometric SE(3) baseline.",
            "gates": _flat(gates, 3),
            "tracks": [_track("race_nmpc", "NMPC", blue),
                       _track("race_geometric", "Geometric SE(3)", orange)],
        },
        {
            "id": "hover", "title": "Rotor failure in hover",
            "blurb": "Rotor lost at t = 2 s. Detected from IMU residuals, NMPC reconfigures, "
                     "holds position while spinning at 26 rad/s, then lands. "
                     "Ghost: baseline without reconfiguration.",
            "gates": [],
            "tracks": [_track("hover_failure", "Fault-tolerant NMPC", blue),
                       _track("hover_failure_baseline", "Geometric SE(3), no reconfiguration",
                              orange)],
        },
        {
            "id": "speed", "title": "Rotor failure at 10 m/s",
            "blurb": "Rotor lost at 10 m/s on the figure-eight in wind and turbulence. "
                     "Recovery, stop, return and landing on three rotors.",
            "gates": [],
            "tracks": [_track("speed_failure", "Fault-tolerant NMPC", blue)],
        },
    ]
    p = QuadParams()
    data = {"thrustMax": p.thrust_max, "arm": [p.arm_x, p.arm_y], "scenarios": scenarios}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    return OUT
