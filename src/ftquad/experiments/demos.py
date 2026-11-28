from __future__ import annotations

from dataclasses import fields

import numpy as np

from ftquad.control.geometric import GeometricController
from ftquad.experiments import benchmark, failure
from ftquad.experiments.common import RESULTS, parallel_map, save_json
from ftquad.params import QuadParams
from ftquad.sim import Log, SimConfig, run, tracking_metrics
from ftquad.trajectory.library import hover, race_lap

LOG_DIR = RESULTS / "logs"
DEMOS = ("race_nmpc", "race_geometric", "hover_failure", "speed_failure", "hover_failure_baseline")


def save_log(name: str, log: Log) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    data = {}
    for f in fields(log):
        value = getattr(log, f.name)
        if isinstance(value, np.ndarray):
            data[f.name] = value
        elif isinstance(value, (bool, int, float)):
            data[f.name] = np.asarray(value)
        elif value is None and f.name in ("fail_time", "detect_time", "touchdown_speed"):
            data[f.name] = np.asarray(np.nan)
    np.savez_compressed(LOG_DIR / f"{name}.npz", **data)


def load_log(name: str) -> dict:
    with np.load(LOG_DIR / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}


def _fly(name: str) -> Log:
    if name == "race_nmpc":
        return benchmark.fly("race", "nominal", "nmpc", True)
    if name == "race_geometric":
        return benchmark.fly("race", "nominal", "geometric", True)
    if name == "hover_failure":
        return failure.hover_demo()
    if name == "speed_failure":
        return failure.speed_demo()
    ref = hover((0.0, 0.0, 3.0), 60.0)
    cfg = SimConfig(duration=10.0, seed=3, fail_time=failure.HOVER_FAIL_TIME, fail_rotor=0,
                    land_after_failure=False)
    return run(cfg, GeometricController(QuadParams(), ref), ref)


def _one(name: str) -> dict:
    log = _fly(name)
    save_log(name, log)
    if "failure" in name:
        return {"name": name, **failure.recovery_metrics(log)}
    return {"name": name, **tracking_metrics(log), "lap_time": race_lap(13.0).duration - 1.5}


def run_experiment() -> dict:
    rows = parallel_map(_one, DEMOS)
    result = {r["name"]: r for r in rows}
    save_json("demos", result)
    return result
