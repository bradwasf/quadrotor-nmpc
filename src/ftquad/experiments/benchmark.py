from __future__ import annotations

import numpy as np

from ftquad.control.geometric import GeometricController
from ftquad.experiments.common import parallel_map, save_json
from ftquad.nmpc.controller import NMPCController
from ftquad.params import QuadParams, Scenario, WindParams
from ftquad.sim import Log, SimConfig, run, tracking_metrics
from ftquad.trajectory.flatness import ReferenceTable
from ftquad.trajectory.library import figure_eight, race_lap

FIG8_SPEEDS = (4.0, 6.0, 8.0, 10.0, 12.0)
RACE_SPEED = 13.0
CONDITIONS = ("nominal", "wind", "mismatch")
CONTROLLERS = {"geometric": GeometricController, "nmpc": NMPCController}


def scenario(condition: str) -> Scenario:
    if condition == "wind":
        return Scenario(wind=WindParams(mean=(4.0, 2.0, 0.0), w20=8.0))
    if condition == "mismatch":
        return Scenario(truth=QuadParams().scaled(mass=1.2, drag=1.5))
    return Scenario()


def trajectory(name: str) -> ReferenceTable:
    return race_lap(RACE_SPEED) if name == "race" else figure_eight(float(name.split("-")[1]))


def fly(traj: str, condition: str, controller: str, estimator: bool, seed: int = 7) -> Log:
    ref = trajectory(traj)
    ctrl = CONTROLLERS[controller](QuadParams(), ref)
    cfg = SimConfig(duration=ref.duration, seed=seed, scenario=scenario(condition),
                    use_estimator=estimator)
    return run(cfg, ctrl, ref)


def _one(job: tuple[str, str, str, bool]) -> dict:
    traj, condition, controller, estimator = job
    log = fly(*job)
    m = tracking_metrics(log)
    m.update(traj=traj, condition=condition, controller=controller,
             feedback="ekf" if estimator else "truth",
             false_alarm=log.detect_time is not None,
             solve_ms=log.solve_times_ms if controller == "nmpc" else None)
    return m


def run_experiment() -> dict:
    trajs = [f"fig8-{v:g}" for v in FIG8_SPEEDS] + ["race"]
    jobs = [(t, c, k, e) for t in trajs for c in CONDITIONS for k in CONTROLLERS
            for e in (True, False)]
    rows = parallel_map(_one, jobs)
    solve = np.concatenate([r.pop("solve_ms") for r in rows if r["controller"] == "nmpc"])
    for r in rows:
        r.pop("solve_ms", None)
    result = {"rows": rows, "race_speed": RACE_SPEED, "fig8_speeds": FIG8_SPEEDS,
              "parallel_solve_ms": {"mean": float(solve.mean()),
                                    "p99": float(np.percentile(solve, 99)),
                                    "max": float(solve.max()), "n": int(len(solve))}}
    save_json("benchmark", result)
    return result
