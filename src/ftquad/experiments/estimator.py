from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from ftquad.control.geometric import GeometricController
from ftquad.experiments.common import parallel_map, save_json
from ftquad.params import QuadParams, Scenario, WindParams
from ftquad.sim import SimConfig, run
from ftquad.trajectory.library import figure_eight

SPEED = 8.0


def _one(seed: int) -> dict:
    ref = figure_eight(SPEED, laps=2.0)
    scenario = Scenario(wind=WindParams(mean=(3.0, 1.0, 0.0), w20=6.0))
    log = run(SimConfig(duration=ref.duration, seed=seed, scenario=scenario, fdi="none"),
              GeometricController(QuadParams(), ref), ref)
    err = log.x[:, 0:3] - log.est_p
    return {
        "t": log.t, "nees": log.nees, "nis_pos": log.nis_pos, "nis_mag": log.nis_mag,
        "pos_err": np.linalg.norm(err, axis=1),
    }


def run_experiment(runs: int = 100) -> dict:
    out = parallel_map(_one, range(1000, 1000 + runs))
    t = out[0]["t"]
    nees = np.mean([o["nees"] for o in out], axis=0)
    n_pos = min(len(o["nis_pos"]) for o in out)
    n_mag = min(len(o["nis_mag"]) for o in out)
    nis_pos = np.mean([o["nis_pos"][:n_pos] for o in out], axis=0)
    nis_mag = np.mean([o["nis_mag"][:n_mag] for o in out], axis=0)

    def bounds(dof: int) -> tuple[float, float]:
        return (chi2.ppf(0.025, dof * runs) / runs, chi2.ppf(0.975, dof * runs) / runs)

    def inside(series: np.ndarray, dof: int, skip: int) -> float:
        lo, hi = bounds(dof)
        s = series[skip:]
        return float(np.mean((s >= lo) & (s <= hi)))

    result = {
        "runs": runs, "speed": SPEED, "t": t, "nees": nees,
        "nis_pos": nis_pos, "nis_mag": nis_mag,
        "nees_bounds": bounds(15), "nis_bounds": bounds(3),
        "nees_mean": float(nees[100:].mean()), "nis_pos_mean": float(nis_pos[50:].mean()),
        "nis_mag_mean": float(nis_mag[100:].mean()),
        "nees_inside": inside(nees, 15, 100),
        "nis_pos_inside": inside(nis_pos, 3, 50),
        "nis_mag_inside": inside(nis_mag, 3, 100),
        "pos_rmse": float(np.sqrt(np.mean([o["pos_err"] ** 2 for o in out]))),
    }
    save_json("eskf_consistency", result)
    return result
