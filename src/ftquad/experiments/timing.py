from __future__ import annotations

import platform

import numpy as np

from ftquad.experiments.common import save_json
from ftquad.nmpc.controller import NMPCConfig, NMPCController
from ftquad.params import QuadParams, Scenario, WindParams
from ftquad.sim import SimConfig, run
from ftquad.trajectory.library import figure_eight, race_lap


def _stats(ms: np.ndarray) -> dict:
    return {"n": int(len(ms)), "mean": float(ms.mean()), "p50": float(np.percentile(ms, 50)),
            "p99": float(np.percentile(ms, 99)), "p999": float(np.percentile(ms, 99.9)),
            "max": float(ms.max())}


def run_experiment(repeats: int = 5) -> dict:
    cfg = NMPCConfig()
    params = QuadParams()
    wind = Scenario(wind=WindParams(mean=(4.0, 2.0, 0.0), w20=8.0))
    nominal, failure, ipm = [], [], []
    for seed in range(repeats):
        ref = race_lap(13.0)
        ctrl = NMPCController(params, ref, cfg)
        log = run(SimConfig(duration=ref.duration, seed=seed, scenario=wind), ctrl, ref)
        nominal.append(log.solve_times_ms)

        ref = figure_eight(10.0)
        ctrl = NMPCController(params, ref, cfg)
        iters: list[int] = []
        inner = ctrl.rti_step

        def counted(x0, inner=inner, iters=iters, ctrl=ctrl):
            ok = inner(x0)
            iters.append(ctrl.info.ipm_iterations)
            return ok

        ctrl.rti_step = counted
        log = run(SimConfig(duration=12.0, seed=seed, scenario=wind, fail_time=5.3,
                            fail_rotor=seed % 4), ctrl, ref)
        mask = np.arange(len(log.solve_times_ms)) * ctrl.period >= 5.3
        failure.append(log.solve_times_ms[mask])
        ipm.append(np.asarray(iters)[mask])
    nominal_ms, failure_ms = np.concatenate(nominal), np.concatenate(failure)
    both = np.concatenate([nominal_ms, failure_ms])
    result = {
        "machine": f"{platform.machine()} {platform.processor()} / {platform.system()}",
        "control_period_ms": 1e3 / cfg.rate, "modelled_delay_ms": 1e3 * cfg.compute_delay,
        "horizon": cfg.horizon, "node_dt": cfg.dt, "max_ipm": cfg.max_ipm,
        "race_lap": _stats(nominal_ms), "after_failure": _stats(failure_ms),
        "all": _stats(both),
        "over_modelled_delay": float(np.mean(both > 1e3 * cfg.compute_delay)),
        "over_period": float(np.mean(both > 1e3 / cfg.rate)),
        "ipm_iterations_after_failure": {"mean": float(np.concatenate(ipm).mean()),
                                         "max": int(np.concatenate(ipm).max())},
        "samples_race_ms": nominal_ms, "samples_failure_ms": failure_ms,
    }
    save_json("nmpc_timing", result)
    return result
