from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ftquad.experiments.common import parallel_map, save_json
from ftquad.failure import relaxed_hover
from ftquad.nmpc.controller import NMPCConfig, NMPCController
from ftquad.params import GRAVITY, QuadParams, Scenario, WindParams
from ftquad.rotations import quat_to_rot
from ftquad.sim import Log, SimConfig, run
from ftquad.trajectory.flatness import ReferenceTable
from ftquad.trajectory.library import figure_eight, hover, race_lap

HOVER_FAIL_TIME = 2.0
SPEED_FAIL_TIME = 5.3


def hover_demo(estimator: bool = True, rotor: int = 0, seed: int = 3) -> Log:
    ref = hover((0.0, 0.0, 3.0), 60.0)
    cfg = SimConfig(duration=40.0, seed=seed, use_estimator=estimator,
                    scenario=Scenario(wind=WindParams(mean=(2.0, 1.0, 0.0), w20=4.0)),
                    fail_time=HOVER_FAIL_TIME, fail_rotor=rotor, hold_after_failure=6.0)
    return run(cfg, NMPCController(QuadParams(), ref), ref)


def speed_demo(estimator: bool = True, rotor: int = 1, seed: int = 1) -> Log:
    ref = figure_eight(10.0)
    cfg = SimConfig(duration=60.0, seed=seed, use_estimator=estimator,
                    scenario=Scenario(wind=WindParams(mean=(3.0, 1.0, 0.0), w20=6.0)),
                    fail_time=SPEED_FAIL_TIME, fail_rotor=rotor, hold_after_failure=2.0)
    return run(cfg, NMPCController(QuadParams(), ref), ref)


def recovery_metrics(log: Log) -> dict:
    t, tf = log.t, log.fail_time
    i0 = int(np.searchsorted(t, tf))
    post = t >= tf
    early = post & (t <= tf + 3.0)
    dev = np.linalg.norm(log.x[:, 0:3] - log.ref_p, axis=1)
    est_pos = np.linalg.norm(log.x[:, 0:3] - log.est_p, axis=1)
    dots = np.abs(np.einsum("nd,nd->n", log.x[:, 6:10], log.est_q))
    est_att = 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))
    home_err = float(np.linalg.norm(log.x[-1, 0:2] - log.ref_p[-1, 0:2]))
    landed = (not log.crashed) and log.touchdown_speed is not None
    return {
        "speed_at_failure": float(np.linalg.norm(log.x[i0, 3:6])),
        "tilt_at_failure": float(np.degrees(np.arccos(quat_to_rot(log.x[i0, 6:10])[2, 2]))),
        "detected": log.detect_time is not None,
        "isolated": log.detect_rotor == log.fail_rotor,
        "detection_delay": None if log.detect_time is None else log.detect_time - tf,
        "crashed": bool(log.crashed),
        "landed": bool(landed),
        "touchdown_speed": log.touchdown_speed,
        "touchdown_offset": home_err if landed else None,
        "altitude_loss": float(log.x[i0, 2] - log.x[early, 2].min()),
        "max_deviation": float(dev[early].max()),
        "max_rate": float(np.abs(log.x[post, 10:13]).max()),
        "gyro_saturated_frac": float(log.gyro_saturated[post].mean()),
        "est_pos_err_max": float(est_pos[post].max()),
        "est_att_err_max_deg": float(np.degrees(est_att[post].max())),
        "qp_failures": int(log.qp_failures),
        "duration": float(t[-1] - tf),
    }


def relaxed_hover_study() -> dict:
    params = QuadParams()
    rhos = np.concatenate([[0.02, 0.05], np.arange(0.1, 1.51, 0.1)])
    sols = [relaxed_hover(params, 0, float(r)) for r in rhos]
    cfg = NMPCConfig()
    log = hover_demo(estimator=False)
    steady = (log.t > HOVER_FAIL_TIME + 2.5) & (log.t < HOVER_FAIL_TIME + 5.5)
    tilt = np.array([np.arccos(quat_to_rot(q)[2, 2]) for q in log.x[steady, 6:10]])
    design = relaxed_hover(params, 0, cfg.fail_rho)
    result = {
        "rho": rhos, "spin": [s.spin for s in sols], "tilt_deg": [np.degrees(s.tilt) for s in sols],
        "thrust_adjacent": [s.thrusts[1] for s in sols],
        "thrust_opposite": [s.thrusts[2] for s in sols],
        "radius_mm": [1e3 * s.radius for s in sols],
        "gyro_range": float(np.deg2rad(2000.0)),
        "design": {"rho": cfg.fail_rho, "rates": design.rates, "thrusts": design.thrusts,
                   "spin": design.spin, "tilt_deg": float(np.degrees(design.tilt)),
                   "radius_mm": 1e3 * design.radius},
        "simulated": {"rates": log.x[steady, 10:13].mean(axis=0),
                      "thrusts": log.thrust[steady].mean(axis=0),
                      "spin": float(np.linalg.norm(log.x[steady, 10:13], axis=1).mean()),
                      "tilt_deg": float(np.degrees(tilt.mean()))},
    }
    save_json("relaxed_hover", result)
    return result


@dataclass(frozen=True)
class Case:
    seed: int
    kind: str
    speed: float
    rotor: int
    fail_frac: float
    wind_speed: float
    wind_dir: float
    w20: float


def draw_case(seed: int) -> Case:
    rng = np.random.default_rng(seed)
    kind = str(rng.choice(["hover", "fig8", "race"], p=[0.15, 0.65, 0.2]))
    return Case(seed, kind, float(rng.uniform(2.0, 12.0)), int(rng.integers(4)),
                float(rng.uniform(0.08, 0.9)), float(rng.uniform(0.0, 8.0)),
                float(rng.uniform(0.0, 2 * np.pi)), float(rng.uniform(0.0, 10.0)))


def case_reference(case: Case) -> ReferenceTable:
    if case.kind == "hover":
        return hover((0.0, 0.0, 3.0), 20.0)
    return race_lap(13.0) if case.kind == "race" else figure_eight(case.speed)


def fly_case(case: Case) -> Log:
    ref = case_reference(case)
    wind = WindParams(mean=(case.wind_speed * np.cos(case.wind_dir),
                            case.wind_speed * np.sin(case.wind_dir), 0.0), w20=case.w20)
    fail_time = max(1.0, case.fail_frac * (ref.duration - 1.5))
    cfg = SimConfig(duration=fail_time + 60.0, seed=case.seed, scenario=Scenario(wind=wind),
                    fail_time=fail_time, fail_rotor=case.rotor, hold_after_failure=1.5)
    return run(cfg, NMPCController(QuadParams(), ref), ref)


def _mc_one(seed: int) -> dict:
    case = draw_case(seed)
    return {**case.__dict__, **recovery_metrics(fly_case(case))}


def monte_carlo(runs: int = 600, seed0: int = 100_000) -> dict:
    rows = parallel_map(_mc_one, range(seed0, seed0 + runs))
    ok = np.array([r["landed"] for r in rows])
    delays = np.array([r["detection_delay"] for r in rows if r["detection_delay"] is not None])

    def pct(key: str, q: float, mask=None) -> float:
        vals = [r[key] for r, m in zip(rows, ok if mask is None else mask, strict=True) if m]
        return float(np.percentile(vals, q))

    summary = {
        "runs": runs, "landed": int(ok.sum()), "success_rate": float(ok.mean()),
        "detected": int(sum(r["detected"] for r in rows)),
        "isolated": int(sum(r["isolated"] for r in rows)),
        "detection_delay_ms": {"mean": 1e3 * float(delays.mean()),
                               "p50": 1e3 * float(np.percentile(delays, 50)),
                               "p99": 1e3 * float(np.percentile(delays, 99)),
                               "max": 1e3 * float(delays.max())},
        "altitude_loss_m": {"p50": pct("altitude_loss", 50), "p95": pct("altitude_loss", 95),
                            "max": pct("altitude_loss", 100)},
        "max_deviation_m": {"p50": pct("max_deviation", 50), "p95": pct("max_deviation", 95),
                            "max": pct("max_deviation", 100)},
        "touchdown_speed": {"p50": pct("touchdown_speed", 50),
                            "max": pct("touchdown_speed", 100)},
        "touchdown_offset_m": {"p50": pct("touchdown_offset", 50),
                               "max": pct("touchdown_offset", 100)},
        "max_rate": {"p50": pct("max_rate", 50), "max": pct("max_rate", 100)},
        "gyro_saturated_runs": int(sum(r["gyro_saturated_frac"] > 0 for r in rows)),
        "est_pos_err_max_m": {"p50": pct("est_pos_err_max", 50), "p95": pct("est_pos_err_max", 95),
                              "max": pct("est_pos_err_max", 100)},
        "est_att_err_max_deg": {"p50": pct("est_att_err_max_deg", 50),
                                "p95": pct("est_att_err_max_deg", 95),
                                "max": pct("est_att_err_max_deg", 100)},
        "qp_failures": int(sum(r["qp_failures"] for r in rows)),
        "max_speed_at_failure": float(max(r["speed_at_failure"] for r in rows)),
        "gravity": GRAVITY,
    }
    by_speed = []
    for lo, hi in ((0, 2), (2, 5), (5, 8), (8, 11), (11, 14)):
        sel = [r for r in rows if lo <= r["speed_at_failure"] < hi]
        if sel:
            by_speed.append({"range": [lo, hi], "n": len(sel),
                             "landed": int(sum(r["landed"] for r in sel)),
                             "median_deviation": float(np.median([r["max_deviation"]
                                                                  for r in sel]))})
    result = {"summary": summary, "by_speed": by_speed, "rows": rows}
    save_json("failure_monte_carlo", result)
    return result


def _false_alarm_one(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ref = race_lap(13.0) if rng.random() < 0.3 else figure_eight(float(rng.uniform(4.0, 12.0)))
    direction = rng.uniform(0, 2 * np.pi)
    speed = rng.uniform(2.0, 10.0)
    truth = QuadParams().scaled(mass=float(rng.uniform(0.85, 1.2)),
                                drag=float(rng.uniform(0.6, 1.6)),
                                inertia=float(rng.uniform(0.85, 1.15)))
    scen = Scenario(truth=truth, wind=WindParams(
        mean=(speed * np.cos(direction), speed * np.sin(direction), 0.0),
        w20=float(rng.uniform(5.0, 15.0))))
    log = run(SimConfig(duration=ref.duration, seed=seed, scenario=scen),
              NMPCController(QuadParams(), ref), ref)
    return {"flight_time": float(log.t[-1]), "false_alarm": log.detect_time is not None,
            "max_count": int(log.fdi_max_count), "crashed": bool(log.crashed)}


def false_alarms(runs: int = 200, seed0: int = 50_000) -> dict:
    rows = parallel_map(_false_alarm_one, range(seed0, seed0 + runs))
    hours = sum(r["flight_time"] for r in rows) / 3600.0
    alarms = sum(r["false_alarm"] for r in rows)
    result = {
        "runs": runs, "flight_hours": hours, "false_alarms": int(alarms),
        "rate_per_hour": alarms / hours,
        "rate_upper_95_per_hour": (3.0 / hours) if alarms == 0 else None,
        "persistence_samples_needed": 10,
        "max_consecutive_hits": int(max(r["max_count"] for r in rows)),
        "crashed": int(sum(r["crashed"] for r in rows)),
    }
    save_json("fdi_false_alarms", result)
    return result
