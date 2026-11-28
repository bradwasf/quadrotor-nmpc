from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ftquad.control.disturbance import DisturbanceObserver
from ftquad.dynamics import IO, IP, IQ, IV, IW, QuadDynamics, hover_state
from ftquad.eskf import ESKF, Estimate
from ftquad.fdi import FDIConfig, RotorFDI
from ftquad.params import GRAVITY, QuadParams, Scenario
from ftquad.rotations import quat_exp, quat_mul, quat_to_rot
from ftquad.sensors import SensorSuite
from ftquad.trajectory.flatness import ReferenceTable
from ftquad.trajectory.library import stop_and_land
from ftquad.wind import DrydenWind


class Controller(Protocol):
    name: str
    period: float
    compute_delay: float

    def set_reference(self, ref: ReferenceTable, t0: float) -> None: ...
    def declare_failure(self, rotor: int) -> None: ...
    def update(self, t: float, est: Estimate, rotor_speeds: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class SimConfig:
    duration: float
    dt: float = 1e-3
    seed: int = 0
    scenario: Scenario = field(default_factory=Scenario)
    use_estimator: bool = True
    fail_time: float | None = None
    fail_rotor: int = 0
    fdi: str = "imu"
    disturbance_observer: bool = True
    fdi_config: FDIConfig = field(default_factory=FDIConfig)
    land_after_failure: bool = True
    home: tuple[float, float, float] | None = None
    hold_after_failure: float = 3.0
    log_every: int = 10
    stop_on_ground: bool = True
    extra_delay: float = 0.0
    initial_tilt: tuple[float, float, float] = (0.0, 0.0, 0.0)
    initial_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class Log:
    t: np.ndarray
    x: np.ndarray
    ref_p: np.ndarray
    ref_v: np.ndarray
    ref_q: np.ndarray
    est_p: np.ndarray
    est_v: np.ndarray
    est_q: np.ndarray
    cmd: np.ndarray
    thrust: np.ndarray
    wind: np.ndarray
    g_load: np.ndarray
    saturated: np.ndarray
    solve_ms: np.ndarray
    nees: np.ndarray
    gyro_saturated: np.ndarray
    fdi_deficit: np.ndarray
    fail_time: float | None = None
    fail_rotor: int | None = None
    detect_time: float | None = None
    detect_rotor: int | None = None
    touchdown_speed: float | None = None
    crashed: bool = False
    nis_pos: np.ndarray | None = None
    nis_mag: np.ndarray | None = None
    solve_times_ms: np.ndarray | None = None
    params: QuadParams | None = None
    fdi_max_count: int = 0
    qp_failures: int = 0


def _truth_estimate(x: np.ndarray, sf: np.ndarray) -> Estimate:
    return Estimate(x[IP].copy(), x[IV].copy(), x[IQ].copy(), x[IW].copy(), sf)


def run(cfg: SimConfig, controller: Controller, ref: ReferenceTable) -> Log:
    rng = np.random.default_rng(cfg.seed)
    truth = cfg.scenario.truth
    dyn = QuadDynamics(truth)
    wind_model = DrydenWind(cfg.scenario.wind, np.random.default_rng(rng.integers(2**31)))
    sensors = SensorSuite(cfg.scenario.sensors, np.random.default_rng(rng.integers(2**31)),
                          cfg.dt)
    model: QuadParams = controller.params

    x = hover_state(truth, tuple(ref.p[0]))
    x[IO] = model.omega_hover
    x[IQ] = quat_mul(ref.q[0], quat_exp(np.asarray(cfg.initial_tilt)))
    x[IP] += cfg.initial_offset
    home = np.asarray(cfg.home if cfg.home is not None else ref.p[0], dtype=float)

    eskf = None
    if cfg.use_estimator:
        sigma0 = ESKF.default_sigma0(cfg.scenario.sensors)
        e0 = rng.standard_normal(15) * sigma0
        eskf = ESKF(cfg.scenario.sensors, x[IP] + e0[0:3], x[IV] + e0[3:6],
                    quat_mul(x[IQ], quat_exp(e0[6:9])), sigma0)
    fdi = RotorFDI(model, cfg.dt * sensors.imu_div, cfg.fdi_config) if cfg.fdi == "imu" else None
    dob = DisturbanceObserver(model, cfg.dt * sensors.imu_div)
    eta_hat = np.ones(4)

    n_steps = int(round(cfg.duration / cfg.dt))
    ctrl_div = max(1, round(controller.period / cfg.dt))
    delay = controller.compute_delay + cfg.extra_delay
    eff = [1.0, 1.0, 1.0, 1.0]
    active_cmd = np.full(4, model.omega_hover)
    pending: list[tuple[float, np.ndarray]] = []
    motor_hat = active_cmd.copy()
    motor_alpha = 1.0 - math.exp(-cfg.dt / model.motor_tau)
    est = _truth_estimate(x, np.array([0.0, 0.0, GRAVITY]))
    t_ref0 = 0.0
    landing = False
    wind = wind_model.mean

    rows: dict[str, list] = {k: [] for k in (
        "t", "x", "ref_p", "ref_v", "ref_q", "est_p", "est_v", "est_q", "cmd", "thrust", "wind",
        "g_load", "saturated", "solve_ms", "nees", "gyro_saturated", "fdi_deficit")}
    log = Log(*(np.empty(0) for _ in range(17)), params=truth)
    solve_times: list[float] = []
    last_solve = 0.0

    for k in range(n_steps):
        t = k * cfg.dt
        if cfg.fail_time is not None and log.fail_time is None and t >= cfg.fail_time:
            eff[cfg.fail_rotor] = 0.0
            log.fail_time, log.fail_rotor = t, cfg.fail_rotor

        while pending and pending[0][0] <= t + 1e-9:
            active_cmd = pending.pop(0)[1]
        wind = wind_model.step(cfg.dt, float(np.linalg.norm(x[IV])))
        x_next, sf = dyn.step(x, tuple(active_cmd), tuple(wind), tuple(eff), cfg.dt)
        motor_hat = motor_hat + motor_alpha * (
            np.clip(active_cmd, model.omega_min, model.omega_max) - motor_hat)

        if k % sensors.imu_div == 0:
            gyro, accel = sensors.imu(x[IW], sf)
            if eskf is not None:
                eskf.predict(gyro, accel, t, sensors.imu_dt)
                w_c, a_c, q_e, v_e = gyro - eskf.bg, accel - eskf.ba, eskf.q, eskf.v
            else:
                w_c, a_c, q_e, v_e = x[IW], sf, x[IQ], x[IV]
            if cfg.disturbance_observer:
                dob.update(q_e, v_e, a_c, motor_hat, eta_hat)
            hit = fdi.update(w_c, a_c, quat_to_rot(q_e).T @ v_e, motor_hat) if fdi else None
            if hit is not None:
                log.detect_time, log.detect_rotor = t, hit
                eta_hat[hit] = 0.0
                controller.declare_failure(hit)
                if cfg.land_after_failure:
                    pr, vr, ar = ref.sample(t - t_ref0, ("p", "v", "a"))
                    ref = stop_and_land(pr, vr, ar, home, hold=cfg.hold_after_failure)
                    t_ref0 = t
                    landing = True
                    controller.set_reference(ref, t_ref0)
        if eskf is not None:
            sensors.sample_aiding(k, t, x[IP], x[IQ])
            for m in sensors.arrivals(t):
                if m.kind == "pos":
                    eskf.update_position(m.z, m.t_valid, t)
                else:
                    eskf.update_mag(m.z, m.t_valid)
            est = eskf.estimate()
        else:
            est = _truth_estimate(x, sf)
        est.dist = dob.d

        if k % ctrl_div == 0:
            cmd = controller.update(t, est, motor_hat)
            last_solve = getattr(controller, "last_solve_ms", 0.0)
            solve_times.append(last_solve)
            pending.append((t + delay, cmd))

        if k % cfg.log_every == 0:
            pr, vr, qr = ref.sample(t - t_ref0, ("p", "v", "q"))
            rows["t"].append(t)
            rows["x"].append(x)
            rows["ref_p"].append(pr)
            rows["ref_v"].append(vr)
            rows["ref_q"].append(qr)
            rows["est_p"].append(est.p.copy())
            rows["est_v"].append(est.v.copy())
            rows["est_q"].append(est.q.copy())
            rows["cmd"].append(active_cmd)
            rows["thrust"].append(truth.kf * x[IO] ** 2 * np.asarray(eff))
            rows["wind"].append(np.asarray(wind))
            rows["g_load"].append(float(np.linalg.norm(sf)) / GRAVITY)
            rows["saturated"].append(bool(
                np.any(active_cmd >= model.omega_max - 1.0)
                or np.any(active_cmd <= model.omega_min + 1.0)))
            rows["solve_ms"].append(last_solve)
            rows["gyro_saturated"].append(sensors.gyro_saturated)
            rows["fdi_deficit"].append(fdi.deficit.copy() if fdi is not None else np.zeros(4))
            if eskf is not None:
                err = eskf.error(x[IP], x[IV], x[IQ], sensors.gyro_bias, sensors.accel_bias)
                rows["nees"].append(eskf.nees(err))
            else:
                rows["nees"].append(0.0)

        x = x_next
        if x[2] <= 0.0 and cfg.stop_on_ground:
            speed = float(np.linalg.norm(x[IV]))
            log.touchdown_speed = speed
            log.crashed = not (landing and speed < 1.0)
            break
        if not np.all(np.isfinite(x)) or float(np.linalg.norm(x[IP])) > 1e3:
            log.crashed = True
            break

    for name, values in rows.items():
        setattr(log, name, np.asarray(values))
    if eskf is not None:
        log.nis_pos = np.asarray(eskf.nis["pos"])
        log.nis_mag = np.asarray(eskf.nis["mag"])
    log.solve_times_ms = np.asarray(solve_times)
    log.fdi_max_count = fdi.max_count if fdi is not None else 0
    log.qp_failures = getattr(getattr(controller, "info", None), "failures", 0)
    return log


def tracking_metrics(log: Log, t_start: float = 0.0, t_end: float | None = None) -> dict:
    m = log.t >= t_start
    if t_end is not None:
        m &= log.t <= t_end
    err = np.linalg.norm(log.x[m, 0:3] - log.ref_p[m], axis=1)
    est_err = np.linalg.norm(log.x[m, 0:3] - log.est_p[m], axis=1)
    thrust = log.thrust[m]
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "max_err": float(err.max()),
        "est_rmse": float(np.sqrt(np.mean(est_err**2))),
        "effort": float(np.mean(np.sum(thrust**2, axis=1))),
        "sat_frac": float(np.mean(log.saturated[m])),
        "v_max": float(np.linalg.norm(log.x[m, 3:6], axis=1).max()),
        "g_max": float(log.g_load[m].max()),
        "crashed": bool(log.crashed),
    }
