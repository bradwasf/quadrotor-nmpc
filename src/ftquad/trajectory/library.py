from __future__ import annotations

import numpy as np

from ftquad.trajectory.flatness import ReferenceTable, flat_to_reference
from ftquad.trajectory.minsnap import (
    PiecewisePolynomial,
    allocate_times,
    min_snap,
    optimize_time_split,
)

REF_DT = 0.005


def _from_polynomial(pp: PiecewisePolynomial, yaw: float, hold: float,
                     gates: np.ndarray | None = None) -> ReferenceTable:
    ts = np.arange(0.0, pp.duration + hold + 0.5 * REF_DT, REF_DT)
    p, v, a, j = (pp.eval(ts, k) for k in range(4))
    after = ts > pp.duration
    v[after], a[after], j[after] = 0.0, 0.0, 0.0
    yaws = np.full(len(ts), yaw)
    return flat_to_reference(REF_DT, p, v, a, j, yaws, np.zeros(len(ts)), gates)


def hover(position: tuple[float, float, float], duration: float, yaw: float = 0.0
          ) -> ReferenceTable:
    n = int(round(duration / REF_DT)) + 1
    z = np.zeros((n, 3))
    return flat_to_reference(REF_DT, np.tile(np.asarray(position, float), (n, 1)), z, z.copy(),
                             z.copy(), np.full(n, yaw), np.zeros(n))


def _smooth_ramp(tau: np.ndarray) -> tuple[np.ndarray, ...]:
    t = np.clip(tau, 0.0, 1.0)
    i0 = 7 * t**5 - 14 * t**6 + 10 * t**7 - 2.5 * t**8
    d1 = 35 * t**4 - 84 * t**5 + 70 * t**6 - 20 * t**7
    d2 = 140 * t**3 - 420 * t**4 + 420 * t**5 - 140 * t**6
    d3 = 420 * t**2 - 1680 * t**3 + 2100 * t**4 - 840 * t**5
    d4 = 840 * t - 5040 * t**2 + 8400 * t**3 - 4200 * t**4
    inside = (tau >= 0.0) & (tau <= 1.0)
    return i0, d1, d2 * inside, d3 * inside, d4 * inside


def _phase(ts: np.ndarray, rate: float, ramp: float, cruise: float) -> list[np.ndarray]:
    up = _smooth_ramp(ts / ramp)
    dn = _smooth_ramp((ts - ramp - cruise) / ramp)
    mid = np.clip(ts - ramp, 0.0, cruise)
    phi = rate * (ramp * up[0] + mid - ramp * dn[0]
                  + np.clip(ts - ramp - cruise, 0.0, ramp))
    out = [phi, rate * (up[1] - dn[1])]
    for k in (2, 3, 4):
        out.append(rate * (up[k] - dn[k]) / ramp ** (k - 1))
    return out


def figure_eight(v_max: float, laps: float = 2.0,
                 size: tuple[float, float, float] = (5.0, 2.5, 0.4),
                 center: tuple[float, float, float] = (0.0, 0.0, 3.0), ramp: float | None = None,
                 hold: float = 1.0) -> ReferenceTable:
    A, B, C = size
    rate = v_max / np.sqrt(A * A + 4 * B * B + C * C)
    ramp = max(3.0, 0.6 * v_max) if ramp is None else ramp
    cruise = (2 * np.pi * laps) / rate - ramp
    ts = np.arange(0.0, 2 * ramp + cruise + hold + 0.5 * REF_DT, REF_DT)
    phi, d1, d2, d3, d4 = _phase(ts, rate, ramp, cruise)
    amp = np.array([A, B, C])
    mult = np.array([1.0, 2.0, 1.0])
    arg = phi[:, None] * mult
    g0 = amp * np.sin(arg)
    g1 = amp * mult * np.cos(arg)
    g2 = -amp * mult**2 * np.sin(arg)
    g3 = -amp * mult**3 * np.cos(arg)
    p = np.asarray(center) + g0
    v = g1 * d1[:, None]
    a = g2 * d1[:, None] ** 2 + g1 * d2[:, None]
    j = g3 * d1[:, None] ** 3 + 3 * g2 * (d1 * d2)[:, None] + g1 * d3[:, None]
    return flat_to_reference(REF_DT, p, v, a, j, np.zeros(len(ts)), np.zeros(len(ts)))


RACE_GATES = np.array([
    [6.0, 1.0, 2.0],
    [12.0, -2.5, 2.4],
    [17.5, 1.5, 2.2],
    [14.0, 7.0, 2.6],
    [7.5, 5.5, 2.2],
    [1.5, 9.0, 2.5],
    [-4.0, 4.5, 2.7],
    [-2.0, -1.5, 2.0],
])
RACE_START = np.array([0.0, 0.0, 1.5])


def race_lap(v_peak: float = 13.0, hold: float = 1.5) -> ReferenceTable:
    wps = np.vstack([RACE_START, RACE_GATES, RACE_START])
    times = optimize_time_split(wps, allocate_times(wps, v_nominal=8.0, a_nominal=10.0))
    pp = min_snap(wps, times)
    ts = np.linspace(0.0, pp.duration, 4000)
    pp = pp.scaled(np.max(np.linalg.norm(pp.eval(ts, 1), axis=1)) / v_peak)
    knots = pp.knot_times[1:-1]
    tangent = pp.eval(knots, 1)
    gates = np.column_stack([RACE_GATES, np.arctan2(tangent[:, 1], tangent[:, 0])])
    return _from_polynomial(pp, 0.0, hold, gates)


def stop_and_land(p0: np.ndarray, v0: np.ndarray, a0: np.ndarray, home: np.ndarray,
                  hold: float = 3.0, cruise_speed: float = 2.0, descent_speed: float = 0.6,
                  decel: float = 5.0, touchdown_depth: float = 0.25) -> ReferenceTable:
    speed = float(np.linalg.norm(v0))
    t_stop = max(1.5, 1.6 * speed / decel)
    p_stop = p0 + 0.5 * v0 * t_stop * 0.9
    p_stop[2] = max(p_stop[2], home[2])
    brake = min_snap(np.vstack([p0, p_stop]), np.array([t_stop]),
                     start=np.vstack([v0, a0, np.zeros(3)]))
    above_home = np.array([home[0], home[1], p_stop[2]])
    touchdown = np.array([home[0], home[1], -touchdown_depth])
    t_cruise = max(2.5, 1.9 * float(np.linalg.norm(above_home - p_stop)) / cruise_speed)
    t_descent = max(2.5, 1.9 * float(above_home[2] + touchdown_depth) / descent_speed)
    cruise = min_snap(np.vstack([p_stop, above_home]), np.array([t_cruise]))
    descent = min_snap(np.vstack([above_home, touchdown]), np.array([t_descent]))

    parts = []
    for pp, pause in ((brake, hold), (cruise, 0.5), (descent, 1.0)):
        ts = np.arange(0.0, pp.duration + pause, REF_DT)
        part = [pp.eval(ts, k) for k in range(4)]
        for arr in part[1:]:
            arr[ts > pp.duration] = 0.0
        parts.append(part)
    p, v, a, j = (np.vstack([part[k] for part in parts]) for k in range(4))
    n = len(p)
    return flat_to_reference(REF_DT, p, v, a, j, np.zeros(n), np.zeros(n))
