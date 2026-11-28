from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ftquad.dynamics import QuadDynamics, hover_state
from ftquad.params import GRAVITY, ROTOR_SPIN, QuadParams


@dataclass
class RelaxedHover:
    rho: float
    rates: np.ndarray
    thrusts: np.ndarray
    spin: float
    tilt: float
    radius: float
    residual: float

    @property
    def axis(self) -> np.ndarray:
        return self.rates / self.spin


def relaxed_hover(params: QuadParams, failed: int = 0, rho: float = 0.5) -> RelaxedHover:
    dyn = QuadDynamics(params)
    eff = [1.0, 1.0, 1.0, 1.0]
    eff[failed] = 0.0
    opposite = (failed + 2) % 4
    sign = ROTOR_SPIN[failed]

    def thrusts(f_adj: float) -> np.ndarray:
        f = np.full(4, f_adj)
        f[opposite] = rho * f_adj
        f[failed] = 0.0
        return f

    def equations(z: np.ndarray) -> np.ndarray:
        w, f = z[0:3] * 10.0, thrusts(z[3])
        x = hover_state(params)
        x[10:13] = w
        x[13:17] = np.sqrt(np.maximum(f, 0.0) / params.kf)
        dx, sf = dyn.deriv(x.tolist(), tuple(x[13:17]), (0.0, 0.0, 0.0), tuple(eff))
        n = w / np.linalg.norm(w)
        return np.array([*dx[10:13], float(np.dot(sf, n)) * sign - GRAVITY])

    z0 = np.array([0.0, 0.0, sign * 2.5, params.mass * GRAVITY / (2.0 + rho)])
    sol = least_squares(equations, z0, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    w = sol.x[0:3] * 10.0
    f = thrusts(sol.x[3])
    spin = float(np.linalg.norm(w))
    n = w / spin * sign
    horizontal = float(f.sum() * np.sqrt(max(0.0, 1.0 - n[2] ** 2)) / params.mass)
    return RelaxedHover(rho, w, f, spin, float(np.arccos(np.clip(n[2], -1, 1))),
                        horizontal / spin**2, float(np.linalg.norm(sol.fun)))
