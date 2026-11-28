from __future__ import annotations

import math

import numpy as np

from ftquad.params import QuadParams
from ftquad.rotations import quat_to_rot


class DisturbanceObserver:
    def __init__(self, params: QuadParams, dt: float, cutoff_hz: float = 3.0,
                 limit: float = 8.0):
        self.p = params
        self.alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff_hz * dt)
        self.limit = limit
        self.d = np.zeros(3)

    def update(self, q: np.ndarray, v: np.ndarray, a_body: np.ndarray, rotor_speeds: np.ndarray,
               eta: np.ndarray) -> np.ndarray:
        p = self.p
        R = quat_to_rot(q)
        model = -0.25 * float(eta.sum()) * np.asarray(p.rotor_drag) * (R.T @ v) / p.mass
        model[2] += p.kf * float(eta @ rotor_speeds**2) / p.mass
        self.d += self.alpha * (R @ (a_body - model) - self.d)
        np.clip(self.d, -self.limit, self.limit, out=self.d)
        return self.d
