from __future__ import annotations

import math

import numpy as np

from ftquad.params import WindParams

_FT = 0.3048


class DrydenWind:
    def __init__(self, params: WindParams, rng: np.random.Generator):
        self.mean = np.asarray(params.mean, dtype=float)
        self.rng = rng
        self.active = params.w20 > 0.0
        h_ft = max(params.altitude / _FT, 10.0)
        denom = 0.177 + 0.000823 * h_ft
        sigma_w = 0.1 * params.w20
        self.sigma = np.array([sigma_w / denom**0.4, sigma_w / denom**0.4, sigma_w])
        self.length = np.array([h_ft / denom**1.2, h_ft / denom**1.2, h_ft]) * _FT
        horiz = math.hypot(self.mean[0], self.mean[1])
        c, s = (self.mean[0] / horiz, self.mean[1] / horiz) if horiz > 1e-6 else (1.0, 0.0)
        self._axes = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self._xi = np.zeros(5)
        self.gust = np.zeros(3)

    def step(self, dt: float, vehicle_speed: float) -> np.ndarray:
        if not self.active:
            return self.mean
        v = max(float(np.linalg.norm(self.mean)), vehicle_speed, 1.0)
        n = self.rng.standard_normal(3) * math.sqrt(dt)
        xi = self._xi
        tu = self.length[0] / v
        xi[0] += -xi[0] / tu * dt + math.sqrt(2.0 / tu) * n[0]
        out = [self.sigma[0] * xi[0]]
        for k, axis in ((1, 1), (3, 2)):
            t = self.length[axis] / v
            x0, x1 = xi[k], xi[k + 1]
            xi[k] = x0 + x1 / t * dt
            xi[k + 1] = x1 - (x0 + 2.0 * x1) / t * dt + 2.0 / math.sqrt(t) * n[axis]
            out.append(0.5 * self.sigma[axis] * (xi[k] + math.sqrt(3.0) * xi[k + 1]))
        self.gust = self._axes @ np.array(out)
        return self.mean + self.gust
