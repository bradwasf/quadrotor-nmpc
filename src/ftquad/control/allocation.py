from __future__ import annotations

import numpy as np

from ftquad.params import QuadParams


def _max_scale(base: np.ndarray, direction: np.ndarray, lo: float, hi: float) -> float:
    s = 1.0
    for b, d in zip(base, direction, strict=True):
        if d > 1e-12:
            s = min(s, (hi - b) / d)
        elif d < -1e-12:
            s = min(s, (lo - b) / d)
    return max(0.0, s)


class Allocator:
    def __init__(self, params: QuadParams):
        self.lo = params.kf * params.omega_min**2
        self.hi = params.thrust_max
        self.kf = params.kf
        self._Ginv = np.linalg.inv(params.allocation)

    def allocate(self, thrust: float, torque: np.ndarray) -> tuple[np.ndarray, bool]:
        lo, hi = self.lo, self.hi
        f_t = np.full(4, thrust / 4.0)
        f_rp = self._Ginv[:, 1:3] @ torque[:2]
        f_y = self._Ginv[:, 3] * torque[2]
        f = f_t + f_rp + f_y
        if f.min() >= lo and f.max() <= hi:
            return f, False

        base = f_t + f_rp
        if base.min() < lo or base.max() > hi:
            spread = f_rp.max() - f_rp.min()
            if spread > hi - lo:
                f_rp = f_rp * (hi - lo) / spread
            shift = np.clip(thrust / 4.0, lo - f_rp.min(), hi - f_rp.max())
            base = shift + f_rp
        f = base + _max_scale(base, f_y, lo, hi) * f_y
        return np.clip(f, lo, hi), True

    def to_speed(self, thrusts: np.ndarray) -> np.ndarray:
        return np.sqrt(thrusts / self.kf)
