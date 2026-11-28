from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ftquad.params import ROTOR_SPIN, QuadParams


@dataclass(frozen=True)
class FDIConfig:
    cutoff_hz: float = 40.0
    loss_fraction: float = 0.5
    min_deficit: float = 0.6
    min_explained: float = 0.8
    persistence: float = 0.010
    thrust_weight: float = 0.5


class _Butter2:
    def __init__(self, cutoff_hz: float, dt: float, dim: int):
        k = math.tan(math.pi * cutoff_hz * dt)
        norm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
        self.b0 = k * k * norm
        self.a1 = 2.0 * (k * k - 1.0) * norm
        self.a2 = (1.0 - math.sqrt(2.0) * k + k * k) * norm
        self.z1 = np.zeros(dim)
        self.z2 = np.zeros(dim)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = self.b0 * x + self.z1
        self.z1 = 2.0 * self.b0 * x - self.a1 * y + self.z2
        self.z2 = self.b0 * x - self.a2 * y
        return y


class RotorFDI:
    def __init__(self, params: QuadParams, dt: float, config: FDIConfig | None = None):
        self.p = params
        self.cfg = config or FDIConfig()
        self.dt = dt
        r = self._r = params.rotor_pos
        arm = float(np.hypot(params.arm_x, params.arm_y))
        self._scale = np.array([self.cfg.thrust_weight, 1.0 / arm, 1.0 / arm])
        self._g = (np.vstack([np.ones(4), r[:, 1], -r[:, 0]]) * self._scale[:, None]).T
        self._gg = np.einsum("ij,ij->i", self._g, self._g)
        self._lp_res = _Butter2(self.cfg.cutoff_hz, dt, 3)
        self._lp_f = _Butter2(self.cfg.cutoff_hz, dt, 4)
        self._w_prev: np.ndarray | None = None
        self._count = np.zeros(4, dtype=int)
        self._need = max(1, round(self.cfg.persistence / dt))
        self.failed: int | None = None
        self.deficit = np.zeros(4)
        self.effectiveness = np.ones(4)
        self.max_count = 0

    def update(self, w: np.ndarray, a_body: np.ndarray, v_body: np.ndarray,
               rotor_speeds: np.ndarray) -> int | None:
        if self._w_prev is None:
            self._w_prev = w.copy()
            return None
        p = self.p
        w_dot = (w - self._w_prev) / self.dt
        self._w_prev = w.copy()
        jx, jy, jz = p.inertia

        f = p.kf * rotor_speeds**2
        h = p.rotor_inertia * float(ROTOR_SPIN @ rotor_speeds)
        r = self._r
        dz = p.rotor_drag[2]
        meas = np.array([
            p.mass * a_body[2],
            jx * w_dot[0] + (jz - jy) * w[1] * w[2],
            jy * w_dot[1] + (jx - jz) * w[2] * w[0],
        ])
        model = np.array([
            f.sum() - dz * v_body[2],
            float(r[:, 1] @ f) - dz * p.arm_y**2 * w[0] - w[1] * h,
            float(-r[:, 0] @ f) - dz * p.arm_x**2 * w[1] + w[0] * h,
        ])
        res = self._lp_res((meas - model) * self._scale)
        f_lp = self._lp_f(f)
        if self.failed is not None:
            return None

        proj = -(self._g @ res)
        self.deficit = proj / self._gg
        energy = float(res @ res) + 1e-12
        explained = np.where(proj > 0, proj * proj / (self._gg * energy), 0.0)
        self.effectiveness = np.clip(1.0 - self.deficit / np.maximum(f_lp, 0.3), 0.0, 1.0)
        cfg = self.cfg
        hit = ((self.deficit > cfg.loss_fraction * f_lp) & (self.deficit > cfg.min_deficit)
               & (explained > cfg.min_explained))
        self._count = np.where(hit, self._count + 1, 0)
        i = int(np.argmax(self._count))
        self.max_count = max(self.max_count, int(self._count[i]))
        if self._count[i] >= self._need:
            self.failed = i
            return i
        return None
