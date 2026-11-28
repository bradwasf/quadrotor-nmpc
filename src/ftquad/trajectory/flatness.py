from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ftquad.params import GRAVITY, QuadParams


@dataclass
class ReferenceTable:
    dt: float
    p: np.ndarray
    v: np.ndarray
    a: np.ndarray
    q: np.ndarray
    w: np.ndarray
    alpha: np.ndarray
    thrust: np.ndarray
    gates: np.ndarray | None = None

    @property
    def duration(self) -> float:
        return (len(self.p) - 1) * self.dt

    def _index(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = np.clip(np.asarray(t, dtype=float) / self.dt, 0.0, len(self.p) - 1.0)
        i = np.minimum(s.astype(int), len(self.p) - 2)
        return i, s - i

    def sample(self, t: np.ndarray | float, fields: tuple[str, ...]) -> list[np.ndarray]:
        i, f = self._index(t)
        out = []
        for name in fields:
            arr = getattr(self, name)
            fb = f[..., None] if arr.ndim == 2 else f
            val = (1.0 - fb) * arr[i] + fb * arr[i + 1]
            if name == "q":
                val = val / np.linalg.norm(val, axis=-1, keepdims=True)
            out.append(val)
        return out

    def rotor_speeds(self, params: QuadParams) -> np.ndarray:
        J = params.J
        torque = self.alpha @ J.T + np.cross(self.w, self.w @ J.T)
        wrench = np.column_stack([params.mass * self.thrust, torque])
        f = np.linalg.solve(params.allocation, wrench.T).T
        return np.sqrt(np.clip(f, params.kf * params.omega_min**2, params.thrust_max) / params.kf)


def flat_to_reference(
    dt: float,
    p: np.ndarray, v: np.ndarray, a: np.ndarray, j: np.ndarray,
    yaw: np.ndarray, yaw_rate: np.ndarray,
    gates: np.ndarray | None = None,
) -> ReferenceTable:
    thrust_vec = a + np.array([0.0, 0.0, GRAVITY])
    c = np.linalg.norm(thrust_vec, axis=1)
    zb = thrust_vec / c[:, None]

    swing = np.column_stack([1.0 + zb[:, 2], -zb[:, 1], zb[:, 0], np.zeros(len(zb))])
    swing /= np.linalg.norm(swing, axis=1, keepdims=True)
    ch, sh = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    q = np.column_stack([
        swing[:, 0] * ch, swing[:, 1] * ch + swing[:, 2] * sh,
        swing[:, 2] * ch - swing[:, 1] * sh, swing[:, 0] * sh,
    ])
    w_, x_, y_, z_ = q.T
    xb = np.column_stack([1 - 2 * (y_**2 + z_**2), 2 * (x_ * y_ + w_ * z_),
                          2 * (x_ * z_ - w_ * y_)])
    yb = np.column_stack([2 * (x_ * y_ - w_ * z_), 1 - 2 * (x_**2 + z_**2),
                          2 * (y_ * z_ + w_ * x_)])

    zb_dot = (j - np.einsum("nd,nd->n", j, zb)[:, None] * zb) / c[:, None]
    wx = -np.einsum("nd,nd->n", zb_dot, yb)
    wy = np.einsum("nd,nd->n", zb_dot, xb)
    wz = np.cross(zb_dot, zb)[:, 2] / (1.0 + zb[:, 2]) + yaw_rate
    w = np.column_stack([wx, wy, wz])

    flip = np.cumprod(np.where(np.einsum("nd,nd->n", q[1:], q[:-1]) < 0, -1.0, 1.0))
    q[1:] *= flip[:, None]
    alpha = np.gradient(w, dt, axis=0) if len(w) > 2 else np.zeros_like(w)
    return ReferenceTable(dt, p, v, a, q, w, alpha, c, gates)
