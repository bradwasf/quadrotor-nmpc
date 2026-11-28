from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ftquad.params import GRAVITY, SensorParams
from ftquad.rotations import (
    quat_conj,
    quat_exp,
    quat_log,
    quat_mul,
    quat_normalize,
    quat_to_rot,
    rot_exp,
    skew,
)

_G = np.array([0.0, 0.0, -GRAVITY])
_I3 = np.eye(3)
_I15 = np.eye(15)
_BUF = 64
SP, SV, ST, SBG, SBA = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15)


@dataclass
class Estimate:
    p: np.ndarray
    v: np.ndarray
    q: np.ndarray
    w: np.ndarray
    a_body: np.ndarray
    dist: np.ndarray = field(default_factory=lambda: np.zeros(3))


class ESKF:
    def __init__(self, sensors: SensorParams, p: np.ndarray, v: np.ndarray, q: np.ndarray,
                 sigma0: np.ndarray):
        self.sp = sensors
        self.p, self.v, self.q = p.copy(), v.copy(), quat_normalize(q)
        self.bg, self.ba = np.zeros(3), np.zeros(3)
        self.P = np.diag(np.asarray(sigma0, dtype=float) ** 2)
        self._prev: tuple[np.ndarray, np.ndarray] | None = None
        self._R = quat_to_rot(self.q)
        self._buf_t = np.full(_BUF, -np.inf)
        self._buf_p = np.zeros((_BUF, 3))
        self._buf_R = np.tile(_I3, (_BUF, 1, 1))
        self._head = 0
        self.w = np.zeros(3)
        self.a_body = -_G.copy()
        self.nis: dict[str, list[float]] = {"pos": [], "mag": []}

    @staticmethod
    def default_sigma0(sensors: SensorParams) -> np.ndarray:
        return np.concatenate([
            np.full(3, 0.05), np.full(3, 0.05), np.full(3, 0.03),
            np.full(3, sensors.gyro_bias_init), np.full(3, sensors.accel_bias_init),
        ])

    def estimate(self) -> Estimate:
        return Estimate(self.p, self.v, self.q, self.w, self.a_body)

    def predict(self, gyro: np.ndarray, accel: np.ndarray, t: float, dt: float) -> None:
        sp = self.sp
        saturated = np.abs(gyro) >= 0.999 * sp.gyro_range
        if self._prev is None:
            self._prev = (gyro, accel)
            self.w, self.a_body = gyro - self.bg, accel - self.ba
            self._push(t)
            return
        w = 0.5 * (gyro + self._prev[0]) - self.bg
        a = 0.5 * (accel + self._prev[1]) - self.ba
        self._prev = (gyro, accel)

        dq = quat_exp(w * dt)
        R_mid = quat_to_rot(quat_mul(self.q, quat_exp(0.5 * w * dt)))
        acc = R_mid @ a + _G
        self.p = self.p + self.v * dt + 0.5 * acc * dt * dt
        self.v = self.v + acc * dt
        self.q = quat_normalize(quat_mul(self.q, dq))

        F = _I15.copy()
        F[SP, SV] = _I3 * dt
        F[SV, ST] = -R_mid @ skew(a) * dt
        F[SV, SBA] = -R_mid * dt
        F[ST, ST] = quat_to_rot(dq).T
        F[ST, SBG] = -_I3 * dt
        P = F @ self.P @ F.T
        idx = np.arange(15)
        qd = np.empty(15)
        qd[SP] = 0.0
        qd[SV] = sp.accel_noise_density**2 * dt
        qd[ST] = sp.gyro_noise_density**2 * dt
        qd[SBG] = sp.gyro_bias_walk**2 * dt
        qd[SBA] = sp.accel_bias_walk**2 * dt
        if saturated.any():
            qd[6:9][saturated] += (0.5 * sp.gyro_range) ** 2 * dt
        P[idx, idx] += qd
        self.P = P

        self._R = quat_to_rot(self.q)
        self.w, self.a_body = gyro - self.bg, accel - self.ba
        self._push(t)

    def _push(self, t: float) -> None:
        i = self._head
        self._buf_t[i], self._buf_p[i], self._buf_R[i] = t, self.p, self._R
        self._head = (i + 1) % _BUF

    def _lookup(self, t_valid: float) -> tuple[float, np.ndarray, np.ndarray]:
        i = int(np.argmin(np.abs(self._buf_t - t_valid)))
        return float(self._buf_t[i]), self._buf_p[i], self._buf_R[i]

    def update_position(self, z: np.ndarray, t_valid: float, t_now: float) -> float:
        t_buf, p_then, _ = self._lookup(t_valid)
        H = np.zeros((3, 15))
        H[:, SP] = _I3
        H[:, SV] = -(t_now - t_buf) * _I3
        return self._update("pos", z - p_then, H, self.sp.pos_sigma**2 * _I3)

    def update_mag(self, z: np.ndarray, t_valid: float) -> float:
        _, _, R_then = self._lookup(t_valid)
        z_hat = R_then.T @ self.sp.mag_field
        H = np.zeros((3, 15))
        H[:, ST] = skew(z_hat) @ (R_then.T @ self._R)
        return self._update("mag", z - z_hat, H, self.sp.mag_sigma**2 * _I3)

    def _update(self, kind: str, nu: np.ndarray, H: np.ndarray, Rm: np.ndarray) -> float:
        PHt = self.P @ H.T
        S = H @ PHt + Rm
        K = np.linalg.solve(S, PHt.T).T
        nis = float(nu @ np.linalg.solve(S, nu))
        dx = K @ nu
        IKH = _I15 - K @ H
        P = IKH @ self.P @ IKH.T + K @ Rm @ K.T

        self.p = self.p + dx[SP]
        self.v = self.v + dx[SV]
        self.q = quat_normalize(quat_mul(self.q, quat_exp(dx[ST])))
        self.bg = self.bg + dx[SBG]
        self.ba = self.ba + dx[SBA]
        G = _I15.copy()
        G[ST, ST] = _I3 - 0.5 * skew(dx[ST])
        self.P = G @ P @ G.T
        self._buf_p += dx[SP]
        self._buf_R = rot_exp(self._R @ dx[ST]) @ self._buf_R
        self._R = quat_to_rot(self.q)
        self.nis[kind].append(nis)
        return nis

    def error(self, p: np.ndarray, v: np.ndarray, q: np.ndarray, bg: np.ndarray,
              ba: np.ndarray) -> np.ndarray:
        dth = quat_log(quat_mul(quat_conj(self.q), q))
        return np.concatenate([p - self.p, v - self.v, dth, bg - self.bg, ba - self.ba])

    def nees(self, err: np.ndarray) -> float:
        return float(err @ np.linalg.solve(self.P, err))
