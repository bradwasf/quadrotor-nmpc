from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from ftquad.control.geometric import GeometricGains
from ftquad.dynamics import QuadDynamics, hover_state
from ftquad.params import GRAVITY, QuadParams
from ftquad.rotations import quat_exp

CHANNELS = ("x", "y", "z", "roll", "pitch", "yaw")
NS = 16
SUBSYSTEMS = {
    "longitudinal": ((0, 3, 7, 10), ("x", "pitch")),
    "lateral": ((1, 4, 6, 9), ("y", "roll")),
    "heave": ((2, 5), ("z",)),
    "yaw": ((8, 11), ("yaw",)),
}


def subsystem_of(channel: str) -> str:
    return next(name for name, (_, chans) in SUBSYSTEMS.items() if channel in chans)


def linearize_hover(params: QuadParams) -> tuple[np.ndarray, np.ndarray]:
    dyn = QuadDynamics(params)
    x0 = hover_state(params)
    u0 = np.full(4, params.omega_hover)

    def f(z: np.ndarray, u: np.ndarray) -> np.ndarray:
        x = x0.copy()
        x[0:6] += z[0:6]
        x[6:10] = quat_exp(z[6:9])
        x[10:17] += z[9:16]
        dx = np.array(dyn.deriv(x.tolist(), tuple(u), (0.0, 0.0, 0.0), (1.0,) * 4)[0])
        return np.concatenate([dx[0:6], 2.0 * dx[7:10], dx[10:17]])

    A = np.zeros((NS, NS))
    B = np.zeros((NS, 4))
    for i in range(NS):
        dz = np.zeros(NS)
        dz[i] = 1e-4 if i >= 12 else 1e-6
        A[:, i] = (f(dz, u0) - f(-dz, u0)) / (2 * dz[i])
    for i in range(4):
        du = np.zeros(4)
        du[i] = 1e-3
        B[:, i] = (f(np.zeros(NS), u0 + du) - f(np.zeros(NS), u0 - du)) / 2e-3
    return A, B


@dataclass
class Margins:
    channel: str
    gain_margin_db: float
    phase_margin_deg: float
    gain_crossover: float
    phase_crossover: float
    delay_margin: float
    gain_margin_exact_db: float


class HoverLoop:
    def __init__(self, params: QuadParams, gains: GeometricGains, period: float, delay: float):
        self.params = params
        self.period = period
        self.delay = delay
        self.A, self.B = linearize_hover(params)
        p = params
        K = np.zeros((6, 12))
        K[0:3, 0:3] = np.diag(gains.kp)
        K[0:3, 3:6] = np.diag(gains.kv)
        K[3:6, 6:9] = np.diag(gains.kr)
        K[3:6, 9:12] = np.diag(gains.kw)
        self.K = K
        tilt = np.zeros((3, 3))
        tilt[0, 1] = -1.0 / GRAVITY
        tilt[1, 0] = 1.0 / GRAVITY
        wrench = np.zeros((4, 6))
        wrench[0, 2] = p.mass
        wrench[1:4, 0:3] = p.J @ np.diag(gains.kr) @ tilt
        wrench[1:4, 3:6] = p.J
        self.M = np.linalg.inv(p.allocation) @ wrench / (2.0 * p.kf * p.omega_hover)
        self.C = np.hstack([np.eye(12), np.zeros((12, 4))])
        self.active = [i for i in range(6) if np.any(K[i] != 0.0)]

    def _discretize(self, delay: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        Ts = self.period
        d = max(1, int(np.ceil(delay / Ts - 1e-9)))
        frac = delay - (d - 1) * Ts

        def gamma(t: float) -> np.ndarray:
            blk = np.zeros((NS + 4, NS + 4))
            blk[:NS, :NS] = self.A
            blk[:NS, NS:] = self.B
            return expm(blk * t)[:NS, NS:]

        Phi = expm(self.A * Ts)
        G0 = gamma(Ts - frac)
        G1 = expm(self.A * (Ts - frac)) @ gamma(frac)
        return Phi, G0, G1, d

    def loop_tf(self, w: np.ndarray) -> np.ndarray:
        Phi, G0, G1, d = self._discretize(self.delay)
        out = np.empty((len(w), 6, 6), dtype=complex)
        eye = np.eye(NS)
        for i, wi in enumerate(w):
            z = np.exp(1j * wi * self.period)
            P = self.C @ np.linalg.solve(z * eye - Phi, (G0 * z ** (1 - d) + G1 * z**-d) @ self.M)
            out[i] = self.K @ P
        return out

    def loop_at_a_time(self, channel: int, w: np.ndarray) -> np.ndarray:
        L = self.loop_tf(w)
        o = [i for i in self.active if i != channel]
        out = np.empty(len(w), dtype=complex)
        for k in range(len(w)):
            Loo = L[k][np.ix_(o, o)]
            out[k] = L[k, channel, channel] - L[k, channel, o] @ np.linalg.solve(
                np.eye(len(o)) + Loo, L[k][o, channel])
        return out

    def closed_loop_radius(self, subsystem: str, extra_delay: float = 0.0,
                           gain_scale: np.ndarray | None = None,
                           oscillatory: bool = False) -> float:
        Phi, G0, G1, d = self._discretize(self.delay + extra_delay)
        scale = np.ones(6) if gain_scale is None else np.asarray(gain_scale)
        F = -self.M @ (np.diag(scale) @ self.K) @ self.C
        n = NS
        Acl = np.zeros((n + 4 * d, n + 4 * d))
        Acl[:n, :n] = Phi
        Acl[:n, n + 4 * (d - 1):n + 4 * d] = G1
        if d == 1:
            Acl[:n, :n] += G0 @ F
        else:
            Acl[:n, n + 4 * (d - 2):n + 4 * (d - 1)] = G0
        Acl[n:n + 4, :n] = F
        for j in range(1, d):
            Acl[n + 4 * j:n + 4 * (j + 1), n + 4 * (j - 1):n + 4 * j] = np.eye(4)
        vals, vecs = np.linalg.eig(Acl)
        own = list(SUBSYSTEMS[subsystem][0])
        share = np.sum(np.abs(vecs[own, :]) ** 2, axis=0)
        total = np.sum(np.abs(vecs[0:12, :]) ** 2, axis=0) + 1e-30
        mask = share / total > 0.5
        if oscillatory:
            mask &= np.abs(vals.imag) > 1e-9
        return float(np.max(np.abs(vals[mask]))) if mask.any() else 0.0

    @staticmethod
    def _first_unstable(fun, lo: float, hi: float) -> float:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if fun(mid) < 1.0 else (lo, mid)
        return 0.5 * (lo + hi)

    def loop_delay_margin(self, subsystem: str, upper: float = 0.5) -> float:
        return self._first_unstable(
            lambda tau: self.closed_loop_radius(subsystem, extra_delay=tau), 0.0, upper)

    def margins(self, channel: int) -> Margins:
        w = np.logspace(-1.5, np.log10(0.98 * np.pi / self.period), 8000)
        L = self.loop_at_a_time(channel, w)
        mag = np.abs(L)
        phase = np.unwrap(np.angle(L))
        phase -= 2 * np.pi * np.round((phase[0] + np.pi) / (2 * np.pi))

        ig = int(np.nonzero((mag[:-1] - 1.0) * (mag[1:] - 1.0) <= 0)[0][-1])
        t = -np.log(mag[ig]) / (np.log(mag[ig + 1]) - np.log(mag[ig]))
        wc = w[ig] * (w[ig + 1] / w[ig]) ** t
        pm = np.pi + phase[ig] + t * (phase[ig + 1] - phase[ig])
        ip = ig + int(np.nonzero((phase[ig:-1] + np.pi) * (phase[ig + 1:] + np.pi) <= 0)[0][0])
        t = (-np.pi - phase[ip]) / (phase[ip + 1] - phase[ip])
        wp = w[ip] * (w[ip + 1] / w[ip]) ** t
        gm = -20 * np.log10(mag[ip] * (mag[ip + 1] / mag[ip]) ** t)

        def radius_for_gain(g: float) -> float:
            scale = np.ones(6)
            scale[channel] = g
            return self.closed_loop_radius(subsystem_of(CHANNELS[channel]), gain_scale=scale)

        gm_exact = 20 * np.log10(
            self._first_unstable(radius_for_gain, 1.0, 10 ** ((gm + 6) / 20)))
        return Margins(CHANNELS[channel], float(gm), float(np.degrees(pm)), float(wc), float(wp),
                       float(pm / wc), float(gm_exact))
