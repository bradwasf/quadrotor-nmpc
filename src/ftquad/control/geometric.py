from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ftquad.control.allocation import Allocator
from ftquad.eskf import Estimate
from ftquad.params import GRAVITY, QuadParams
from ftquad.rotations import quat_to_rot, skew
from ftquad.trajectory.flatness import ReferenceTable


@dataclass(frozen=True)
class GeometricGains:
    kp: tuple[float, float, float] = (4.0, 4.0, 14.0)
    kv: tuple[float, float, float] = (3.4, 3.4, 6.0)
    kr: tuple[float, float, float] = (120.0, 120.0, 25.0)
    kw: tuple[float, float, float] = (22.0, 22.0, 7.0)


class GeometricController:
    name = "geometric"

    def __init__(self, params: QuadParams, ref: ReferenceTable,
                 gains: GeometricGains | None = None, rate: float = 500.0,
                 compute_delay: float = 0.001, loop_gain: tuple[float, ...] = (1,) * 6):
        self.params = params
        self.gains = gains or GeometricGains()
        self.period = 1.0 / rate
        self.compute_delay = compute_delay
        self.alloc = Allocator(params)
        self.failed_rotor: int | None = None
        self.loop_gain = np.asarray(loop_gain, dtype=float)
        self.set_reference(ref, 0.0)

    def set_reference(self, ref: ReferenceTable, t0: float) -> None:
        self.ref, self.t0 = ref, t0

    def declare_failure(self, rotor: int) -> None:
        self.failed_rotor = rotor

    def update(self, t: float, est: Estimate, rotor_speeds: np.ndarray) -> np.ndarray:
        p, g = self.params, self.gains
        pr, vr, ar, qr, wr, alr = self.ref.sample(
            t - self.t0, ("p", "v", "a", "q", "w", "alpha"))
        R = quat_to_rot(est.q)

        fb = np.asarray(g.kp) * (pr - est.p) + np.asarray(g.kv) * (vr - est.v)
        acc = ar + fb * self.loop_gain[0:3] - est.dist
        acc[2] += GRAVITY
        force = p.mass * acc + R @ (np.asarray(p.rotor_drag) * (R.T @ est.v))
        thrust = max(0.0, float(force @ R[:, 2]))

        b3 = force / max(np.linalg.norm(force), 1e-6)
        R_ref = quat_to_rot(qr)
        axis = np.cross(R_ref[:, 2], b3)
        cos_t = float(R_ref[:, 2] @ b3)
        K = skew(axis)
        Rd = (np.eye(3) + K + K @ K / (1.0 + max(cos_t, -0.999))) @ R_ref

        E = Rd.T @ R
        e_R = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        w_d = E.T @ wr
        e_w = est.w - w_d
        alpha = (-np.asarray(g.kr) * e_R - np.asarray(g.kw) * e_w) * self.loop_gain[3:6]
        alpha += E.T @ alr - np.cross(est.w, w_d)
        J = p.J
        torque = J @ alpha + np.cross(est.w, J @ est.w)

        f, _ = self.alloc.allocate(thrust, torque)
        return self.alloc.to_speed(f)
