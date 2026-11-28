from __future__ import annotations

import math

import numpy as np

from ftquad.params import GRAVITY, ROTOR_SPIN, QuadParams

NX = 17
IP, IV, IQ, IW, IO = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), slice(13, 17)

Vec3 = tuple[float, float, float]
Vec4 = tuple[float, float, float, float]


def hover_state(params: QuadParams, position: Vec3 = (0.0, 0.0, 1.0)) -> np.ndarray:
    x = np.zeros(NX)
    x[IP] = position
    x[6] = 1.0
    x[IO] = params.omega_hover
    return x


class QuadDynamics:
    def __init__(self, params: QuadParams):
        self.params = params
        p = params
        self._rotors = [
            (float(r[0]), float(r[1]), float(s)) for r, s in zip(p.rotor_pos, ROTOR_SPIN,
                                                                    strict=True)
        ]
        self._om_lo, self._om_hi = p.omega_min, p.omega_max
        self._drag_ref = 1.0 / p.omega_hover if p.rotor_drag_speed_scaling else 0.0

    def deriv(self, x: list[float], cmd: Vec4, wind: Vec3, eff: Vec4) -> tuple[list[float], Vec3]:
        p = self.params
        (_, _, _, vx, vy, vz, qw, qx, qy, qz, wx, wy, wz, o0, o1, o2, o3) = x
        r00 = 1 - 2 * (qy * qy + qz * qz)
        r01 = 2 * (qx * qy - qw * qz)
        r02 = 2 * (qx * qz + qw * qy)
        r10 = 2 * (qx * qy + qw * qz)
        r11 = 1 - 2 * (qx * qx + qz * qz)
        r12 = 2 * (qy * qz - qw * qx)
        r20 = 2 * (qx * qz - qw * qy)
        r21 = 2 * (qy * qz + qw * qx)
        r22 = 1 - 2 * (qx * qx + qy * qy)

        ax, ay, az = vx - wind[0], vy - wind[1], vz - wind[2]
        ub = r00 * ax + r10 * ay + r20 * az
        vb = r01 * ax + r11 * ay + r21 * az
        wb = r02 * ax + r12 * ay + r22 * az

        dx, dy, dz = p.rotor_drag
        kf, kappa, tau_m = p.kf, p.kappa, p.motor_tau
        fx = fy = fz = tx = ty = tz = 0.0
        h = hdot = 0.0
        odot = []
        for (xi, yi, si), oi, ci, ei in zip(self._rotors, (o0, o1, o2, o3), cmd, eff,
                                            strict=True):
            fi = ei * kf * oi * oi
            fz += fi
            tx += yi * fi
            ty -= xi * fi
            tz -= si * kappa * fi
            g = 0.25 * ei * (oi * self._drag_ref if self._drag_ref else 1.0)
            fdx = -g * dx * (ub - wz * yi)
            fdy = -g * dy * (vb + wz * xi)
            fdz = -g * dz * (wb + wx * yi - wy * xi)
            fx += fdx
            fy += fdy
            fz += fdz
            tx += yi * fdz
            ty -= xi * fdz
            tz += xi * fdy - yi * fdx
            od = (min(max(ci, self._om_lo), self._om_hi) - oi) / tau_m
            odot.append(od)
            h += si * ei * oi
            hdot += si * ei * od

        cqx, cqy, cqz = p.body_drag
        speed = math.sqrt(ub * ub + vb * vb + wb * wb)
        fx -= cqx * speed * ub
        fy -= cqy * speed * vb
        fz -= cqz * speed * wb
        wn = math.sqrt(wx * wx + wy * wy + wz * wz) * p.body_rot_drag
        tx -= wn * wx
        ty -= wn * wy
        tz -= wn * wz

        jr = p.rotor_inertia
        tx -= wy * jr * h
        ty += wx * jr * h
        tz -= jr * hdot

        sx, sy, sz = fx / p.mass, fy / p.mass, fz / p.mass
        jx, jy, jz = p.inertia
        return [
            vx, vy, vz,
            r00 * sx + r01 * sy + r02 * sz,
            r10 * sx + r11 * sy + r12 * sz,
            r20 * sx + r21 * sy + r22 * sz - GRAVITY,
            0.5 * (-qx * wx - qy * wy - qz * wz),
            0.5 * (qw * wx + qy * wz - qz * wy),
            0.5 * (qw * wy - qx * wz + qz * wx),
            0.5 * (qw * wz + qx * wy - qy * wx),
            (tx - (jz - jy) * wy * wz) / jx,
            (ty - (jx - jz) * wz * wx) / jy,
            (tz - (jy - jx) * wx * wy) / jz,
            *odot,
        ], (sx, sy, sz)

    def step(
        self, x: np.ndarray, cmd: Vec4, wind: Vec3, eff: Vec4, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        k1, sf = self.deriv(x.tolist(), cmd, wind, eff)
        k1 = np.array(k1)
        k2 = np.array(self.deriv((x + 0.5 * dt * k1).tolist(), cmd, wind, eff)[0])
        k3 = np.array(self.deriv((x + 0.5 * dt * k2).tolist(), cmd, wind, eff)[0])
        k4 = np.array(self.deriv((x + dt * k3).tolist(), cmd, wind, eff)[0])
        xn = x + (dt / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)
        q = xn[IQ]
        xn[IQ] = q / math.sqrt(q @ q)
        return xn, np.array(sf)
