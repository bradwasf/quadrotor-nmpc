from __future__ import annotations

from pathlib import Path

import casadi as ca
import numpy as np

from ftquad.params import GRAVITY, ROTOR_SPIN, QuadParams

NX, NE, NU = 17, 16, 4
NW = 23
NPAR = 7
RK4_SUBSTEPS = 2


def _qmul(a: ca.SX, b: ca.SX) -> ca.SX:
    return ca.vertcat(
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


def _qconj(q: ca.SX) -> ca.SX:
    return ca.vertcat(q[0], -q[1], -q[2], -q[3])


def _rot(q: ca.SX) -> ca.SX:
    w, x, y, z = q[0], q[1], q[2], q[3]
    return ca.vertcat(
        ca.horzcat(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        ca.horzcat(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        ca.horzcat(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def dynamics(x: ca.SX, u: ca.SX, eta: ca.SX, dist: ca.SX, p: QuadParams) -> ca.SX:
    v, q, w, s = x[3:6], x[6:10], x[10:13], x[13:17]
    om = s * p.omega_max
    f = eta * p.kf * om**2
    R = _rot(q)
    vb = R.T @ v
    D = ca.DM(p.rotor_drag)
    force = ca.vertcat(0, 0, ca.sum1(f))
    torque = ca.SX.zeros(3)
    s_dot = (u - s) / p.motor_tau
    h = 0
    h_dot = 0
    for i in range(4):
        r = ca.DM(p.rotor_pos[i])
        fd = -0.25 * eta[i] * D * (vb + ca.cross(w, r))
        force += fd
        torque += ca.cross(r, fd) + ca.cross(r, ca.vertcat(0, 0, f[i]))
        torque[2] -= ROTOR_SPIN[i] * p.kappa * f[i]
        h += p.rotor_inertia * ROTOR_SPIN[i] * eta[i] * om[i]
        h_dot += p.rotor_inertia * ROTOR_SPIN[i] * eta[i] * s_dot[i] * p.omega_max
    torque += ca.vertcat(-w[1] * h, w[0] * h, -h_dot)
    J = ca.DM(p.J)
    acc = R @ force / p.mass + ca.vertcat(0, 0, -GRAVITY) + dist
    w_dot = ca.solve(J, torque - ca.cross(w, J @ w))
    q_dot = 0.5 * _qmul(q, ca.vertcat(0, w))
    return ca.vertcat(v, acc, q_dot, w_dot, s_dot)


def _rk4(x: ca.SX, u: ca.SX, par: ca.SX, h: ca.SX | float, p: QuadParams, steps: int) -> ca.SX:
    eta, dist = par[0:4], par[4:7]
    dt = h / steps
    for _ in range(steps):
        k1 = dynamics(x, u, eta, dist, p)
        k2 = dynamics(x + 0.5 * dt * k1, u, eta, dist, p)
        k3 = dynamics(x + 0.5 * dt * k2, u, eta, dist, p)
        k4 = dynamics(x + dt * k3, u, eta, dist, p)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return ca.vertcat(x[0:6], x[6:10] / ca.norm_2(x[6:10]), x[10:17])


def _retract(x: ca.SX, dx: ca.SX) -> ca.SX:
    dq = ca.vertcat(1, 0.5 * dx[6:9])
    q = _qmul(x[6:10], dq / ca.norm_2(dq))
    return ca.vertcat(x[0:6] + dx[0:6], q, x[10:17] + dx[9:16])


def _local(x_ref: ca.SX, x: ca.SX) -> ca.SX:
    qe = _qmul(_qconj(x_ref[6:10]), x[6:10])
    return ca.vertcat(x[0:6] - x_ref[0:6], 2 * ca.sign(qe[0]) * qe[1:4],
                      x[10:17] - x_ref[10:17])


def _residual(x: ca.SX, x_ref: ca.SX, axis: ca.SX) -> ca.SX:
    qe = _qmul(_qconj(x_ref[6:10]), x[6:10])
    n = _rot(qe) @ axis
    tilt = 2 * n[0:2] / ca.sqrt(2 * (1 + n[2]) + 1e-6)
    yaw = 2 * qe[3] * ca.sign(qe[0]) / ca.sqrt(qe[0] * qe[0] + qe[3] * qe[3] + 1e-9)
    return ca.vertcat(x[0:6] - x_ref[0:6], tilt, yaw, x[10:17] - x_ref[10:17])


def build_functions(p: QuadParams, dt: float) -> dict[str, ca.Function]:
    x, xn, xr = ca.SX.sym("x", NX), ca.SX.sym("xn", NX), ca.SX.sym("xr", NX)
    u, ur = ca.SX.sym("u", NU), ca.SX.sym("ur", NU)
    par = ca.SX.sym("par", NPAR)
    wts = ca.SX.sym("w", NW)
    dx = ca.SX.sym("dx", NE)
    h = ca.SX.sym("h")
    zero = ca.DM.zeros(NE)

    e = _local(xn, _rk4(_retract(x, dx), u, par, dt, p, RK4_SUBSTEPS))
    A = ca.substitute(ca.jacobian(e, dx), dx, zero)
    B = ca.substitute(ca.jacobian(e, u), dx, zero)
    d = ca.substitute(e, dx, zero)
    stage = ca.Function("ftq_stage", [x, u, xn, par],
                        [ca.densify(A), ca.densify(B), ca.densify(d)])

    res = _residual(_retract(x, dx), xr, wts[NE + NU:NW])
    Jr = ca.substitute(ca.jacobian(res, dx), dx, zero)
    res0 = ca.substitute(res, dx, zero)
    wx, wu = wts[0:NE], wts[NE:NE + NU]
    Q = Jr.T @ ca.diag(wx) @ Jr
    q = Jr.T @ (wx * res0)
    val = 0.5 * ca.dot(res0, wx * res0) + 0.5 * ca.dot(u - ur, wu * (u - ur))
    cost = ca.Function("ftq_cost", [x, u, xr, ur, wts],
                       [ca.densify(Q), ca.densify(q), wu, wu * (u - ur), val])

    return {
        "stage": stage,
        "cost": cost,
        "local": ca.Function("ftq_local", [xr, x], [_local(xr, x)]),
        "retract": ca.Function("ftq_retract", [x, dx], [_retract(x, dx)]),
        "predict": ca.Function("ftq_predict", [x, u, h, par], [_rk4(x, u, par, h, p, 1)]),
        "dynamics": ca.Function("ftq_dynamics", [x, u, par],
                                [dynamics(x, u, par[0:4], par[4:7], p)]),
        "step": ca.Function("ftq_step", [x, u, par], [_rk4(x, u, par, dt, p, RK4_SUBSTEPS)]),
        "residual": ca.Function("ftq_residual", [x, xr, wts], [_residual(x, xr, wts[NE + NU:NW])]),
    }


def generate_c(p: QuadParams, dt: float, out_dir: Path) -> None:
    fns = build_functions(p, dt)
    gen = ca.CodeGenerator("ftq_model", {"with_header": True})
    for name in ("stage", "cost", "local", "retract", "predict"):
        gen.add(fns[name])
    gen.generate(str(out_dir) + "/")


def state_vector(p: np.ndarray, v: np.ndarray, q: np.ndarray, w: np.ndarray,
                 rotor_speeds: np.ndarray, params: QuadParams) -> np.ndarray:
    return np.concatenate([p, v, q, w, rotor_speeds / params.omega_max])
