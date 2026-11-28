import casadi as ca
import numpy as np
import pytest

from ftquad.eskf import Estimate
from ftquad.nmpc.controller import NMPCConfig, NMPCController, _ptr
from ftquad.nmpc.model import NE, NU, NX, build_functions
from ftquad.params import QuadParams
from ftquad.trajectory.library import hover

TIGHT = NMPCConfig(max_ipm=60, mu_tol=1e-12)


def _controller(cfg: NMPCConfig = TIGHT) -> NMPCController:
    c = NMPCController(QuadParams(), hover((0.0, 0.0, 1.0), 5.0), cfg)
    c._fill_reference(0.0)
    c._X[:] = c._xref
    c._U[:] = np.clip(c._uref, c._lb, c._ub)
    return c


def _state(offset) -> np.ndarray:
    p = QuadParams()
    x0 = np.zeros(NX)
    x0[0:3] = np.array([0.0, 0.0, 1.0]) + offset
    x0[6] = 1.0
    x0[13:17] = p.omega_hover / p.omega_max
    return x0


def _qp_kkt(c: NMPCController, x0: np.ndarray) -> tuple[float, float, int]:
    fns = build_functions(c.params, c.cfg.dt)
    n = c.cfg.horizon
    X, U = c._X.copy(), c._U.copy()
    lin = [[np.array(m) for m in fns["stage"](X[k], U[k], X[k + 1], c._par)] for k in range(n)]
    cost = [[np.array(m) for m in fns["cost"](X[k], U[k], c._xref[k], c._uref[k], c._W)]
            for k in range(n)]
    QN, qN = (np.array(m) for m in fns["cost"](X[n], U[n - 1], c._xref[n], U[n - 1],
                                                c._WN)[:2])
    dx0 = np.array(fns["local"](X[0], x0)).ravel()

    assert c.rti_step(x0)
    dx, v = np.zeros((n + 1, NE)), np.zeros((n, NU))
    c._lib.ftq_last_step(_ptr(dx), _ptr(v))

    dyn = np.abs(dx[0] - dx0).max()
    for k in range(n):
        A, B, d = lin[k]
        dyn = max(dyn, np.abs(dx[k + 1] - (A @ dx[k] + B @ v[k] + d.ravel())).max())
    lam = QN @ dx[n] + qN.ravel()
    violation, active = 0.0, 0
    for k in reversed(range(n)):
        A, B, _ = lin[k]
        Q, q, R, r, _ = cost[k]
        g = (R.ravel() + c.cfg.levenberg) * v[k] + r.ravel() + B.T @ lam
        lo, hi = c._lb - U[k], c._ub - U[k]
        for j in range(NU):
            if hi[j] - lo[j] < 1e-9:
                violation = max(violation, abs(v[k, j] - lo[j]))
            elif v[k, j] - lo[j] < 1e-6:
                active += 1
                violation = max(violation, max(0.0, -g[j]))
            elif hi[j] - v[k, j] < 1e-6:
                active += 1
                violation = max(violation, max(0.0, g[j]))
            else:
                violation = max(violation, abs(g[j]))
        lam = Q @ dx[k] + q.ravel() + A.T @ lam
    return dyn, violation, active


def test_riccati_solution_satisfies_kkt_unconstrained():
    dyn, violation, active = _qp_kkt(_controller(), _state([0.1, -0.05, 0.05]))
    assert active == 0 and dyn < 1e-9 and violation < 1e-8


def test_interior_point_solution_satisfies_kkt_with_active_bounds():
    c = _controller()
    x0 = _state([1.5, -0.8, -0.6])
    for _ in range(2):
        c.rti_step(x0)
    dyn, violation, active = _qp_kkt(c, x0)
    assert active >= 4
    assert dyn < 1e-8 and violation < 1e-5


def test_interior_point_handles_a_pinned_rotor():
    c = _controller()
    c.declare_failure(2)
    c._fill_reference(0.0)
    dyn, violation, active = _qp_kkt(c, _state([0.3, 0.2, -0.2]))
    assert dyn < 1e-8 and violation < 1e-5
    assert np.all(c._U[:, 2] == c._lb[2])


def test_sqp_converges_to_the_ipopt_solution():
    c = _controller()
    x0 = _state([0.6, -0.3, 0.2])
    iterations = 0
    while iterations < 150 and (iterations == 0 or c.info.step > 1e-8):
        c.rti_step(x0)
        iterations += 1
    assert iterations < 100
    assert np.any(c._U >= c._ub - 1e-6) or np.any(c._U <= c._lb + 1e-6)

    fns = build_functions(c.params, c.cfg.dt)
    n = c.cfg.horizon
    opti = ca.Opti()
    X, U = opti.variable(NX, n + 1), opti.variable(NU, n)
    W, WN = c._W, c._WN
    cost = 0
    opti.subject_to(X[:, 0] == x0)
    for k in range(n):
        r = fns["residual"](X[:, k], c._xref[k], W)
        du = U[:, k] - c._uref[k]
        cost += 0.5 * ca.dot(r, W[:16] * r) + 0.5 * ca.dot(du, W[16:20] * du)
        opti.subject_to(X[:, k + 1] == fns["step"](X[:, k], U[:, k], c._par))
        opti.subject_to(opti.bounded(c._lb, U[:, k], c._ub))
    r = fns["residual"](X[:, n], c._xref[n], WN)
    cost += 0.5 * ca.dot(r, WN[:16] * r)
    opti.minimize(cost)
    opti.set_initial(X, c._xref.T)
    opti.set_initial(U, c._uref.T)
    opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "tol": 1e-10})
    sol = opti.solve()
    assert np.abs(c._U - sol.value(U).T).max() < 1e-4
    assert np.abs(c._X[:, :3] - sol.value(X).T[:, :3]).max() < 1e-5


def test_solve_time_budget():
    cfg = NMPCConfig()
    c = _controller(cfg)
    est = Estimate(np.array([0.4, -0.3, 0.8]), np.zeros(3), np.array([1.0, 0, 0, 0]),
                   np.zeros(3), np.zeros(3))
    speeds = np.full(4, c.params.omega_hover)
    times = []
    for k in range(300):
        c.update(0.01 * k, est, speeds)
        times.append(c.last_solve_ms)
    times = np.array(times[5:])
    assert np.median(times) < 0.3 * 1e3 / cfg.rate
    assert np.percentile(times, 99) < 1e3 / cfg.rate


def test_solver_recovers_from_a_corrupted_guess():
    c = _controller(NMPCConfig())
    est = Estimate(np.array([0.0, 0.0, 1.0]), np.zeros(3), np.array([1.0, 0, 0, 0]),
                   np.zeros(3), np.zeros(3))
    speeds = np.full(4, c.params.omega_hover)
    c.update(0.0, est, speeds)
    c._X[3, 4] = np.nan
    cmd = c.update(0.01, est, speeds)
    assert c.info.failures == 1 and np.all(np.isfinite(cmd))
    cmd = c.update(0.02, est, speeds)
    assert np.all(np.isfinite(c._X)) and np.allclose(cmd, c.params.omega_hover, rtol=0.05)


@pytest.mark.parametrize("rotor", [0, 3])
def test_generated_library_is_cached(rotor):
    from ftquad.nmpc.build import build_dir

    p = QuadParams()
    assert build_dir(p, 20, 0.05) == build_dir(p, 20, 0.05)
    assert build_dir(p, 20, 0.05) != build_dir(p.scaled(mass=1.1), 20, 0.05)
