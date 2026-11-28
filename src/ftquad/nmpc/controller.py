from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass

import numpy as np

from ftquad.eskf import Estimate
from ftquad.failure import relaxed_hover
from ftquad.nmpc.build import load_library
from ftquad.nmpc.model import NU, NX
from ftquad.params import QuadParams
from ftquad.trajectory.flatness import ReferenceTable

_DBL = ctypes.POINTER(ctypes.c_double)


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(_DBL)


@dataclass(frozen=True)
class NMPCConfig:
    horizon: int = 20
    dt: float = 0.05
    rate: float = 100.0
    compute_delay: float = 0.003
    max_ipm: int = 25
    mu_tol: float = 1e-5
    sqp_iterations: int = 1
    levenberg: float = 2.0
    w_pos: tuple[float, float, float] = (400.0, 400.0, 500.0)
    w_vel: tuple[float, float, float] = (8.0, 8.0, 10.0)
    w_tilt: float = 60.0
    w_yaw: float = 40.0
    w_rate: tuple[float, float, float] = (1.0, 1.0, 1.0)
    w_rotor: float = 0.5
    w_input: float = 2.0
    terminal_scale: float = 5.0
    fail_rho: float = 0.5
    fail_w_tilt: float = 80.0
    fail_w_rate: tuple[float, float, float] = (0.3, 0.3, 0.1)
    fail_w_pos: tuple[float, float, float] = (60.0, 60.0, 300.0)
    fail_w_vel: tuple[float, float, float] = (20.0, 20.0, 30.0)

    def weights(self, failed: bool, axis: np.ndarray | None = None) -> np.ndarray:
        axis = np.array([0.0, 0.0, 1.0]) if axis is None else axis
        if failed:
            return np.array([*self.fail_w_pos, *self.fail_w_vel, self.fail_w_tilt,
                             self.fail_w_tilt, 0.0, *self.fail_w_rate, *([self.w_rotor] * 4),
                             *([self.w_input] * 4), *axis])
        return np.array([*self.w_pos, *self.w_vel, self.w_tilt, self.w_tilt, self.w_yaw,
                         *self.w_rate, *([self.w_rotor] * 4), *([self.w_input] * 4), *axis])

    def terminal(self, w: np.ndarray) -> np.ndarray:
        return np.concatenate([w[:20] * self.terminal_scale, w[20:]])


@dataclass
class SolveInfo:
    ipm_iterations: int = 0
    mu: float = 0.0
    step: float = 0.0
    cost: float = 0.0
    failures: int = 0


class NMPCController:
    name = "nmpc"

    def __init__(self, params: QuadParams, ref: ReferenceTable, config: NMPCConfig | None = None):
        self.params = params
        self.cfg = config or NMPCConfig()
        cfg = self.cfg
        self.period = 1.0 / cfg.rate
        self.compute_delay = cfg.compute_delay
        self.failed_rotor: int | None = None
        self.last_solve_ms = 0.0
        self.info = SolveInfo()
        self._lib = load_library(params, cfg.horizon, cfg.dt)
        n = cfg.horizon
        self._X = np.zeros((n + 1, NX))
        self._U = np.zeros((n, NU))
        self._xref = np.zeros((n + 1, NX))
        self._uref = np.zeros((n, NU))
        self._par = np.concatenate([np.ones(4), np.zeros(3)])
        self._lb = np.full(4, params.omega_min / params.omega_max)
        self._ub = np.ones(4)
        self._W = cfg.weights(False)
        self._WN = cfg.terminal(self._W)
        self._info = np.zeros(4)
        self._x0 = np.zeros(NX)
        self._xpred = np.zeros(NX)
        self._u_prev = np.full(4, params.omega_hover / params.omega_max)
        self._nodes = np.arange(n + 1) * cfg.dt
        self._initialised = False
        self.set_reference(ref, 0.0)

    def set_reference(self, ref: ReferenceTable, t0: float) -> None:
        self.ref, self.t0 = ref, t0
        self._ref_speeds = ref.rotor_speeds(self.params) / self.params.omega_max
        if self.failed_rotor is not None:
            self._apply_failure_reference()

    def declare_failure(self, rotor: int) -> None:
        p, cfg = self.params, self.cfg
        self.failed_rotor = rotor
        self._par[rotor] = 0.0
        self._ub[rotor] = self._lb[rotor]
        self._U[:, rotor] = self._lb[rotor]
        trim = relaxed_hover(p, rotor, cfg.fail_rho)
        self._trim_rates = trim.rates
        speeds = np.sqrt(trim.thrusts / p.kf)
        speeds[rotor] = p.omega_min
        self._trim_speeds = speeds / p.omega_max
        axis = trim.axis * np.sign(trim.axis[2])
        self._W = cfg.weights(True, axis)
        self._WN = cfg.terminal(self._W)
        self._apply_failure_reference()

    def _apply_failure_reference(self) -> None:
        self._ref_speeds = np.tile(self._trim_speeds, (len(self.ref.p), 1))

    def _fill_reference(self, t: float) -> None:
        ts = t - self.t0 + self._nodes
        p, v, q, w = self.ref.sample(ts, ("p", "v", "q", "w"))
        i, f = self.ref._index(ts)
        s = (1.0 - f[:, None]) * self._ref_speeds[i] + f[:, None] * self._ref_speeds[i + 1]
        xr = self._xref
        xr[:, 0:3], xr[:, 3:6], xr[:, 6:10], xr[:, 13:17] = p, v, q, s
        xr[:, 10:13] = self._trim_rates if self.failed_rotor is not None else w
        self._uref[:] = s[:-1]

    def _shift(self) -> None:
        a = self.period / self.cfg.dt
        X, U = self._X, self._U
        X[:-1] = (1.0 - a) * X[:-1] + a * X[1:]
        X[:, 6:10] /= np.linalg.norm(X[:, 6:10], axis=1, keepdims=True)
        U[:-1] = (1.0 - a) * U[:-1] + a * U[1:]

    def rti_step(self, x0: np.ndarray) -> bool:
        cfg = self.cfg
        status = self._lib.ftq_rti(
            _ptr(x0), _ptr(self._X), _ptr(self._U), _ptr(self._xref), _ptr(self._uref),
            _ptr(self._W), _ptr(self._WN), _ptr(self._par), _ptr(self._lb), _ptr(self._ub),
            cfg.max_ipm, cfg.mu_tol, cfg.levenberg, _ptr(self._info))
        self.info.ipm_iterations = int(self._info[0])
        self.info.mu, self.info.step, self.info.cost = (float(v) for v in self._info[1:4])
        if status != 0:
            self.info.failures += 1
            self._initialised = False
        return status == 0

    def update(self, t: float, est: Estimate, rotor_speeds: np.ndarray) -> np.ndarray:
        tic = time.perf_counter()
        p, cfg = self.params, self.cfg
        x0 = self._x0
        x0[0:3], x0[3:6], x0[6:10], x0[10:13] = est.p, est.v, est.q, est.w
        x0[13:17] = rotor_speeds / p.omega_max
        self._par[4:7] = est.dist
        self._lib.ftq_predict_state(_ptr(x0), _ptr(self._u_prev), cfg.compute_delay,
                                    _ptr(self._par), _ptr(self._xpred))
        self._fill_reference(t + cfg.compute_delay)
        if not self._initialised:
            self._X[:] = self._xref
            self._X[:, 6:10] = self._xpred[6:10]
            self._X[0] = self._xpred
            self._U[:] = np.clip(self._uref, self._lb, self._ub)
            self._initialised = True
        else:
            self._shift()
        for _ in range(cfg.sqp_iterations):
            if not self.rti_step(self._xpred):
                break
        u = np.clip(self._U[0], self._lb, self._ub)
        self._u_prev = u.copy()
        self.last_solve_ms = (time.perf_counter() - tic) * 1e3
        return u * p.omega_max
