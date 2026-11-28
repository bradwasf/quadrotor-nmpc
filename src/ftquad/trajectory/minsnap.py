from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.optimize import minimize

ORDER = 7
NC = ORDER + 1
ND = 4


def _deriv_row(t: float, k: int) -> np.ndarray:
    row = np.zeros(NC)
    for n in range(k, NC):
        row[n] = factorial(n) / factorial(n - k) * t ** (n - k)
    return row


def _snap_hessian(T: float) -> np.ndarray:
    Q = np.zeros((NC, NC))
    for m in range(4, NC):
        for n in range(4, NC):
            cm = factorial(m) / factorial(m - 4)
            cn = factorial(n) / factorial(n - 4)
            Q[m, n] = cm * cn * T ** (m + n - 7) / (m + n - 7)
    return Q


@dataclass
class PiecewisePolynomial:
    coeffs: np.ndarray
    durations: np.ndarray

    def __post_init__(self) -> None:
        self._starts = np.concatenate([[0.0], np.cumsum(self.durations)])
        self._dcoeffs = [self.coeffs]
        for _ in range(4):
            c = self._dcoeffs[-1]
            d = np.zeros_like(c)
            d[:, :-1] = c[:, 1:] * np.arange(1, NC)[None, :, None]
            self._dcoeffs.append(d)

    @property
    def duration(self) -> float:
        return float(self._starts[-1])

    @property
    def knot_times(self) -> np.ndarray:
        return self._starts

    def eval(self, ts: np.ndarray, order: int = 0) -> np.ndarray:
        ts = np.clip(np.atleast_1d(np.asarray(ts, dtype=float)), 0.0, self.duration)
        seg = np.clip(np.searchsorted(self._starts, ts, side="right") - 1, 0,
                      len(self.durations) - 1)
        tau = ts - self._starts[seg]
        powers = tau[:, None] ** np.arange(NC)[None, :]
        return np.einsum("nk,nkd->nd", powers, self._dcoeffs[order][seg])

    def scaled(self, k: float) -> PiecewisePolynomial:
        scale = k ** -np.arange(NC)
        return PiecewisePolynomial(self.coeffs * scale[None, :, None], self.durations * k)

    def snap_cost(self) -> float:
        return float(sum(
            np.einsum("md,mn,nd->", c, _snap_hessian(T), c)
            for c, T in zip(self.coeffs, self.durations, strict=True)
        ))


def min_snap(
    waypoints: np.ndarray,
    durations: np.ndarray,
    start: np.ndarray | None = None,
    end: np.ndarray | None = None,
) -> PiecewisePolynomial:
    waypoints = np.asarray(waypoints, dtype=float)
    n = len(durations)
    dim = waypoints.shape[1]
    start = np.zeros((3, dim)) if start is None else np.asarray(start, dtype=float)
    end = np.zeros((3, dim)) if end is None else np.asarray(end, dtype=float)

    A_inv = np.zeros((NC * n, NC * n))
    Q = np.zeros((NC * n, NC * n))
    M = np.zeros((NC * n, ND * (n + 1)))
    for i, T in enumerate(durations):
        A = np.vstack([_deriv_row(0.0, k) for k in range(ND)]
                      + [_deriv_row(T, k) for k in range(ND)])
        s = slice(NC * i, NC * (i + 1))
        A_inv[s, s] = np.linalg.inv(A)
        Q[s, s] = _snap_hessian(T)
        M[NC * i:NC * i + ND, ND * i:ND * (i + 1)] = np.eye(ND)
        M[NC * i + ND:NC * (i + 1), ND * (i + 1):ND * (i + 2)] = np.eye(ND)

    fixed = [ND * k for k in range(n + 1)] + [1, 2, 3] + [ND * n + 1, ND * n + 2, ND * n + 3]
    free = [i for i in range(ND * (n + 1)) if i not in fixed]
    R = M.T @ A_inv.T @ Q @ A_inv @ M
    R_pp = R[np.ix_(free, free)]
    R_fp = R[np.ix_(fixed, free)]

    d = np.zeros((ND * (n + 1), dim))
    d[[ND * k for k in range(n + 1)]] = waypoints
    d[[1, 2, 3]] = start
    d[[ND * n + 1, ND * n + 2, ND * n + 3]] = end
    if free:
        d[free] = -np.linalg.solve(R_pp, R_fp.T @ d[fixed])
    coeffs = (A_inv @ M @ d).reshape(n, NC, dim)
    return PiecewisePolynomial(coeffs, np.asarray(durations, dtype=float))


def allocate_times(waypoints: np.ndarray, v_nominal: float, a_nominal: float) -> np.ndarray:
    dist = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    times = dist / v_nominal
    times[0] += 0.5 * v_nominal / a_nominal
    times[-1] += 0.5 * v_nominal / a_nominal
    return times


def optimize_time_split(waypoints: np.ndarray, durations: np.ndarray, **kw) -> np.ndarray:
    total = float(np.sum(durations))

    def split(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - z.max())
        return total * e / e.sum()

    def cost(z: np.ndarray) -> float:
        return np.log(min_snap(waypoints, split(z), **kw).snap_cost())

    res = minimize(cost, np.log(durations / total), method="L-BFGS-B",
                   options={"maxiter": 60})
    return split(res.x)
