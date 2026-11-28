import numpy as np

from ftquad.params import GRAVITY, QuadParams
from ftquad.rotations import quat_conj, quat_log, quat_mul, quat_to_rot
from ftquad.trajectory import library
from ftquad.trajectory.minsnap import allocate_times, min_snap, optimize_time_split


def _waypoints():
    return np.array([[0, 0, 1], [4, 1, 2], [7, -2, 2.5], [9, 3, 1.5], [12, 0, 2.0]], float)


def test_min_snap_interpolates_and_is_smooth():
    wps = _waypoints()
    times = allocate_times(wps, 4.0, 6.0)
    pp = min_snap(wps, times)
    assert np.allclose(pp.eval(pp.knot_times, 0), wps, atol=1e-8)
    eps = 1e-7
    for knot in pp.knot_times[1:-1]:
        for order in range(4):
            lo, hi = pp.eval([knot - eps], order), pp.eval([knot + eps], order)
            assert np.allclose(lo, hi, atol=1e-3 * max(1.0, np.abs(hi).max()))
    for order in (1, 2, 3):
        assert np.allclose(pp.eval([0.0, pp.duration], order), 0.0, atol=1e-7)


def test_min_snap_honours_initial_state():
    start = np.array([[2.0, -1.0, 0.5], [1.0, 0.0, -2.0], [0.0, 0.0, 0.0]])
    pp = min_snap(np.array([[0.0, 0, 3], [5.0, -2, 3]]), np.array([2.5]), start=start)
    assert np.allclose(pp.eval([0.0], 1)[0], start[0])
    assert np.allclose(pp.eval([0.0], 2)[0], start[1])
    assert np.allclose(pp.eval([pp.duration], 1), 0.0, atol=1e-8)


def test_time_allocation_reduces_snap():
    wps = _waypoints()
    times = allocate_times(wps, 4.0, 6.0)
    better = optimize_time_split(wps, times)
    assert np.isclose(better.sum(), times.sum())
    assert min_snap(wps, better).snap_cost() <= min_snap(wps, times).snap_cost() * (1 + 1e-9)


def test_time_scaling_preserves_path():
    pp = min_snap(_waypoints(), allocate_times(_waypoints(), 4.0, 6.0))
    slow = pp.scaled(2.0)
    ts = np.linspace(0, pp.duration, 50)
    assert np.allclose(slow.eval(2 * ts, 0), pp.eval(ts, 0), atol=1e-9)
    assert np.allclose(slow.eval(2 * ts, 1), pp.eval(ts, 1) / 2, atol=1e-9)


def test_flatness_round_trip():
    for ref in (library.race_lap(13.0), library.figure_eight(10.0)):
        idx = np.arange(50, len(ref.q) - 50, 23)
        w_fd = np.array([quat_log(quat_mul(quat_conj(ref.q[k - 1]), ref.q[k + 1])) / (2 * ref.dt)
                         for k in idx])
        assert np.abs(w_fd - ref.w[idx]).max() < 0.02
        for k in idx[::5]:
            acc = ref.thrust[k] * quat_to_rot(ref.q[k])[:, 2] - np.array([0, 0, GRAVITY])
            assert np.allclose(acc, ref.a[k], atol=1e-9)
        v_fd = (ref.p[idx + 1] - ref.p[idx - 1]) / (2 * ref.dt)
        assert np.abs(v_fd - ref.v[idx]).max() < 2e-3


def test_race_lap_is_aggressive_and_feasible():
    ref = library.race_lap(13.0)
    assert np.linalg.norm(ref.v, axis=1).max() >= 10.0
    assert ref.thrust.max() / GRAVITY >= 3.0
    p = QuadParams()
    speeds = ref.rotor_speeds(p)
    assert speeds.max() < 0.95 * p.omega_max
    for gate in ref.gates:
        assert np.linalg.norm(ref.p - gate[:3], axis=1).min() < 0.03


def test_figure_eight_returns_to_start():
    ref = library.figure_eight(8.0)
    assert np.allclose(ref.p[0], ref.p[-1], atol=1e-9)
    assert np.allclose(ref.v[[0, -1]], 0.0, atol=1e-9)
    assert np.isclose(np.linalg.norm(ref.v, axis=1).max(), 8.0, rtol=1e-3)
