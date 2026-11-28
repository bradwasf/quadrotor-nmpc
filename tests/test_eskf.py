import numpy as np
import pytest
from scipy.stats import chi2

from ftquad.control.geometric import GeometricController
from ftquad.eskf import ESKF
from ftquad.params import QuadParams, Scenario, SensorParams, WindParams
from ftquad.rotations import quat_exp, quat_mul, quat_to_rot
from ftquad.sim import SimConfig, run
from ftquad.trajectory.library import figure_eight


def _fly(seed: int, duration: float = 8.0):
    ref = figure_eight(6.0)
    scenario = Scenario(wind=WindParams(mean=(2.0, 1.0, 0.0), w20=5.0))
    return run(SimConfig(duration=duration, seed=seed, scenario=scenario, fdi="none"),
               GeometricController(QuadParams(), ref), ref)


def test_filter_is_consistent_on_a_short_run():
    logs = [_fly(seed) for seed in range(4)]
    n = sum(len(log.nees) - 100 for log in logs)
    nees = np.mean(np.concatenate([log.nees[100:] for log in logs]))
    eff = n / 100
    assert chi2.ppf(0.001, 15 * eff) / eff < nees < chi2.ppf(0.999, 15 * eff) / eff
    for key in ("nis_pos", "nis_mag"):
        nis = np.concatenate([getattr(log, key)[20:] for log in logs])
        m = len(nis)
        assert chi2.ppf(1e-4, 3 * m) / m < nis.mean() < chi2.ppf(1 - 1e-4, 3 * m) / m


def test_estimation_accuracy():
    log = _fly(11)
    err = np.linalg.norm(log.x[200:, 0:3] - log.est_p[200:], axis=1)
    assert np.sqrt(np.mean(err**2)) < 0.03


def test_delayed_magnetometer_update_at_high_spin():
    sp = SensorParams()
    spin = np.array([0.0, 0.0, 25.0])
    dt = 1e-3
    q = np.array([1.0, 0.0, 0.0, 0.0])
    f = ESKF(sp, np.zeros(3), np.zeros(3), q, ESKF.default_sigma0(sp))
    accel = np.array([0.0, 0.0, 9.80665])
    history = []
    for k in range(400):
        t = k * dt
        f.predict(spin, accel, t, dt)
        history.append((t, q.copy()))
        if k % 10 == 9:
            t_old, q_old = history[-6]
            nis = f.update_mag(quat_to_rot(q_old).T @ sp.mag_field, t_old)
            assert nis < 1e-3
        q = quat_mul(q, quat_exp(spin * dt))
    assert f.nees(f.error(np.zeros(3), np.zeros(3), history[-1][1], np.zeros(3),
                          np.zeros(3))) < 5.0


@pytest.mark.slow
def test_nees_monte_carlo_within_bounds():
    from ftquad.experiments.estimator import run_experiment

    r = run_experiment(runs=30)
    lo, hi = r["nees_bounds"]
    assert lo < r["nees_mean"] < hi
    assert r["nees_inside"] > 0.85 and r["nis_pos_inside"] > 0.9
