import numpy as np
import pytest

from ftquad.control.geometric import GeometricController
from ftquad.experiments.failure import hover_demo, recovery_metrics, speed_demo
from ftquad.failure import relaxed_hover
from ftquad.fdi import RotorFDI
from ftquad.nmpc.controller import NMPCConfig, NMPCController
from ftquad.params import GRAVITY, ROTOR_SPIN, QuadParams, SensorParams
from ftquad.sim import SimConfig, run
from ftquad.trajectory.library import figure_eight, hover


@pytest.mark.parametrize("rotor", range(4))
def test_relaxed_hover_solution(params, rotor):
    sol = relaxed_hover(params, rotor, rho=0.5)
    assert sol.residual < 1e-9
    assert np.sign(sol.rates[2]) == ROTOR_SPIN[rotor]
    assert sol.thrusts[rotor] == 0.0
    assert np.isclose(sol.thrusts[(rotor + 2) % 4], 0.5 * sol.thrusts[(rotor + 1) % 4])
    assert np.isclose(sol.thrusts.sum() * np.cos(sol.tilt), params.mass * GRAVITY, rtol=0.02)
    assert 15.0 < sol.spin < 0.85 * SensorParams().gyro_range


def test_spin_rate_falls_as_the_opposite_rotor_takes_load(params):
    spins = [relaxed_hover(params, 0, rho).spin for rho in (0.1, 0.3, 0.5, 0.7)]
    tilts = [relaxed_hover(params, 0, rho).tilt for rho in (0.1, 0.3, 0.5, 0.7)]
    assert np.all(np.diff(spins) < 0) and np.all(np.diff(tilts) > 0)


def test_fdi_isolates_each_rotor_from_a_synthetic_wrench(params):
    J = params.J
    for rotor in range(4):
        fdi = RotorFDI(params, 1e-3)
        speeds = np.full(4, params.omega_hover)
        f = params.kf * speeds**2
        w = np.zeros(3)
        hit = None
        for k in range(200):
            eff = np.ones(4)
            if k >= 50:
                eff[rotor] = 0.0
            wrench = params.allocation @ (f * eff)
            w = w + 1e-3 * np.linalg.solve(J, wrench[1:] - np.cross(w, J @ w))
            hit = fdi.update(w, np.array([0, 0, wrench[0] / params.mass]), np.zeros(3), speeds)
            if hit is not None:
                break
        assert hit == rotor
        assert 50 < k < 50 + 40


def test_recovery_from_rotor_failure_in_hover():
    ref = hover((0.0, 0.0, 3.0), 20.0)
    cfg = SimConfig(duration=8.0, seed=2, fail_time=2.0, fail_rotor=3,
                    land_after_failure=False)
    log = run(cfg, NMPCController(QuadParams(), ref), ref)
    assert not log.crashed
    assert log.detect_rotor == 3 and 0.0 < log.detect_time - 2.0 < 0.05
    late = log.t > 5.0
    err = np.linalg.norm(log.x[:, 0:3] - log.ref_p, axis=1)
    assert err.max() < 0.5 and err[late].max() < 0.1
    spin = np.abs(log.x[late, 12])
    assert 20.0 < spin.mean() < 30.0
    assert not log.gyro_saturated[late].any()
    est = np.linalg.norm(log.x[:, 0:3] - log.est_p, axis=1)
    assert est[log.t > 2.0].max() < 0.06


def test_baseline_without_reconfiguration_does_not_survive():
    ref = hover((0.0, 0.0, 3.0), 20.0)
    cfg = SimConfig(duration=8.0, seed=2, fail_time=2.0, fail_rotor=3,
                    land_after_failure=False)
    log = run(cfg, GeometricController(QuadParams(), ref), ref)
    assert log.crashed


def test_failure_weights_follow_the_relaxed_hover_design(params):
    c = NMPCController(params, hover((0.0, 0.0, 1.0), 2.0), NMPCConfig())
    c.declare_failure(1)
    trim = relaxed_hover(params, 1, NMPCConfig().fail_rho)
    assert np.allclose(c._W[20:23], trim.axis * np.sign(trim.axis[2]))
    assert c._W[8] == 0.0
    assert c._ub[1] == c._lb[1] and c._par[1] == 0.0


@pytest.mark.slow
def test_hover_failure_demo_lands():
    m = recovery_metrics(hover_demo())
    assert m["landed"] and m["touchdown_speed"] < 0.6 and m["max_deviation"] < 0.5


@pytest.mark.slow
def test_high_speed_failure_demo_lands():
    log = speed_demo()
    m = recovery_metrics(log)
    assert m["speed_at_failure"] >= 8.0
    assert m["landed"] and m["touchdown_speed"] < 0.6 and m["touchdown_offset"] < 0.2


@pytest.mark.slow
def test_no_false_alarm_in_turbulent_aggressive_flight():
    from ftquad.params import Scenario, WindParams

    ref = figure_eight(12.0)
    scen = Scenario(wind=WindParams(mean=(6.0, 3.0, 0.0), w20=15.0))
    log = run(SimConfig(duration=ref.duration, seed=4, scenario=scen),
              NMPCController(QuadParams(), ref), ref)
    assert log.detect_time is None and not log.crashed
