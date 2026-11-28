import numpy as np
import pytest

from ftquad.analysis.margins import HoverLoop
from ftquad.control.allocation import Allocator
from ftquad.control.geometric import GeometricController, GeometricGains
from ftquad.nmpc.controller import NMPCController
from ftquad.params import GRAVITY, QuadParams
from ftquad.sim import SimConfig, run, tracking_metrics
from ftquad.trajectory.library import figure_eight


def test_allocation_is_exact_when_feasible(params):
    alloc = Allocator(params)
    thrust, torque = params.mass * GRAVITY, np.array([0.02, -0.03, 0.01])
    f, saturated = alloc.allocate(thrust, torque)
    assert not saturated
    assert np.allclose(params.allocation @ f, [thrust, *torque])


def test_allocation_drops_yaw_first(params):
    alloc = Allocator(params)
    thrust, torque = params.mass * GRAVITY, np.array([0.05, 0.04, 0.5])
    f, saturated = alloc.allocate(thrust, torque)
    wrench = params.allocation @ f
    assert saturated
    assert np.allclose(wrench[:3], [thrust, 0.05, 0.04])
    assert 0 < wrench[3] < 0.5
    assert f.min() >= alloc.lo - 1e-12 and f.max() <= alloc.hi + 1e-12


def test_allocation_keeps_roll_pitch_over_thrust(params):
    alloc = Allocator(params)
    f, saturated = alloc.allocate(4 * params.thrust_max, np.array([0.3, 0.0, 0.0]))
    wrench = params.allocation @ f
    assert saturated
    assert np.isclose(wrench[1], 0.3) and wrench[0] < 4 * params.thrust_max


def test_baseline_gains_have_classical_margins(params):
    loop = HoverLoop(params, GeometricGains(), 1 / 500.0, 0.001)
    for channel in range(6):
        m = loop.margins(channel)
        assert m.gain_margin_db >= 10.0, m
        assert m.phase_margin_deg >= 40.0, m


def test_geometric_tracking_threshold():
    ref = figure_eight(6.0)
    log = run(SimConfig(duration=ref.duration, use_estimator=False, fdi="none"),
              GeometricController(QuadParams(), ref), ref)
    m = tracking_metrics(log)
    assert not m["crashed"] and m["rmse"] < 0.15 and m["max_err"] < 0.3


def test_nmpc_tracking_threshold_on_estimator():
    ref = figure_eight(8.0)
    log = run(SimConfig(duration=ref.duration, seed=5), NMPCController(QuadParams(), ref), ref)
    m = tracking_metrics(log)
    assert not m["crashed"] and m["rmse"] < 0.06 and m["max_err"] < 0.15
    assert log.detect_time is None


@pytest.mark.slow
def test_margin_prediction_matches_nonlinear_simulation():
    from ftquad.experiments import margins as exp

    loop = HoverLoop(QuadParams(), GeometricGains(), 1 / exp.CTRL_RATE, exp.COMPUTE_DELAY)
    predicted = loop.loop_delay_margin("lateral")
    ones = (1.0,) * 6
    assert exp.growth_rate("lateral", predicted - 0.002, ones) < 0
    assert exp.growth_rate("lateral", predicted + 0.002, ones) > 0
