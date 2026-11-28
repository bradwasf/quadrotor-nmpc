import numpy as np

from ftquad.nmpc.controller import NMPCController
from ftquad.params import QuadParams, Scenario, WindParams
from ftquad.sim import SimConfig, run
from ftquad.trajectory.library import figure_eight


def _run(seed: int):
    ref = figure_eight(6.0)
    scen = Scenario(wind=WindParams(mean=(3.0, 0.0, 0.0), w20=6.0))
    cfg = SimConfig(duration=4.0, seed=seed, scenario=scen, fail_time=3.0, fail_rotor=1,
                    land_after_failure=False)
    return run(cfg, NMPCController(QuadParams(), ref), ref)


def test_same_seed_is_bit_identical():
    a, b = _run(42), _run(42)
    assert np.array_equal(a.x, b.x)
    assert np.array_equal(a.est_p, b.est_p)
    assert np.array_equal(a.cmd, b.cmd)
    assert a.detect_time == b.detect_time


def test_different_seeds_differ():
    a, b = _run(42), _run(43)
    assert not np.array_equal(a.x, b.x)
