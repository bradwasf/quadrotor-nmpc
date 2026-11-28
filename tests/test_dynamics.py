from dataclasses import replace

import casadi as ca
import numpy as np

from ftquad.dynamics import IO, IP, IQ, IV, IW, QuadDynamics, hover_state
from ftquad.nmpc.model import build_functions
from ftquad.params import GRAVITY, ROTOR_SPIN, QuadParams, WindParams
from ftquad.rotations import quat_normalize, quat_to_rot
from ftquad.wind import DrydenWind

NO_WIND = (0.0, 0.0, 0.0)
ALL = (1.0, 1.0, 1.0, 1.0)


def _drag_free(p: QuadParams) -> QuadParams:
    return replace(p, rotor_drag=(0.0, 0.0, 0.0), body_drag=(0.0, 0.0, 0.0), body_rot_drag=0.0)


def test_vehicle_class(params):
    assert 0.75 <= params.mass <= 1.0
    assert params.thrust_to_weight >= 4.0
    assert 0.02 <= params.motor_tau <= 0.035


def test_hover_is_an_equilibrium(params):
    dyn = QuadDynamics(params)
    x = hover_state(params)
    dx, sf = dyn.deriv(x.tolist(), (params.omega_hover,) * 4, NO_WIND, ALL)
    assert np.allclose(dx, 0.0, atol=1e-9)
    assert np.allclose(sf, [0, 0, GRAVITY], atol=1e-9)


def test_free_fall_conserves_mechanical_energy(params, rng):
    p = _drag_free(params)
    dyn = QuadDynamics(p)
    x = hover_state(p, (0.0, 0.0, 100.0))
    x[IV] = [3.0, -2.0, 4.0]
    x[IQ] = quat_normalize(rng.normal(size=4))
    x[IW] = [2.0, -1.0, 0.5]
    none = (0.0, 0.0, 0.0, 0.0)

    def energy(s):
        return (0.5 * p.mass * s[IV] @ s[IV] + p.mass * GRAVITY * s[2]
                + 0.5 * s[IW] @ (p.J @ s[IW]))

    e0 = energy(x)
    for _ in range(2000):
        x, _ = dyn.step(x, tuple(x[IO]), NO_WIND, none, 1e-3)
    assert abs(energy(x) - e0) / e0 < 1e-9


def test_torque_free_motion_conserves_angular_momentum(params, rng):
    p = _drag_free(replace(params, kf=1e-20))
    dyn = QuadDynamics(p)
    x = hover_state(p, (0.0, 0.0, 1e4))
    x[IQ] = quat_normalize(rng.normal(size=4))
    x[IW] = [4.0, -3.0, 2.0]
    x[IO] = [1500.0, 900.0, 1200.0, 600.0]

    def momentum(s):
        h = p.rotor_inertia * float(ROTOR_SPIN @ s[IO])
        return quat_to_rot(s[IQ]) @ (p.J @ s[IW] + np.array([0.0, 0.0, h]))

    def spin_energy(s):
        return 0.5 * s[IW] @ (p.J @ s[IW])

    l0, e0 = momentum(x), spin_energy(x)
    for _ in range(3000):
        x, _ = dyn.step(x, tuple(x[IO]), NO_WIND, ALL, 1e-3)
    assert np.allclose(momentum(x), l0, rtol=1e-8, atol=1e-10)
    assert abs(spin_energy(x) - e0) / e0 < 1e-8


def test_motor_lag_and_saturation(params):
    dyn = QuadDynamics(params)
    x = hover_state(params)
    for _ in range(int(params.motor_tau / 1e-3)):
        x, _ = dyn.step(x, (1e6,) * 4, NO_WIND, ALL, 1e-3)
    expected = params.omega_hover + (params.omega_max - params.omega_hover) * (1 - np.exp(-1))
    assert np.allclose(x[IO], expected, rtol=2e-2)
    for _ in range(1000):
        x, _ = dyn.step(x, (1e6,) * 4, NO_WIND, ALL, 1e-3)
    assert np.allclose(x[IO], params.omega_max, rtol=1e-6)


def test_lost_rotor_produces_no_wrench(params):
    dyn = QuadDynamics(params)
    x = hover_state(params)
    dx, sf = dyn.deriv(x.tolist(), (params.omega_hover,) * 4, NO_WIND, (0.0, 1.0, 1.0, 1.0))
    assert np.isclose(sf[2], 0.75 * GRAVITY)
    assert dx[10] < 0 and dx[11] > 0
    assert np.sign(dx[12]) == ROTOR_SPIN[0]


def test_nmpc_model_matches_truth_model(params, rng):
    p = replace(params, body_drag=(0.0, 0.0, 0.0), body_rot_drag=0.0,
                rotor_drag_speed_scaling=False)
    dyn = QuadDynamics(p)
    f = build_functions(p, 0.05)["dynamics"]
    for _ in range(20):
        x = hover_state(p)
        x[IP] = rng.normal(size=3)
        x[IV] = rng.normal(size=3) * 5
        x[IQ] = quat_normalize(rng.normal(size=4))
        x[IW] = rng.normal(size=3) * 5
        x[IO] = rng.uniform(p.omega_min, p.omega_max, 4)
        cmd = rng.uniform(p.omega_min, p.omega_max, 4)
        eff = (1.0, 1.0, 0.0, 1.0) if rng.random() < 0.3 else ALL
        dx, _ = dyn.deriv(x.tolist(), tuple(cmd), NO_WIND, eff)
        xs = np.concatenate([x[:13], x[IO] / p.omega_max])
        par = np.concatenate([eff, np.zeros(3)])
        dxs = np.array(f(ca.DM(xs), ca.DM(cmd / p.omega_max), ca.DM(par))).ravel()
        dxs[13:] *= p.omega_max
        assert np.allclose(dxs, dx, rtol=1e-9, atol=1e-8)


def test_dryden_variance_is_independent_of_airspeed():
    for speed in (1.0, 6.0, 13.0):
        wind = DrydenWind(WindParams(mean=(0.5, 0.0, 0.0), w20=10.0), np.random.default_rng(3))
        gust = np.array([wind.step(1e-3, speed) - wind.mean for _ in range(400_000)])
        scale = 400.0 * speed / wind.length
        tol = 4.0 * np.sqrt(2.0 / scale)
        assert np.all(np.abs(gust.std(axis=0) / wind.sigma - 1.0) < np.maximum(tol, 0.08))
