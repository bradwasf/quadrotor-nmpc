import numpy as np

from ftquad import rotations as rot


def test_exp_log_round_trip(rng):
    for _ in range(200):
        theta = rng.normal(size=3) * rng.uniform(0, 1.0)
        assert np.allclose(rot.quat_log(rot.quat_exp(theta)), theta, atol=1e-12)
    assert np.allclose(rot.quat_exp(np.zeros(3)), [1, 0, 0, 0])


def test_quaternion_product_matches_rotation_matrices(rng):
    for _ in range(100):
        a = rot.quat_normalize(rng.normal(size=4))
        b = rot.quat_normalize(rng.normal(size=4))
        assert np.allclose(rot.quat_to_rot(rot.quat_mul(a, b)),
                           rot.quat_to_rot(a) @ rot.quat_to_rot(b), atol=1e-12)
        R = rot.quat_to_rot(a)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)


def test_rot_to_quat_inverts_quat_to_rot(rng):
    for _ in range(200):
        q = rot.quat_normalize(rng.normal(size=4))
        q = q if q[0] >= 0 else -q
        assert np.allclose(rot.rot_to_quat(rot.quat_to_rot(q)), q, atol=1e-9)


def test_body_rate_kinematics(rng):
    q = rot.quat_normalize(rng.normal(size=4))
    w = rng.normal(size=3)
    dt = 1e-6
    q_dot = 0.5 * rot.quat_mul(q, np.concatenate([[0.0], w]))
    assert np.allclose((rot.quat_mul(q, rot.quat_exp(w * dt)) - q) / dt, q_dot, atol=1e-5)


def test_tilt_angle_ignores_yaw():
    tilted = rot.quat_mul(rot.quat_exp(np.array([0.0, 0.0, 2.0])),
                          rot.quat_exp(np.array([0.4, 0.0, 0.0])))
    assert np.isclose(rot.tilt_angle(tilted, np.array([1.0, 0, 0, 0])), 0.4)
