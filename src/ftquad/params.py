from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

GRAVITY = 9.80665

ROTOR_SIGNS_XY = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
ROTOR_SPIN = np.array([1.0, -1.0, 1.0, -1.0])


@dataclass(frozen=True)
class QuadParams:
    mass: float = 0.752
    inertia: tuple[float, float, float] = (0.0025, 0.0021, 0.0043)
    arm_x: float = 0.075
    arm_y: float = 0.10
    kf: float = 1.562522e-6
    kappa: float = 0.022
    motor_tau: float = 0.033
    omega_min: float = 150.0
    thrust_max: float = 8.5
    rotor_drag: tuple[float, float, float] = (0.26, 0.28, 0.42)
    rotor_inertia: float = 1.0e-5
    body_drag: tuple[float, float, float] = (0.008, 0.008, 0.03)
    body_rot_drag: float = 2.0e-5
    rotor_drag_speed_scaling: bool = True

    @property
    def J(self) -> np.ndarray:
        return np.diag(self.inertia)

    @property
    def omega_max(self) -> float:
        return float(np.sqrt(self.thrust_max / self.kf))

    @property
    def omega_hover(self) -> float:
        return float(np.sqrt(self.mass * GRAVITY / (4.0 * self.kf)))

    @property
    def rotor_pos(self) -> np.ndarray:
        xy = ROTOR_SIGNS_XY * np.array([self.arm_x, self.arm_y])
        return np.column_stack([xy, np.zeros(4)])

    @property
    def allocation(self) -> np.ndarray:
        r = self.rotor_pos
        return np.vstack([np.ones(4), r[:, 1], -r[:, 0], -ROTOR_SPIN * self.kappa])

    @property
    def thrust_to_weight(self) -> float:
        return 4.0 * self.thrust_max / (self.mass * GRAVITY)

    def scaled(self, mass: float = 1.0, drag: float = 1.0, inertia: float = 1.0) -> QuadParams:
        return replace(
            self,
            mass=self.mass * mass,
            inertia=tuple(inertia * j for j in self.inertia),
            rotor_drag=tuple(drag * d for d in self.rotor_drag),
            body_drag=tuple(drag * d for d in self.body_drag),
        )


@dataclass(frozen=True)
class SensorParams:
    imu_rate: float = 1000.0
    gyro_noise_density: float = 1.6968e-4
    gyro_bias_walk: float = 1.9393e-5
    accel_noise_density: float = 2.0e-3
    accel_bias_walk: float = 3.0e-3
    gyro_bias_init: float = 5.0e-3
    accel_bias_init: float = 5.0e-2
    gyro_range: float = np.deg2rad(2000.0)
    accel_range: float = 16.0 * GRAVITY
    pos_rate: float = 50.0
    pos_sigma: float = 0.02
    pos_latency: float = 0.020
    mag_rate: float = 100.0
    mag_sigma: float = 0.03
    mag_latency: float = 0.005
    mag_inclination: float = np.deg2rad(60.0)

    @property
    def mag_field(self) -> np.ndarray:
        return np.array([0.0, np.cos(self.mag_inclination), -np.sin(self.mag_inclination)])


@dataclass(frozen=True)
class WindParams:
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    w20: float = 0.0
    altitude: float = 5.0


@dataclass(frozen=True)
class Scenario:
    truth: QuadParams = field(default_factory=QuadParams)
    sensors: SensorParams = field(default_factory=SensorParams)
    wind: WindParams = field(default_factory=WindParams)
