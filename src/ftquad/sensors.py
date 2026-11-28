from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ftquad.params import SensorParams
from ftquad.rotations import quat_to_rot


@dataclass
class Measurement:
    kind: str
    t_valid: float
    t_arrival: float
    z: np.ndarray


class SensorSuite:
    def __init__(self, params: SensorParams, rng: np.random.Generator, dt: float):
        self.p = params
        self.rng = rng
        self.dt = dt
        self.imu_div = max(1, round(1.0 / (params.imu_rate * dt)))
        self.pos_div = max(1, round(1.0 / (params.pos_rate * dt)))
        self.mag_div = max(1, round(1.0 / (params.mag_rate * dt)))
        self.imu_dt = self.imu_div * dt
        self.gyro_bias = rng.standard_normal(3) * params.gyro_bias_init
        self.accel_bias = rng.standard_normal(3) * params.accel_bias_init
        self._queue: deque[Measurement] = deque()
        self.gyro_saturated = False

    def imu(self, omega: np.ndarray, specific_force: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, dt = self.p, self.imu_dt
        sq = math.sqrt(dt)
        n = self.rng.standard_normal(12)
        self.gyro_bias = self.gyro_bias + p.gyro_bias_walk * sq * n[0:3]
        self.accel_bias = self.accel_bias + p.accel_bias_walk * sq * n[3:6]
        gyro = omega + self.gyro_bias + p.gyro_noise_density / sq * n[6:9]
        accel = specific_force + self.accel_bias + p.accel_noise_density / sq * n[9:12]
        self.gyro_saturated = bool(np.any(np.abs(gyro) >= p.gyro_range))
        return (np.clip(gyro, -p.gyro_range, p.gyro_range),
                np.clip(accel, -p.accel_range, p.accel_range))

    def sample_aiding(self, k: int, t: float, pos: np.ndarray, quat: np.ndarray) -> None:
        p = self.p
        if k % self.pos_div == 0:
            z = pos + p.pos_sigma * self.rng.standard_normal(3)
            self._queue.append(Measurement("pos", t, t + p.pos_latency, z))
        if k % self.mag_div == 0:
            z = quat_to_rot(quat).T @ p.mag_field + p.mag_sigma * self.rng.standard_normal(3)
            self._queue.append(Measurement("mag", t, t + p.mag_latency, z))

    def arrivals(self, t: float) -> list[Measurement]:
        due = sorted((m for m in self._queue if m.t_arrival <= t + 1e-9),
                     key=lambda m: m.t_arrival)
        for m in due:
            self._queue.remove(m)
        return due
