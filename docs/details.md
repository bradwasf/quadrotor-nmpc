# ftquad: an agile quadrotor flight stack that survives losing a rotor

![A rotor is lost in hover; the fault is detected from IMU residuals in 15 ms, the NMPC reconfigures and holds position while the vehicle spins at 26 rad/s. Ghost: the baseline without reconfiguration.](media/hero.gif)

*Rotor failure in hover, replayed at half speed in the bundled 3D viewer. Blue: fault-tolerant
NMPC. Orange ghost: geometric baseline with no reconfiguration. Open
[`viewer/dist/index.html`](../viewer/dist/index.html) by double-click to fly the logs yourself;
[`docs/media/replay.mp4`](media/replay.mp4) has the high-speed failure and the race lap.*

A complete guidance, navigation and control stack for a 0.75 kg, thrust-to-weight 4.6
quadrotor, written from scratch and validated in a 1 kHz simulation with motor lag, rotor
drag, rotor gyroscopics, Dryden turbulence, sensor noise, latency and computation delay:
an **error-state EKF** on the quaternion manifold, **minimum-snap** planning with a
differential-flatness feed-forward, a **geometric SE(3)** baseline tuned from classical
margins, and a **real-time-iteration NMPC** that commands the four rotor speeds directly.
The NMPC's QP is solved by a hand-written Riccati-based interior-point method in 351 lines of
C on top of CasADi-generated derivatives. When a rotor is lost, a detector that uses **no RPM
telemetry** isolates it from IMU residuals, and the same NMPC keeps flying on three rotors
about the relaxed-hover solution of Mueller and D'Andrea, then returns and lands.

## Headline results

Everything in this table is written by `uv run ftquad report` from the experiment outputs in
[`results/`](../results/); the full tables are in [docs/results.md](results.md).

| Result | Measured |
|---|---|
| Race lap, 8 gates, EKF feedback | peak 14.0 m/s, 3.3 g; position RMSE **7.5 cm** (NMPC) vs 34.7 cm (geometric) |
| NMPC solve time (100 Hz loop) | mean **0.22 ms**, p99 0.55 ms, max 6.07 ms over 7715 steps |
| Rotor-failure Monte Carlo | **567 / 600** (94.5%) recovered and landed; 459 / 463 below 8 m/s, 108 / 137 at 8 to 14 m/s |
| Fault detection without RPM feedback | 600 / 600 correct rotor; delay median **16 ms**, p99 129 ms; 0 false alarms in 51 min of turbulent, mismatched flight |
| Hover failure demo | max deviation 14.6 cm, altitude loss 1.1 cm, touchdown at 0.32 m/s |
| Analysis vs simulation | predicted delay margin 40.2 ms, instability onset in nonlinear sim 40.2 ms (0.2% apart); six gain margins within 0.13 dB |
| ESKF consistency | NEES 14.5 (ideal 15), NIS 3.02 / 3.00 (ideal 3) over 30 runs; position RMSE 1.0 cm |

Where the Monte Carlo losses are: all 418 failures at less than 50 deg of bank were recovered. Each of the 33 losses is a ground strike 0.6 to 1.5 s after a failure at 56 to 78 deg of bank and 5.2 to 12.9 m/s, flying 2 to 3 m above the ground.

## Key figures

| | |
|---|---|
| ![Race lap](figures/race_lap.png) | ![Figure-eight benchmark](figures/benchmark_figure_eight.png) |
| Race lap (reference peaks at 13 m/s; 14.0 m/s and 3.3 g flown): NMPC vs geometric control on the EKF estimate. | Position RMSE vs speed, in nominal conditions, in wind and with model mismatch. |
| ![Hover failure](figures/hover_failure.png) | ![Failure Monte Carlo](figures/failure_monte_carlo.png) |
| Rotor failure in hover: detection, recovery, spin-up to the predicted relaxed hover. | 600 random rotor failures: detection delay, outcome vs speed and bank angle. |
| ![Margin validation](figures/margins_validation.png) | ![ESKF consistency](figures/eskf_consistency.png) |
| Predicted stability margins against the onset of instability in the nonlinear simulation. | NEES and NIS over 100 Monte Carlo runs against chi-square bounds. |

More: [Bode plots](figures/margins_bode.png), [solve-time histogram](figures/nmpc_timing.png),
[relaxed-hover solutions](figures/relaxed_hover.png),
[failure at 10 m/s](figures/failure_speed.png).

## 3D viewer

![Race lap in the replay viewer: NMPC with the geometric baseline as ghost](media/screens/race_orbit.png)

[`viewer/dist/index.html`](../viewer/dist/index.html) is one self-contained file (three.js and the
flight logs are inlined): double-click it, or drop it on any static host. Scenarios: race lap
(NMPC with the geometric baseline as ghost), rotor failure in hover, rotor failure at
10 m/s. Orbit, chase and FPV cameras, scrubbing and slow motion, and a HUD with speed, load,
spin rate, per-rotor thrust, tracking error, estimator error and the fault-detection state.

## Reproduce

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), a C compiler (`cc`), and for the
viewer and media Node 20+ and ffmpeg.

```bash
make setup      # uv sync + npm ci
make test       # fast test suite, about 30 s (make test-all adds the slow closed-loop tests)
make all        # every experiment, figure, docs/results.md, the viewer, the GIF and the MP4
```

`make all` took 16 minutes on an 18-core Apple M5 Pro with 5 worker processes
(`FTQUAD_WORKERS` changes that).
Individual pieces:

```bash
uv run ftquad experiment failure-mc      # or estimator, margins, benchmark, timing,
                                         # relaxed-hover, demos, false-alarms
uv run ftquad fly --traj race --controller nmpc --condition wind
uv run ftquad export-c                   # stand-alone C controller + timing harness
uv run ftquad figures && uv run ftquad report
```

The first NMPC call generates C with CasADi and compiles it with `cc` (about 3 s); the
library is cached under `build/`.

## Architecture

```
                 reference (min-snap / figure-eight / stop-and-land), flatness map
                                        |
  truth model 1 kHz RK4                 v
  rigid body, motors,      +---------------------------+        +-------------------+
  rotor drag, gyroscopics, |  geometric SE(3), 500 Hz  |---+    | 3D viewer         |
  wind + Dryden gusts ---->|  NMPC (RTI), 100 Hz       |   |    | three.js, one     |
        ^        |         +---------------------------+   |    | self-contained    |
        |        v                ^        ^       ^       |    | HTML with logs    |
        |   IMU 1 kHz, position   |        |       |       |    +-------------------+
        |   50 Hz (20 ms late),   |        |       |       |
        |   magnetometer 100 Hz   |    rotor fault   disturbance
        |        |                |    detection     observer
        |        v                |    (IMU residual)
        |   error-state EKF ------+
        |                                                  |
        +---- rotor speed commands, applied after the modelled computation delay
```

| Path | What it is |
|---|---|
| `src/ftquad/dynamics.py`, `wind.py`, `sensors.py` | truth model, turbulence, sensor models |
| `src/ftquad/eskf.py` | error-state EKF with delayed-measurement handling |
| `src/ftquad/trajectory/` | minimum-snap QP, time allocation, flatness map, trajectories |
| `src/ftquad/control/` | geometric controller, allocation with saturation priorities, disturbance observer |
| `src/ftquad/nmpc/model.py` | CasADi model, manifold linearisation, Gauss-Newton cost, C generation |
| `src/ftquad/nmpc/c/rti.c` | RTI step and Riccati interior-point QP solver (hand-written C) |
| `src/ftquad/failure.py`, `fdi.py` | relaxed-hover solver, rotor fault detection and isolation |
| `src/ftquad/analysis/margins.py` | sampled-data loop model, gain / phase / delay margins |
| `src/ftquad/sim.py` | closed-loop simulation with failure injection and mission logic |
| `src/ftquad/experiments/`, `plotting.py`, `report.py` | everything that produces a published number or figure |
| `viewer/`, `tools/capture.py` | 3D replay viewer and its headless capture |
| `docs/theory.md` | derivations: dynamics, ESKF, flatness, control, NMPC and RTI, relaxed hover, FDI, margins |

Design choices worth a look:

- **NMPC commands rotor speeds, no inner loop.** Rotor speeds are states, so the motor lag is
  in the prediction and one controller covers four-rotor and three-rotor flight
  ([theory 5.1](theory.md#51-design-decisions)).
- **Structure-exploiting QP solve.** Input boxes are the only inequalities, so each
  interior-point step is one Riccati recursion; checked against KKT conditions and against
  IPOPT in the tests ([theory 5.4](theory.md#54-qp-solver-riccati-based-interior-point)).
- **The post-failure cost is centred on the relaxed-hover solution.** The spin rate is a
  design choice (26 rad/s, inside the gyro range), and the closed loop settles on the predicted
  equilibrium ([theory 6](theory.md#6-flight-after-losing-a-rotor)).
- **Margins are computed and then tested.** The baseline's gains come from a sampled-data
  loop analysis; the predicted delay and gain margins are cross-checked against where the
  nonlinear simulation actually goes unstable ([theory 8](theory.md#8-stability-margins)).

## References

Full list with what each source is used for: [docs/theory.md](theory.md#references).
The main ones: Solà (2017) for the ESKF; Mellinger and Kumar (2011) and Richter, Bry and
Roy (2016) for minimum snap; Lee, Leok and McClamroch (2010) for geometric control;
Faessler, Franchi and Scaramuzza (2018) for rotor drag; Diehl, Bock and Schlöder (2005) for
the real-time iteration; Mueller and D'Andrea (2014), Sun et al. (2018, 2021) and Nan, Sun,
Foehn and Scaramuzza (2022) for flight after rotor failure; Foehn et al. (2022) for the
vehicle parameters.

## License

MIT, see [LICENSE](../LICENSE).
