# ftquad: a quadrotor flight stack that survives losing a rotor

![A rotor is lost in hover; the fault is isolated from IMU residuals and the NMPC holds position on three rotors](docs/media/hero.gif)

A guidance, navigation and control stack for a 0.75 kg quadrotor, written from scratch. An error-state Kalman
filter feeds a 100 Hz real-time-iteration NMPC that commands rotor speeds through a hand-written 351-line C
interior-point solver. When a rotor fails, a detector isolates it from IMU residuals (no RPM telemetry) and the
same controller keeps flying on three rotors. Validated in a 1 kHz simulation with motor lag, turbulence,
sensor noise and latency.

## Results

<!-- results:start -->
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
<!-- results:end -->

## Run it

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/) and a C compiler (Node 20+ and ffmpeg for the viewer and media).

```bash
make setup                                               # uv sync + npm ci
make test                                                # fast test suite, ~30 s
uv run ftquad fly --traj race --controller nmpc --condition wind
make all                                                 # every experiment, figure and the viewer
```

Interactive replay: open `viewer/dist/index.html`. Video: [docs/media/replay.mp4](docs/media/replay.mp4).

## More

- [Full write-up](docs/details.md): architecture, design decisions, references
- [Results tables](docs/results.md) and [theory](docs/theory.md)

## License

MIT, see [LICENSE](LICENSE).
