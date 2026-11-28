from __future__ import annotations

import argparse
import json
import time

EXPERIMENTS = ("estimator", "margins", "benchmark", "timing", "relaxed-hover", "demos",
               "failure-mc", "false-alarms")


def _run_experiment(name: str, quick: bool) -> dict:
    if name == "estimator":
        from ftquad.experiments.estimator import run_experiment
        return run_experiment(runs=20 if quick else 100)
    if name == "margins":
        from ftquad.experiments.margins import run_experiment
        return run_experiment()
    if name == "benchmark":
        from ftquad.experiments.benchmark import run_experiment
        return run_experiment()
    if name == "timing":
        from ftquad.experiments.timing import run_experiment
        return run_experiment(repeats=1 if quick else 5)
    if name == "relaxed-hover":
        from ftquad.experiments.failure import relaxed_hover_study
        return relaxed_hover_study()
    if name == "demos":
        from ftquad.experiments.demos import run_experiment
        return run_experiment()
    if name == "failure-mc":
        from ftquad.experiments.failure import monte_carlo
        return monte_carlo(runs=40 if quick else 600)
    if name == "false-alarms":
        from ftquad.experiments.failure import false_alarms
        return false_alarms(runs=20 if quick else 200)
    raise SystemExit(f"unknown experiment {name!r}; choose from {EXPERIMENTS}")


def _brief(result: dict) -> dict:
    out = {}
    for key, value in result.items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            out[key] = value
        elif isinstance(value, dict) and key in ("summary", "all", "race_lap", "after_failure"):
            out[key] = _brief(value) | {k: v for k, v in value.items() if isinstance(v, dict)
                                        and all(isinstance(x, (int, float)) for x in v.values())}
    return out


def cmd_experiment(args: argparse.Namespace) -> None:
    names = EXPERIMENTS if args.name == "all" else (args.name,)
    for name in names:
        tic = time.time()
        result = _run_experiment(name, args.quick)
        print(f"[{name}] done in {time.time() - tic:.0f} s")
        print(json.dumps(_brief(result), indent=1, default=float))


def cmd_figures(_: argparse.Namespace) -> None:
    from ftquad.plotting import make_all
    for path in make_all():
        print(path)


def cmd_export(_: argparse.Namespace) -> None:
    from ftquad.viewer_export import export_all
    print(export_all())


def cmd_report(_: argparse.Namespace) -> None:
    from ftquad.report import write_results
    print(write_results())


def cmd_export_c(_: argparse.Namespace) -> None:
    from ftquad.nmpc.export_c import export_and_time
    print(json.dumps(export_and_time(), indent=1))


def cmd_fly(args: argparse.Namespace) -> None:
    from ftquad.experiments.benchmark import fly
    from ftquad.sim import tracking_metrics
    log = fly(args.traj, args.condition, args.controller, not args.truth)
    print(json.dumps(tracking_metrics(log), indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ftquad", description="Command line entry point: `uv run ftquad <command>`."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("experiment", help="run an experiment and write results/<name>.json")
    p.add_argument("name", choices=(*EXPERIMENTS, "all"))
    p.add_argument("--quick", action="store_true", help="reduced run counts (smoke test)")
    p.set_defaults(func=cmd_experiment)
    sub.add_parser("figures", help="render every figure from results/").set_defaults(
        func=cmd_figures)
    sub.add_parser("report", help="write docs/results.md from results/").set_defaults(
        func=cmd_report)
    sub.add_parser("export-viewer", help="write the flight logs the 3D viewer inlines"
                   ).set_defaults(func=cmd_export)
    sub.add_parser("export-c", help="export the NMPC as stand-alone C and time the harness"
                   ).set_defaults(func=cmd_export_c)
    p = sub.add_parser("fly", help="fly one trajectory and print tracking metrics")
    p.add_argument("--traj", default="race", help="race or fig8-<speed>, e.g. fig8-10")
    p.add_argument("--controller", default="nmpc", choices=("nmpc", "geometric"))
    p.add_argument("--condition", default="nominal", choices=("nominal", "wind", "mismatch"))
    p.add_argument("--truth", action="store_true", help="feed back the true state")
    p.set_defaults(func=cmd_fly)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
