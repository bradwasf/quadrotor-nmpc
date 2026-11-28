from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ftquad.experiments.common import ROOT, save_json
from ftquad.nmpc import model
from ftquad.nmpc.controller import NMPCConfig, NMPCController
from ftquad.params import QuadParams
from ftquad.trajectory.library import hover

OUT = ROOT / "build" / "c_export"
ITERATIONS = 5000


def _array(name: str, values: np.ndarray) -> str:
    body = ", ".join(repr(float(v)) for v in np.asarray(values).ravel())
    return f"static const double {name}[] = {{{body}}};\n"


def export_and_time() -> dict:
    params, cfg = QuadParams(), NMPCConfig()
    src = Path(model.__file__).parent / "c"
    OUT.mkdir(parents=True, exist_ok=True)
    model.generate_c(params, cfg.dt, OUT)
    for name in ("rti.c", "harness.c"):
        shutil.copy(src / name, OUT / name)

    ctrl = NMPCController(params, hover((0.0, 0.0, 1.0), 5.0), cfg)
    ctrl._fill_reference(0.0)
    case = [f"#define CASE_ITERATIONS {ITERATIONS}\n", f"#define CASE_MAX_IPM {cfg.max_ipm}\n",
            f"#define CASE_MU_TOL {cfg.mu_tol!r}\n", f"#define CASE_LM {cfg.levenberg!r}\n",
            _array("CASE_XREF", ctrl._xref), _array("CASE_UREF", ctrl._uref),
            _array("CASE_W", ctrl._W), _array("CASE_WN", ctrl._WN),
            _array("CASE_PAR", ctrl._par), _array("CASE_LB", ctrl._lb),
            _array("CASE_UB", ctrl._ub)]
    ctrl.declare_failure(0)
    case += [_array("CASE_W_FAIL", ctrl._W), _array("CASE_WN_FAIL", ctrl._WN),
             _array("CASE_PAR_FAIL", ctrl._par), _array("CASE_UB_FAIL", ctrl._ub)]
    (OUT / "ftq_case.h").write_text("".join(case))

    cc = os.environ.get("CC") or shutil.which("cc") or "gcc"
    subprocess.run([cc, "-O2", f"-DFTQ_N={cfg.horizon}", "-o", "harness", "harness.c", "rti.c",
                    "ftq_model.c", "-lm"], cwd=OUT, check=True)
    stdout = subprocess.run([str(OUT / "harness")], check=True, capture_output=True,
                            text=True).stdout
    lines = sum(1 for _ in (OUT / "rti.c").open())
    result = {"iterations": ITERATIONS, "cases": json.loads(stdout),
              "directory": str(OUT.relative_to(ROOT)), "rti_c_lines": lines,
              "horizon": cfg.horizon}
    save_json("c_harness", result)
    return result
