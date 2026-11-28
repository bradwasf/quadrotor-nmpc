from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import casadi as ca

from ftquad.nmpc import model
from ftquad.params import QuadParams

_SRC = Path(__file__).parent / "c" / "rti.c"
_DBL = ctypes.POINTER(ctypes.c_double)


def _build_root() -> Path:
    env = os.environ.get("FTQUAD_BUILD_DIR")
    if env:
        return Path(env)
    root = Path(__file__).resolve().parents[3]
    if (root / "pyproject.toml").exists() and os.access(root, os.W_OK):
        return root / "build" / "nmpc"
    return Path(tempfile.gettempdir()) / "ftquad-build"


def build_dir(params: QuadParams, horizon: int, dt: float) -> Path:
    key = repr((sorted(asdict(params).items()), horizon, dt, ca.__version__, sys.platform,
                _SRC.read_text(), Path(model.__file__).read_text()))
    return _build_root() / hashlib.sha256(key.encode()).hexdigest()[:16]


@lru_cache(maxsize=8)
def load_library(params: QuadParams, horizon: int, dt: float) -> ctypes.CDLL:
    out = build_dir(params, horizon, dt)
    lib_path = out / ("libftq.dylib" if sys.platform == "darwin" else "libftq.so")
    if not lib_path.exists():
        cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which(
            "clang")
        if cc is None:
            raise RuntimeError("the NMPC needs a C compiler (cc / gcc / clang) on PATH")
        tmp = Path(tempfile.mkdtemp(prefix="ftq-", dir=_build_root_ensure()))
        model.generate_c(params, dt, tmp)
        shutil.copy(_SRC, tmp / "rti.c")
        subprocess.run(
            [cc, "-O2", "-fPIC", "-shared", f"-DFTQ_N={horizon}", "-o", lib_path.name,
             "rti.c", "ftq_model.c", "-lm"],
            cwd=tmp, check=True, capture_output=True, text=True,
        )
        if out.exists():
            shutil.rmtree(tmp)
        else:
            try:
                tmp.rename(out)
            except OSError:
                shutil.rmtree(tmp, ignore_errors=True)
    lib = ctypes.CDLL(str(lib_path))
    lib.ftq_rti.argtypes = [_DBL] * 10 + [ctypes.c_int, ctypes.c_double, ctypes.c_double, _DBL]
    lib.ftq_rti.restype = ctypes.c_int
    lib.ftq_predict_state.argtypes = [_DBL, _DBL, ctypes.c_double, _DBL, _DBL]
    lib.ftq_predict_state.restype = None
    lib.ftq_last_step.argtypes = [_DBL, _DBL]
    lib.ftq_last_step.restype = None
    lib.ftq_init.restype = ctypes.c_int
    if lib.ftq_init() != 0:
        raise RuntimeError("ftq_init failed")
    return lib


def _build_root_ensure() -> Path:
    root = _build_root()
    root.mkdir(parents=True, exist_ok=True)
    return root
