"""Build and call the independent timestamp-level C++ simulator."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "aoi_simulator.cpp"
BUILD = ROOT / "build"


def simulator_path() -> Path:
    return BUILD / ("aoi_simulator.exe" if os.name == "nt" else "aoi_simulator")


def build_simulator(force: bool = False) -> Path:
    """Compile when needed. CXX may name a C++17 compiler executable."""
    binary = simulator_path()
    if not force and binary.exists() and binary.stat().st_mtime >= SOURCE.stat().st_mtime:
        return binary
    requested = os.environ.get("CXX", "g++")
    compiler = shutil.which(requested)
    if compiler is None:
        raise RuntimeError(
            f"C++ compiler {requested!r} was not found. Install g++ (see README.md), "
            "or set CXX to a C++17 compiler executable. Saved-result plotting "
            "does not require a compiler."
        )
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run([compiler, "-O3", "-std=c++17", str(SOURCE), "-o", str(binary)], check=True)
    return binary


def validate_parameters(c, lam, mu, beta, gamma, warmup, duration, seed):
    if isinstance(c, bool) or not isinstance(c, int) or c < 1:
        raise ValueError("c must be a positive integer")
    values = (lam, mu, beta, gamma, warmup, duration)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("All rates and times must be finite")
    if min(lam, mu, gamma, duration) <= 0 or beta < 0 or warmup < 0:
        raise ValueError("Require lambda, mu, gamma, duration > 0 and beta, warmup >= 0")
    if lam >= c * mu * gamma / (beta + gamma):
        raise ValueError("Stationary simulations require rho=lambda*(beta+gamma)/(c*mu*gamma) < 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")


def run_replication(c, lam, mu, beta, gamma, warmup, duration, seed, binary=None):
    validate_parameters(c, lam, mu, beta, gamma, warmup, duration, seed)
    exe = Path(binary) if binary is not None else build_simulator()
    command = [str(exe), str(c), *(f"{v:.17g}" for v in
               (lam, mu, beta, gamma, warmup, duration)), str(seed)]
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip() or f"Simulator exited with code {completed.returncode}")
    result = json.loads(completed.stdout)
    if not all(math.isfinite(v) for v in result.values()):
        raise ArithmeticError("A simulation metric was not finite")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Rebuild even if a binary exists")
    arguments = parser.parse_args()
    print(build_simulator(arguments.force))
