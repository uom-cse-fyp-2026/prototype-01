#!/usr/bin/env python3
"""Dispatch the Prototype 01 setup, build, inference, and experiment commands."""

import os
from pathlib import Path
import shutil
import sys

from jobs import guard

ROOT = Path(__file__).resolve().parents[1]
TOOLS = {"llm-build": ("llm_assets.py", "build"),
         "llm-run": ("llm_experiment.py", "run"),
         "llm-generate": ("llm_experiment.py", "generate"),
         "llm-reference": ("llm_reference.py",),
         "llm-scored": ("scored.py",),
         "llm-inspectors": ("inspectors.py",),
         "llm-final": ("final.py",)}


def doctor():
    print(f"Python {sys.version.split()[0]}: {sys.executable}")
    llvm_bin = os.environ.get("NM_LLVM_BIN")
    for tool in ("cmake", "ninja", "tmux", "mlir-opt", "mlir-translate", "llc"):
        llvm_tool = tool in {"mlir-opt", "mlir-translate", "llc"}
        names = [tool]
        if llvm_tool:
            names.extend(f"{tool}-{version}" for version in (22, 21, 20))
        locations = (shutil.which(name, path=llvm_bin if llvm_tool else None) for name in names)
        print(f"{tool}: {next((path for path in locations if path), 'missing')}")


def main():
    if sys.platform != "linux":
        raise RuntimeError("Prototype 01 requires an x86-64 Linux environment")
    command, *args = sys.argv[1:] or ["help"]
    if command in {"help", "--help", "-h"}:
        print("Use just for Prototype 01 setup, build, run, generation, references, and tests.")
        return
    if command == "doctor":
        doctor()
        return
    guard()
    if command == "setup":
        os.execvp("bash", ["bash", str(ROOT / "scripts/setup_toolchain.sh"), *args])
    if command not in TOOLS:
        raise ValueError(f"Unknown Prototype 01 command: {command}")
    if sys.version_info < (3, 11):
        raise RuntimeError("Python 3.11 or later is required. Run just setup or set NM_PYTHON.")
    script, *parameters = TOOLS[command]
    os.execv(sys.executable, [sys.executable, str(ROOT / "tools" / script), *parameters, *args])


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
