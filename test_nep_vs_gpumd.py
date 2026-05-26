#!/usr/bin/env python3
"""
Compare NEP (nep.exe) vs GPUMD (gpumd.exe) total energies on LiFePO4.

Usage (from FastTrack-main/):
    python test_nep_vs_gpumd.py

Environment variables (optional):
    FASTTRACK_NEP_FILE      path to nep89 potential
    FASTTRACK_NEP_EXE       path to nep.exe
    FASTTRACK_GPUMD_PATH    path to gpumd.exe
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from ase.io import read

from FastTrack.GPUMDCalculator import GPUMDCalculator
from FastTrack.NEPPredictor import predict_structures

DEFAULT_NEP_FILE = r"e:\FastTrack-main\nep89_20250409\nep89_20250409.txt"
DEFAULT_NEP_EXE = r"e:\FastTrack-main\nep_prediction\nep.exe"
DEFAULT_GPUMD = r"E:\GPUMD-5.0\GPUMD-5.0\src\nep_prediction\gpumd.exe"
TOLERANCE_EV = float(os.environ.get("FASTTRACK_NEP_GPUMD_TOL_EV", "0.05"))


def main() -> int:
    nep_file = os.environ.get("FASTTRACK_NEP_FILE", DEFAULT_NEP_FILE)
    nep_exe = os.environ.get("FASTTRACK_NEP_EXE", DEFAULT_NEP_EXE)
    gpumd_path = os.environ.get("FASTTRACK_GPUMD_PATH", DEFAULT_GPUMD)

    cif_path = os.path.join(ROOT, "example", "LiFePO4.cif")
    if not os.path.isfile(cif_path):
        print(f"[FAIL] Structure not found: {cif_path}")
        return 1
    if not os.path.isfile(nep_file):
        print(f"[FAIL] NEP potential not found: {nep_file}")
        return 1
    if not os.path.isfile(nep_exe):
        print(f"[FAIL] nep.exe not found: {nep_exe}")
        return 1

    atoms = read(cif_path)
    natoms = len(atoms)
    print(f"Structure: {cif_path}  ({natoms} atoms)")

    nep_energies = predict_structures(
        [atoms],
        nep_file=nep_file,
        nep_exe=nep_exe,
        verbose=True,
    )
    nep_total = float(nep_energies[0])
    nep_epa = nep_total / natoms
    print(f"NEP  total energy: {nep_total:.6f} eV  ({nep_epa:.4f} eV/atom)")

    if not os.path.isfile(gpumd_path):
        print(f"[SKIP] gpumd.exe not found: {gpumd_path}")
        print("Set FASTTRACK_GPUMD_PATH to enable cross-check.")
        return 0

    calc = GPUMDCalculator(
        nep_file=nep_file,
        gpumd_path=gpumd_path,
        device=os.environ.get("FASTTRACK_DEVICE", "gpu"),
        verbose=True,
    )
    gpumd_total = float(calc.get_potential_energy(atoms))
    gpumd_epa = gpumd_total / natoms
    print(f"GPUMD total energy: {gpumd_total:.6f} eV  ({gpumd_epa:.4f} eV/atom)")

    diff = abs(nep_total - gpumd_total)
    print(f"Absolute difference: {diff:.6f} eV  (tolerance {TOLERANCE_EV} eV)")
    if diff <= TOLERANCE_EV:
        print("[PASS] NEP and GPUMD energies agree.")
        return 0
    print("[FAIL] Energy mismatch — check nep.in hyperparameters and train.xyz ordering.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
