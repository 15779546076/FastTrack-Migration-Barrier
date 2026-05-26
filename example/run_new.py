import os
import sys
from multiprocessing import freeze_support

# Ensure we import FastTrack from this workspace checkout.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from FastTrack import perc_barrier


def main():
    # =========================
    # TODO: Change these fields
    # =========================
    structure_file = "LiFePO4.cif"  # TODO: replace with your structure file in example/, e.g. "YourMaterial.cif"
    migrating_ion = "Li"            # TODO: replace migrating specie if needed, e.g. "Na"
    atom_env = 1                    # TODO: 1 (default), 2 (more strict local env), 0 (dilute-like)
    pes_visualization = True        # TODO: True to write html surfaces, False for faster runs

    # Optional: parallel workers for GPUMD single-point tasks.
    # You can also set this in PowerShell before running:
    #   $env:FASTTRACK_GPUMD_WORKERS='4'
    os.environ.setdefault("FASTTRACK_GPUMD_WORKERS", "4")

    thr = perc_barrier(
        structure_file,
        migrating_ion,
        atom_env=atom_env,
        pes_visualization=pes_visualization,
    )
    print(f"\n[run_new] Percolation bottleneck threshold: {thr:.6f} eV")


if __name__ == "__main__":
    freeze_support()
    main()
