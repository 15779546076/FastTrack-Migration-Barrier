import os

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from FastTrack.NEPPredictor import predict_structures


class NEPExeCalculator(Calculator):
    implemented_properties = ["energy", "forces", "free_energy", "stress"]
    implemented_parameters = ["nep_file", "nep_exe", "verbose"]

    def __init__(self, nep_file=None, nep_exe=None, verbose=False, **kwargs):
        super().__init__(**kwargs)
        self.nep_file = nep_file
        self.nep_exe = nep_exe
        self.verbose = verbose
        self.results = {}

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        energies, forces = predict_structures(
            atoms_list=[atoms.copy()],
            nep_file=self.nep_file,
            nep_exe=self.nep_exe,
            require_forces=True,
            verbose=self.verbose,
        )
        energy = float(energies[0])
        force = np.array(forces[0], dtype=float)
        if np.max(np.abs(force)) < float(os.environ.get("FASTTRACK_NEP_FORCE_MIN_ABS", "1e-10")):
            raise RuntimeError(
                "nep.exe returned near-zero forces for relaxation structure. "
                "This indicates current nep.in prediction mode is not providing usable forces. "
                "Keep relaxation backend on GPUMD or update nep.exe prediction settings."
            )
        self.results = {
            "energy": energy,
            "forces": force,
            "free_energy": energy,
        }
        if "stress" in properties:
            self.results["stress"] = np.zeros(6)
