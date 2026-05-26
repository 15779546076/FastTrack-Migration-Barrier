import csv
import os

from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from ase import Atom
from FastTrack.config import Calculator
try:
    from FastTrack.config import predict_batch
except ImportError:
    predict_batch = None
import numpy as np


def _filter_pes_energy_outliers(energies, natoms: int):
    """Drop NEP grid spikes so PES interpolation stays physical.

    Two-stage filter:
      1. Absolute: energies far above the global minimum are unphysical
         for migration-barrier analysis (typical barriers < 10 eV).
      2. Per-atom median: catches systematic shifts that the absolute
         filter might miss.
    """
    arr = np.asarray(energies, dtype=float)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return arr.tolist()

    min_e = float(np.nanmin(arr))
    abs_tol = float(os.environ.get("FASTTRACK_NEP_PES_ABS_TOL", "5.0"))
    abs_bad = finite & ((arr - min_e) > abs_tol)

    epa = arr / natoms
    median_epa = float(np.nanmedian(epa[finite]))
    epa_tol = float(os.environ.get("FASTTRACK_NEP_PES_OUTLIER_EPAV", "1.0"))
    epa_bad = finite & (np.abs(epa - median_epa) > epa_tol)

    bad = abs_bad | epa_bad
    if np.any(bad):
        arr = arr.copy()
        arr[bad] = np.nan
        n_abs = int(np.sum(abs_bad))
        n_epa = int(np.sum(epa_bad))
        n_both = int(np.sum(abs_bad & epa_bad))
        print(
            f"[PES] Filtered {int(np.sum(bad))}/{int(np.sum(finite))} outlier energies "
            f"(abs>{abs_tol}eV: {n_abs}, |E/n-median|>{epa_tol}: {n_epa}, "
            f"both: {n_both})",
            flush=True,
        )
    return arr.tolist()

def compute(ion_pos, nearest_ion_pos, input_file, atom_type, output, batch_size=128):
    
    struc = Structure.from_file(input_file)  
    adp = AseAtomsAdaptor()
    atoms = adp.get_atoms(struc)

    xmin, xmax, ymin, ymax, zmin, zmax, nx, ny, nz ,nearest_ion_pos_wrapped= _get_wrapping_box(atoms, ion_pos, nearest_ion_pos)

    calc = Calculator()
    atoms.calc = calc
    results = []

    grid_points = []
    valid_mask = []
    for k in range(nz):
        for i in range(nx):
            for j in range(ny):
                z = zmin + (k * (zmax - zmin) / nz)
                x = xmin + (i * (xmax - xmin) / nx)
                y = ymin + (j * (ymax - ymin) / ny)
                cart_pos = np.array([x, y, z], dtype=float)
                distances = np.linalg.norm(atoms.positions - cart_pos, axis=1)
                grid_points.append(cart_pos)
                valid_mask.append(bool(np.min(distances) >= 0.5))

    if predict_batch is not None:
        host = adp.get_structure(atoms)
        valid_structures = []
        valid_indices = []
        for idx, is_valid in enumerate(valid_mask):
            if not is_valid:
                continue
            s = host.copy()
            s.append(atom_type, grid_points[idx], coords_are_cartesian=True)
            valid_structures.append(adp.get_atoms(s))
            valid_indices.append(idx)

        pred_by_idx = {}
        if valid_structures:
            energies = predict_batch(calc, valid_structures, batch_size=batch_size)
            for local_i, global_i in enumerate(valid_indices):
                pred_by_idx[global_i] = float(energies[local_i])

        for idx, cart_pos in enumerate(grid_points):
            x, y, z = cart_pos.tolist()
            if not valid_mask[idx]:
                results.append([x, y, z, float("nan")])
                continue
            if idx not in pred_by_idx:
                raise RuntimeError(f"Missing predicted energy for valid grid point index {idx}")
            e = pred_by_idx[idx]
            results.append([x, y, z, e])
    else:
        for idx, cart_pos in enumerate(grid_points):
            x, y, z = cart_pos.tolist()
            if not valid_mask[idx]:
                results.append([x, y, z, float("nan")])
                continue
            atoms.append(Atom(atom_type, position=cart_pos))
            e = atoms.get_potential_energy()
            atoms.pop()
            results.append([x, y, z, e])

    with open(output, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)   
        writer.writerow(["x", "y", "z", "energy"])
        writer.writerows(results)
    
    return nearest_ion_pos_wrapped

def _get_wrapping_box(atoms, ion_pos, nearest_ion_pos, padding=1.3):
    cell = atoms.get_cell()
    pbc = atoms.get_pbc()

    ion_frac = np.linalg.solve(cell.T, ion_pos)
    nearest_ion_frac = np.linalg.solve(cell.T, nearest_ion_pos)

    
    for i in range(3):
        if pbc[i]:
            delta = nearest_ion_frac[i] - ion_frac[i]
            if delta > 0.5:
                nearest_ion_frac[i] -= 1.0
            elif delta < -0.5:
                nearest_ion_frac[i] += 1.0

    
    nearest_ion_pos_wrapped = np.dot(nearest_ion_frac, cell)
    
    xmin = min(ion_pos[0], nearest_ion_pos_wrapped[0]) - padding
    xmax = max(ion_pos[0], nearest_ion_pos_wrapped[0]) + padding
    ymin = min(ion_pos[1], nearest_ion_pos_wrapped[1]) - padding
    ymax = max(ion_pos[1], nearest_ion_pos_wrapped[1]) + padding
    zmin = min(ion_pos[2], nearest_ion_pos_wrapped[2]) - padding
    zmax = max(ion_pos[2], nearest_ion_pos_wrapped[2]) + padding
    # 减少网格点密度，从5点/Å减少到2点/Å，以提高计算速度
    nx = max(8, min(20, 8 + int(abs(ion_pos[0]-nearest_ion_pos_wrapped[0]) * 2)))
    ny = max(8, min(20, 8 + int(abs(ion_pos[1]-nearest_ion_pos_wrapped[1]) * 2)))
    nz = max(8, min(20, 8 + int(abs(ion_pos[2]-nearest_ion_pos_wrapped[2]) * 2)))

    return xmin, xmax, ymin, ymax, zmin, zmax , nx , ny ,nz ,nearest_ion_pos_wrapped
