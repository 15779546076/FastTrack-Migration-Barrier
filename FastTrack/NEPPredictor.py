import os
import shutil
import subprocess
import tempfile
from typing import Optional

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator


def _cell_to_lattice_string(atoms: Atoms) -> str:
    cell = atoms.get_cell()
    vals = [
        cell[0, 0], cell[0, 1], cell[0, 2],
        cell[1, 0], cell[1, 1], cell[1, 2],
        cell[2, 0], cell[2, 1], cell[2, 2],
    ]
    return " ".join(f"{v:.8f}" for v in vals)


def _pbc_string(atoms: Atoms) -> str:
    return " ".join("T" if bool(v) else "F" for v in atoms.get_pbc())


def _infer_type_symbols(atoms_list) -> list[str]:
    seen = []
    for atoms in atoms_list:
        for sym in atoms.get_chemical_symbols():
            if sym not in seen:
                seen.append(sym)
    return seen


def _write_train_xyz(path: str, atoms_list, type_symbols=None):
    if type_symbols is None:
        type_symbols_env = os.environ.get("FASTTRACK_NEP_TYPES")
        if type_symbols_env:
            type_order = type_symbols_env.split()
        else:
            type_order = []
            seen = set()
            for atoms in atoms_list:
                for atom in atoms:
                    sym = atom.symbol
                    if sym not in seen:
                        seen.add(sym)
                        type_order.append(sym)
    else:
        type_order = type_symbols

    reorder_maps = []
    with open(path, "w", encoding="utf-8") as f:
        for atoms in atoms_list:
            atoms_by_type = {sym: [] for sym in type_order}
            for atom in atoms:
                if atom.symbol in atoms_by_type:
                    atoms_by_type[atom.symbol].append(atom)

            ordered_atoms = []
            orig_to_ordered = [0] * len(atoms)
            ordered_idx = 0
            for sym in type_order:
                for atom in atoms_by_type[sym]:
                    orig_to_ordered[atom.index] = ordered_idx
                    ordered_idx += 1
                    ordered_atoms.append(atom)

            ordered_to_orig = [0] * len(atoms)
            for orig_i, ordered_i in enumerate(orig_to_ordered):
                ordered_to_orig[ordered_i] = orig_i
            reorder_maps.append(ordered_to_orig)

            natoms = len(ordered_atoms)
            f.write(f"{natoms}\n")
            lattice = _cell_to_lattice_string(atoms)
            pbc = _pbc_string(atoms)
            f.write(
                f'energy=0.0 config_type=fasttrack pbc="{pbc}" '
                f'Lattice="{lattice}" Properties=species:S:1:pos:R:3:force:R:3\n'
            )
            for atom in ordered_atoms:
                x, y, z = atom.position
                f.write(f"{atom.symbol} {x:.8f} {y:.8f} {z:.8f} 0.0 0.0 0.0\n")

    return reorder_maps


def _parse_nep_potential_header(nep_file: str) -> dict:
    """从 nep.txt 文件头解析类型列表与架构超参（至权重矩阵之前）。"""
    header: dict = {}
    with open(nep_file, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            token = parts[0]
            if token[0] in "-+" or _looks_like_float(token):
                break
            key = token.lower()
            if key in ("nep4", "nep4_zbl"):
                num_types = int(parts[1])
                header["model"] = key
                header["type_symbols"] = parts[2 : 2 + num_types]
            elif key == "zbl":
                header["zbl"] = parts[1:]
            elif key == "cutoff":
                header["cutoff"] = parts[1:3]
            elif key == "n_max":
                header["n_max"] = parts[1:3]
            elif key == "basis_size":
                header["basis_size"] = parts[1:3]
            elif key == "l_max":
                header["l_max"] = parts[1:]
            elif key == "ann":
                header["neuron"] = parts[1]
    if "type_symbols" not in header:
        raise ValueError(f"无法从势能文件解析类型列表: {nep_file}")
    return header


def _looks_like_float(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def _parse_nep_potential_types(nep_file: str) -> list[str]:
    """从 NEP 势能文件中解析元素类型列表。"""
    return _parse_nep_potential_header(nep_file)["type_symbols"]


def _write_nep_in(path: str, nep_file: str):
    """
    写入与 nep.txt 架构一致的 nep.in（prediction 模式）。

    nep.exe 在 prediction 下会读取同目录的 nep.txt，但 nep.in 中的
    cutoff / n_max / neuron 等必须与势函数训练时一致，否则会退回默认
  架构并给出错误能量。
    """
    header = _parse_nep_potential_header(nep_file)
    type_symbols = header["type_symbols"]
    model = header.get("model", "nep4")

    lines = [
        f"type       {len(type_symbols)} {' '.join(type_symbols)}",
        "version    4",
    ]
    if model == "nep4_zbl":
        lines.append("zbl        2")

    for key, nep_in_key in (
        ("cutoff", "cutoff"),
        ("n_max", "n_max"),
        ("basis_size", "basis_size"),
        ("l_max", "l_max"),
    ):
        if key in header:
            lines.append(f"{nep_in_key:<10} {' '.join(header[key])}")

    if "neuron" in header:
        lines.append(f"neuron     {header['neuron']}")

    lines.extend(
        [
            "lambda_1   0",
            "lambda_e   1",
            "lambda_f   1",
            "lambda_v   1",
            "batch      5000",
            "prediction 1",
            "population 10",
            "generation 1000",
        ]
    )

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def _resolve_type_symbols(atoms_list, verbose=False) -> list[str]:
    type_symbols_env = os.environ.get("FASTTRACK_NEP_TYPES")
    if type_symbols_env:
        return type_symbols_env.split()
    symbols = _infer_type_symbols(atoms_list)
    if verbose:
        print(
            "[NEP Predictor] FASTTRACK_NEP_TYPES not set; "
            f"using inferred order: {' '.join(symbols)}"
        )
    return symbols


def _read_energy_train(path: str, atoms_list, strict_check=True):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing NEP output file: {path}")

    per_atom_energies = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            fields = s.split()
            try:
                per_atom_energies.append(float(fields[0]))
            except (ValueError, IndexError) as e:
                raise RuntimeError(f"Failed to parse energy_train.out line: {line!r}") from e

    if len(per_atom_energies) != len(atoms_list):
        raise RuntimeError(
            f"NEP returned {len(per_atom_energies)} energies for {len(atoms_list)} structures"
        )

    if strict_check:
        max_abs_e_pa = max(abs(v) for v in per_atom_energies)
        limit = float(os.environ.get("FASTTRACK_NEP_EPA_ABS_MAX", "100.0"))
        if max_abs_e_pa > limit:
            mode = os.environ.get("FASTTRACK_NEP_STRICT_ENERGY_CHECK", "0")
            msg = (
                "Abnormal NEP predicted energy per atom detected "
                f"(max |Epa| = {max_abs_e_pa:.3f} eV/atom > {limit:.3f}). "
                "Likely type mapping mismatch. Check FASTTRACK_NEP_TYPES."
            )
            if mode in {"1", "true", "True"}:
                raise RuntimeError(msg)
            print(f"[NEP Predictor] Warning: {msg}")

    return [e_pa * len(atoms) for e_pa, atoms in zip(per_atom_energies, atoms_list)]


def _read_force_train(path: str, atoms_list, reorder_maps=None):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing NEP output file: {path}")

    nrows = sum(len(a) for a in atoms_list)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            fields = s.split()
            if len(fields) < 3:
                raise RuntimeError(f"Failed to parse force_train.out line: {line!r}")
            rows.append([float(fields[0]), float(fields[1]), float(fields[2])])

    if len(rows) != nrows:
        raise RuntimeError(
            f"NEP returned {len(rows)} force rows for {nrows} atoms across structures"
        )

    forces = []
    idx = 0
    for struct_i, atoms in enumerate(atoms_list):
        n = len(atoms)
        f_ordered = np.array(rows[idx: idx + n], dtype=float)
        if reorder_maps is not None and struct_i < len(reorder_maps):
            mapping = reorder_maps[struct_i]
            f_orig = np.empty_like(f_ordered)
            for ordered_i, orig_i in enumerate(mapping):
                f_orig[orig_i] = f_ordered[ordered_i]
            forces.append(f_orig)
        else:
            forces.append(f_ordered)
        idx += n
    return forces


def predict_structures(
    atoms_list,
    nep_file: str,
    nep_exe: Optional[str] = None,
    require_forces: bool = False,
    verbose: bool = False,
):
    nep_exe = nep_exe or os.environ.get("FASTTRACK_NEP_EXE", r"e:\FastTrack-main\nep_prediction\nep.exe")
    if not os.path.exists(nep_exe):
        raise FileNotFoundError(
            f"NEP executable not found: {nep_exe}. Set FASTTRACK_NEP_EXE to your nep.exe path."
        )

    nep_file = os.path.abspath(nep_file)
    if not os.path.exists(nep_file):
        raise FileNotFoundError(f"NEP potential file not found: {nep_file}")

    base_dir = os.environ.get(
        "FASTTRACK_NEP_WORKDIR",
        os.path.abspath(os.path.join(os.getcwd(), "nep_prediction_tmp")),
    )
    os.makedirs(base_dir, exist_ok=True)
    work_dir = tempfile.mkdtemp(prefix="nep_pred_", dir=base_dir)

    try:
        # 从势能文件中获取正确的类型顺序
        type_symbols = _parse_nep_potential_types(nep_file)
        if verbose:
            print(f"[NEP Predictor] 使用势能文件中的类型顺序: {len(type_symbols)} 种元素")
        
        reorder_maps = _write_train_xyz(os.path.join(work_dir, "train.xyz"), atoms_list, type_symbols)
        _write_nep_in(os.path.join(work_dir, "nep.in"), nep_file)
        shutil.copy2(nep_file, os.path.join(work_dir, "nep.txt"))

        result = subprocess.run(
            [nep_exe],
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=int(os.environ.get("FASTTRACK_NEP_TIMEOUT_SEC", "300")),
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"nep.exe prediction failed with return code {result.returncode}. "
                f"stdout: {result.stdout}\nstderr: {result.stderr}"
            )

        energies = _read_energy_train(
            os.path.join(work_dir, "energy_train.out"),
            atoms_list,
            strict_check=True,
        )
        if require_forces:
            forces = _read_force_train(os.path.join(work_dir, "force_train.out"), atoms_list, reorder_maps)
            return energies, forces
        return energies
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def predict_batch(calc, atoms_list, batch_size=128):
    del batch_size
    return predict_structures(
        atoms_list=atoms_list,
        nep_file=calc.nep_file,
        nep_exe=os.environ.get("FASTTRACK_NEP_EXE"),
        require_forces=False,
        verbose=bool(getattr(calc, "verbose", False)),
    )


class NEPCalculator(Calculator):
    """ASE-compatible calculator backed by nep.exe (energy + forces)."""

    implemented_properties = ["energy", "forces", "stress", "free_energy"]

    def __init__(self, nep_file=None, verbose=False, **kwargs):
        super().__init__(**kwargs)
        self.nep_file = nep_file or os.environ.get(
            "FASTTRACK_NEP_FILE",
            r"e:\FastTrack-main\nep89_20250409\nep89_20250409.txt",
        )
        self.nep_exe = os.environ.get(
            "FASTTRACK_NEP_EXE",
            r"e:\FastTrack-main\nep_prediction\nep.exe",
        )
        self.verbose = verbose

    def calculate(self, atoms=None, properties=None, system_changes=None):
        super().calculate(atoms, properties, system_changes)
        energies, forces = predict_structures(
            atoms_list=[self.atoms],
            nep_file=self.nep_file,
            nep_exe=self.nep_exe,
            require_forces=True,
            verbose=self.verbose,
        )
        self.results = {
            "energy": float(energies[0]),
            "forces": forces[0],
            "free_energy": float(energies[0]),
            "stress": np.zeros(6),
        }
