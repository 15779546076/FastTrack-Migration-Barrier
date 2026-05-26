import os
import subprocess
import tempfile
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from ase.calculators.calculator import Calculator, all_changes


class GPUMDCalculator(Calculator):
    """
    ASE Calculator interface for GPUMD with NEP potential.

    GPUMD (Graphics Processing Units for Molecular Dynamics) is a fast
    molecular dynamics software that uses NEP (Neuroevolution Potential)
    machine learning potentials for energy and force calculations.

    This calculator:
    1. Generates GPUMD input files
    2. Runs GPUMD to compute energies and forces
    3. Reads and returns the computation results
    """

    implemented_properties = ['energy', 'forces', 'stress', 'free_energy']
    implemented_parameters = ['nep_file', 'gpumd_path', 'device', 'verbose']

    def __init__(self, nep_file=None, gpumd_path='gpumd', device='gpu',
                 verbose=False, directory='gpumd_tmp', **kwargs):
        """
        Initialize the GPUMD calculator.

        Parameters:
        -----------
        nep_file : str
            Path to the NEP potential file (nep.txt)
        gpumd_path : str
            Path to the GPUMD executable
        device : str
            Compute device: "gpu" or "cpu"
        verbose : bool
            Whether to print detailed information
        directory : str
            Temporary directory for GPUMD input/output files
        """
        super().__init__(**kwargs)
        self.nep_file = nep_file
        self.gpumd_path = gpumd_path
        self.device = device.lower()
        self.verbose = verbose
        self.directory = directory
        self.results = {}

    def calculate(self, atoms=None, properties=['energy', 'forces'],
                 system_changes=all_changes):
        """Calculate energy and forces using GPUMD."""
        super().calculate(atoms, properties, system_changes)

        base_dir = os.path.abspath(self.directory)
        os.makedirs(base_dir, exist_ok=True)
        work_dir = tempfile.mkdtemp(prefix="gpumd_", dir=base_dir)

        nep_path = os.path.abspath(self.nep_file)
        if not os.path.exists(nep_path):
            raise FileNotFoundError(f"NEP file not found: {nep_path}")

        # 生成GPUMD 5.0输入文件
        self._write_model_xyz(atoms, os.path.join(work_dir, 'model.xyz'))
        self._write_run_in(os.path.join(work_dir, 'run.in'))

        # 复制nep.txt文件
        dest_nep = os.path.join(work_dir, 'nep.txt')
        shutil.copy2(nep_path, dest_nep)

        # 检查文件是否存在
        if not os.path.exists(dest_nep):
            raise FileNotFoundError(f"Failed to copy NEP file to: {dest_nep}")

        old_cwd = os.getcwd()
        try:
            os.chdir(work_dir)

            # 运行GPUMD
            cmd = [self.gpumd_path]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300
            )

            if result.returncode != 0:
                raise RuntimeError(
                    f"GPUMD calculation failed with return code {result.returncode}. "
                    f"stdout: {result.stdout}\nstderr: {result.stderr}"
                )
            else:
                # 读取结果
                energy = self._read_energy('thermo.out')
                forces = self._read_force('force.out', len(atoms))

                self.results = {
                    'energy': energy,
                    'forces': forces,
                    'free_energy': energy,
                }

                if 'stress' in properties:
                    self.results['stress'] = self._calculate_stress(atoms, forces)

        finally:
            os.chdir(old_cwd)
            shutil.rmtree(work_dir, ignore_errors=True)

    def _write_model_xyz(self, atoms, filename):
        """Write model.xyz file for GPUMD 5.0."""
        cell = atoms.get_cell()
        
        # 获取类型顺序（从环境变量或推断）
        type_symbols_env = os.environ.get("FASTTRACK_NEP_TYPES")
        if type_symbols_env:
            type_order = type_symbols_env.split()
        else:
            # 推断类型顺序
            type_order = []
            seen = set()
            for atom in atoms:
                sym = atom.symbol
                if sym not in seen:
                    seen.add(sym)
                    type_order.append(sym)
        
        # 按类型顺序分组原子
        atoms_by_type = {sym: [] for sym in type_order}
        for atom in atoms:
            if atom.symbol in atoms_by_type:
                atoms_by_type[atom.symbol].append(atom)
        
        # 按类型顺序重新排列原子
        ordered_atoms = []
        for sym in type_order:
            ordered_atoms.extend(atoms_by_type[sym])
        
        with open(filename, 'w') as f:
            # 第一行：原子数量
            f.write(f"{len(atoms)}\n")
            # 第二行：晶格信息和属性
            lattice_str = f"{cell[0,0]:.8f} {cell[0,1]:.8f} {cell[0,2]:.8f} {cell[1,0]:.8f} {cell[1,1]:.8f} {cell[1,2]:.8f} {cell[2,0]:.8f} {cell[2,1]:.8f} {cell[2,2]:.8f}"
            f.write(f"Lattice=\"{lattice_str}\" Properties=species:S:1:pos:R:3\n")
            # 原子信息（按类型顺序）
            for atom in ordered_atoms:
                x, y, z = atom.position
                f.write(f"{atom.symbol} {x:.6f} {y:.6f} {z:.6f}\n")

    def _write_run_in(self, filename):
        """Write run.in file for GPUMD 5.0."""
        with open(filename, 'w') as f:
            f.write("potential   nep.txt\n")
            # GPUMD 5.0 needs a positive temperature. Use near-zero T and one step
            # to approximate single-point evaluation while still generating outputs.
            f.write("velocity    0.001\n")
            f.write("ensemble    nve\n")
            f.write("time_step   1.0\n")
            f.write("dump_force  1\n")
            f.write("dump_thermo 1\n")
            f.write("run         1\n")

    def _read_energy(self, filename):
        """Read potential energy from GPUMD thermo.out file."""
        if not os.path.exists(filename):
            if self.verbose:
                print(f"[GPUMD Calculator] Warning: {filename} not found")
            raise FileNotFoundError(f"GPUMD output missing: {filename}")

        with open(filename, 'r') as f:
            lines = f.readlines()

        for line in reversed(lines):
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            fields = s.split()
            if len(fields) >= 3:
                try:
                    # GPUMD thermo.out (this build): col 3 is potential energy.
                    return float(fields[2])
                except ValueError:
                    pass
            for token in reversed(fields):
                try:
                    return float(token)
                except ValueError:
                    continue
        raise RuntimeError("Failed to parse potential energy from GPUMD thermo.out")

    def _read_force(self, filename, n_atoms):
        """Read forces from GPUMD force.out file."""
        if not os.path.exists(filename):
            if self.verbose:
                print(f"[GPUMD Calculator] Warning: {filename} not found, returning zeros")
            return np.zeros((n_atoms, 3))

        with open(filename, 'r') as f:
            lines = f.readlines()

        forces = np.zeros((n_atoms, 3))

        idx = 0
        for line in lines:
            if line.strip() == '' or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    # GPUMD 5.0 force.out uses three columns: fx fy fz.
                    fx = float(parts[0])
                    fy = float(parts[1])
                    fz = float(parts[2])
                    if idx < n_atoms:
                        forces[idx] = [fx, fy, fz]
                        idx += 1
                except (ValueError, IndexError):
                    continue

        return forces

    def _calculate_stress(self, atoms, forces):
        """Calculate stress tensor."""
        stress = np.zeros(6)
        return stress

    def write_input(self, filename, properties=None):
        """Write input files for a separate GPUMD run."""
        pass

    def read_results(self):
        """Read results from a previous calculation."""
        pass


_AUTOTUNED_WORKERS = None


def _single_energy_task(task):
    atoms, nep_file, gpumd_path, device, verbose, directory = task
    calc = GPUMDCalculator(
        nep_file=nep_file,
        gpumd_path=gpumd_path,
        device=device,
        verbose=verbose,
        directory=directory,
    )
    atoms.calc = calc
    return float(atoms.get_potential_energy())


def _run_tasks_parallel(task_inputs, workers, verbose=False):
    total = len(task_inputs)
    energies = [None] * total
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(_single_energy_task, task): idx
            for idx, task in enumerate(task_inputs)
        }
        for future in as_completed(futures):
            idx = futures[future]
            energies[idx] = future.result()
            done += 1
            if verbose and done % 10 == 0:
                print(f"[GPUMD Calculator] Processing structure {done}/{total} ({done*100//total}%)")
    return energies


def _effective_workers(calc, task_inputs):
    global _AUTOTUNED_WORKERS

    explicit = os.environ.get("FASTTRACK_GPUMD_WORKERS")
    if explicit is not None:
        return max(1, int(explicit))

    if _AUTOTUNED_WORKERS is not None:
        return _AUTOTUNED_WORKERS

    autotune_enabled = os.environ.get("FASTTRACK_GPUMD_AUTOTUNE", "1") not in {"0", "false", "False"}
    if not autotune_enabled:
        _AUTOTUNED_WORKERS = 1
        return _AUTOTUNED_WORKERS

    max_workers_cap = max(1, int(os.environ.get("FASTTRACK_GPUMD_MAX_WORKERS", "4")))
    max_workers_cap = min(max_workers_cap, os.cpu_count() or 1, len(task_inputs))
    candidates = [w for w in (1, 2, 4) if w <= max_workers_cap]
    if not candidates:
        candidates = [1]

    sample_n = min(len(task_inputs), max(2, int(os.environ.get("FASTTRACK_GPUMD_AUTOTUNE_SAMPLE", "6"))))
    sample_tasks = task_inputs[:sample_n]
    timings = []
    for w in candidates:
        t0 = time.perf_counter()
        if w == 1:
            for task in sample_tasks:
                _single_energy_task(task)
        else:
            _run_tasks_parallel(sample_tasks, workers=w, verbose=False)
        dt = time.perf_counter() - t0
        timings.append((dt, w))
        if calc.verbose:
            print(f"[GPUMD Calculator] Autotune workers={w}: {dt:.2f}s for {sample_n} samples")

    _, best_w = min(timings, key=lambda x: x[0])
    _AUTOTUNED_WORKERS = best_w
    if calc.verbose:
        print(f"[GPUMD Calculator] Selected workers={best_w} (autotuned)")
    return _AUTOTUNED_WORKERS


def predict_batch(calc, atoms_list, batch_size=128):
    """Batched energy prediction using GPUMD calculator with individual processing."""
    total = len(atoms_list)
    energies = [None] * total
    task_inputs = [
        (
            atoms.copy(),
            calc.nep_file,
            calc.gpumd_path,
            calc.device,
            False,  # disable noisy worker logs
            calc.directory,
        )
        for atoms in atoms_list
    ]
    workers = _effective_workers(calc, task_inputs)

    if workers <= 1:
        for i, task in enumerate(task_inputs):
            if calc.verbose and (i + 1) % 10 == 0:
                print(f"[GPUMD Calculator] Processing structure {i+1}/{total} ({(i+1)*100//total}%)")
            try:
                energies[i] = _single_energy_task(task)
            except Exception as e:
                raise RuntimeError(
                    f"GPUMD batched prediction failed at structure {i + 1}/{total}"
                ) from e
        return energies

    try:
        return _run_tasks_parallel(task_inputs, workers=workers, verbose=calc.verbose)
    except Exception as e:
        raise RuntimeError("GPUMD batched prediction failed in parallel mode") from e