import numpy as np
import pandas as pd
from ase.io import read, write
from ase import Atom
import os
from ase.constraints import FixAtoms
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator, make_interp_spline
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter
from FastTrack.structure_processing import optimize_structure_with_fixed_atom
from pymatgen.core import Structure


def optimize_point_in_grid(idx, path,interpolator, start_point, end_point, regularization_coeff=0.1):
    grid_size = 0.6
    grid_points = 50
    
    current_point = path[idx]
    line_direction = (end_point - start_point) / np.linalg.norm(end_point - start_point)  
    plane_normal = line_direction  
    
    u = np.cross(plane_normal, np.array([1, 0, 0]))  
    if np.linalg.norm(u) < 1e-8:
        u = np.cross(plane_normal, np.array([0, 1, 0]))  
    u /= np.linalg.norm(u)
    v = np.cross(plane_normal, u)
    
   
    grid_range = np.linspace(-grid_size / 2, grid_size / 2, grid_points)
    grid_u, grid_v = np.meshgrid(grid_range, grid_range)
    
    
    grid_points_3d = (
        current_point
        + grid_u[..., None] * u
        + grid_v[..., None] * v
    )
    grid_points_3d = grid_points_3d.reshape(-1, 3)  
    
   
    grid_energies = interpolator(grid_points_3d)
    
    
    prev_point = path[idx - 1] if idx > 0 else current_point 
    next_point = path[idx + 1] if idx < len(path) - 1 else current_point 
    
    regularization_term = regularization_coeff * (
        np.linalg.norm(grid_points_3d - prev_point, axis=1) +
        np.linalg.norm(grid_points_3d - next_point, axis=1)
    )
    
    
    total_energies = grid_energies + regularization_term
    
    
    min_energy_idx = np.argmin(total_energies)
    min_energy_point = grid_points_3d[min_energy_idx]
    
    return min_energy_point


def optimize_point_with_neighbors(idx, path, interpolator, grid_size=0.4, grid_points=50, regularization_coeff=0.1):
    """
    
    """
    prev_point = path[idx - 1]
    next_point = path[idx + 1]
    
    
    midpoint = (prev_point + next_point) / 2
    
    
    line_direction = next_point - prev_point
    line_direction /= np.linalg.norm(line_direction)  
    
    
    u = np.cross(line_direction, np.array([1, 0, 0])) 
    if np.linalg.norm(u) < 1e-8:
        u = np.cross(line_direction, np.array([0, 1, 0]))  
    u /= np.linalg.norm(u)
    v = np.cross(line_direction, u)  
    
    
    grid_range = np.linspace(-grid_size / 2, grid_size / 2, grid_points)
    grid_u, grid_v = np.meshgrid(grid_range, grid_range)
    
   
    grid_points_3d = (
        midpoint
        + grid_u[..., None] * u
        + grid_v[..., None] * v
    )
    grid_points_3d = grid_points_3d.reshape(-1, 3)  
    
    
    grid_energies = interpolator(grid_points_3d)
    
    
    regularization_term = regularization_coeff * (
        np.linalg.norm(grid_points_3d - prev_point, axis=1) +
        np.linalg.norm(grid_points_3d - next_point, axis=1)
    )
    
    
    total_energies = grid_energies + regularization_term
    
    
    min_energy_idx = np.argmin(total_energies)
    min_energy_point = grid_points_3d[min_energy_idx]
    
    return min_energy_point

def Migration_Energy(potential_file, s_point, e_point, num_points=11, iteration_=10,
                     output="optimized_path.csv"):

    csv_file = potential_file
    df = pd.read_csv(csv_file)

    points = df[['x', 'y', 'z']].values
    energy = df['energy'].values
    valid = np.isfinite(energy)
    if np.count_nonzero(valid) < 4:
        raise RuntimeError("Not enough valid PES points for interpolation.")
    points = points[valid]
    energy = energy[valid]

    interpolator = LinearNDInterpolator(points, energy, fill_value=np.max(energy))

    start_point = np.array(s_point)
    end_point = np.array(e_point)

    num_points = num_points
    path = np.linspace(start_point, end_point, num_points)

    for iteration in range(100):
        for i in range(1, num_points - 1):
            new_point = optimize_point_in_grid(i, path, interpolator, start_point, end_point)
            path[i] = new_point
        if iteration > iteration_:
            print(f"Optimization converged after {iteration + 1} iterations.")
            break
    else:
        print("Reached maximum number of iterations without full convergence.")

    fixed_indices = [0, len(path) // 2, len(path) - 1]
    for iteration in range(100):
        for i in range(1, num_points - 1):
            if i not in fixed_indices:
                path[i] = optimize_point_with_neighbors(i, path, interpolator)

        if iteration > iteration_:
            print(f"Second optimization converged after {iteration + 1} iterations.")
            break
    else:
        print("Reached maximum number of iterations without full convergence in the second optimization.")

    output_file = output
    np.savetxt(output_file, path, delimiter=",", header="x,y,z", comments="")
    print(f"Optimized path saved to {output_file}.")

    path_energies = interpolator(path)
    energies_min = np.min(path_energies)
    energies_shifted = path_energies - energies_min

    max_idx = np.argmax(path_energies)
    max_point = path[max_idx]
    print(f"Highest energy point: {max_point}")
    print("E1------ [" + ", ".join(f"{v:.8f}" for v in energies_shifted) + "]")

    return max(energies_shifted), path, energies_shifted


def Migration_Energy_op(path, atom_type, di, outf, POSCAR_rm ,out_xsf, e0):
    """
    GPUMD版本: Optimized路径使用NEP/GPUMD直接计算能量
    """
    import os
    POSCAR_rm = os.path.abspath(POSCAR_rm)

    path_energies = []
    trajectory = []
    for points in path:
        e, a = optimize_structure_with_fixed_atom(POSCAR_rm, points, atom_symbol=atom_type, fmax=0.01, steps=300, di=di)
        path_energies.append(e)
        trajectory.append(a)

    write(out_xsf, trajectory, format="xsf")

    e0_min = np.min(e0)
    energies_shifted = path_energies - np.min(path_energies) + e0_min
    print("E2------ [" + ", ".join(f"{v:.8f}" for v in energies_shifted) + "]")

    plot_energy_profile_fixed_labels(
        image_indices1=np.linspace(0, 1, len(energies_shifted)),
        energies1=e0,
        image_indices2=np.linspace(0, 1, len(energies_shifted)),
        energies2=energies_shifted,
        output_filename=outf,
        save_plot=True,
        show_plot=False
    )

    return max(energies_shifted)



def potential_draw(energy_b , min_energy,output_potential, output_path , out_html):
    
    df = pd.read_csv(output_potential) 
    df.loc[df['energy'] < (min_energy - 0.1), 'energy'] = min_energy

    x = df['x'].values
    y = df['y'].values
    z = df['z'].values
    energy = df['energy'].values
    valid = np.isfinite(energy)
    if np.count_nonzero(valid) < 4:
        raise RuntimeError("Not enough valid PES points for 3D visualization.")
    x = x[valid]
    y = y[valid]
    z = z[valid]
    energy = energy[valid]

    
    interpolator = LinearNDInterpolator(
        points=(x, y, z),
        values=energy,
        fill_value=float(np.max(energy)),
    )

    
    grid_x, grid_y, grid_z = np.mgrid[
        x.min():x.max():100j,  
        y.min():y.max():100j,
        z.min():z.max():100j,
    ]

   
    grid_energy = interpolator(grid_x, grid_y, grid_z)
    grid_energy = _fill_nans_nearest(grid_energy, fill_value=float(np.max(energy)))
    grid_energy = gaussian_filter(grid_energy, sigma=1.4)

    
    fig = go.Figure()

    
    fig.add_trace(
        go.Isosurface(
            x=grid_x.ravel(),
            y=grid_y.ravel(),
            z=grid_z.ravel(),
            value=grid_energy.ravel(),
            isomin=np.nanmin(grid_energy)-0.1,  
            isomax=np.nanmin(grid_energy)+ energy_b,  
            surface_count=6,  
            colorscale='Viridis',  
            caps=dict(x_show=False, y_show=False, z_show=False), 
            colorbar_title="Energy", 
            opacity=0.7  
        )
    )

    
    loaded_path = np.loadtxt(output_path, delimiter=",", skiprows=1) 

    
    fig.add_trace(
        go.Scatter3d(
            x=loaded_path[:, 0],  
            y=loaded_path[:, 1],  
            z=loaded_path[:, 2],  
            mode='markers+lines', 
            marker=dict(size=5, color='red'),  
            line=dict(color='blue', width=3),  
            name="Optimized Path"  
        )
    )

    fig.update_layout(
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z"
        ),
        title="3D Energy Isosurfaces with Smooth Interpolation"
    )

    fig.write_html(out_html)

    grd_file = out_html.replace('.html', '.grd')
    export_vesta_grd(
        grid_x,
        grid_y,
        grid_z,
        grid_energy,
        grd_file,
        downsample=(56, 56, 56),
        clip_percentile=98.5,
        n_levels=4,
    )
    print(f"  - VESTA .grd file         : -> {grd_file}", flush=True)


def _fill_nans_nearest(field, fill_value=None):
    arr = np.asarray(field, dtype=float)
    mask = np.isfinite(arr)
    if mask.all():
        return arr.copy()
    if not np.any(mask):
        if fill_value is None:
            raise ValueError("No finite values in energy grid")
        return np.full(arr.shape, float(fill_value), dtype=float)

    import scipy.ndimage as ndi
    _dist, inds = ndi.distance_transform_edt(~mask, return_indices=True)
    filled = arr.copy()
    nearest = arr[inds[0], inds[1], inds[2]]
    filled[~mask] = nearest[~mask]
    return filled


def _paper_iso_levels(shifted_field, n_levels=4):
    finite = np.asarray(shifted_field, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("No finite values in shifted field")

    min_val = float(np.min(finite))
    max_val = float(np.max(finite))
    if np.isclose(min_val, max_val):
        return [min_val]

    percentiles = np.linspace(8.0, 45.0, max(2, n_levels))
    levels = [float(np.percentile(finite, p)) for p in percentiles]
    levels = sorted(set(levels))
    if levels[-1] >= max_val:
        levels[-1] = max_val - 1e-6
    return levels


def _write_vesta_notes(output_file, levels, shifted_min, shifted_max, grid_shape):
    notes_file = output_file.replace(".grd", "_vesta_notes.txt")
    with open(notes_file, "w", newline="") as f:
        f.write("VESTA paper-figure notes\r\n")
        f.write("========================\r\n")
        f.write(f"GRD file: {os.path.basename(output_file)}\r\n")
        f.write(f"Grid: {grid_shape[0]} x {grid_shape[1]} x {grid_shape[2]}\r\n")
        f.write(f"Displayed data range: {shifted_min:.6f} to {shifted_max:.6f} eV\r\n")
        f.write("\r\n")
        f.write("Recommended isosurface levels (enter one-by-one in VESTA):\r\n")
        for level in levels:
            f.write(f"{level:.6f}\r\n")
        f.write("\r\n")
        f.write("Recommended VESTA settings:\r\n")
        f.write("1. Properties -> Isosurfaces -> New: add 4 surfaces using the levels above.\r\n")
        f.write("2. Colors: lowest level red, then orange, yellow, cyan.\r\n")
        f.write("3. Opacity: 20, 28, 36, 45 percent.\r\n")
        f.write("4. Style: Mesh off, solid fill on.\r\n")
        f.write("5. Objects -> Boundary: keep box lines thin or hide them for the final screenshot.\r\n")
        f.write("6. Edit -> Edit Data -> Volumetric Data: disable any extra slice/section if visible.\r\n")
        f.write("7. Use perspective view and rotate slightly away from the long axis.\r\n")
    return notes_file


def export_vesta_grd(
    grid_x,
    grid_y,
    grid_z,
    grid_energy,
    output_file,
    downsample=None,
    clip_percentile=98.5,
    n_levels=4,
):
    """Export a local PES box as a BVSE-style VESTA .grd file."""
    field = np.asarray(grid_energy, dtype=float)
    valid_mask = np.isfinite(field)
    if not np.any(valid_mask):
        raise ValueError("No finite values in energy grid")

    min_val = float(np.nanmin(field))
    max_val = float(np.nanmax(field))
    energy_range = max_val - min_val

    filled = _fill_nans_nearest(field, fill_value=max_val)
    shifted = filled - max_val

    nx, ny, nz = shifted.shape
    if downsample is not None:
        tx, ty, tz = downsample
        if (tx, ty, tz) != (nx, ny, nz):
            import scipy.ndimage as ndi
            zoom_factors = (float(tx) / nx, float(ty) / ny, float(tz) / nz)
            shifted = ndi.zoom(shifted, zoom_factors, order=1)
            nx, ny, nz = shifted.shape

    if clip_percentile is not None:
        lower_bound = float(np.percentile(shifted, 100.0 - float(clip_percentile)))
        shifted = np.maximum(shifted, lower_bound)

    xmin, xmax = float(np.min(grid_x)), float(np.max(grid_x))
    ymin, ymax = float(np.min(grid_y)), float(np.max(grid_y))
    zmin, zmax = float(np.min(grid_z)), float(np.max(grid_z))
    a_len = xmax - xmin
    b_len = ymax - ymin
    c_len = zmax - zmin

    total_data = nx * ny * nz
    print(f"      [GRD] Input data: min={min_val:.4f}, max={max_val:.4f}, barrier={energy_range:.4f} eV")
    print(f"      [GRD] Output range: [{shifted.min():.4f}, {shifted.max():.4f}] eV")
    print(f"      [GRD] Grid: {nx}x{ny}x{nz} = {total_data} points")
    print(f"      [GRD] Local box: [{xmin:.4f},{xmax:.4f}] x [{ymin:.4f},{ymax:.4f}] x [{zmin:.4f},{zmax:.4f}]")

    output_data = shifted.flatten(order='C')
    with open(output_file, 'w', newline='') as f:
        f.write(
            "#BVSE origin=0.000000 0.000000 0.000000 "
            f"avec={a_len:12.6f} {0.0:12.6f} {0.0:12.6f} "
            f"bvec={0.0:12.6f} {b_len:12.6f} {0.0:12.6f} "
            f"cvec={0.0:12.6f} {0.0:12.6f} {c_len:12.6f}\r\n"
        )
        f.write(
            f"{a_len:20.13E}{b_len:20.13E}{c_len:20.13E}"
            f"{90.0:8.2f}{90.0:8.2f}{90.0:8.2f}\r\n"
        )
        f.write(f"{nx:d} {ny:d} {nz:d}\r\n")
        for val in output_data:
            f.write(f"{float(val):20.13E}\r\n")

    levels = _paper_iso_levels(shifted, n_levels=n_levels)
    notes_file = _write_vesta_notes(
        output_file,
        levels,
        float(np.min(shifted)),
        float(np.max(shifted)),
        (nx, ny, nz),
    )
    print(f"      [GRD] Written {total_data} data points to {output_file}")
    print(f"      [GRD] Suggested VESTA levels: {', '.join(f'{v:.4f}' for v in levels)}")
    print(f"      [GRD] VESTA notes            : -> {notes_file}")


def export_vesta_grd_filled(grid_x, grid_y, grid_z, grid_energy, output_file, downsample=(50,50,50)):
    """Backward-compatible wrapper for the unified VESTA exporter."""
    export_vesta_grd(
        grid_x,
        grid_y,
        grid_z,
        grid_energy,
        output_file,
        downsample=downsample,
    )


def plot_energy_profile_fixed_labels(
    image_indices1, energies1,
    image_indices2=None, energies2=None,
    output_filename="Migration_Energy_op.jpg",
    save_plot=True, show_plot=False,
    title=None,
):
    """
    Plot fixed-lattice and (optional) relaxed-lattice migration energy
    profiles with Savitzky-Golay smoothing + cubic-spline interpolation.

    Font family is set to 'sans-serif' only (no specific font name), so that
    the plot renders on headless servers that may not ship Arial/DejaVu.
    Output is written as JPG.
    """
    label1_text = "Fixed"
    color1_val = "#4a90d9"
    marker1_style = "o"
    label2_text = "Optimized"
    color2_val = "#e17c72"
    marker2_style = "s"

    x_label_text = "Path distance"
    y_label_text = "Energy (eV)"
    num_smooth_points_val = 300
    spline_k_val = 3
    figsize_val = (4, 3)

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': 14,
        'axes.labelsize': 16,
        'axes.titlesize': 16,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 14,
        'lines.linewidth': 2.0,
        'lines.markersize': 5,
    })

    fig, ax = plt.subplots(figsize=figsize_val)

    def _plot_one(x, y, color, marker, label):
        x_np = np.asarray(x, dtype=float)
        y_np = np.asarray(y, dtype=float)
        n = len(x_np)

        # Savitzky-Golay filter: window must be odd, >= polyorder+2, <= n.
        y_filt = y_np
        if n >= 5:
            win = min(7, n if n % 2 == 1 else n - 1)
            poly = min(3, win - 2)
            if win >= 3 and poly >= 1:
                try:
                    y_filt = savgol_filter(y_np, win, poly)
                except Exception:
                    y_filt = y_np

        if n > spline_k_val:
            x_smooth = np.linspace(x_np.min(), x_np.max(), num_smooth_points_val)
            try:
                y_smooth = make_interp_spline(x_np, y_filt, k=spline_k_val)(x_smooth)
                ax.plot(x_smooth, y_smooth, color=color, label=label)
            except Exception:
                ax.plot(x_np, y_filt, color=color, label=label)
        else:
            ax.plot(x_np, y_np, color=color, label=label)

        ax.scatter(x_np, y_np, marker=marker,
                   facecolors='none', edgecolors=color, linewidths=1.0)

    _plot_one(image_indices1, energies1, color1_val, marker1_style, label1_text)
    if image_indices2 is not None and energies2 is not None:
        _plot_one(image_indices2, energies2, color2_val, marker2_style, label2_text)

    ax.set_xlabel(x_label_text)
    ax.set_ylabel(y_label_text)
    if title:
        ax.set_title(title)

    ax.set_xticks([])
    ax.set_xlim(0, 1)
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6, color='grey')

    if save_plot and output_filename:
        plt.tight_layout()
        plt.savefig(output_filename, format='jpg', dpi=300, bbox_inches='tight')
        print(f"fig save as: {output_filename}")

    if show_plot:
        plt.tight_layout()
        plt.show()

    plt.close(fig)


def export_path_to_cif(
    structure_file: str,
    hop_list: list,
    migrating_specie: str,
    out_cif: str = "percolation_path.cif",
    add_midpoints: bool = True,
    midpoint_specie: str = "H",
    n_inserts: int = 6,
):
    vis = Structure.from_file(structure_file).copy()
    mids = []
    path_points = []
    prev_fc = None

    for h in hop_list:
        hop = h["hop"]
        is_fc_raw = hop.isite.frac_coords
        es_fc_raw = hop.esite.frac_coords

        if prev_fc is None:
            is_fc = is_fc_raw % 1.0
            path_points.append(is_fc)
        else:
            is_fc = prev_fc

        delta = es_fc_raw - is_fc_raw
        delta = delta - np.round(delta)
        es_fc = is_fc + delta
        path_points.append(es_fc)
        prev_fc = es_fc

        if add_midpoints:
            cart_delta = np.dot(delta, vis.lattice.matrix)
            chord_len = np.linalg.norm(cart_delta)
            if chord_len > 1e-8:
                ref = np.array([1.0, 0.0, 0.0])
                if abs(np.dot(cart_delta, ref) / chord_len) > 0.9:
                    ref = np.array([0.0, 1.0, 0.0])
                n_hat = np.cross(cart_delta, ref)
                n_hat = n_hat / np.linalg.norm(n_hat)
                arc_amp = 0.05 * chord_len
                for kk in range(1, n_inserts + 1):
                    t = kk / (n_inserts + 1)
                    base_fc = is_fc + t * delta
                    base_cart = vis.lattice.get_cartesian_coords(base_fc)
                    offset_cart = arc_amp * np.sin(np.pi * t) * n_hat
                    p_cart = base_cart + offset_cart
                    p_fc = vis.lattice.get_fractional_coords(p_cart) % 1.0
                    mids.append(p_fc)

    for fc in path_points:
        vis.append(migrating_specie, fc % 1.0)
    for fc in mids:
        vis.append(midpoint_specie, fc)

    vis.to(out_cif)
    print(f"Saved CIF: {out_cif}")


def export_local_path_to_cif(
    structure_file: str,
    path_csv: str,
    out_cif: str = "path_for_vesta.cif",
    node_specie: str = "He",
    midpoint_specie: str = "H",
    n_inserts: int = 2,
):
    """Append a local migration path to a structure for VESTA overlay.

    The optimized path is stored in Cartesian coordinates. This helper adds
    the path nodes plus a few interpolated midpoints so VESTA can render them
    as a smooth connected polyline using bond visualization.
    """
    vis = Structure.from_file(structure_file).copy()
    path_cart = np.loadtxt(path_csv, delimiter=",", skiprows=1)
    if path_cart.ndim != 2 or path_cart.shape[1] != 3:
        raise ValueError(f"Invalid path CSV format: {path_csv}")

    lattice = vis.lattice
    inserted_cart = []
    for idx, cart in enumerate(path_cart):
        inserted_cart.append(np.asarray(cart, dtype=float))
        if idx == len(path_cart) - 1 or n_inserts <= 0:
            continue
        nxt = np.asarray(path_cart[idx + 1], dtype=float)
        for kk in range(1, n_inserts + 1):
            t = kk / (n_inserts + 1)
            inserted_cart.append((1.0 - t) * cart + t * nxt)

    for idx, cart in enumerate(inserted_cart):
        specie = node_specie if idx % (n_inserts + 1) == 0 else midpoint_specie
        frac = lattice.get_fractional_coords(cart) % 1.0
        vis.append(specie, frac)

    vis.to(out_cif)
    print(f"Saved local path CIF: {out_cif}")
