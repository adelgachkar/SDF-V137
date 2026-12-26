"""
Lattice Benchmark Module for SDF-V137
"""

import time
from typing import Dict, Any, Tuple, Union
import numpy as np

from src.gauge_dynamics import GaugeLattice2D
from src.vortex_tracker import track_vortices


def _msps(total_samples: int, elapsed_time: float) -> float:
    """Mega samples per second, or 0.0 for a non-positive interval."""
    return (total_samples / elapsed_time) / 1e6 if elapsed_time > 0 else 0.0


def run_lattice_benchmark(
    grid_size: Union[int, Tuple[int, int]] = (32, 32),
    steps: int = 100,
    warmup: int = 10
) -> Dict[str, Any]:
    """
    Executes throughput benchmarks on GaugeLattice2D and returns performance metrics.
    """
    if isinstance(grid_size, int):
        grid_dim = (grid_size, grid_size)
    else:
        grid_dim = grid_size

    lattice = GaugeLattice2D(grid_size=grid_dim)
    sample_count = grid_dim[0] * grid_dim[1] * steps

    # Constant current field for the divergence throughput benchmark
    current = np.zeros((2, grid_dim[0], grid_dim[1]), dtype=np.float64)
    current[0] = 0.2
    current[1] = 0.1

    # Smooth complex field for the vortex tracker throughput benchmark
    psi = np.ones(grid_dim, dtype=np.complex128)

    # Warmup phase
    for _ in range(warmup):
        lattice.update_plaquettes()
        lattice.compute_current_divergence(current)
        track_vortices(psi)

    # Timed benchmark phase
    start_time = time.perf_counter()
    for _ in range(steps):
        lattice.update_plaquettes()
    elapsed_time = time.perf_counter() - start_time

    start_current = time.perf_counter()
    for _ in range(steps):
        lattice.compute_current_divergence(current)
    elapsed_current = time.perf_counter() - start_current

    start_vortex = time.perf_counter()
    for _ in range(steps):
        track_vortices(psi)
    elapsed_vortex = time.perf_counter() - start_vortex

    total_plaquettes = grid_dim[0] * grid_dim[1] * steps
    plaquette_msps = _msps(total_plaquettes, elapsed_time)
    current_div_msps = _msps(sample_count, elapsed_current)
    vortex_tracker_msps = _msps(sample_count, elapsed_vortex)

    results = {
        "grid_size": grid_dim,
        "steps": steps,
        "elapsed_time_s": elapsed_time,
        "total_plaquettes": total_plaquettes,
        "plaquette_msps": plaquette_msps,  # Mega Samples / Plaquettes Per Second
        "current_div_elapsed_s": elapsed_current,
        "current_div_msps": current_div_msps,
        "vortex_tracker_elapsed_s": elapsed_vortex,
        "vortex_tracker_msps": vortex_tracker_msps,
        "status": "success"
    }

    return results
