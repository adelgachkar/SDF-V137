"""
Vortex and topological defect tracking on 2D scalar/complex lattices.
Vectorized implementation using gauge-invariant link phases.
"""

from typing import Dict, List
import numpy as np


def track_vortices(psi: np.ndarray, threshold: float = 0.5) -> List[Dict]:
    """
    Scans the complex field psi for phase singularities on elementary plaquettes.

    Winding number:
        q = (1 / 2pi) * \sum_{loop} \Delta \theta mod 2pi

    Loop convention (counter-clockwise on ij-grid):
        (x, y) -> (x+1, y) -> (x+1, y+1) -> (x, y+1) -> (x, y)
    """
    # 4 corners of each plaquette using periodic boundaries
    psi_00 = psi
    psi_10 = np.roll(psi, -1, axis=0)
    psi_11 = np.roll(np.roll(psi, -1, axis=0), -1, axis=1)
    psi_01 = np.roll(psi, -1, axis=1)

    # Gauge link phase differences along counter-clockwise loop:
    # np.angle(psi_b * conj(psi_a)) guarantees robust principal value
    d1 = np.angle(psi_10 * np.conj(psi_00))
    d2 = np.angle(psi_11 * np.conj(psi_10))
    d3 = np.angle(psi_01 * np.conj(psi_11))
    d4 = np.angle(psi_00 * np.conj(psi_01))

    loop_sum = d1 + d2 + d3 + d4
    winding = np.round(loop_sum / (2.0 * np.pi)).astype(int)

    vortices: List[Dict] = []
    singularity_coords = np.argwhere(np.abs(winding) > threshold)

    for x, y in singularity_coords:
        q = int(winding[x, y])
        vortices.append({
            "x": int(x),
            "y": int(y),
            "charge": q,
            "type": "vortex" if q > 0 else "antivortex",
            "core_amplitude": float(np.abs(psi[x, y]))
        })

    return vortices


def total_topological_charge(psi: np.ndarray) -> int:
    """Computes total net topological charge over periodic lattice."""
    vortices = track_vortices(psi)
    return sum(v["charge"] for v in vortices)
