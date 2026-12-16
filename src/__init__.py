"""SDF-V137 package root.

Expose the canonical :class:`GaugeLattice2D` implementation so that
``from src import GaugeLattice2D`` and
``from src.gauge_dynamics import GaugeLattice2D`` resolve to the same,
tested class.
"""

from .gauge_dynamics import GaugeLattice2D

__all__ = ["GaugeLattice2D"]
