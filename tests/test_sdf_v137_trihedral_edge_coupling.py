import math
import pytest

def test_trihedral_active_edge_partitioning():
    # 1. Exact geometric angles
    theta_d = math.acos(1.0 / 3.0)
    delta_0 = 2.0 * math.pi - 5.0 * theta_d
    legacy_delta = 0.044175
    
    # Check theoretical angular deficit
    assert math.isclose(delta_0, 0.128388220476, rel_tol=1e-8)
    
    # 2. 3-Active + 1-Passive edge partition check
    covering_index = delta_0 / legacy_delta
    assert 2.85 < covering_index < 3.05, f"Unexpected covering ratio: {covering_index}"
    
    # Check passive edge reactive fringe boundary (< 5%)
    reactive_fringe = (3.0 - covering_index) / 3.0
    assert 0.02 < reactive_fringe < 0.05, f"Reactive fringe outside bounds: {reactive_fringe}"
    
    # 3. Nyquist closure to 147 base modes
    phi_closure = 6.0 * math.pi
    nyquist_steps = phi_closure / delta_0
    assert math.ceil(nyquist_steps) == 147
