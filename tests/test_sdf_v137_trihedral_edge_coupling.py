import math


CODATA_ALPHA_INV = 137.035999084


def geometry():
    """Doc section 3: exact geometry plus the single 3+1 split."""
    theta_d = math.acos(1.0 / 3.0)
    delta_0 = 2.0 * math.pi - 5.0 * theta_d
    lam = delta_0 / (2.0 * math.pi)
    delta_fringe = lam * delta_0
    delta_active = (1.0 - lam) / 3.0 * delta_0
    return theta_d, delta_0, lam, delta_active, delta_fringe


def test_trihedral_geometry_is_exact():
    theta_d, delta_0, _, _, _ = geometry()
    assert math.isclose(theta_d, 1.230959417341, rel_tol=1e-11)
    assert math.isclose(delta_0, 0.128388220476, rel_tol=1e-8)
    # five tetrahedra around one shared hinge leave the Frank angle
    assert math.isclose(2.0 * math.pi - 5.0 * theta_d, delta_0)


def test_single_3_plus_1_partition_sums_back_to_delta_0():
    _, delta_0, lam, delta_active, delta_fringe = geometry()
    assert math.isclose(3.0 * delta_active + delta_fringe, delta_0, rel_tol=1e-12)
    assert math.isclose(lam, delta_0 / (2.0 * math.pi))
    assert math.isclose(delta_fringe, delta_0**2 / (2.0 * math.pi), rel_tol=1e-12)
    assert math.isclose(delta_active, 0.041921594792, rel_tol=1e-10)
    assert math.isclose(delta_fringe, 0.002623436100, rel_tol=1e-9)
    assert 0.0 < lam < 0.25


def test_partition_does_not_reuse_the_discarded_legacy_constant():
    _, delta_0, _, delta_active, _ = geometry()
    # the old 3.1215% "reactive fringe" was (3 - delta_0/0.044175)/3, i.e. a
    # restatement of a rejected constant; the active share must differ from it
    legacy_variant = delta_0 * (1.0 - 0.031215) / 3.0
    assert not math.isclose(delta_active, legacy_variant, rel_tol=1e-3)


def test_nyquist_step_count_and_open_alpha_gap():
    _, delta_0, _, _, _ = geometry()
    capacity = 6.0 * math.pi / delta_0
    assert math.isclose(capacity, 146.816864130495, rel_tol=1e-12)
    assert math.ceil(capacity) == 147
    assert math.isclose(capacity - math.floor(capacity), 0.816864, abs_tol=1e-6)
    # the model inverse coupling uses the continuous capacity, never the ceiling
    alpha_inv = (14.0 / 15.0) * capacity
    assert math.isclose(alpha_inv, 137.0290732, rel_tol=1e-7)
    # the gap to CODATA stays open; a test may not close it silently
    assert math.isclose(CODATA_ALPHA_INV - alpha_inv, 0.0069259, abs_tol=1e-6)
    assert not math.isclose(alpha_inv, CODATA_ALPHA_INV, rel_tol=1e-5)
