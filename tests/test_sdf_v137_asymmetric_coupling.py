"""
Unit tests for SDF-V137 asymmetric coupling and trapped mass metrics.
"""

import math
import pytest
from src.sdf_v137_asymmetric_coupling import (
    ValveParameters,
    asymmetric_coupling,
    DELTA_0,
    NYQUIST_CAPACITY
)

class TestAsymmetricCoupling:

    def test_zero_pressure_bias_symmetry(self):
        params = ValveParameters()
        res = asymmetric_coupling(face=1.0, velocity=1.0, params=params)
        assert math.isclose(res.g_forward, res.g_reverse, rel_tol=1e-5)
        assert abs(res.delta_p) < 1e-5

    def test_rectification_directionality(self):
        params = ValveParameters()
        res_pos = asymmetric_coupling(face=2.0, velocity=1.0, params=params)
        assert res_pos.g_forward > 0.0
        assert res_pos.g_reverse > 0.0
        # sin(theta_d) = 0.943 > cos(theta_d) = 1/3, so the reverse face swings
        # further than the forward face and the flux ratio lands below 1.
        assert res_pos.rectification_ratio < 1.0
        assert not math.isclose(res_pos.rectification_ratio, 1.0, rel_tol=1e-3)

    def test_flux_follows_pressure_sign(self):
        for p in (0.25, 1.0, 4.0):
            pos = asymmetric_coupling(face=1.0, velocity=0.0, pressure=+p)
            neg = asymmetric_coupling(face=1.0, velocity=0.0, pressure=-p)
            assert pos.delta_p > 0.0 > neg.delta_p, (p, pos.delta_p, neg.delta_p)

    def test_rectification_magnitudes_differ(self):
        pos = asymmetric_coupling(face=1.0, velocity=0.0, pressure=1.0)
        neg = asymmetric_coupling(face=1.0, velocity=0.0, pressure=-1.0)
        assert not math.isclose(abs(pos.delta_p), abs(neg.delta_p), rel_tol=1e-3)
        assert math.isclose(
            abs(pos.delta_p) / abs(neg.delta_p), pos.rectification_ratio, rel_tol=1e-9
        )

    def test_kappa_above_nyquist_bound_raises(self):
        with pytest.raises(ValueError):
            ValveParameters(kappa=0.2)
        with pytest.raises(ValueError):
            ValveParameters(kappa=0.0)
        assert ValveParameters(kappa=1.0 / (6.0 * math.pi)).kappa > 0.0

    def test_nyquist_capacity_bounding(self):
        assert NYQUIST_CAPACITY > 146.0
        params = ValveParameters()
        assert params.saturation_limit == NYQUIST_CAPACITY

    def test_3d_face_simulation_signature(self):
        face = ((0., -1., -1.), (0., 1., -1.), (0., 0., 1.))
        velocity = (-1.2, 0.08, 0.0)
        shear = (0.0, 0.0, 0.08)
        res = asymmetric_coupling(
            face=face,
            velocity=velocity,
            pressure=1.0,
            shear=shear,
            alpha=math.acos(1.0 / 3.0)
        )
        assert hasattr(res, "delta_p")
        assert hasattr(res, "chiral_vorticity")
        assert len(res.chiral_vorticity) == 3
