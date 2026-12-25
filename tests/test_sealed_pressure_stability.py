"""Analytic pressure-prestress controls; no identification of real SDF modes."""
import unittest
import numpy as np
from pressure_volume_coupling import fan_interface_control,pressure_volume_coupling
from finite_volume_exchange import coupling_at,finite_volume_coupling,geometric_network_step
from five_cavity_wave_network import FiveCavityWaveNetwork
from sealed_pressure_stability import (volume_hessians,sealed_reference,
    sealed_response,sealed_linear_modes)


def mixed_model():
    c=fan_interface_control()
    return pressure_volume_coupling(c.mesh,np.stack((c.mesh.vertices,c.coupling.modes[0])))


def dilation_model():
    c=fan_interface_control()
    return pressure_volume_coupling(c.mesh,c.mesh.vertices[None,:,:])


def balanced_dilation(multiplier):
    model=dilation_model();V=model.mesh.volumes;p=multiplier*V
    # Explicit CONSTANT generalized external control, not a force inferred
    # for the actual crystal and not a hidden automatic equilibrium solver.
    f=-model.G.T@p
    return sealed_reference(model,[0.],p,np.ones(5),dead_force=f)


class SealedStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.model=mixed_model()

    def test_01_analytic_volume_hessians_match_cubic_formula(self):
        q=[.12,.03];s=1+q[0];g=np.zeros(5);g[0]=np.sqrt(3)/12;g[1]=-g[0]
        H=volume_hessians(self.model,q)
        np.testing.assert_allclose(H[:,0,0],6*s*self.model.mesh.volumes+2*q[1]*g,atol=3e-16)
        np.testing.assert_allclose(H[:,0,1],2*s*g,atol=2e-16)
        np.testing.assert_allclose(H[:,1,1],0.,atol=1e-17)
        np.testing.assert_array_equal(H,H.transpose(0,2,1))

    def test_02_volume_hessians_match_independent_derivative_of_G(self):
        q=np.array([.07,-.02]);h=1e-5;H=volume_hessians(self.model,q)
        for b in range(2):
            d=np.eye(2)[b]*h
            derivative=(coupling_at(self.model,q+d).G-coupling_at(self.model,q-d).G)/(2*h)
            np.testing.assert_allclose(H[:,:,b],derivative,atol=2e-11)

    def test_03_second_volume_difference_matches_analytic_hessian(self):
        q=np.array([.02,.01]);d=np.array([.3,-.2]);h=.001
        v=lambda x:coupling_at(self.model,x).mesh.volumes
        second=(v(q+h*d)-2*v(q)+v(q-h*d))/(h*h)
        expected=np.einsum('a,cab,b->c',d,volume_hessians(self.model,q),d)
        np.testing.assert_allclose(second,expected,atol=2e-10)

    def test_04_internal_linear_volume_tents_have_zero_hessian(self):
        m=fan_interface_control().coupling
        np.testing.assert_allclose(volume_hessians(m,[.02,-.01]),0.,atol=1e-17)

    def test_05_hessians_ignore_common_static_translation_of_mesh(self):
        shifted=fan_interface_control().mesh
        from pressure_volume_coupling import closed_pressure_mesh
        shifted=closed_pressure_mesh(shifted.vertices+[11.,-7.,3.],shifted.cells)
        m=pressure_volume_coupling(shifted,self.model.modes)
        np.testing.assert_allclose(volume_hessians(m,[.03,.02]),volume_hessians(self.model,[.03,.02]),atol=2e-15)

    def test_06_reference_reconstructs_pressure_and_sealed_content(self):
        p=np.array([.1,.2,-.1,0.,.3]);C=np.array([1.,2.,.5,.8,1.2]);q=[.02,-.01]
        ref=sealed_reference(self.model,q,p,C);r=sealed_response(ref,q)
        np.testing.assert_allclose(r.pressures,p,atol=5e-17)
        np.testing.assert_allclose(C*r.pressures+r.volumes,ref.content,atol=3e-17)

    def test_07_potential_gradient_matches_negative_total_force(self):
        ref=sealed_reference(self.model,[0.,0.],np.arange(5)*.02,np.ones(5),dead_force=[.01,-.02])
        q=np.array([.06,-.03]);r=sealed_response(ref,q);h=1e-5
        for a in range(2):
            d=h*np.eye(2)[a]
            derivative=(sealed_response(ref,q+d).total_potential-sealed_response(ref,q-d).total_potential)/(2*h)
            self.assertAlmostEqual(derivative,r.gradient[a],delta=2e-10)
        np.testing.assert_array_equal(r.gradient,-r.force)

    def test_08_total_tangent_matches_derivative_of_potential_gradient(self):
        ref=sealed_reference(self.model,[0.,0.],np.arange(5)*.04,np.ones(5))
        q=np.array([.06,-.03]);r=sealed_response(ref,q);h=1e-5
        for a in range(2):
            d=h*np.eye(2)[a]
            derivative=(sealed_response(ref,q+d).gradient-sealed_response(ref,q-d).gradient)/(2*h)
            np.testing.assert_allclose(derivative,r.total_tangent[:,a],atol=4e-10)

    def test_09_frozen_positive_tangent_misses_geometric_prestress(self):
        ref=balanced_dilation(2.);r=sealed_response(ref,[0.])
        self.assertAlmostEqual(r.material_tangent[0,0],.625,places=14)
        self.assertAlmostEqual(r.geometric_tangent[0,0],-5/6,places=14)
        self.assertAlmostEqual(r.total_tangent[0,0],-5/24,places=14)

    def test_10_same_geometry_compliance_and_mass_allow_opposite_local_verdicts(self):
        a=sealed_linear_modes(balanced_dilation(1.),[0.],[[1.]])
        b=sealed_linear_modes(balanced_dilation(2.),[0.],[[1.]])
        np.testing.assert_array_equal(a.response.G,b.response.G)
        self.assertEqual(a.classification,'strict_local_minimum')
        self.assertEqual(b.classification,'linearly_unstable')
        self.assertAlmostEqual(a.eigenvalues[0],5/24,places=14)
        self.assertAlmostEqual(b.eigenvalues[0],-5/24,places=14)

    def test_11_nonstationary_point_is_not_given_a_stability_verdict(self):
        m=dilation_model();ref=sealed_reference(m,[0.],2*m.mesh.volumes,np.ones(5))
        r=sealed_linear_modes(ref,[0.],[[1.]])
        self.assertEqual(r.classification,'not_equilibrium')
        self.assertGreater(r.equilibrium_residual,.1)
        self.assertLess(r.eigenvalues[0],0.)

    def test_12_zero_eigenvalue_is_inconclusive_not_neutral_stability(self):
        ref=balanced_dilation(1.5);r=sealed_linear_modes(ref,[0.],[[1.]])
        self.assertEqual(r.classification,'marginal_or_unresolved')
        self.assertLess(abs(r.eigenvalues[0]),r.eigenvalue_tolerance)
        U=r.response.total_potential
        self.assertLess(sealed_response(ref,[-.001]).total_potential,U)
        self.assertGreater(sealed_response(ref,[.001]).total_potential,U)

    def test_13_positive_compression_energy_does_not_imply_positive_tangent(self):
        r=sealed_response(balanced_dilation(2.),[0.])
        self.assertGreater(r.compression_energy,0.)
        self.assertLess(r.total_tangent[0,0],0.)

    def test_14_zero_pressure_tent_reference_recovers_positive_stage29_tangent(self):
        model=fan_interface_control().coupling
        ref=sealed_reference(model,[0.,0.],np.zeros(5),np.ones(5))
        r=sealed_linear_modes(ref,[0.,0.],np.eye(2))
        self.assertEqual(r.classification,'strict_local_minimum')
        np.testing.assert_allclose(r.response.total_tangent,model.G.T@model.G,atol=1e-17)

    def test_15_generalized_eigenvalues_scale_with_supplied_mass(self):
        ref=balanced_dilation(1.)
        a=sealed_linear_modes(ref,[0.],[[1.]])
        b=sealed_linear_modes(ref,[0.],[[4.]])
        self.assertAlmostEqual(a.eigenvalues[0]/4,b.eigenvalues[0],places=15)

    def test_16_generalized_modes_are_mass_orthonormal(self):
        m=fan_interface_control().coupling;M=np.array([[2.,.3],[.3,1.]])
        ref=sealed_reference(m,[0.,0.],np.zeros(5),np.ones(5))
        r=sealed_linear_modes(ref,[0.,0.],M)
        np.testing.assert_allclose(r.physical_modes.T@M@r.physical_modes,np.eye(2),atol=4e-16)

    def test_17_affine_basis_change_preserves_generalized_spectrum(self):
        m=fan_interface_control().coupling;M=np.array([[2.,.3],[.3,1.]])
        ref=sealed_reference(m,[0.,0.],np.zeros(5),np.ones(5))
        a=sealed_linear_modes(ref,[0.,0.],M)
        b=sealed_linear_modes(ref,[0.,0.],M,basis=[[2.,.3],[-.1,.5]])
        np.testing.assert_allclose(a.eigenvalues,b.eigenvalues,atol=2e-17)

    def test_18_affine_restriction_tests_only_its_allowed_force_components(self):
        m=fan_interface_control().coupling
        ref=sealed_reference(m,[0.,0.],np.zeros(5),np.ones(5),dead_force=[1.,0.])
        all_modes=sealed_linear_modes(ref,[0.,0.],np.eye(2))
        restricted=sealed_linear_modes(ref,[0.,0.],np.eye(2),basis=[[0.],[1.]])
        self.assertEqual(all_modes.classification,'not_equilibrium')
        self.assertEqual(restricted.classification,'strict_local_minimum')
        np.testing.assert_allclose(restricted.physical_modes[0],0.)

    def test_19_finite_discrete_pressure_work_matches_exact_potential_difference(self):
        ref=sealed_reference(self.model,[0.,0.],[.1,.02,.03,.04,.05],np.ones(5),dead_force=[.02,-.01])
        a=np.array([.01,.02]);b=np.array([.12,-.02])
        x=sealed_response(ref,a);y=sealed_response(ref,b)
        Gbar=finite_volume_coupling(self.model,a,b).G
        force=Gbar.T@((x.pressures+y.pressures)/2)+ref.dead_force
        self.assertAlmostEqual(y.total_potential-x.total_potential,-force@(b-a),delta=5e-17)

    def test_20_sealed_reduction_matches_repeated_stage30_dynamics(self):
        q=np.array([.02,-.01]);p=np.array([.01,0.,0.,0.,0.]);v=np.array([.005,-.003]);M=np.array([[1.,.1],[.1,.9]])
        ref=sealed_reference(self.model,q,p,np.ones(5))
        net=FiveCavityWaveNetwork(np.ones(5),M,coupling_at(self.model,q).G,(),.05,p,v,q)
        E=net.stored_energy
        for _ in range(10):
            net=geometric_network_step(self.model,net).network;r=sealed_response(ref,net.q)
            np.testing.assert_allclose(r.pressures,net.p,atol=3e-16)
            self.assertAlmostEqual(r.total_potential+.5*net.v@M@net.v,E,delta=5e-18)

    def test_21_invalid_compliances_and_pressure_shapes_are_not_repaired(self):
        for C in ([1.],[-1.]*5,[0.]*5,[np.inf]*5,[1j]*5):
            with self.assertRaises(ValueError):sealed_reference(self.model,[0.,0.],np.zeros(5),C)
        with self.assertRaises(ValueError):sealed_reference(self.model,[0.,0.],[1.],np.ones(5))

    def test_22_invalid_mass_and_dependent_basis_are_rejected(self):
        ref=sealed_reference(self.model,[0.,0.],np.zeros(5),np.ones(5))
        for M in ([[1.,1.],[0.,1.]],[[1.,0.],[0.,0.]],[[1.,0.],[0.,-1.]]):
            with self.assertRaises(ValueError):sealed_linear_modes(ref,[0.,0.],M)
        with self.assertRaises(ValueError):sealed_linear_modes(ref,[0.,0.],np.eye(2),basis=[[1.,1.],[0.,0.]])
        with self.assertRaises(ValueError):sealed_linear_modes(ref,[0.,0.],np.eye(2),basis=np.empty((2,0)))

    def test_23_invalid_tolerance_or_nonpositive_volume_stops_without_mutation(self):
        ref=sealed_reference(self.model,[0.,0.],np.zeros(5),np.ones(5));before=ref.content.copy()
        for t in (-1.,np.inf,True,1j):
            with self.assertRaises(ValueError):sealed_linear_modes(ref,[0.,0.],np.eye(2),equilibrium_tolerance=t)
        with self.assertRaises(ValueError):sealed_response(ref,[-2.,0.])
        np.testing.assert_array_equal(ref.content,before)

    def test_24_state_and_diagnostic_arrays_are_readonly(self):
        ref=balanced_dilation(1.);r=sealed_linear_modes(ref,[0.],[[1.]])
        for a in (ref.content,ref.compliances,r.eigenvalues,r.physical_modes,r.response.volume_hessians,r.response.total_tangent):
            with self.assertRaises(ValueError):a.flat[0]=4.


if __name__=='__main__':unittest.main(verbosity=2)
