"""Tests of conditional identities, not a simulation of the SDF valve cycle."""
import math
import unittest
import numpy as np
from tetrahedral_pair_geometry import OpenFan
from cavity_virtual_work import (modal_energy, modal_torques, equivalent_pressure,
    swept_volume_coordinate, outward_port_rhs, outward_port_gradient,
    advance_normalized_tail, normalized_tail_energy, tail_energy_rhs,
    residual_transport_energy)


class VirtualWorkTests(unittest.TestCase):
    def test_01_modal_force_is_fixed_action_energy_derivative(self):
        # Smooth functions are derivative witnesses, not substrate eigenvalues.
        J=np.array([.2,.3]); q=.1; h=1e-6
        w=lambda q:np.array([2+q*q,3+math.sin(q)])
        dw=np.array([[2*q],[math.cos(q)]])
        fd=(modal_energy(J,w(q+h))-modal_energy(J,w(q-h)))/(2*h)
        self.assertAlmostEqual(float(modal_torques(J,dw)[0]),-fd,places=9)
    def test_02_multimode_chain_rule_power(self):
        J=np.array([.4,.3]); w=np.array([2.,3.]); Jdot=np.array([.1,-.2])
        dw=np.array([[.2,.4],[.7,-.3]]); qdot=np.array([.3,-.1])
        udot=Jdot@w+J@(dw@qdot)
        self.assertAlmostEqual(udot+modal_torques(J,dw)@qdot,Jdot@w)
    def test_03_spectral_derivative_changes_force_without_changing_instant_energy(self):
        J=[1.]; w=[2.]
        self.assertEqual(modal_energy(J,w),2.)
        self.assertNotEqual(float(modal_torques(J,[[1.]])[0]),
                            float(modal_torques(J,[[-1.]])[0]))
    def test_04_uniform_pressure_conversion_both_faces(self):
        f=OpenFan(1.3)
        for side in (1,2):
            for p in (-3.,0.,2.):
                self.assertAlmostEqual(equivalent_pressure(f,side,f.torque(side,p)),p)
    def test_05_swept_coordinate_derivative(self):
        f=OpenFan();h=1e-6
        for side in (1,2):
            fd=(swept_volume_coordinate(f,side,.1+h)-swept_volume_coordinate(f,side,.1-h))/(2*h)
            self.assertAlmostEqual(fd,f.swept_flux(side,1))
    def test_06_signed_boundary_work(self):
        f=OpenFan();p=-2.;qd=.3
        for side in (1,2):
            self.assertAlmostEqual(f.torque(side,p)*qd,p*f.swept_flux(side,qd))
    def test_07_axial_fixed_area_mode_pressure(self):
        # E=J*k/L, V=A*L. Only this axial deformation is varied.
        J,k,A,L=.3,2.,1.7,1.1;h=1e-6
        E=lambda L:J*k/L
        p=-(E(L+h)-E(L-h))/(2*h*A)
        self.assertAlmostEqual(p,E(L)/(A*L),places=9)
    def test_08_isotropic_mode_pressure_has_one_third(self):
        J,k,V=.3,2.,1.7;h=1e-6
        E=lambda V:J*k/V**(1/3)
        p=-(E(V+h)-E(V-h))/(2*h)
        self.assertAlmostEqual(p,E(V)/(3*V),places=9)
    def test_09_pressure_factor_is_not_a_universal_correction(self):
        # Same nominal E/V, but different virtual deformations and stresses.
        E,V=2.,3.
        self.assertNotEqual(E/V,E/(3*V))
    def test_10_storage_mechanics_energy_cancels(self):
        f=OpenFan()
        for side in (1,2):
            for p,Q in ((2.,.7),(-1.,.3),(.2,-.5)):
                kw=dict(fan=f,side=side,pressure=p,flow=Q,flap_momentum=.4,
                        inertia=1.2,transport_energy_q=.7,hinge_energy_q=-.2)
                self.assertAlmostEqual(outward_port_gradient(**kw)@outward_port_rhs(**kw),0)
    def test_11_geometry_torque_recovered_when_other_gradients_vanish(self):
        f=OpenFan()
        for side in (1,2):
            rhs=outward_port_rhs(f,side,2.,.3,.1,1.)
            self.assertAlmostEqual(rhs[3],f.torque(side,2.))
    def test_12_geometry_dependent_inertance_has_reaction(self):
        # T=Pi^2/(2L(q)); force contribution is -T_q.
        Pi,q=.8,.2;h=1e-6
        L=lambda q:2+q*q
        T=lambda q:Pi*Pi/(2*L(q))
        minus_Tq=-(T(q+h)-T(q-h))/(2*h)
        Q=Pi/L(q)
        self.assertAlmostEqual(minus_Tq,.5*Q*Q*(2*q),places=9)
    def test_13_tail_propagator_preserves_energy(self):
        for P,F in ((1.,0.),(.2,.7),(-.1,.3)):
            for s in (.1,.6,1.8):
                p,f=advance_normalized_tail(P,F,s)
                self.assertAlmostEqual(normalized_tail_energy(P,F),normalized_tail_energy(p,f))
    def test_14_pressure_zero_does_not_stop_flow(self):
        P,F=advance_normalized_tail(1.,0.,math.pi/2)
        self.assertAlmostEqual(P,0.);self.assertAlmostEqual(F,1.)
    def test_15_pressure_deficit_coexists_with_continuing_outflow(self):
        P,F=advance_normalized_tail(1.,0.,2*math.pi/3)
        self.assertLess(P,0.);self.assertGreater(F,0.)
    def test_16_zero_pressure_moment_has_negative_pressure_derivative(self):
        pd,qd=tail_energy_rhs(0.,.3,2.,3.)
        self.assertLess(pd,0.);self.assertEqual(qd,0.)
    def test_17_pressure_deficit_decelerates_outflow(self):
        pd,qd=tail_energy_rhs(-.1,.3,2.,3.)
        self.assertLess(pd,0.);self.assertLess(qd,0.)
    def test_18_linear_tail_power_cancels(self):
        for p,Q in ((1.,.4),(-.1,.2),(.3,-.4)):
            C,L=2.,3.;pd,qd=tail_energy_rhs(p,Q,C,L)
            self.assertAlmostEqual(C*p*pd+L*Q*qd,0.)
    def test_19_minimum_pressure_at_first_outflow_stop_in_free_reduction(self):
        P,F=advance_normalized_tail(1.,0.,math.pi)
        self.assertAlmostEqual(P,-1.);self.assertAlmostEqual(F,0.)
    def test_20_erasing_nonzero_flow_erases_energy(self):
        before=residual_transport_energy(.4,2.)
        after=residual_transport_energy(0.,2.)
        self.assertGreater(before,0.);self.assertEqual(after,0.)
    def test_21_normalized_tail_is_not_a_valve_switching_rule(self):
        # Beyond the first stop the unswitched free reduction reverses flow.
        # A real one-way valve requires additional contact/connection dynamics.
        _,F=advance_normalized_tail(1.,0.,1.2*math.pi)
        self.assertLess(F,0.)
    def test_22_tail_propagator_solves_equations(self):
        P,F=.3,.7;h=1e-6
        plus=np.array(advance_normalized_tail(P,F,h))
        minus=np.array(advance_normalized_tail(P,F,-h))
        np.testing.assert_allclose((plus-minus)/(2*h),[-F,P],atol=1e-10)
    def test_23_validation(self):
        with self.assertRaises(ValueError):tail_energy_rhs(1.,1.,0.,1.)
        with self.assertRaises(ValueError):outward_port_rhs(OpenFan(),1,1.,1.,1.,0.)
        with self.assertRaises(ValueError):modal_energy([1.],[0.])
        with self.assertRaises(ValueError):modal_torques([1.],[[1.],[2.]])


if __name__=='__main__':unittest.main(verbosity=2)
