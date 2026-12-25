"""Synthetic Hamiltonian controls; no SDF mode, mass or phase law is fitted."""
import copy
import math
import unittest
import numpy as np
from phase_resolved_boundary_work import quadratic_boundary_snapshot as snapshot
from cavity_virtual_work import modal_torques


class PhaseResolvedBoundaryWorkTests(unittest.TestCase):
    def setUp(self):
        self.x=np.array([.2,-.4]);self.p=np.array([.5,.3])
        self.A=np.array([[2.,.25],[.25,1.]])
        self.K=np.array([[3.,.4],[.4,2.]])
        self.dA=np.array([[[.1,.2],[.2,-.1]],[[.5,0.],[0.,-.3]]])
        self.dK=np.array([[[1.,.3],[.3,-.2]],[[-.4,.1],[.1,.6]]])
        self.v=np.array([.1,-.2])

    def args(self):
        return [a.copy() for a in (self.x,self.p,self.A,self.K,self.dA,self.dK,self.v)]

    def test_01_energy_is_the_supplied_quadratic_hamiltonian(self):
        r=snapshot(*self.args())
        expected=.5*sum(self.p[i]*self.A[i,j]*self.p[j]+self.x[i]*self.K[i,j]*self.x[j]
                         for i in range(2) for j in range(2))
        self.assertAlmostEqual(r.field_energy,expected,places=14)

    def test_02_force_matches_independent_boundary_finite_difference(self):
        r=snapshot(*self.args());h=1e-6
        def energy(A,K):return .5*(self.p@A@self.p+self.x@K@self.x)
        for i in range(2):
            derivative=(energy(self.A+h*self.dA[i],self.K+h*self.dK[i])-
                        energy(self.A-h*self.dA[i],self.K-h*self.dK[i]))/(2*h)
            self.assertAlmostEqual(r.generalized_force[i],-derivative,places=9)

    def test_03_same_energy_different_phase_gives_different_load(self):
        a=snapshot([0.],[math.sqrt(2)],[[1.]],[[1.]],[[[0.]]],[[[2.]]],[0.])
        b=snapshot([math.sqrt(2)],[0.],[[1.]],[[1.]],[[[0.]]],[[[2.]]],[0.])
        self.assertAlmostEqual(a.field_energy,b.field_energy)
        self.assertAlmostEqual(a.generalized_force[0],0.)
        self.assertAlmostEqual(b.generalized_force[0],-2.)

    def test_04_uniform_frozen_phase_average_matches_action_formula(self):
        J,m,w,dw=.7,1.3,2.,.4
        forces=[]
        for theta in np.arange(128)*2*math.pi/128:
            x=math.sqrt(2*J/(m*w))*math.sin(theta)
            p=math.sqrt(2*J*m*w)*math.cos(theta)
            r=snapshot([x],[p],[[1/m]],[[m*w*w]],[[[0.]]],[[[2*m*w*dw]]],[0.])
            forces.append(r.generalized_force[0])
        self.assertAlmostEqual(float(np.mean(forces)),float(modal_torques([J],[[dw]])[0]),places=13)

    def test_05_constant_frequency_need_not_mean_zero_instantaneous_force(self):
        # Fixed canonical basis, A(z)=exp(-z), K(z)=exp(z); omega=1.
        # A purely synthetic profile, NOT an identified SDF mode.
        a=snapshot([0.],[math.sqrt(2)],[[1.]],[[1.]],[[[-1.]]],[[[1.]]],[0.])
        b=snapshot([math.sqrt(2)],[0.],[[1.]],[[1.]],[[[-1.]]],[[[1.]]],[0.])
        self.assertAlmostEqual(a.field_energy,1.)
        self.assertAlmostEqual(b.field_energy,1.)
        self.assertAlmostEqual(a.generalized_force[0],1.)
        self.assertAlmostEqual(b.generalized_force[0],-1.)
        self.assertEqual(float(modal_torques([1.],[[0.]])[0]),0.)

    def test_06_boundary_mechanical_work_is_reciprocal(self):
        r=snapshot(*self.args())
        self.assertNotEqual(r.mechanical_power,0.)
        self.assertAlmostEqual(r.mechanical_power,float(r.generalized_force@self.v))
        self.assertAlmostEqual(r.field_boundary_power,-r.mechanical_power)
        self.assertAlmostEqual(r.power_residual,0.,places=14)

    def test_07_no_input_array_is_modified(self):
        args=self.args();before=copy.deepcopy(args)
        snapshot(*args)
        for a,b in zip(args,before):np.testing.assert_array_equal(a,b)

    def test_08_coherent_offdiagonal_readout_is_retained(self):
        A=K=np.eye(2);dA=np.zeros((1,2,2));dK=np.array([[[0.,1.],[1.,0.]]])
        a=snapshot([1.,1.],[0.,0.],A,K,dA,dK,[0.])
        b=snapshot([1.,-1.],[0.,0.],A,K,dA,dK,[0.])
        self.assertAlmostEqual(a.field_energy,b.field_energy)
        self.assertAlmostEqual(a.generalized_force[0],-1.)
        self.assertAlmostEqual(b.generalized_force[0],1.)

    def test_09_fixed_canonical_basis_permutation_covariance(self):
        R=np.array([[0.,-1.],[1.,0.]])
        r=snapshot(*self.args())
        q=snapshot(R@self.x,R@self.p,R@self.A@R.T,R@self.K@R.T,
                   np.array([R@d@R.T for d in self.dA]),
                   np.array([R@d@R.T for d in self.dK]),self.v)
        self.assertAlmostEqual(r.field_energy,q.field_energy)
        np.testing.assert_allclose(r.generalized_force,q.generalized_force,atol=1e-14)
        np.testing.assert_allclose(q.field_position_rate,R@r.field_position_rate,atol=1e-14)
        np.testing.assert_allclose(q.field_momentum_rate,R@r.field_momentum_rate,atol=1e-14)

    def test_10_nonsymmetric_inputs_are_rejected_not_repaired(self):
        for index in (2,3,4,5):
            args=self.args()
            if index<4:args[index][0,1]+=.01
            else:args[index][0,0,1]+=.01
            with self.subTest(index=index):
                with self.assertRaises(ValueError):snapshot(*args)

    def test_11_nonpositive_energy_metrics_are_rejected(self):
        for index in (2,3):
            for bad in (np.diag([1.,0.]),np.diag([1.,-1.])):
                args=self.args();args[index]=bad
                with self.assertRaises(ValueError):snapshot(*args)

    def test_12_empty_and_mismatched_state_and_derivatives_are_rejected(self):
        for index,bad in ((0,[]),(1,[0.]),(2,np.eye(3)),(4,np.zeros((1,2,2))),
                          (5,np.zeros((2,3,3))),(6,[])):
            args=self.args();args[index]=bad
            with self.subTest(index=index):
                with self.assertRaises(ValueError):snapshot(*args)

    def test_13_nonreal_nonfinite_and_boolean_samples_are_rejected(self):
        for bad in (True,'0',1j,math.nan,math.inf):
            args=self.args();args[0]=np.array([bad,.2],dtype=object)
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):snapshot(*args)

    def test_14_canonical_field_motion_and_boundary_chain_rule(self):
        r=snapshot(*self.args())
        np.testing.assert_allclose(r.field_position_rate,self.A@self.p)
        np.testing.assert_allclose(r.field_momentum_rate,-self.K@self.x)
        self.assertAlmostEqual(r.internal_field_power,0.,places=14)
        dA=np.einsum('b,bij->ij',self.v,self.dA)
        dK=np.einsum('b,bij->ij',self.v,self.dK)
        def energy(t):
            x=self.x+t*r.field_position_rate;p=self.p+t*r.field_momentum_rate
            return .5*(p@(self.A+t*dA)@p+x@(self.K+t*dK)@x)
        h=1e-6
        derivative=(energy(h)-energy(-h))/(2*h)
        self.assertAlmostEqual(derivative,r.field_boundary_power,places=9)
        self.assertAlmostEqual(derivative+r.mechanical_power,0.,places=9)


if __name__=='__main__':
    unittest.main()
