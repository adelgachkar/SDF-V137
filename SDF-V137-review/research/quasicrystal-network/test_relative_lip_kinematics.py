"""Paired-boundary controls, not evidence of an anatomical SDF aperture."""
import math
import unittest
import numpy as np
from relative_lip_kinematics import relative_lip_kinematics as trace
from flexible_heel_geometry import HeelFaceWitness


class RelativeLipKinematicsTests(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[0.,0.,0.],[0.,1.,0.]])
        self.y=np.array([[.2,0.,0.],[.3,1.,0.]])
        self.zero=np.zeros((2,3))
        self.n=np.array([[1.,0.,0.],[1.,0.,0.]])

    def test_stationary_closed_pairs(self):
        r=trace(self.x,self.x,self.zero,self.zero,self.n,self.zero)
        np.testing.assert_array_equal(r.signed_gaps,[0.,0.])
        np.testing.assert_array_equal(r.gap_rates,[0.,0.])

    def test_both_boundaries_move_together_without_opening(self):
        velocity=np.array([[.3,.2,-.1],[-.1,.4,.2]])
        r=trace(self.x,self.x,velocity,velocity,self.n,self.zero)
        np.testing.assert_array_equal(r.relative_velocities,self.zero)
        np.testing.assert_array_equal(r.gap_rates,[0.,0.])

    def test_differential_motion_changes_paired_gap(self):
        v1=np.array([[.1,0.,0.],[.2,0.,0.]])
        v2=np.array([[.4,0.,0.],[-.3,0.,0.]])
        r=trace(self.x,self.y,v1,v2,self.n,self.zero)
        np.testing.assert_allclose(r.signed_gaps,[.2,.3])
        np.testing.assert_allclose(r.gap_rates,[.3,-.5])

    def test_moving_normal_term_is_not_dropped(self):
        x=np.array([[0.,0.,0.]])
        y=np.array([[.2,.7,0.]])
        zero=np.zeros((1,3));n=np.array([[1.,0.,0.]])
        ndot=np.array([[0.,.4,0.]])
        r=trace(x,y,zero,zero,n,ndot)
        self.assertAlmostEqual(r.gap_rates[0],.28)
        h=1e-6
        def gap(t):return y[0]@np.array([math.cos(.4*t),math.sin(.4*t),0.])
        self.assertAlmostEqual((gap(h)-gap(-h))/(2*h),r.gap_rates[0],places=9)

    def test_common_translation_and_boost_invariance(self):
        shift=np.array([2.,-3.,4.]);boost=np.array([.2,.3,-.1])
        r=trace(self.x,self.y,self.zero,self.zero,self.n,self.zero)
        q=trace(self.x+shift,self.y+shift,self.zero+boost,self.zero+boost,self.n,self.zero)
        np.testing.assert_allclose(q.signed_gaps,r.signed_gaps)
        np.testing.assert_allclose(q.gap_rates,r.gap_rates)
        np.testing.assert_allclose(q.tangential_offsets,r.tangential_offsets,atol=1e-14)

    def test_fixed_rotation_covariance(self):
        c,s=math.cos(.73),math.sin(.73)
        R=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        vx=np.array([[.1,.2,.3],[.4,.2,-.1]]);vy=-vx
        r=trace(self.x,self.y,vx,vy,self.n,self.zero)
        q=trace(self.x@R.T,self.y@R.T,vx@R.T,vy@R.T,self.n@R.T,self.zero)
        np.testing.assert_allclose(q.signed_gaps,r.signed_gaps)
        np.testing.assert_allclose(q.gap_rates,r.gap_rates)
        np.testing.assert_allclose(q.tangential_offsets,r.tangential_offsets@R.T,atol=1e-14)

    def test_corotating_normal_cancels_common_rotation_velocity(self):
        omega=np.array([0.,0.,.6])
        y=self.y+np.array([0.,.4,0.])
        vx=np.cross(omega,self.x);vy=np.cross(omega,y)
        ndot=np.cross(omega,self.n)
        r=trace(self.x,y,vx,vy,self.n,ndot)
        np.testing.assert_allclose(r.gap_rates,[0.,0.],atol=1e-14)

    def test_negative_gap_is_retained_not_clipped(self):
        r=trace(self.x,self.y-2*self.n,self.zero,self.zero,self.n,self.zero)
        np.testing.assert_allclose(r.signed_gaps,[-1.8,-1.7])

    def test_zero_projection_with_tangential_offset_is_not_sealing(self):
        y=self.x+np.array([0.,.4,.2])
        r=trace(self.x,y,self.zero,self.zero,self.n,self.zero)
        np.testing.assert_allclose(r.signed_gaps,[0.,0.])
        self.assertTrue(np.all(np.linalg.norm(r.tangential_offsets,axis=1)>0))
        self.assertFalse(hasattr(r,'sealed'))

    def test_incoming_velocity_at_zero_gap_is_not_reset(self):
        r=trace(self.x,self.x,self.zero,-.2*self.n,self.n,self.zero)
        np.testing.assert_allclose(r.signed_gaps,[0.,0.])
        np.testing.assert_allclose(r.gap_rates,[-.2,-.2])
        np.testing.assert_allclose(r.relative_velocities,-.2*self.n)

    def test_inputs_are_not_modified(self):
        arrays=[self.x,self.y,self.zero.copy(),self.zero.copy(),self.n,self.zero.copy()]
        before=[a.copy() for a in arrays]
        trace(*arrays)
        for a,b in zip(arrays,before):np.testing.assert_array_equal(a,b)

    def test_empty_mismatched_and_nonvector_inputs_rejected(self):
        for a in ([],[0.,0.,0.],[[0.,0.]],np.zeros((1,3))):
            with self.subTest(shape=np.shape(a)):
                with self.assertRaises(ValueError):
                    trace(a,self.y,self.zero,self.zero,self.n,self.zero)

    def test_nonreal_or_nonfinite_samples_rejected(self):
        for bad in (True,1j,'0',math.nan,math.inf):
            a=self.x.astype(object);a[0,0]=bad
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    trace(a,self.y,self.zero,self.zero,self.n,self.zero)

    def test_nonunit_normals_rejected_without_repair(self):
        for n in (self.n*2,self.zero):
            with self.assertRaises(ValueError):
                trace(self.x,self.y,self.zero,self.zero,n,self.zero)

    def test_nontangent_normal_rates_rejected(self):
        with self.assertRaises(ValueError):
            trace(self.x,self.y,self.zero,self.zero,self.n,self.n*.1)

    def test_two_flexing_cotraces_need_not_open_relative_gap(self):
        # Both traces use a fabricated profile; neither is identified as a
        # particular anatomical wall or opposing valve face.
        w=HeelFaceWitness(1.,2);samples=[(.2,.1),(.7,0.)]
        moved=np.array([w.point(1,u,z,.2) for u,z in samples])
        reference=np.array([w.point(1,u,z,0.) for u,z in samples])
        self.assertTrue(np.all(np.linalg.norm(moved-reference,axis=1)>0))
        normals=np.array([w.normal(1,u,.2) for u,z in samples])
        velocities=np.array([.3*w.profile(u)[0]*w.fan.normal(1) for u,z in samples])
        # Include the actual changing graph normal, not an implicit
        # fixed-normal approximation to a flexing surface.
        er,n0,_=w.fan.basis(1);normal_rates=[]
        for u,z in samples:
            k=w.profile(u)[1]/w.fan.rho
            slope=.2*k;sdot=.3*k;den=math.hypot(1.,slope)
            normal_rates.append(-sdot*er/den-(n0-slope*er)*slope*sdot/den**3)
        r=trace(moved,moved,velocities,velocities,normals,normal_rates)
        np.testing.assert_array_equal(r.signed_gaps,[0.,0.])
        np.testing.assert_array_equal(r.gap_rates,[0.,0.])


if __name__=='__main__':
    unittest.main()
