"""Analytic-identity and geometry tests; not validation of substrate physics."""
import unittest
import math
import os
import importlib.util
import sys
from pathlib import Path
from itertools import combinations
import numpy as np
from tetrahedral_pair_geometry import OpenFan,one_open_face


class GeometryTests(unittest.TestCase):
    def setUp(self): self.f=OpenFan()
    def close(self,x,y,tol=1e-11): np.testing.assert_allclose(x,y,atol=tol,rtol=tol)
    def test_01_all_thirty_edge_occurrences(self):
        v=self.f.vertices()
        for c in self.f.cells:
            for a,b in combinations(c,2): self.close(np.linalg.norm(v[a]-v[b]),1)
    def test_02_open_incidence(self):
        e,fs=self.f.incidence()
        self.assertEqual((len(self.f.vertices()),len(e),len(fs)),(8,18,16))
        self.assertEqual(sum(k==2 for k in fs.values()),4)
        self.assertEqual(sum(k==1 for k in fs.values()),12)
    def test_03_gap_is_not_closed(self):
        v=self.f.vertices(); self.assertGreater(np.linalg.norm(v['C0']-v['C5']),0)
        self.close(self.f.matched_face_distance(self.f.rho),np.linalg.norm(v['C0']-v['C5']))
    def test_04_free_faces_present_once(self):
        _,fs=self.f.incidence()
        for k in ('C0','C5'): self.assertEqual(fs[tuple(sorted(('A','B',k)))],1)
    def test_05_face_areas(self):
        for s in (1,2):
            a,b,c=self.f.corners(s);self.close(np.linalg.norm(np.cross(b-a,c-a))/2,self.f.area)
    def test_06_tetrahedral_volumes(self):
        v=self.f.vertices()
        for tet in self.f.cells:
            a,b,c,d=[v[k] for k in tet]
            self.close(abs(np.linalg.det(np.stack([b-a,c-a,d-a])))/6,self.f.tetrahedron_volume)
    def test_07_outward_normals(self):
        v=self.f.vertices()
        for s,opposite in ((1,'C1'),(2,'C4')):
            corners=self.f.corners(s)
            self.assertLess(np.dot(self.f.normal(s),v[opposite]-corners.mean(axis=0)),0)
    def test_08_reference_normal_product(self):
        self.close(np.dot(self.f.normal(1),self.f.normal(2)),-math.cos(self.f.delta))
    def test_09_fixed_hinge_endpoints(self):
        for s in (1,2):
            for q in (-.1,0,.1):self.close(self.f.corners(s,q)[:2],self.f.corners(s)[:2])
    def test_10_rigid_lengths_and_normals(self):
        for s in (1,2):
            for q in (-.1,.03):
                a,b,c=self.f.corners(s,q)
                for u,v in ((a,b),(a,c),(b,c)):self.close(np.linalg.norm(u-v),1)
                n=self.f.normal(s,q=q)
                self.close(np.dot(n,b-a),0);self.close(np.dot(n,c-a),0)
    def test_11_normal_derivative(self):
        h=1e-6;ez=np.array([0,0,1])
        for s in (1,2):
            n=self.f.normal(s,q=.03)
            fd=(self.f.normal(s,q=.03+h)-self.f.normal(s,q=.03-h))/(2*h)
            self.close(fd,np.cross(ez,n),1e-9)
    def test_12_free_edge_separation(self):
        for s in (1,2):
            a,b,c=self.f.corners(s);aa,bb,cc=self.f.corners(s,.07)
            for u in (0,.2,.7,1):
                self.close(np.linalg.norm((1-u)*a+u*c-((1-u)*aa+u*cc)),self.f.rim_separation(u,.07))
    def test_13_one_face_covers_other_reference(self):
        self.close(self.f.corners(1,-self.f.delta),self.f.corners(2))
        self.close(self.f.corners(2,self.f.delta),self.f.corners(1))
    def test_14_normals_opposite_at_ideal_contact(self):
        self.close(self.f.normal(1,q=-self.f.delta),-self.f.normal(2))
    def test_15_face_gap_at_corresponding_points(self):
        for q1,q2 in ((0,0),(-.03,.02),(-self.f.delta,0)):
            for r,z in ((.1,0),(.2,.1),(.3,-.1)):
                d=np.linalg.norm(self.f.point(1,r,z,q1)-self.f.point(2,r,z,q2))
                self.close(d,self.f.matched_face_distance(r,q1,q2))
    def test_16_radial_area_moment(self):
        integral=sum(np.linalg.norm(p[:2])*w for p,w in self.f.triangle_quadrature(1))
        self.close(integral,self.f.pressure_moment)
    def test_17_quadratic_area_moment(self):
        integral=sum(np.dot(p[:2],p[:2])*w for p,w in self.f.triangle_quadrature(1))
        self.close(integral/self.f.area,self.f.ell**2/8)
    def test_18_pressure_torque_direct_surface_integral(self):
        for s in (1,2):
            for q in (-.08,.04):
                n=self.f.normal(s,q=q)
                tau=sum(np.cross(p,2.3*n)[2]*w for p,w in self.f.triangle_quadrature(s,q))
                self.close(tau,self.f.torque(s,2.3))
    def test_19_swept_flux_direct_velocity(self):
        ez=np.array([0,0,1])
        for s in (1,2):
            n=self.f.normal(s,q=.02)
            flux=sum(np.dot(.4*np.cross(ez,p),n)*w for p,w in self.f.triangle_quadrature(s,.02))
            self.close(flux,self.f.swept_flux(s,.4))
    def test_20_pressure_work_identity(self):
        for s in (1,2):self.close(self.f.torque(s,3)*.2,3*self.f.swept_flux(s,.2))
    def test_21_equal_pressure_opposite_torques(self):
        self.close(self.f.torque(1,2)+self.f.torque(2,2),0)
    def test_22_length_scaling(self):
        g=OpenFan(2)
        self.close(g.area/self.f.area,4);self.close(g.pressure_moment/self.f.pressure_moment,8)
        self.close(g.tetrahedron_volume/self.f.tetrahedron_volume,8)
    def test_23_bubble_zero_on_entire_boundary(self):
        for u in np.linspace(0,1,11):
            for r,z in ((0,u-.5),(self.f.rho*u,(1-u)/2),(self.f.rho*u,-(1-u)/2)):
                self.close(self.f.bubble(r,z,.1)[0],0)
    def test_24_bubble_is_nonzero_inside(self):
        w,_,_=self.f.bubble(self.f.rho/3,0,.1)
        self.close(w,.1/27)
    def test_25_bubble_changes_interior_normal(self):
        r,z=self.f.rho*.4,.08
        self.assertGreater(np.linalg.norm(self.f.normal(1,r,z,amplitude=.1)-self.f.normal(1)),1e-4)
    def test_26_bubble_normal_tangent_orthogonality(self):
        for s in (1,2):
            r,z=.3,.05;er,n,ez=self.f.basis(s,.01)
            _,wr,wz=self.f.bubble(r,z,.1)
            nn=self.f.normal(s,r,z,.01,.1)
            self.close(np.dot(nn,er+wr*n),0);self.close(np.dot(nn,ez+wz*n),0)
    def test_27_bubble_derivatives(self):
        r,z=.3,.05;h=1e-6;a=.1
        _,wr,wz=self.f.bubble(r,z,a)
        self.close(wr,(self.f.bubble(r+h,z,a)[0]-self.f.bubble(r-h,z,a)[0])/(2*h),1e-9)
        self.close(wz,(self.f.bubble(r,z+h,a)[0]-self.f.bubble(r,z-h,a)[0])/(2*h),1e-9)
    def test_28_rigid_rotation_has_zero_green_strain(self):
        q=.1;R=np.array([[math.cos(q),-math.sin(q),0],[math.sin(q),math.cos(q),0],[0,0,1]])
        self.close((R.T@R-np.eye(3))/2,np.zeros((3,3)))
    def test_29_interlock_is_not_complementary_sum(self):
        self.assertTrue(one_open_face(.1,0));self.assertTrue(one_open_face(0,.1))
        self.assertTrue(one_open_face(0,0));self.assertFalse(one_open_face(.05,.05))
    def test_30_gyro_force_does_no_work(self):
        G=np.array([[0,2,-3],[-2,0,4],[3,-4,0.]])
        for v in ([1,2,3],[.2,-.8,.5]):
            v=np.array(v);self.close(v@G@v,0)
    def test_31_scalar_gyro_force_vanishes(self):
        g=np.array([[0.]])
        self.close(g@np.array([3.]),[0])
    def test_32_retraced_interlock_loop_has_no_regular_holonomy(self):
        # Exact line integrals for A1=2*a1+3*a2+1, A2=5*a1+4*a2-2.
        # Each occupied branch returns along exactly the same path.
        h=self.f.delta
        out1=h*h+h;back1=-out1
        out2=2*h*h-2*h;back2=-out2
        self.close(out1+back1+out2+back2,0)
    def test_33_em_normalization_nonuniqueness(self):
        eps,mu,E=2.,3.,4.;H=E/math.sqrt(mu/eps)
        speed=1/math.sqrt(eps*mu);power=E*H;energy=(eps*E*E+mu*H*H)/2
        for a in (.2,.5,2,5):
            ee,mm=eps/a**2,mu*a**2;ef,hf=a*E,H/a
            self.close(1/math.sqrt(ee*mm),speed)
            self.close(ef*hf,power)
            self.close((ee*ef*ef+mm*hf*hf)/2,energy)
            self.close(ef/hf,a*a*(E/H))
    def test_34_pressure_sign_does_not_fix_work_sign(self):
        self.assertGreater((-2)*(-3),0);self.assertLess((-2)*3,0)
    def test_35_balanced_impulses_need_not_mean_zero_energy(self):
        # Two separate equal masses at rest, impulses +J and -J.
        J,m=.2,2.
        self.close(J-J,0);self.assertGreater(J*J/(2*m)+J*J/(2*m),0)
    def test_38_exact_ninth_gap_identity(self):
        self.close(math.sin(self.f.delta/2),1/(9*math.sqrt(3)))
        for ell in (.2,1,3):
            f=OpenFan(ell)
            self.close(f.matched_face_distance(f.rho),ell/9)
    def test_39_local_plate_wedge_moment_diverges_without_core(self):
        # Dimensionless radial factor only, NOT the actual Casimir wedge law.
        rho=self.f.rho
        integral=lambda rc:.5*(1/rc-1/rho)**2
        h=1e-8;rc=.02
        derivative=(integral(rc+h)-integral(rc-h))/(2*h)
        self.close(derivative,-(rc**-3-rc**-2/rho),1e-8)
        self.assertGreater(integral(.001)/integral(.002),4.)
        self.assertGreater(integral(.0001),integral(.001))
    def test_40_outlet_outward_inlet_inward_are_same_handed_opening(self):
        self.assertGreater(self.f.swept_flux(1,-.1),0)
        self.assertLess(self.f.swept_flux(2,-.1),0)
        self.assertLess(self.f.torque(1,1),0)
        self.assertLess(self.f.torque(2,-1),0)
    def test_41_covering_rotation_of_second_face_is_not_inward(self):
        self.assertGreater(self.f.swept_flux(2,.1),0)
        self.close(self.f.corners(2,self.f.delta),self.f.corners(1))
    def test_36_input_validation(self):
        for ell in (0,-1,float('inf')):
            with self.assertRaises(ValueError):OpenFan(ell)
        with self.assertRaises(ValueError):self.f.corners(3)


class PinnedSourceTests(unittest.TestCase):
    def test_37_upstream_candidate_does_not_enforce_interlock(self):
        path=Path(os.environ.get('SDF_REVIEW_UPSTREAM','../../../tmp/sdf-v137-review'))/'src/sdf_v137_valve_node.py'
        if not path.exists():self.skipTest('pinned checkout not present; geometric tests remain self-contained')
        spec=importlib.util.spec_from_file_location('review_valve_source',path)
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
        p=mod.PhenomenologicalParameters(kappa_transfer=0,force_threshold=0,force_scale=1,
            inlet_gain=.5,outlet_gain=.5,inlet_baseline=.5,outlet_baseline=.5,beta_flexo=0)
        node=mod.SDFV137ValveNode()
        for x in (-2.,0.,2.):
            a,b=node.candidate_valve_response(x,p)
            self.assertGreater(a*b,0)
            self.assertAlmostEqual(a+b,1)
            self.assertAlmostEqual(a*b,.25/(math.cosh(x)**2))


if __name__=='__main__':unittest.main(verbosity=2)
