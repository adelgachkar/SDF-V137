"""Reference-mechanism checks, not empirical tests of SDF or gravity."""
import unittest
import numpy as np
import hinge_cell_homogenization as h
from conservative_network_bridge import solve_graph


class TwoFaceTests(unittest.TestCase):
    a=2.
    ell=np.array([.4,.25])
    c=np.array([[3.,.2],[.2,5.]])
    tau=np.array([.1,-.05])

    def test_diagonal_series_compliance(self):
        link=h.condense_faces(self.a,self.ell,np.diag([3.,5.]))
        expected=1/(1/self.a+.4**2/3+.25**2/5)
        self.assertAlmostEqual(link['k'],expected,places=14)
        self.assertGreater(link['k'],0.)
        self.assertLess(link['k'],self.a)

    def test_both_faces_deform(self):
        link=h.condense_faces(self.a,self.ell,self.c)
        self.assertTrue(np.all(link['theta_slope']!=0))
        self.assertGreater(np.linalg.eigvalsh(self.c)[0],0.)

    def test_eliminated_energy_matches_full_energy(self):
        link=h.condense_faces(self.a,self.ell,self.c,self.tau)
        for delta in (-.7,0.,.2,1.1):
            theta=link['theta_slope']*delta+link['theta_offset']
            direct=h.face_energy(delta,theta,self.a,self.ell,self.c,self.tau)
            reduced=.5*link['k']*delta**2-link['J']*delta+link['constant']
            self.assertAlmostEqual(direct,reduced,places=14)

    def test_eliminated_theta_is_stationary(self):
        link=h.condense_faces(self.a,self.ell,self.c,self.tau)
        delta=.3
        theta=link['theta_slope']*delta+link['theta_offset']
        gradient=-self.a*self.ell*(delta-self.ell@theta)+self.c@theta-self.tau
        np.testing.assert_allclose(gradient,0,atol=3e-16)

    def test_theta_energy_minimum(self):
        link=h.condense_faces(self.a,self.ell,self.c,self.tau)
        theta=link['theta_slope']*.3+link['theta_offset']
        e=h.face_energy(.3,theta,self.a,self.ell,self.c,self.tau)
        for d in ([.1,0],[0,-.1],[.2,-.3]):
            self.assertGreater(h.face_energy(.3,theta+d,self.a,self.ell,self.c,self.tau),e)

    def test_uniform_coordinate_shift_is_not_pinned(self):
        link=h.condense_faces(self.a,self.ell,self.c,self.tau)
        qi,qj=.2,.7
        e=lambda delta:.5*link['k']*delta**2-link['J']*delta+link['constant']
        self.assertAlmostEqual(e(qj-qi),e((qj+2)-(qi+2)),places=14)

    def test_zero_torque_has_no_source(self):
        link=h.condense_faces(self.a,self.ell,self.c)
        self.assertEqual(link['J'],0.)
        self.assertEqual(link['constant'],0.)

    def test_torque_loads_have_zero_total_source(self):
        s=h.finite_torque_sources(4,[(0,1,2.),(1,2,-.7),(2,3,.4)])
        self.assertAlmostEqual(s.sum(),0.,places=15)
        np.testing.assert_allclose(s,[-2.,2.7,-1.1,.4],atol=2e-16)

    def test_oriented_source_reversal(self):
        np.testing.assert_array_equal(h.finite_torque_sources(2,[(0,1,2.)]),
                                      h.finite_torque_sources(2,[(1,0,-2.)]))

    def test_torque_driven_closed_equilibrium(self):
        link=h.condense_faces(self.a,self.ell,self.c,self.tau)
        s=h.finite_torque_sources(3,[(0,1,link['J'])])
        q,a,source=solve_graph(3,[(0,1,link['k']),(1,2,1.)],s)
        np.testing.assert_allclose(a@q,source,atol=1e-16)

    def test_invalid_face_parameters_rejected(self):
        for a,c in ((0,self.c),(self.a,[[1,2],[2,1]]),(self.a,[[1,1],[0,1]]),(self.a,[[1,0],[0,0]])):
            with self.subTest(a=a,c=c),self.assertRaises(ValueError):
                h.condense_faces(a,self.ell,c)


class HomogenizationTests(unittest.TestCase):
    cube=[(0,0,(1,0,0),2.),(0,0,(0,1,0),2.),(0,0,(0,0,1),2.)]
    two=[(0,1,(0,0,0),1.),(1,0,(1,0,0),3.),(0,0,(0,1,0),1.),(0,0,(0,0,1),1.)]
    positions=np.array([[0.,0.,0.],[.25,0.,0.]])

    def test_cubic_symmetry_gives_scalar_K(self):
        r=h.homogenize_scalar_cell(np.eye(3),[[0.,0.,0.]],self.cube)
        np.testing.assert_allclose(r['K'],2*np.eye(3),atol=1e-15)

    def test_anisotropy_is_not_averaged_away(self):
        edges=[(0,0,(1,0,0),1.),(0,0,(0,1,0),2.),(0,0,(0,0,1),3.)]
        r=h.homogenize_scalar_cell(np.eye(3),[[0.,0.,0.]],edges)
        np.testing.assert_allclose(r['K'],np.diag([1,2,3]),atol=1e-15)

    def test_internal_relaxation_changes_affine_estimate(self):
        r=h.homogenize_scalar_cell(np.eye(3),self.positions,self.two)
        np.testing.assert_allclose(r['K_affine'],np.diag([1.75,1,1]),atol=1e-15)
        np.testing.assert_allclose(r['K'],np.diag([.75,1,1]),atol=1e-15)
        self.assertAlmostEqual(r['corrector'][1,0],.5,places=15)
        self.assertGreaterEqual(np.linalg.eigvalsh(r['K_affine']-r['K'])[0],-1e-15)

    def test_corrector_stationarity_and_energy(self):
        r=h.homogenize_scalar_cell(np.eye(3),self.positions,self.two)
        p=np.array([.2,-.3,.7])
        chi=r['corrector']@p
        mismatch=r['bond_vectors']@p+r['incidence']@chi
        grad=r['incidence'].T@(r['weights']*mismatch)
        np.testing.assert_allclose(grad,0,atol=1e-15)
        e=.5*np.sum(r['weights']*mismatch**2)/r['volume']
        self.assertAlmostEqual(e,.5*p@r['K']@p,places=15)

    def test_rotation_covariance(self):
        angle=.37
        rotation=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
        original=h.homogenize_scalar_cell(np.eye(3),self.positions,self.two)
        rotated=h.homogenize_scalar_cell(rotation,self.positions@rotation.T,self.two)
        np.testing.assert_allclose(rotated['K'],rotation@original['K']@rotation.T,atol=7e-16)

    def test_physical_volume_scaling(self):
        r=h.homogenize_scalar_cell(3*np.eye(3),[[0.,0.,0.]],self.cube)
        np.testing.assert_allclose(r['K'],2*np.eye(3)/3,atol=3e-16)

    def test_missing_spatial_directions_stay_missing(self):
        r=h.homogenize_scalar_cell(np.eye(3),[[0.,0.,0.]],self.cube[:1])
        np.testing.assert_array_equal(np.diag(r['K']),[2.,0.,0.])

    def test_invalid_cells_rejected_without_pinning(self):
        bad_cases=[(np.zeros((3,3)),[[0,0,0]],self.cube),
                   (np.eye(3),self.positions,self.cube),
                   (np.eye(3),[[0,0,0]],[(0,0,(1,0,0),1.),(0,0,(-1,0,0),1.)]),
                   (np.eye(3),[[0,0,0]],[(0,0,(0,0,0),1.)])]
        for lattice,positions,edges in bad_cases:
            with self.subTest(edges=edges),self.assertRaises(ValueError):
                h.homogenize_scalar_cell(lattice,positions,edges)


if __name__=='__main__':
    unittest.main()
