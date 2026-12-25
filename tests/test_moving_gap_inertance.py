"""Kinematic, energy and spectral checks of the moving-gap surrogate only."""
import unittest
import numpy as np
from numpy.polynomial.legendre import leggauss
from coherent_delay_response import mode_response
import moving_gap_inertance as m


def quadrature():
    x,w=leggauss(12)
    return (x+1)/2,w/2


class MovingGapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states={sense:m.gap_state(sense=sense) for sense in ('closing','opening')}
        cls.modes={sense:m.closed_modes(s) for sense,s in cls.states.items()}

    def test_volume_from_face_shape(self):
        x,w=quadrature();g=self.states['closing']['geometry']
        expected=g['face_areas']*g['face_motion_levers']*np.sum(w*x*x)
        np.testing.assert_allclose(expected,g['bulk_volume_levers'],atol=1e-15)

    def test_neck_volume_continuity_and_pressure_work(self):
        for s in self.states.values():
            g=s['geometry'];v=np.array([.2,-.13]);p=1.7
            incoming=g['bulk_volume_levers']*v
            wall=g['neck_widths']*g['neck_lengths']*g['gap_motion_levers']*v
            outgoing=s['volume_levers']*v
            np.testing.assert_allclose(incoming-wall,outgoing,atol=1e-15)
            self.assertAlmostEqual(p*sum(incoming-wall),p*s['volume_levers']@v,places=14)
            self.assertGreater(np.linalg.norm(g['bulk_volume_levers']-s['volume_levers']),.001)

    def test_velocity_field_incompressibility(self):
        for s in self.states.values():
            g=s['geometry'];v=np.array([.14,.19]);k=g['gap_motion_levers'];gap=s['gaps']
            du_dx=-k*v/gap;dv_dy=k*v/gap
            np.testing.assert_allclose(du_dx+dv_dy,0.,atol=1e-15)

    def test_full_neck_kinetic_energy_by_volume_quadrature(self):
        x,w=quadrature()
        for s in self.states.values():
            g=s['geometry'];v=np.array([.17,-.21])
            for i in range(2):
                length=g['neck_lengths'][i];width=g['neck_widths'][i];gap=s['gaps'][i]
                xx=length*x[:,None];yy=gap*x[None,:];k=g['gap_motion_levers'][i]
                ux=(g['bulk_volume_levers'][i]-width*k*xx)*v[i]/(width*gap)
                uy=k*yy*v[i]/gap
                energy=.5*g['fluid_density']*width*length*gap*np.sum(w[:,None]*w[None,:]*(ux*ux+uy*uy))
                neck=s['inertia'][i,i]-g['face_inertia'][i,i]
                self.assertAlmostEqual(energy,.5*neck*v[i]*v[i],places=14)
                self.assertGreater(g['transverse_coefficient'][i]*gap,0.)

    def test_strip_bending_energy_integral(self):
        x,w=quadrature();g=self.states['closing']['geometry']
        curvature=2*g['face_motion_levers']/g['face_lengths']**2
        coefficient=g['young_modulus']*g['section_moments']*g['face_lengths']*curvature**2*sum(w)
        np.testing.assert_allclose(coefficient,g['strip_stiffness'],rtol=1e-14)

    def test_strip_inertia_integral(self):
        x,w=quadrature();g=self.states['closing']['geometry']
        expected=g['face_masses']*g['face_motion_levers']**2*np.sum(w*x**4)
        np.testing.assert_allclose(expected,np.diag(g['face_inertia']),rtol=1e-14)

    def test_static_equilibrium_and_zero_frequency_limit(self):
        for s in self.states.values():
            np.testing.assert_allclose(s['equilibrium_hessian']@s['theta'],s['pressure']*s['volume_levers'],atol=1e-15)
            np.testing.assert_allclose(m.closed_dynamic_matrix(1e-5,s)[0],s['equilibrium_hessian'],atol=2e-9)

    def test_equilibrium_pressure_derivative(self):
        h=1e-5
        for sense,s in self.states.items():
            fd=(m.gap_state(h,sense)['theta']-m.gap_state(-h,sense)['theta'])/(2*h)
            np.testing.assert_allclose(fd,s['theta_q'],rtol=1e-9,atol=1e-11)

    def test_inertia_derivative_from_one_geometry(self):
        h=1e-5
        for sense,s in self.states.items():
            fd=(m.gap_state(h,sense)['inertia']-m.gap_state(-h,sense)['inertia'])/(2*h)
            np.testing.assert_allclose(fd,s['inertia_q'],rtol=2e-8,atol=2e-11)

    def test_closed_matrix_pressure_derivative(self):
        h=1e-5
        for sense,s in self.states.items():
            lo=m.closed_dynamic_matrix(1.7,m.gap_state(-h,sense))[0]
            hi=m.closed_dynamic_matrix(1.7,m.gap_state(h,sense))[0]
            np.testing.assert_allclose((hi-lo)/(2*h),m.closed_dynamic_matrix(1.7,s)[2],rtol=3e-8,atol=2e-10)

    def test_scattering_unitarity(self):
        for state in self.states.values():
            s=m.scattering(1.7,state)['S']
            np.testing.assert_allclose(s.conj().T@s,np.eye(2),atol=4e-15)

    def test_delay_equals_total_local_stored_energy(self):
        for state in self.states.values():
            s=m.scattering(1.7,state)
            np.testing.assert_allclose(s['delay_matrix'],2*s['energy_matrix'],atol=2e-14)
            self.assertTrue(np.all(np.linalg.eigvalsh(s['delay_matrix'])>0))

    def test_full_return_root_checks(self):
        for modes in self.modes.values():
            self.assertEqual(len(modes),9)
            self.assertGreater(modes[0]['omega'],1.)
            self.assertLess(max(r['return_error'] for r in modes),2e-9)

    def test_mode_slopes_match_followed_roots(self):
        h=1e-5
        for sense,modes in self.modes.items():
            lo=m.closed_modes(m.gap_state(-h,sense));hi=m.closed_modes(m.gap_state(h,sense))
            fd=(np.array([r['omega'] for r in hi])-np.array([r['omega'] for r in lo]))/(2*h)
            np.testing.assert_allclose(fd,[r['frequency_slope'] for r in modes],rtol=2e-5,atol=3e-9)

    def test_independent_unitary_mode_phase_derivative(self):
        for sense,state in self.states.items():
            for r in self.modes[sense]:
                s=m.scattering(r['omega'],state)
                result=mode_response(r['omega'],s['S'],state['delays'],[0.,0.],junction_q=s['S_q'],junction_omega=s['S_omega'])
                self.assertAlmostEqual(result['gamma'],r['gamma'],places=11)

    def test_closing_gap_gives_positive_reference_wave_charge(self):
        self.assertTrue(all(r['gamma']>0 for r in self.modes['closing']))
        self.assertTrue(np.all(np.diag(self.states['closing']['inertia_q'])>0))

    def test_opening_gap_reverses_the_reference_sign(self):
        self.assertTrue(all(r['gamma']<0 for r in self.modes['opening']))
        self.assertTrue(np.all(np.diag(self.states['opening']['inertia_q'])<0))

    def test_geometric_response_exists_without_material_preload(self):
        state=m.gap_state(bias=0.)
        np.testing.assert_array_equal(state['theta'],np.zeros(2))
        self.assertTrue(all(r['gamma']>0 for r in m.closed_modes(state)))

    def test_zero_neck_length_removes_geometric_modal_response(self):
        state=m.gap_state(neck_length_scale=0.)
        np.testing.assert_array_equal(state['inertia_q'],np.zeros((2,2)))
        self.assertTrue(all(r['gamma']==0 for r in m.closed_modes(state)))

    def test_working_branch_and_resource_guards(self):
        with self.assertRaises(ValueError):m.gap_state(q=.3)
        with self.assertRaises(ValueError):m.gap_state(pressure_scale=0.)
        with self.assertRaises(ValueError):m.reference_geometry(neck_length_scale=1.1)
        with self.assertRaises(ValueError):m.closed_modes(self.states['closing'],40.)
        g=m.reference_geometry();g['initial_gaps']=np.array([.001,.001])
        with self.assertRaises(ValueError):m.inertia_at([.1,.1],g)

    def test_nonlinear_metric_force_preserves_mechanical_power(self):
        result=m.kinetic_power_check([.08,.05],[.2,.3],[.04,-.02],m.reference_geometry())
        self.assertLess(abs(result['power_error']),2e-16)

    def test_omitting_metric_force_would_violate_power(self):
        result=m.kinetic_power_check([.08,.05],[.2,.3],[.04,-.02],m.reference_geometry())
        self.assertGreater(abs(result['omitted_metric_power']),1e-5)

    def test_modal_response_is_not_universal(self):
        gamma=[r['gamma'] for r in self.modes['closing']]
        self.assertGreater(max(gamma)/min(gamma),20.)
        np.testing.assert_array_equal(self.states['closing']['delays'],m.gap_state(.1)['delays'])

    def test_pressure_normalization_is_not_a_physical_prediction(self):
        other=m.closed_modes(m.gap_state(bias=.5,pressure_scale=2.))
        for a,b in zip(self.modes['closing'],other):
            self.assertAlmostEqual(a['omega'],b['omega'],places=12)
            self.assertAlmostEqual(2*a['gamma'],b['gamma'],places=12)


if __name__=='__main__':unittest.main()
