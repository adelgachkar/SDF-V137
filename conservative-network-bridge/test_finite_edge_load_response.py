"""Fixed-reference finite receiver checks, not physical cavity validation."""
import math
import unittest
import numpy as np
from scipy.integrate import quad
import finite_edge_load_response as f
import triangular_gap_added_mass as base


class FiniteEdgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models={n:f.build_receiver(n=n) for n in (8,16,32,64)}
        cls.m=cls.models[16]

    def test_pressure_release_baseline_unchanged(self):
        r=base.solve_gap(n=16)
        self.assertAlmostEqual(self.m['vented_mass'],r['added_mass'],places=14)

    def test_compliance_positive_and_volume_defined(self):
        m=self.m
        self.assertGreater(np.linalg.eigvalsh(m['C'])[0],0.)
        expected=sum(m['line_areas']*m['line_lengths']/m['wave_speeds']**2)
        self.assertAlmostEqual(m['total_compliance'],expected,places=14)

    def test_two_lines_share_exactly_one_tip_state(self):
        m=self.m;a,b=m['edge_nodes']
        self.assertEqual(len(m['boundary']),2*m['n']+1)
        self.assertEqual(a[-1],b[-1]);self.assertNotEqual(a[0],b[0])
        self.assertEqual(len(set(a)&set(b)),1)

    def test_constant_pressure_coordinate_not_removed(self):
        m=self.m;ones=np.ones(len(m['h']))
        np.testing.assert_allclose(m['S']@ones,0.,atol=1e-13)
        self.assertEqual(m['eigenvalues'][0],0.)
        self.assertGreater(m['coupling'][0],0.)
        self.assertTrue(np.all(m['eigenvalues'][1:]>0))

    def test_total_wall_flux_and_uniform_load(self):
        m=self.m
        self.assertAlmostEqual(sum(m['h']),m['wall_area'],places=13)
        self.assertAlmostEqual(m['coupling'][0],m['wall_area']/math.sqrt(m['total_compliance']),places=13)
        self.assertAlmostEqual(m['compression_stiffness'],m['density']*m['wall_area']**2/m['total_compliance'],places=13)

    def test_generalized_modes_are_complete_and_orthonormal(self):
        m=self.m;e=m['modes'];c=m['C'];s=m['S'];lam=m['eigenvalues']
        np.testing.assert_allclose(e.T@c@e,np.eye(len(lam)),atol=2e-13)
        residual=s@e-(c@e)*lam[None,:]
        self.assertLess(np.linalg.norm(residual)/(1+np.linalg.norm(s@e)),1e-12)

    def test_condensed_harmonic_extension_satisfies_interior_equations(self):
        m=self.m;r=f.frequency_response(m,2.);phi=r['potential']
        residual=m['gap_matrix']@phi-m['rhs']
        np.testing.assert_allclose(residual[m['interior']],0.,atol=2e-13)

    def test_spectral_response_matches_independent_full_matrix_solve(self):
        m=self.m;omega=2.;r=f.frequency_response(m,omega)
        a=m['gap_matrix'].toarray();ix=np.ix_(m['boundary'],m['boundary'])
        a[ix]+=m['S_line']-omega**2*m['C']
        phi=np.linalg.solve(a,m['rhs'])
        np.testing.assert_allclose(phi,r['potential'],rtol=2e-11,atol=2e-12)
        self.assertAlmostEqual(float(m['density']*m['rhs']@phi),r['effective_mass'],places=12)

    def test_low_frequency_limit_is_positive_compression_stiffness(self):
        m=self.m;omega=1e-3;r=f.frequency_response(m,omega)
        self.assertLess(r['effective_mass'],0.)
        self.assertAlmostEqual(-omega**2*r['effective_mass']/m['compression_stiffness'],1.,places=6)

    def test_impedance_is_positive_real_without_physical_damping(self):
        for sigma in (.05,.2,1.):
            for omega in (.1,1.,2.,4.,8.,20.):
                self.assertGreater(f.laplace_impedance(self.m,sigma+1j*omega).real,0.)

    def test_memory_kernel_initial_value(self):
        m=self.m;expected=m['density']*m['h']@np.linalg.solve(m['C'],m['h'])
        self.assertAlmostEqual(float(f.memory_kernel(m,0.)),expected,places=12)

    def test_memory_is_causal_and_not_reset_after_an_interval(self):
        m=self.m;values=f.memory_kernel(m,np.array([0.,.2,1.,2.]))
        self.assertTrue(np.isfinite(values).all())
        self.assertGreater(abs(values[-1]),1e-4)
        with self.assertRaises(ValueError):f.memory_kernel(m,-.01)

    def test_memory_convolution_matches_constant_velocity_solution(self):
        m=self.m;t=.1;g=m['coupling'];omega=np.sqrt(m['eigenvalues'])
        sine_integral=np.empty(len(g));sine_integral[0]=t
        sine_integral[1:]=np.sin(omega[1:]*t)/omega[1:]
        analytic=m['density']*sum(g*g*sine_integral)
        integrated=quad(lambda x:float(f.memory_kernel(m,x)),0.,t,epsabs=1e-12)[0]
        self.assertAlmostEqual(integrated,analytic,places=12)

    def test_shape_derivative_with_fixed_receiver(self):
        m=self.m;h=1e-5;dc=base.face_integrals()['critical_squeeze']
        hi=f.build_receiver(n=16,closure_fraction=h)
        lo=f.build_receiver(n=16,closure_fraction=-h)
        derivative=(f.frequency_response(hi,1.)['effective_mass']-f.frequency_response(lo,1.)['effective_mass'])/(2*h*dc)
        analytic=f.frequency_response(m,1.)['mass_squeeze_derivative']
        self.assertAlmostEqual(derivative/analytic,1.,places=6)

    def test_partial_inertia_derivative_remains_positive_off_poles(self):
        for model in (self.m,f.build_receiver(n=16,degree=3)):
            for omega in (.5,1.,2.,4.,8.):
                self.assertGreater(f.frequency_response(model,omega)['mass_squeeze_derivative'],0.)

    def test_doubling_receiver_volume_halves_compression_stiffness(self):
        a=self.m;b=f.build_receiver(n=16,line_areas=(.02,.02))
        self.assertAlmostEqual(b['compression_stiffness']/a['compression_stiffness'],.5,places=13)
        self.assertAlmostEqual(a['vented_mass'],b['vented_mass'],places=14)

    def test_poles_are_refused_not_regularized(self):
        pole=math.sqrt(self.m['eigenvalues'][1])
        with self.assertRaisesRegex(ValueError,'no regularization'):f.frequency_response(self.m,pole)

    def test_closed_generator_has_exact_quadratic_energy_identity(self):
        m=self.m;size=len(m['h']);mass=1.+m['vented_mass'];stiffness=4.
        weights=np.r_[stiffness,mass,m['density']*m['eigenvalues'],m['density']*np.ones(size)]
        a=f.closed_generator(m);ha=weights[:,None]*a
        np.testing.assert_allclose(ha+ha.T,0.,atol=2e-13)

    def test_unforced_motion_conserves_energy(self):
        m=self.m;rng=np.random.default_rng(137)
        state=f.initial_state(m,displacement=1e-4,velocity=-2e-4,
                              potential=rng.normal(size=len(m['h']))*1e-5,
                              pressure=rng.normal(size=len(m['h']))*1e-5)
        energy=f.closed_energy(m,state)
        for time in (.1,.5,1.,2.):
            final=f.advance_closed(m,state,time)
            self.assertAlmostEqual(f.closed_energy(m,final)/energy,1.,places=10)

    def test_uniform_compression_content_is_retained(self):
        m=self.m;state=f.initial_state(m,displacement=1e-4,pressure=np.ones(len(m['h']))*2e-4)
        content=f.compression_content(m,state)
        self.assertNotEqual(content,0.)
        for time in (.2,.7,2.):
            self.assertAlmostEqual(f.compression_content(m,f.advance_closed(m,state,time)),content,places=14)

    def test_same_body_state_with_different_pressure_history_evolves_differently(self):
        m=self.m;a=f.initial_state(m)
        b=f.initial_state(m,pressure=np.ones(len(m['h']))*1e-4)
        self.assertEqual(f.closed_energy(m,a),0.);self.assertGreater(f.closed_energy(m,b),0.)
        x=f.advance_closed(m,a,.3);y=f.advance_closed(m,b,.3)
        self.assertGreater(abs(x[0]-y[0]),1e-8)

    def test_counterphase_field_can_be_dark_but_keeps_its_energy(self):
        m=self.m;z=m['nodes'][m['boundary'],1];pressure=1e-4*z
        odd=f.initial_state(m,pressure=pressure)
        initial_energy=f.closed_energy(m,odd);self.assertGreater(initial_energy,0.)
        final=f.advance_closed(m,odd,.4)
        self.assertLess(abs(final[0]),1e-14)
        self.assertAlmostEqual(f.closed_energy(m,final)/initial_energy,1.,places=10)
        even=f.advance_closed(m,f.initial_state(m,pressure=np.abs(pressure)),.4)
        self.assertGreater(abs(even[0]),1e-9)

    def test_low_bright_pole_mesh_convergence(self):
        frequencies=[]
        for n in (8,16,32,64):
            m=self.models[n];indices=np.flatnonzero(m['coupling'][1:]**2>1e-10*max(m['coupling']**2))+1
            frequencies.append(math.sqrt(m['eigenvalues'][indices[0]]))
        self.assertTrue(np.all(np.diff(frequencies)<0))
        self.assertLess(abs(frequencies[-1]/frequencies[-2]-1),.001)

    def test_explicit_input_and_resource_guards(self):
        with self.assertRaises(ValueError):f.build_receiver(n=128)
        with self.assertRaises(ValueError):f.build_receiver(n=8,line_areas=(0.,.01))
        with self.assertRaises(ValueError):f.build_receiver(n=8,wave_speeds=(1.,-1.))
        with self.assertRaises(ValueError):f.laplace_impedance(self.m,1j)
        with self.assertRaises(ValueError):f.frequency_response(self.m,0.)
        with self.assertRaises(ValueError):f.initial_state(self.m,pressure=[1.])
        with self.assertRaises(ValueError):f.advance_closed(self.m,f.initial_state(self.m),-.1)


if __name__=='__main__':unittest.main()
