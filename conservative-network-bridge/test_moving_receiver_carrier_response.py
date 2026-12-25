"""Tests of the declared material receiver component, not its gap attachment."""
import math
import unittest
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh, solve
import moving_receiver_carrier_response as m
import moving_receiver_volume_work as volume


class MovingReceiverCarrierTests(unittest.TestCase):
    def test_same_geometric_volume_and_derivative(self):
        a=m.build_receiver(closure_fraction=.2)
        b=volume.volume_budget(closure_fraction=.2)
        self.assertAlmostEqual(a['volume'],b['receiver_volumes'][0],places=14)
        self.assertAlmostEqual(a['volume_derivative'],b['receiver_volume_derivatives'][0],places=14)

    def test_positive_mass_and_nonnegative_open_port_stiffness(self):
        a=m.build_receiver(n=8)
        self.assertGreater(np.linalg.eigvalsh(a['M'])[0],0.)
        self.assertGreater(np.linalg.eigvalsh(a['K'])[0],-1e-10)
        # Axial P1 strain has one exact constant-Z kernel. A geometric
        # zero-strain eta path need not lie in P1; do not assert its exact rank.
        self.assertEqual(np.linalg.matrix_rank(a['K'][1:,1:],tol=1e-9),8)
        constant=np.r_[0.,np.ones(9)]
        np.testing.assert_allclose(a['K']@constant,0.,atol=1e-11)

    def test_matrix_energy_equals_absolute_velocity_integral(self):
        a=m.build_receiver(n=8,closure_fraction=.2)
        v=np.random.default_rng(5).normal(size=10)*1e-5
        direct=m.kinetic_terms(a,v)['absolute']
        self.assertAlmostEqual(direct/(.5*v@a['M']@v),1.,places=13)

    def test_carrier_relative_and_cross_energy_terms(self):
        a=m.build_receiver(n=8);v=np.linspace(-.1,.2,10)
        t=m.kinetic_terms(a,v)
        self.assertAlmostEqual(t['absolute'],t['carrier']+t['relative']+t['cross'],places=13)

    def test_zero_relative_flux_does_not_mean_zero_kinetic_energy(self):
        a=m.build_receiver(n=8);v=np.zeros(10);v[0]=1.
        t=m.kinetic_terms(a,v)
        self.assertEqual(t['relative'],0.);self.assertGreater(t['absolute'],0.)
        self.assertAlmostEqual(t['absolute'],t['carrier'],places=16)

    def test_normal_motion_lower_bound_cannot_be_canceled_by_axial_flow(self):
        a=m.build_receiver(n=8);mass=a['M'];i=np.arange(1,10)
        schur=mass[0,0]-mass[0,i]@solve(mass[np.ix_(i,i)],mass[i,0],assume_a='pos')
        self.assertGreaterEqual(schur,a['normal_carrier_mass']*(1-1e-11))
        for seed in range(4):
            v=np.random.default_rng(seed).normal(size=10)
            t=m.kinetic_terms(a,v)
            self.assertGreaterEqual(t['absolute'],t['normal_lower_bound'])

    def test_relative_flux_is_not_the_absolute_tangential_velocity(self):
        a=m.build_receiver(n=8);v=np.zeros(10);v[0]=.2;v[1:]=.001
        f=m.fields(a,np.zeros(10),v)
        actual=np.sum(f['absolute_velocity']*a['tangent'],axis=1)
        expected=f['relative_flux']/a['area']+.2*np.sum(a['r_d']*a['tangent'],axis=1)
        np.testing.assert_allclose(actual,expected,rtol=1e-13)
        self.assertGreater(np.max(abs(actual-f['relative_flux']/a['area'])),.001)

    def test_reflected_side_keeps_energy_but_reflects_velocity(self):
        a=m.build_receiver(n=8,side=1);b=m.build_receiver(n=8,side=-1)
        np.testing.assert_allclose(a['M'],b['M'],rtol=1e-14)
        v=np.linspace(0.,.01,10);q=np.zeros(10)
        fa=m.fields(a,q,v)['absolute_velocity'];fb=m.fields(b,q,v)['absolute_velocity']
        np.testing.assert_allclose(fa[:,0],fb[:,0]);np.testing.assert_allclose(fa[:,1],-fb[:,1])

    def test_integrated_strain_has_correct_material_volume_and_end_terms(self):
        a=m.build_receiver(n=8,closure_fraction=.2);q=np.linspace(-.001,.002,10)
        f=m.fields(a,q,np.zeros(10),content_pressure=.03)
        self.assertAlmostEqual(a['weights']@f['volume_strain_numerator'],a['volume_derivative']*q[0]+q[-1]-q[1],places=14)
        content=a['weights']@(a['J']*f['pressure']/a['bulk_modulus'])+a['content_vector']@q
        self.assertAlmostEqual(content,.03*a['volume']/a['bulk_modulus'],places=14)

    def test_initial_uniform_compression_is_retained_not_projected_out(self):
        a=m.build_receiver(n=8);s=m.initial_state(a,content_pressure=.003)
        end=m.advance_sealed(a,s,1.7);f=m.fields(a,end['q'],end['v'],end['content_pressure'])
        np.testing.assert_allclose(f['pressure'],.003,atol=1e-15)
        self.assertGreater(m.energy(a,end['q'],end['v'],end['content_pressure']),0.)
        self.assertAlmostEqual(m.sealed_reaction(a,end)['force_on_body'],.003*a['volume_derivative'],places=14)
        balance=m.port_acceleration(a,np.zeros(10),mechanical_force=-.003*a['volume_derivative'],
                                    left_pressure=.003,right_pressure=.003,content_pressure=.003)
        np.testing.assert_allclose(balance,0.,atol=1e-14)

    def test_mechanical_and_two_pressure_ports_obey_power_balance(self):
        a=m.build_receiver(n=8,closure_fraction=.2);rng=np.random.default_rng(15)
        q=rng.normal(size=10)*1e-6;v=rng.normal(size=10)*1e-5
        fm,pl,pr,p0=.002,.03,-.02,.004
        acc=m.port_acceleration(a,q,fm,pl,pr,p0)
        f=m.fields(a,q,v,p0)
        edot=v@a['M']@acc-a['weights']@(f['pressure']*(a['strain_map']@v))
        pin=fm*v[0]+pl*v[1]-pr*v[-1]
        self.assertAlmostEqual(edot,pin,places=16)

    def test_static_compression_bound_and_mesh_convergence(self):
        values=[]
        for n in (8,16,32):
            s=m.static_reduction(m.build_receiver(n=n));values.append(s['stiffness'])
            self.assertGreaterEqual(s['stiffness'],s['uniform_volume_lower_bound']*(1-1e-10))
        self.assertGreater(values[0],values[1]);self.assertGreater(values[1],values[2])
        bound=s['uniform_volume_lower_bound']
        self.assertLess((values[-1]-bound)/bound,.001)

    def test_quasistatic_inertance_includes_carrier_and_is_positive(self):
        a=m.build_receiver(n=16);s=m.static_reduction(a)
        self.assertGreater(s['quasistatic_inertance'],a['normal_carrier_mass'])
        self.assertGreater(abs(s['quasistatic_inertance']-s['relative_only_inertance']),1e-7)

    def test_dynamic_response_has_correct_low_frequency_mass(self):
        a=m.build_receiver(n=16);s=m.static_reduction(a);omega=.001
        f=m.frequency_response(a,omega)
        inferred=(s['stiffness']-f['dynamic_stiffness'])/omega**2
        self.assertAlmostEqual(inferred/s['quasistatic_inertance'],1.,places=5)
        self.assertGreater(abs(f['dynamic_stiffness']-f['omitting_carrier_dynamic_stiffness']),1e-12)

    def test_no_pole_regularization(self):
        a=m.build_receiver(n=8);i=a['fluid_indices']
        lam=eigh(a['K'][np.ix_(i,i)],a['M'][np.ix_(i,i)],eigvals_only=True)
        with self.assertRaises(ValueError):m.frequency_response(a,math.sqrt(lam[0]))

    def test_acoustic_frequency_converges_to_straight_line_reference(self):
        errors=[]
        for n in (8,16,32):
            a=m.build_receiver(n=n);freq=m.frequency_response(a,.5)['sealed_frequencies'][0]
            exact=math.pi*a['wave_speed']*a['area']/a['volume']
            errors.append(abs(freq/exact-1))
        self.assertGreater(errors[0],errors[1]);self.assertGreater(errors[1],errors[2])
        self.assertLess(errors[-1],.001)

    def test_closed_clamped_receiver_preserves_energy_and_content(self):
        a=m.build_receiver(n=16);u=a['nodes'];z=1e-6*np.sin(math.pi*u);z[[0,-1]]=0.
        flux=2e-6*np.sin(2*math.pi*u);flux[[0,-1]]=0.
        state=m.initial_state(a,z,flux,content_pressure=.0002)
        e=m.energy(a,state['q'],state['v'],state['content_pressure'])
        for time in (.1,.5,1.,2.):
            s=m.advance_sealed(a,state,time)
            self.assertAlmostEqual(m.energy(a,s['q'],s['v'],s['content_pressure'])/e,1.,places=12)
            self.assertEqual(s['content_pressure'],state['content_pressure'])

    def test_initial_phase_history_changes_reaction(self):
        a=m.build_receiver(n=8);z=1e-6*np.sin(math.pi*a['nodes']);z[[0,-1]]=0.
        s=m.initial_state(a,z);t=m.initial_state(a,relative_flux=z)
        rs=m.sealed_reaction(a,m.advance_sealed(a,s,.2))['force_on_body']
        rt=m.sealed_reaction(a,m.advance_sealed(a,t,.2))['force_on_body']
        self.assertGreater(abs(rs-rt),1e-9)

    def test_counterphase_components_can_cancel_force_not_energy(self):
        a=m.build_receiver(n=8);z=1e-6*np.sin(math.pi*a['nodes']);z[[0,-1]]=0.
        s=m.advance_sealed(a,m.initial_state(a,z),.2)
        t=m.advance_sealed(a,m.initial_state(a,-z),.2)
        self.assertAlmostEqual(m.sealed_reaction(a,s)['force_on_body']+m.sealed_reaction(a,t)['force_on_body'],0.,places=18)
        self.assertGreater(m.energy(a,s['q'],s['v'])+m.energy(a,t['q'],t['v']),0.)

    def test_continuum_nonuniform_pressure_needs_the_carrier_term(self):
        for degree in (2,3):
            g=volume.edge_kinematics(1.,degree=degree);ell=float(g['arc_density'])
            area=.01;rho=bulk=1.;amplitude=1e-6;omega=math.pi/ell
            def terms(u):
                v=volume.edge_kinematics(u,degree=degree)
                p=-bulk*amplitude*math.pi*math.cos(math.pi*u)/(area*ell)
                pressure=p*area*float(v['arc_derivative'])
                carrier=rho*float(v['x_u'])*float(v['x_d'])*omega**2*amplitude*math.sin(math.pi*u)
                return pressure,carrier
            pressure=quad(lambda u:terms(u)[0],0,1,epsabs=1e-18)[0]
            carrier=quad(lambda u:terms(u)[1],0,1,epsabs=1e-18)[0]
            exact=bulk*amplitude*math.pi*float(g['x_d'])*float(g['x_u'])/ell**2
            self.assertAlmostEqual((pressure+carrier)/exact,1.,places=12)
            self.assertAlmostEqual(pressure/exact,(4 if degree==2 else 6)/math.pi**2,places=12)

    def test_finite_element_nonuniform_force_converges_to_endpoint_reference(self):
        errors=[]
        for n in (8,16,32,64):
            a=m.build_receiver(n=n);z=1e-6*np.sin(math.pi*a['nodes']);z[[0,-1]]=0.
            actual=m.sealed_reaction(a,m.initial_state(a,z))['force_on_body']
            g=volume.edge_kinematics(1.)
            exact=1e-6*math.pi*float(g['x_d'])*float(g['x_u'])/float(g['arc_density'])**2
            errors.append(abs(actual/exact-1))
        self.assertTrue(all(x>y for x,y in zip(errors[:-1],errors[1:])))
        self.assertLess(errors[-1],.001)

    def test_input_guards(self):
        for kwargs in ({'n':1},{'n':65},{'area':0.},{'bulk_modulus':0.},{'fluid_density':-1.},
                       {'side':0},{'quadrature_order':2},{'closure_fraction':.9}):
            with self.assertRaises(ValueError):m.build_receiver(**kwargs)
        a=m.build_receiver(n=8)
        with self.assertRaises(ValueError):m.frequency_response(a,0.)
        with self.assertRaises(ValueError):m.initial_state(a,volume_displacement=np.ones(9))
        with self.assertRaises(ValueError):m.advance_sealed(a,m.initial_state(a),-1.)

    def test_quadrature_convergence_for_curved_reference(self):
        a=m.build_receiver(n=8,degree=3,closure_fraction=.2,quadrature_order=6)
        b=m.build_receiver(n=8,degree=3,closure_fraction=.2,quadrature_order=10)
        np.testing.assert_allclose(a['M'],b['M'],rtol=1e-11,atol=1e-13)
        np.testing.assert_allclose(a['K'],b['K'],rtol=1e-11,atol=1e-11)

    def test_geometric_units_scaling(self):
        a=m.build_receiver(n=8);b=m.build_receiver(n=8,edge=2.)
        sa=m.static_reduction(a);sb=m.static_reduction(b)
        self.assertAlmostEqual(sb['stiffness']/sa['stiffness'],2.,places=10)
        self.assertAlmostEqual(sb['quasistatic_inertance']/sa['quasistatic_inertance'],8.,places=11)
        fa=m.frequency_response(a,.5)['sealed_frequencies'][0]
        fb=m.frequency_response(b,.5)['sealed_frequencies'][0]
        self.assertAlmostEqual(fb/fa,.5,places=12)


if __name__=='__main__':unittest.main()
