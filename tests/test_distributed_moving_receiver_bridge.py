"""Conservation/interconnection tests of the declared linear reference bridge."""
import unittest
import numpy as np
from scipy.linalg import eigh
import distributed_moving_receiver_bridge as m


class DistributedMovingBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.model=m.build_bridge(n=8)

    def state(self,clamped=False,seed=5):
        a=self.model;rng=np.random.default_rng(seed)
        q=rng.normal(size=a['size'])*1e-7;v=rng.normal(size=a['size'])*1e-6
        if clamped:q[0]=v[0]=0.
        return m.initial_state(a,q,v,(1e-4,-.7e-4),clamped)

    def test_mass_positive_stiffness_nonnegative(self):
        a=self.model
        self.assertGreater(np.linalg.eigvalsh(a['M'])[0],0.)
        self.assertGreater(np.linalg.eigvalsh(a['K'])[0],-1e-9)
        q=np.linspace(-1e-7,2e-7,a['size']);v=np.zeros_like(q)
        fluid_energy=m.energy(a,q,v)-.5*a['solid_stiffness']*q[0]**2
        compliance=sum(line['volume']/line['bulk_modulus'] for line in a['lines'])
        lower=.5*(a['net_compression_area']*q[0])**2/compliance
        self.assertGreaterEqual(fluid_energy,lower*(1-1e-10))

    def test_moving_gap_source_matches_reynolds_volume(self):
        a=self.model;b=a['volume_budget']
        self.assertAlmostEqual(a['gap_source'].sum(),-b['gap_volume_derivative'],places=13)
        self.assertAlmostEqual(a['gap_boundary_sweep'].sum(),b['projected_boundary_sweep'],places=13)
        np.testing.assert_allclose(a['gap_source']+a['gap_boundary_sweep'],a['gap_eulerian_source'],atol=1e-15)

    def test_distributed_flux_map_preserves_material_volume(self):
        a=self.model;s=self.state();flow=a['injection_map']@s['v']
        self.assertAlmostEqual(flow.sum(),a['gap_wall_flux']*s['v'][0],places=18)
        np.testing.assert_allclose(a['gap_loading'].sum(axis=0),0.,atol=1e-14)

    def test_closed_incompressible_gap_refuses_incompatible_motion(self):
        a=self.model
        with self.assertRaisesRegex(ValueError,'NOT subtracted'):
            m.raw_gap_potential(a,1.,np.zeros(16))

    def test_compatible_raw_gap_and_coordinate_solution_agree(self):
        a=self.model;v=self.state()['v'];flow=a['injection_map']@v
        phi=m.raw_gap_potential(a,v[0],flow)
        np.testing.assert_allclose(phi,a['gap_potentials']@v,rtol=1e-11,atol=1e-15)
        self.assertLess(a['gap_residual'],1e-10)

    def test_gap_kinetic_matrix_equals_independent_gradient_energy(self):
        a=self.model;v=self.state()['v'];phi=a['gap_potentials']@v
        direct=a['density']*phi@(a['gap_matrix']@phi)
        self.assertAlmostEqual(direct/(v@a['M_gap']@v),1.,places=12)

    def test_common_tip_relative_flows_cancel_without_averaging(self):
        a=self.model;v=self.state()['v']
        first=a['line_maps'][0]@v;second=a['line_maps'][1]@v
        self.assertEqual(first[-1]+second[-1],0.)
        self.assertEqual(first[1],0.);self.assertEqual(second[1],0.)
        self.assertNotEqual(first[-1],0.)

    def test_two_intrinsic_face_energies_are_derived_not_external_spring(self):
        a=self.model;f=m.base.face_integrals()
        self.assertAlmostEqual(a['solid_mass'],.5*f['area']*f['mass_fraction'],places=14)
        self.assertAlmostEqual(a['solid_stiffness'],.5*f['bending_per_plate_rigidity'],places=14)
        b=m.build_bridge(n=4,face_areal_density=2.,plate_rigidity=3.)
        self.assertAlmostEqual(b['solid_mass']/a['solid_mass'],2.,places=13)
        self.assertAlmostEqual(b['solid_stiffness']/a['solid_stiffness'],3.,places=13)

    def test_total_material_compression_content_is_preserved(self):
        a=self.model;s=self.state();p0=s['initial_pressures']
        expected=sum(p*line['volume']/line['bulk_modulus'] for p,line in zip(p0,a['lines']))
        for t in (0.,.2,.6):
            x=m.advance_closed(a,s,t);f=m.fields(a,x['q'],x['v'],p0)
            total=sum(line['weights']@(line['J']*field['pressure']/line['bulk_modulus'])
                      for line,field in zip(a['lines'],f['receivers']))
            self.assertAlmostEqual(total-a['net_compression_area']*x['q'][0],expected,places=15)

    def test_receiver_potential_gradient_matches_assembled_load(self):
        a=self.model;s=self.state();q=s['q'];v=np.zeros(a['size']);i=6;h=1e-8
        direction=np.zeros(a['size']);direction[i]=h
        derivative=(m.energy(a,q+direction,v,s['initial_pressures'])-m.energy(a,q-direction,v,s['initial_pressures']))/(2*h)
        exact=(a['K']@q-m.load(a,s['initial_pressures']))[i]
        self.assertAlmostEqual(derivative,exact,places=10)

    def test_uniform_pressure_patch_keeps_physical_mean_pressure(self):
        a=self.model;s=m.initial_state(a,initial_pressures=(.003,.003),clamped=True)
        r=m.interface_audit(a,s)
        self.assertAlmostEqual(r['force_on_body'],-.003*a['net_compression_area'],places=13)
        self.assertAlmostEqual(r['gap_pressure_offset'],.003,places=13)
        np.testing.assert_allclose(r['gap_port_pressures'],.003,atol=1e-13)
        self.assertGreater(m.energy(a,s['q'],s['v'],s['initial_pressures']),0.)

    def test_initial_pressure_difference_is_not_reset(self):
        a=self.model;s=m.initial_state(a,initial_pressures=(1e-4,-1e-4),clamped=True)
        f=m.fields(a,s['q'],s['v'],s['initial_pressures'])
        np.testing.assert_allclose(f['receivers'][0]['pressure'],1e-4,atol=1e-18)
        np.testing.assert_allclose(f['receivers'][1]['pressure'],-1e-4,atol=1e-18)
        final=m.advance_closed(a,s,.1)
        np.testing.assert_array_equal(final['initial_pressures'],s['initial_pressures'])
        self.assertGreater(np.linalg.norm(final['v']),1e-9)

    def test_cellwise_pressure_matching_uses_dual_volume_ports(self):
        a=self.model;s=m.advance_closed(a,self.state(),.2);r=m.interface_audit(a,s)
        np.testing.assert_allclose(r['receiver_port_pressures'],r['gap_port_pressures'],rtol=1e-10,atol=1e-12)

    def test_interface_power_cancels_for_nonuniform_fields(self):
        a=self.model;s=m.advance_closed(a,self.state(),.3);r=m.interface_audit(a,s)
        self.assertAlmostEqual(r['power_into_receivers'],r['power_out_of_gap'],places=16)
        self.assertGreater(abs(r['power_into_receivers']),1e-15)
        self.assertAlmostEqual(r['gap_kinetic_energy_rate'],r['gap_power_identity'],places=16)

    def test_clamped_gap_storage_exchanges_energy_with_receivers(self):
        a=self.model;s=m.advance_closed(a,self.state(clamped=True),.25);r=m.interface_audit(a,s)
        self.assertAlmostEqual(r['gap_kinetic_energy_rate'],-r['power_into_receivers'],places=16)

    def test_full_closed_energy_preserved_with_both_faces_moving(self):
        a=self.model;s=self.state();e=m.energy(a,s['q'],s['v'],s['initial_pressures'])
        for t in (.1,.5,1.):
            f=m.advance_closed(a,s,t)
            self.assertAlmostEqual(m.energy(a,f['q'],f['v'],f['initial_pressures'])/e,1.,places=10)

    def test_clamped_closed_energy_preserved_without_pressure_projection(self):
        a=self.model;s=self.state(clamped=True);e=m.energy(a,s['q'],s['v'],s['initial_pressures'])
        f=m.advance_closed(a,s,.7)
        self.assertAlmostEqual(m.energy(a,f['q'],f['v'],f['initial_pressures'])/e,1.,places=10)
        self.assertEqual(f['q'][0],0.);self.assertEqual(f['v'][0],0.)

    def test_known_circulation_kernel_is_retained(self):
        a=self.model;n=a['loop_basis'];active,lam,modes=m._spectral(a,False)
        self.assertEqual(sum(lam==0),15);self.assertEqual(len(lam),a['size'])
        np.testing.assert_allclose(a['K']@n,0.,atol=1e-11)
        np.testing.assert_allclose(modes.T@a['M']@modes,np.eye(a['size']),atol=1e-11)

    def test_circulation_velocity_has_positive_energy_and_linear_drift(self):
        a=self.model;v=a['loop_basis'][:,0]*1e-6
        s=m.initial_state(a,velocity=v);f=m.advance_closed(a,s,.4)
        np.testing.assert_allclose(f['v'],v,rtol=1e-9,atol=1e-15)
        np.testing.assert_allclose(f['q'],.4*v,rtol=1e-9,atol=1e-15)
        self.assertGreater(m.energy(a,s['q'],s['v']),0.)

    def test_phase_history_survives_and_semigroup_agrees(self):
        a=self.model;s=self.state()
        once=m.advance_closed(a,s,.3);twice=m.advance_closed(a,m.advance_closed(a,s,.1),.2)
        np.testing.assert_allclose(once['q'],twice['q'],rtol=1e-9,atol=1e-14)
        np.testing.assert_allclose(once['v'],twice['v'],rtol=1e-9,atol=1e-14)
        other=m.initial_state(a,initial_pressures=s['initial_pressures'])
        f=m.advance_closed(a,other,.3)
        self.assertGreater(np.linalg.norm(f['q']-once['q']),1e-8)

    def test_nonzero_frequencies_converge_without_changing_physics(self):
        first=[]
        for n in (4,8,16):
            a=m.build_bridge(n=n);_,lam,_=m._spectral(a,False)
            first.append(np.sqrt(lam[lam>0][0]))
        self.assertGreater(first[0],first[1]);self.assertGreater(first[1],first[2])
        self.assertLess(abs(first[-1]/first[-2]-1),.005)

    def test_asymmetric_curved_reference_keeps_pressure_and_power_matching(self):
        a=m.build_bridge(n=4,degree=3,closure_fraction=.2,receiver_areas=(.01,.02),bulk_moduli=(1.,1.5))
        rng=np.random.default_rng(9);q=rng.normal(size=a['size'])*1e-7;v=rng.normal(size=a['size'])*1e-6
        s=m.initial_state(a,q,v,(1e-4,2e-4));r=m.interface_audit(a,s)
        self.assertLess(r['pressure_match_residual'],1e-11)
        self.assertAlmostEqual(r['power_into_receivers'],r['power_out_of_gap'],places=15)

    def test_previous_carrier_component_recovers_when_all_injections_zero(self):
        a=self.model;local=np.zeros(a['lines'][0]['n']+2);local[2]=1e-7
        q=np.zeros(a['size']);q[1]=1e-7;v=np.zeros_like(q)
        # eta=0 and all injection coordinates=0; the other receiver is undeformed.
        f=m.fields(a,q,v)
        old=m.carrier.fields(a['lines'][0],local,np.zeros_like(local))
        np.testing.assert_allclose(f['receivers'][0]['pressure'],old['pressure'],atol=1e-14)

    def test_input_guards_and_no_initial_state_projection(self):
        for kw in ({'n':2},{'n':4.},{'n':True},{'receiver_areas':(.01,0.)},
                   {'face_areal_density':0.},{'plate_rigidity':0.},{'closure_fraction':.9}):
            with self.assertRaises(ValueError):m.build_bridge(**kw)
        a=self.model;q=np.ones(a['size'])*1e-8
        with self.assertRaises(ValueError):m.initial_state(a,q,clamped=True)
        with self.assertRaises(ValueError):m.advance_closed(a,m.initial_state(a),-1.)
        with self.assertRaises(ValueError):m.initial_state(a,initial_pressures=(1.,))


if __name__=='__main__':unittest.main()
