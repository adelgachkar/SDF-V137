"""Geometric/reciprocal controls, not experimental validation of SDF cavities."""
import math
import unittest
import numpy as np
from pressure_volume_coupling import (closed_pressure_mesh,pressure_volume_coupling,
    pressure_work,displaced_vertices,fan_interface_control)
from five_cavity_wave_network import FiveCavityWaveNetwork,CavityConnection
from coherent_resultant_probe import energy_state,energy_propagator
from environment_memory_probe import partition_propagator,split_state,memory_trace


def network(control,*,paths=True):
    edges=tuple(CavityConnection(i,i+1,1.,2) for i in range(4)) if paths else ()
    # Length-mode mass and compliance are DECLARED reference values, not
    # material measurements or the old angular flap moment of inertia.
    return FiveCavityWaveNetwork(np.ones(5),np.eye(2),control.coupling.G,
        edges,.125,[.01,0.,0.,0.,0.],[0.,0.],[0.,0.])


class PressureVolumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.control=fan_interface_control();cls.mesh=cls.control.mesh;cls.c=cls.control.coupling

    def test_01_five_regular_control_volumes_are_preserved_by_face_refinement(self):
        self.assertEqual(len(self.mesh.cells),5)
        np.testing.assert_allclose(self.mesh.volumes,np.ones(5)/(6*np.sqrt(2)),atol=5e-17)
        self.assertEqual(self.mesh.vertices.shape,(10,3))

    def test_02_shared_and_external_triangle_incidence_is_explicit(self):
        self.assertEqual(self.mesh.shared_triangles,8)
        self.assertEqual(self.mesh.boundary_triangles,12)
        self.assertEqual(sum(map(len,self.mesh.cells)),28)

    def test_03_coupling_is_area_over_three_with_opposite_adjacent_signs(self):
        g=np.sqrt(3)/12;expected=g*np.array([[1.,0.],[-1.,0.],[0.,0.],[0.,1.],[0.,-1.]])
        np.testing.assert_allclose(self.c.G,expected,atol=7e-17)
        self.assertAlmostEqual(self.control.modal_area_coefficient,g)

    def test_04_all_declared_internal_interface_pairs_follow_pressure_jumps(self):
        for interfaces in ((1,2),(1,3),(1,4),(2,3),(2,4),(3,4),(4,1)):
            control=fan_interface_control(interfaces=interfaces);expected=np.zeros((5,2))
            for a,j in enumerate(interfaces):expected[j-1,a]=control.modal_area_coefficient;expected[j,a]=-control.modal_area_coefficient
            np.testing.assert_allclose(control.coupling.G,expected,atol=8e-17)

    def test_05_nodal_modal_and_fluid_power_are_reciprocal(self):
        rng=np.random.default_rng(29)
        for _ in range(20):
            r=pressure_work(self.c,rng.normal(size=5),rng.normal(size=2))
            self.assertLess(abs(r.reciprocal_residual),3e-16)
            self.assertLess(abs(r.surface_residual),3e-16)

    def test_06_finite_internal_tent_snapshots_have_the_predicted_volume_changes(self):
        q=np.array([.03,-.02]);m=closed_pressure_mesh(displaced_vertices(self.c,q),self.mesh.cells)
        np.testing.assert_allclose(m.volumes-self.mesh.volumes,self.c.G@q,atol=4e-17)
        self.assertAlmostEqual(float(np.sum(m.volumes)),float(np.sum(self.mesh.volumes)))

    def test_07_volume_gradients_match_independent_central_differences(self):
        eps=1e-6
        for node in range(10):
            for axis in range(3):
                plus=self.mesh.vertices.copy();minus=plus.copy();plus[node,axis]+=eps;minus[node,axis]-=eps
                derivative=(closed_pressure_mesh(plus,self.mesh.cells).volumes-closed_pressure_mesh(minus,self.mesh.cells).volumes)/(2*eps)
                np.testing.assert_allclose(derivative,self.mesh.volume_gradients[:,node,axis],atol=4e-11)

    def test_08_nodal_loads_match_direct_uniform_triangle_tractions(self):
        p=np.array([1.,-.4,.3,.8,-.2]);expected=np.zeros((10,3));x=self.mesh.vertices
        for pressure,faces in zip(p,self.mesh.cells):
            for a,b,c in faces:
                load=pressure*np.cross(x[b]-x[a],x[c]-x[a])/6
                for node in (a,b,c):expected[node]+=load
        r=pressure_work(self.c,p,[.2,-.3])
        np.testing.assert_allclose(r.nodal_forces,expected,atol=1e-16)

    def test_09_common_translation_does_not_change_any_closed_cell_volume(self):
        modes=np.tile(np.array([.3,-.5,.2]),(1,10,1));c=pressure_volume_coupling(self.mesh,modes)
        # Closed-surface cancellation is evaluated without zeroing G. Use
        # a summation-scale roundoff bound, not a sub-ulp absolute threshold.
        bound=64*np.finfo(float).eps*np.einsum('cnd,and->ca',np.abs(self.mesh.volume_gradients),np.abs(modes))
        self.assertTrue(np.all(np.abs(c.G)<=bound))

    def test_10_common_rigid_rotation_has_no_scalar_pressure_volume_coupling(self):
        modes=np.cross([.2,.3,-.4],self.mesh.vertices-[.1,-.2,.3])[None,:,:]
        c=pressure_volume_coupling(self.mesh,modes)
        np.testing.assert_allclose(c.G,0.,atol=4e-17)
        r=pressure_work(self.c,[1.,.2,.3,.4,-.5],[0.,0.])
        np.testing.assert_allclose(np.sum(r.nodal_forces,axis=0),0.,atol=2e-16)
        np.testing.assert_allclose(np.sum(np.cross(self.mesh.vertices,r.nodal_forces),axis=0),0.,atol=2e-16)

    def test_11_dilation_has_three_volume_coupling_not_rigid_rotation(self):
        c=pressure_volume_coupling(self.mesh,self.mesh.vertices[None,:,:])
        np.testing.assert_allclose(c.G[:,0],3*self.mesh.volumes,atol=2e-16)
        self.assertGreater(pressure_work(c,np.ones(5),[.1]).mechanical_power,0.)

    def test_12_zero_first_volume_rate_is_not_a_finite_rigidity_certificate(self):
        mode=self.mesh.vertices*np.array([1.,-1.,0.]);c=pressure_volume_coupling(self.mesh,mode[None,:,:])
        np.testing.assert_allclose(c.G,0.,atol=7e-17)
        q=.02;m=closed_pressure_mesh(displaced_vertices(c,[q]),self.mesh.cells)
        np.testing.assert_allclose(m.volumes,(1-q*q)*self.mesh.volumes,atol=7e-17)
        self.assertGreater(np.linalg.norm(m.volumes-self.mesh.volumes),0.)

    def test_13_equal_pressures_cancel_internal_modes_not_all_wall_loads(self):
        r=pressure_work(self.c,np.ones(5),[.3,.2])
        np.testing.assert_allclose(r.generalized_forces,0.,atol=6e-17)
        self.assertGreater(np.linalg.norm(r.nodal_forces[:8]),.1)
        np.testing.assert_allclose(r.nodal_forces[8:],0.,atol=6e-17)

    def test_14_generalized_forces_depend_on_pressure_differences(self):
        p=np.array([1.,.2,-.3,.4,-.7]);r=pressure_work(self.c,p,[0.,0.]);g=self.control.modal_area_coefficient
        np.testing.assert_allclose(r.generalized_forces,g*np.array([p[0]-p[1],p[3]-p[4]]),atol=1e-16)

    def test_15_pressure_loads_use_the_combined_resultant(self):
        a=np.array([1.,.2,.3,.1,-.3]);b=np.array([-.2,.4,-.1,.2,.5]);v=[.2,-.1]
        one=pressure_work(self.c,a+b,v);left=pressure_work(self.c,a,v);right=pressure_work(self.c,b,v)
        np.testing.assert_allclose(one.generalized_forces,left.generalized_forces+right.generalized_forces,atol=5e-17)
        np.testing.assert_allclose(one.nodal_forces,left.nodal_forces+right.nodal_forces,atol=1e-16)

    def test_16_reversing_motion_reverses_signed_work_not_an_assigned_loss(self):
        p=[1.,0.,0.,0.,0.];a=pressure_work(self.c,p,[.3,0.]);b=pressure_work(self.c,p,[-.3,0.])
        self.assertGreater(a.mechanical_power,0.)
        self.assertAlmostEqual(a.mechanical_power,-b.mechanical_power)
        self.assertAlmostEqual(a.fluid_compression_power,-a.mechanical_power)

    def test_17_incompatible_declared_rim_motion_is_rejected_without_projection(self):
        modes=self.c.modes.copy();modes[0,0,0]=.1
        with self.assertRaises(ValueError):pressure_volume_coupling(self.mesh,modes,constraint_rows=self.c.constraint_rows)
        self.assertEqual(self.c.constraint_residual,0.)

    def test_18_relative_rim_constraints_and_coupling_arrays_are_readonly(self):
        self.assertEqual(self.c.constraint_rows.shape,(24,30))
        np.testing.assert_array_equal(self.c.modes[:,:8],np.zeros((2,8,3)))
        for a in (self.mesh.vertices,self.mesh.volumes,self.mesh.volume_gradients,self.c.modes,self.c.G):
            with self.assertRaises(ValueError):a.flat[0]=9.

    def test_19_missing_constraints_are_recorded_as_no_assumed_equalities(self):
        c=pressure_volume_coupling(self.mesh,self.c.modes)
        self.assertEqual(c.constraint_rows.shape,(0,30))
        np.testing.assert_array_equal(c.G,self.c.G)

    def test_20_node_relabeling_preserves_volumes_and_coupling(self):
        perm=np.array([4,7,0,9,1,8,3,6,5,2]);inverse=np.argsort(perm)
        cells=tuple(tuple(tuple(int(inverse[i]) for i in face) for face in cell) for cell in self.mesh.cells)
        mesh=closed_pressure_mesh(self.mesh.vertices[perm],cells)
        c=pressure_volume_coupling(mesh,self.c.modes[:,perm])
        np.testing.assert_allclose(mesh.volumes,self.mesh.volumes,atol=3e-17)
        np.testing.assert_allclose(c.G,self.c.G,atol=3e-17)

    def test_21_common_frame_change_preserves_geometric_coupling(self):
        t=.4;R=np.array([[np.cos(t),-np.sin(t),0.],[np.sin(t),np.cos(t),0.],[0.,0.,1.]])
        x=self.mesh.vertices@R.T+np.array([.3,-.4,.2]);mesh=closed_pressure_mesh(x,self.mesh.cells)
        c=pressure_volume_coupling(mesh,self.c.modes@R.T)
        np.testing.assert_allclose(c.G,self.c.G,atol=1e-16)
        np.testing.assert_allclose(mesh.volumes,self.mesh.volumes,atol=5e-17)

    def test_22_length_mode_coupling_scales_as_area_and_cell_volume_as_cube(self):
        big=fan_interface_control(2.)
        np.testing.assert_allclose(big.coupling.G,4*self.c.G,atol=1e-16)
        np.testing.assert_allclose(big.mesh.volumes,8*self.mesh.volumes,atol=1e-16)

    def test_23_open_or_locally_reversed_boundaries_are_not_closed_cells(self):
        cells=list(self.mesh.cells);cells[0]=cells[0][:-1]
        with self.assertRaises(ValueError):closed_pressure_mesh(self.mesh.vertices,cells)
        cells=list(self.mesh.cells);faces=list(cells[0]);faces[0]=tuple(reversed(faces[0]));cells[0]=tuple(faces)
        with self.assertRaises(ValueError):closed_pressure_mesh(self.mesh.vertices,cells)

    def test_24_negative_orientation_is_rejected_not_fixed_by_absolute_volume(self):
        cells=tuple(tuple(tuple(reversed(face)) for face in cell) for cell in self.mesh.cells)
        with self.assertRaises(ValueError):closed_pressure_mesh(self.mesh.vertices,cells)

    def test_25_degenerate_nonfinite_or_invalid_mesh_data_are_rejected(self):
        x=self.mesh.vertices.copy();x[8]=x[0]
        with self.assertRaises(ValueError):closed_pressure_mesh(x,self.mesh.cells)
        x=self.mesh.vertices.copy();x[0,0]=np.nan
        with self.assertRaises(ValueError):closed_pressure_mesh(x,self.mesh.cells)
        for bad in ((),((0,0,1),),((0,1,99),),((True,1,2),)):
            with self.assertRaises(ValueError):closed_pressure_mesh(self.mesh.vertices,(bad,))

    def test_26_duplicate_face_owners_and_duplicate_cell_surfaces_are_rejected(self):
        cell=self.mesh.cells[0]
        with self.assertRaises(ValueError):closed_pressure_mesh(self.mesh.vertices,(cell,cell))
        with self.assertRaises(ValueError):closed_pressure_mesh(self.mesh.vertices,(cell+(cell[0],),))

    def test_27_invalid_modes_constraints_and_control_choices_are_rejected(self):
        for modes in (np.zeros((10,3)),np.zeros((1,9,3)),np.zeros((0,10,3)),self.c.modes.astype(complex)):
            with self.assertRaises(ValueError):pressure_volume_coupling(self.mesh,modes)
        with self.assertRaises(ValueError):pressure_volume_coupling(self.mesh,self.c.modes,constraint_rows=np.zeros((1,29)))
        for interfaces in ((0,4),(1,1),(True,4),(1,5)):
            with self.assertRaises(ValueError):fan_interface_control(interfaces=interfaces)
        for edge in (0.,-1.,True,np.inf,1j):
            with self.assertRaises(ValueError):fan_interface_control(edge)

    def test_28_pressure_and_coordinate_inputs_must_have_real_complete_dimensions(self):
        for p,v in (([1.],[1.,0.]),(np.ones(5),[1.]),([np.nan]*5,[0.,0.]),(np.ones(5,dtype=complex),[0.,0.])):
            with self.assertRaises(ValueError):pressure_work(self.c,p,v)
        with self.assertRaises(ValueError):displaced_vertices(self.c,[.1])

    def test_29_geometrically_derived_G_enters_both_network_equations(self):
        net=network(self.control);net.v=np.array([.2,-.1]);before=net.stored_energy;r=net.step()
        np.testing.assert_allclose(r.pressure_drive,self.c.G.T@r.midpoint_pressures,atol=1e-17)
        work=pressure_work(self.c,r.midpoint_pressures,r.midpoint_velocities)
        self.assertLess(abs(work.reciprocal_residual),1e-17)
        self.assertAlmostEqual(net.stored_energy,before,places=14)

    def test_30_derived_coupling_preserves_all_waves_and_exact_environment_memory(self):
        net=network(self.control);T=energy_propagator(net)
        np.testing.assert_allclose(T.T@T,np.eye(len(T)),atol=5e-16)
        p=partition_propagator(T,tuple(range(7)));x,y=split_state(p,energy_state(net));t=memory_trace(p,x,y,80)
        initial=net.stored_energy
        for n in range(81):
            np.testing.assert_allclose(t.local_states[n],energy_state(net)[:7],atol=3e-15)
            self.assertAlmostEqual(net.stored_energy,initial,places=13)
            if n<80:net.step()

    def test_31_sealed_reference_matches_analytic_midpoint_pressure_shape_exchange(self):
        net=network(self.control,paths=False);g=self.control.modal_area_coefficient
        theta=2*math.atan(np.sqrt(2)*g*net.dt/2)
        for n in range(121):
            self.assertAlmostEqual(net.p[0]-net.p[1],.01*math.cos(n*theta),places=15)
            self.assertAlmostEqual(net.v[0],.01*math.sin(n*theta)/np.sqrt(2),places=15)
            self.assertAlmostEqual(net.stored_energy,.00005,places=17)
            if n<120:net.step()

    def test_32_relative_mode_can_be_superposed_with_collective_rigid_motion(self):
        rigid=np.cross([.2,-.1,.3],self.mesh.vertices)+[.4,.2,-.3]
        c=pressure_volume_coupling(self.mesh,self.c.modes+rigid[None,:,:])
        np.testing.assert_allclose(c.G,self.c.G,atol=6e-17)
        # No external pins are inferred from the relative-frame witness.


if __name__=='__main__':unittest.main(verbosity=2)
