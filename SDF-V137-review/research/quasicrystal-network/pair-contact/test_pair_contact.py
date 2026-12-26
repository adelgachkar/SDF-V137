"""Independent geometric checks; these do NOT validate substrate physics."""
import math
import unittest
from itertools import combinations, product
import numpy as np
from scipy.optimize import linprog, minimize
from pair_contact import (OpenFan, Pose, rotation, unit, vertices, tetrahedra,
    boundary, port, closest_point_triangle, segment_distance,
    triangle_distance, segment_hits_triangle, tetra_relation, halfspaces,
    segment_interior_interval, alignment, support_gap_pose, arrangements,
    pair_metrics, ordinary_state_routes, body_metrics)


class ContactTests(unittest.TestCase):
    def close(self,a,b,tol=1e-10):np.testing.assert_allclose(a,b,atol=tol,rtol=tol)

    def test_01_eight_explicit_cases(self):
        cases=arrangements();self.assertEqual(len(cases),8);self.assertEqual(len({c.key for c in cases}),8)

    def test_02_all_poses_proper(self):
        for c in arrangements():self.close(c.pose.R.T@c.pose.R,np.eye(3));self.close(np.linalg.det(c.pose.R),1)

    def test_03_reflection_and_invalid_pose_rejected(self):
        for r,t in [(np.diag([1,1,-1]),np.zeros(3)),(np.eye(3)*2,np.zeros(3)),(np.eye(3),[math.nan,0,0])]:
            with self.assertRaises(ValueError):Pose(r,t)

    def test_04_edges_preserved_all_cells(self):
        for c in arrangements():
            for tet in tetrahedra(c.pose):
                for i,j in combinations(range(4),2):self.close(np.linalg.norm(tet[i]-tet[j]),1)

    def test_05_no_seam_identification(self):
        for c in arrangements():
            v=vertices(c.pose);self.close(np.linalg.norm(v['C0']-v['C5']),1/9)

    def test_06_boundary_incidence(self):
        self.assertEqual(len(boundary(Pose.identity())),12)
        for c in arrangements():self.assertEqual(len(tetrahedra(c.pose)),5)

    def test_07_port_labels_and_hosts(self):
        for pose in [Pose.identity(),arrangements()[7].pose]:
            v=vertices(pose)
            for s,tip in [(1,'C0'),(2,'C5')]:self.close(port(pose,s)['triangle'],[v['A'],v['B'],v[tip]])

    def test_08_outward_normals_from_host(self):
        for c in arrangements():
            v=vertices(c.pose)
            for s,opposite in [(1,'C1'),(2,'C4')]:
                p=port(c.pose,s);self.assertLess(p['normal']@(v[opposite]-p['center']),0)

    def test_09_normal_is_perpendicular(self):
        for c in arrangements():
            for s in (1,2):
                p=port(c.pose,s);a,b,d=p['triangle'];self.close(p['normal']@(b-a),0);self.close(p['normal']@(d-a),0);self.close(np.linalg.norm(p['normal']),1)

    def test_10_no_default_hinge_imposed(self):
        self.assertIsNone(port(Pose.identity(),1)['hinge_direction'])
        with self.assertRaises(ValueError):port(Pose.identity(),1,'visual_guess')

    def test_11_off_axis_hinge_is_allowed(self):
        for s in (1,2):
            p=port(arrangements()[7].pose,s,'AC')
            self.assertGreater(np.linalg.norm(np.cross(p['hinge_direction'],p['cluster_axis'])),.5)
            self.close(np.linalg.norm(p['hinge_direction']),1)

    def test_12_pose_composition(self):
        a=arrangements()[7].pose;b=arrangements()[4].pose;p=np.array([.2,-.4,.7])
        self.close(a.then(b).points(p),b.points(a.points(p)))

    def test_13_triangle_parallel_gap(self):
        t=OpenFan().corners(1);n=OpenFan().normal(1)
        self.close(triangle_distance(t,t+.37*n),.37)

    def test_14_triangle_coplanar_overlap(self):
        t=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        self.close(triangle_distance(t,t+np.array([.1,.1,0])),0)
        self.close(triangle_distance(t,t*.1+np.array([.1,.1,0])),0)

    def test_15_triangle_coplanar_separation(self):
        t=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        self.close(triangle_distance(t,t+[2,0,0]),1)

    def test_16_triangle_crossing_without_vertex_on_plane(self):
        a=np.array([[0.,0,0],[2,0,0],[0,2,0]])
        b=np.array([[.2,.2,-1],[.4,.2,1],[.2,.4,1]])
        self.assertTrue(segment_hits_triangle(b[0],b[1],a));self.close(triangle_distance(a,b),0)

    def test_17_segment_degenerate_and_skew(self):
        self.close(segment_distance(np.zeros(3),np.zeros(3),np.ones(3),np.ones(3)),math.sqrt(3))
        self.close(segment_distance(np.array([-1.,0,0]),np.array([1.,0,0]),np.array([0,-1.,2]),np.array([0,1.,2])),2)

    def test_18_closest_point_regions(self):
        t=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        for p,q in [([-1,-1,0],[0,0,0]),([2,-1,0],[1,0,0]),([-.2,2,0],[0,1,0]),([.2,.2,2],[.2,.2,0]),([.5,-1,0],[.5,0,0])]:self.close(closest_point_triangle(np.array(p),t),q)

    def test_19_triangle_distance_against_independent_convex_QP(self):
        rng=np.random.default_rng(531)
        for _ in range(16):
            a=rng.normal(size=(3,3));b=rng.normal(size=(3,3))
            def objective(w):return np.linalg.norm(w[:3]@a-w[3:]@b)**2
            result=minimize(objective,np.ones(6)/3,method='SLSQP',bounds=[(0,1)]*6,
                constraints=[{'type':'eq','fun':lambda w:w[:3].sum()-1},{'type':'eq','fun':lambda w:w[3:].sum()-1}],options={'ftol':1e-13,'maxiter':500})
            self.assertTrue(result.success);self.close(triangle_distance(a,b),math.sqrt(max(result.fun,0)),tol=2e-6)

    def test_20_tetra_separation_contact_overlap(self):
        t=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        self.assertEqual(tetra_relation(t,t+[2,0,0])[0],'separated')
        self.assertEqual(tetra_relation(t,t+[1,0,0])[0],'touching')
        self.assertEqual(tetra_relation(t,t+[.1,0,0])[0],'penetrating')
        self.assertEqual(tetra_relation(t,t)[0],'penetrating')

    def test_21_containment_detected(self):
        t=tetrahedra(Pose.identity())[0];small=t.mean(axis=0)+.2*(t-t.mean(axis=0))
        self.assertEqual(tetra_relation(t,small)[0],'penetrating')

    def test_22_SAT_against_independent_inball_LP_all_200_cell_pairs(self):
        # A shared positive-radius ball exists iff the interiors intersect.
        a=tetrahedra(Pose.identity())
        for cfg in arrangements():
            for x,y in product(a,tetrahedra(cfg.pose)):
                hs=halfspaces(x)+halfspaces(y)
                res=linprog([0,0,0,-1],A_ub=np.array([list(n)+[1.] for n,h in hs]),b_ub=np.array([h for n,h in hs]),bounds=[(None,None)]*4,method='highs')
                self.assertTrue(res.success)
                radius=res.x[3];expected='penetrating' if radius>1e-8 else 'separated' if radius< -1e-8 else 'touching'
                self.assertEqual(tetra_relation(x,y)[0],expected,msg=cfg.key)

    def test_23_triangle_distance_rigid_invariant(self):
        p=arrangements()[7].pose;a=OpenFan().corners(1);b=OpenFan().corners(2)+[.3,.2,.1]
        self.close(triangle_distance(a,b),triangle_distance(p.points(a),p.points(b)))

    def test_24_SAT_rigid_invariant(self):
        p=arrangements()[7].pose;a=tetrahedra(Pose.identity())[0];b=a+[.2,-.2,.3]
        self.assertEqual(tetra_relation(a,b)[0],tetra_relation(p.points(a),p.points(b))[0])

    def test_25_seam_match_has_opposing_normals_but_bulk_overlap(self):
        a=Pose.identity();b=arrangements()[0].pose
        self.close(port(a,1)['triangle'],port(b,2)['triangle'])
        self.close(port(a,1)['normal'],-port(b,2)['normal'])
        self.assertTrue(any(tetra_relation(x,y)[0]=='penetrating' for x,y in product(tetrahedra(a),tetrahedra(b))))

    def test_26_seam_gap_and_twist_keep_normals_and_plane_gap(self):
        for k in (1,2):
            m=pair_metrics(Pose.identity(),arrangements()[k].pose,1,2)
            self.close(m['normal_opposition'],1);self.close(m['triangle_distance'],.15)

    def test_27_support_clearance_exact(self):
        vv=np.array(list(OpenFan().vertices().values()))
        for key,n in [(3,OpenFan().normal(1)),(7,np.array([1,0,0]))]:
            b=arrangements()[key].pose;ww=b.points(vv)
            self.close((ww@n).min()-(vv@n).max(),.15)
            for x,y in product(tetrahedra(Pose.identity()),tetrahedra(b)):self.assertEqual(tetra_relation(x,y)[0],'separated')

    def test_28_outer_face_contact_has_no_bulk_penetration(self):
        for idx in (4,6):
            rel=[tetra_relation(x,y)[0] for x,y in product(tetrahedra(Pose.identity()),tetrahedra(arrangements()[idx].pose))]
            self.assertNotIn('penetrating',rel);self.assertIn('touching',rel)

    def test_29_outer_gap_all_cells_separated(self):
        b=arrangements()[5].pose
        for x,y in product(tetrahedra(Pose.identity()),tetrahedra(b)):self.assertEqual(tetra_relation(x,y)[0],'separated')

    def test_30_segment_clip_inside_crossing_and_tangent(self):
        t=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        self.assertIsNotNone(segment_interior_interval(np.array([-.1,.1,.1]),np.array([1.,.1,.1]),t))
        self.assertIsNone(segment_interior_interval(np.array([-1.,0,0]),np.array([2.,0,0]),t))
        self.assertIsNone(segment_interior_interval(np.array([-1.,2,0]),np.array([2.,2,0]),t))

    def test_31_zero_centroid_direction_not_invented(self):
        m=pair_metrics(Pose.identity(),arrangements()[0].pose,1,2)
        self.assertTrue(math.isnan(m['cos_A_toward_B']));self.assertFalse(m['facing_hemispheres'])
        self.assertEqual(m['straight_segment'],'zero-length: undefined')

    def test_32_exclusive_states_roles_not_all_edges(self):
        a=Pose.identity();b=arrangements()[1].pose
        metrics={(i,j):pair_metrics(a,b,i,j) for i,j in product((1,2),repeat=2)}
        body={'body_status':'separated'}
        states=[ordinary_state_routes(a,b,body,metrics,i,j) for i,j in product((1,2),repeat=2)]
        self.assertEqual(sum(s['role_compatible'] for s in states),2)
        self.assertTrue(all(s['exclusive_state'] for s in states))
        self.assertFalse(states[0]['geometric_centerline_pass']);self.assertFalse(states[3]['geometric_centerline_pass'])
        with self.assertRaises(ValueError):ordinary_state_routes(a,b,body,metrics,3,2)

    def test_33_penetration_disqualifies_local_candidate(self):
        a=Pose.identity();b=arrangements()[1].pose
        metrics={(i,j):pair_metrics(a,b,i,j) for i,j in product((1,2),repeat=2)}
        for i,j in product((1,2),repeat=2):self.assertFalse(ordinary_state_routes(a,b,{'body_status':'penetrating'},metrics,i,j)['geometric_centerline_pass'])

    def test_34_no_passing_screen_implies_no_unspecified_fluid_claim(self):
        # Exercise both directions of the purely Boolean screen explicitly.
        m={(1,2):dict(facing_hemispheres=True,straight_segment='clear')}
        s=ordinary_state_routes(None,None,{'body_status':'separated'},m,1,2)
        self.assertTrue(s['geometric_centerline_pass']);self.assertEqual(s['directed_candidate'],'A:F1 -> B:F2')
        m[(1,2)]['straight_segment']='blocked'
        self.assertFalse(ordinary_state_routes(None,None,{'body_status':'separated'},m,1,2)['geometric_centerline_pass'])

    def test_35_centroid_distance_not_surface_distance(self):
        t=OpenFan().corners(1);offset=t+[0,0,.1]
        self.assertGreater(np.linalg.norm(t.mean(axis=0)-offset.mean(axis=0)),triangle_distance(t,offset)+.05)

    def test_36_full_body_distance_and_cell_count(self):
        m,rel=body_metrics(Pose.identity(),arrangements()[5].pose)
        self.assertEqual(len(rel),25);self.assertEqual(m['body_status'],'separated');self.close(m['solid_distance'],.15)


if __name__=='__main__':unittest.main(verbosity=2)
