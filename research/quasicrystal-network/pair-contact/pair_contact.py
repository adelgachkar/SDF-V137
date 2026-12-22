"""Rigid open-fan contact witnesses, NOT substrate packing or fluid dynamics.

Run from any directory: python3 -B <path>/pair_contact.py [--output-dir DIR]
Tests: python3 -B -m unittest discover -s <this directory> -p 'test_*.py' -v
Requires numpy, pandas, openpyxl, matplotlib (tests also scipy); imports the unchanged parent geometry.
All lengths are in ell; poses are proper SE(3). Reference faces remain undeformed.
Port arrows are declared normal conventions, not computed streamlines. Ordinary
one-open states are enumerated without suppressing the author's both-open transition.
"""
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
import argparse
import math
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tetrahedral_pair_geometry import OpenFan

TOL = 1e-9  # absolute distance in the normalized ell=1 coordinates


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-14:
        raise ValueError('zero direction')
    return v/n


def rotation(axis, angle):
    u = unit(axis)
    x,y,z = u
    K = np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])
    return np.eye(3) + math.sin(angle)*K + (1-math.cos(angle))*(K@K)


@dataclass
class Pose:
    R: np.ndarray
    t: np.ndarray

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=float)
        self.t = np.asarray(self.t, dtype=float)
        if self.R.shape != (3,3) or self.t.shape != (3,) or not np.all(np.isfinite(self.R)) or not np.all(np.isfinite(self.t)):
            raise ValueError('finite 3x3 rotation and 3-vector translation required')
        if not np.allclose(self.R.T@self.R, np.eye(3), atol=1e-12, rtol=0) or abs(np.linalg.det(self.R)-1)>1e-12:
            raise ValueError('proper orthogonal rotation required; reflections forbidden')

    @classmethod
    def identity(cls):
        return cls(np.eye(3), np.zeros(3))

    def points(self, p):
        return np.asarray(p)@self.R.T+self.t

    def vectors(self, v):
        return np.asarray(v)@self.R.T

    def then(self, after):
        return Pose(after.R@self.R, after.R@self.t+after.t)


def vertices(pose, fan=None):
    fan = fan or OpenFan()
    return {k:pose.points(v) for k,v in fan.vertices().items()}


def tetrahedra(pose):
    f = OpenFan(); v = vertices(pose, f)
    return [np.array([v[k] for k in cell]) for cell in f.cells]


def boundary(pose):
    f=OpenFan(); v=vertices(pose,f); _, fs=f.incidence()
    return [(names,np.array([v[k] for k in names])) for names,count in fs.items() if count==1]


def port(pose, side, hinge='unspecified'):
    f=OpenFan(); tri=pose.points(f.corners(side)); tip='C0' if side==1 else 'C5'
    edges={'AB':(tri[0],tri[1]),'AC':(tri[0],tri[2]),'BC':(tri[1],tri[2])}
    if hinge not in ('unspecified',*edges):
        raise ValueError('hinge must be unspecified, AB, AC or BC')
    return dict(triangle=tri, center=tri.mean(axis=0), normal=pose.vectors(f.normal(side)),
                cluster_axis=pose.vectors([0.,0.,1.]), edges=edges, tip=tip,
                hinge_direction=None if hinge=='unspecified' else unit(edges[hinge][1]-edges[hinge][0]))


def closest_point_triangle(p, tri):
    """Ericson Voronoi-region formula for a nondegenerate closed triangle."""
    a,b,c=tri; ab=b-a; ac=c-a; ap=p-a
    d1=ab@ap; d2=ac@ap
    if d1<=0 and d2<=0:return a.copy()
    bp=p-b; d3=ab@bp; d4=ac@bp
    if d3>=0 and d4<=d3:return b.copy()
    vc=d1*d4-d3*d2
    if vc<=0 and d1>=0 and d3<=0:return a+(d1/(d1-d3))*ab
    cp=p-c; d5=ab@cp; d6=ac@cp
    if d6>=0 and d5<=d6:return c.copy()
    vb=d5*d2-d1*d6
    if vb<=0 and d2>=0 and d6<=0:return a+(d2/(d2-d6))*ac
    va=d3*d6-d5*d4
    if va<=0 and d4-d3>=0 and d5-d6>=0:return b+(d4-d3)/(d4-d3+d5-d6)*(c-b)
    denom=1/(va+vb+vc)
    return a+vb*denom*ab+vc*denom*ac


def segment_distance(p0,p1,q0,q1):
    """Minimum over two bounded segments, including degenerate segments."""
    u=p1-p0; v=q1-q0; w=p0-q0
    a=u@u; b=u@v; c=v@v; d=u@w; e=v@w
    candidates=[]
    if a<1e-28 and c<1e-28:return float(np.linalg.norm(w))
    if a>1e-28:
        for t in (0.,1.):
            s=np.clip((b*t-d)/a,0,1); candidates.append(np.linalg.norm(w+s*u-t*v))
    if c>1e-28:
        for s in (0.,1.):
            t=np.clip((b*s+e)/c,0,1); candidates.append(np.linalg.norm(w+s*u-t*v))
    det=a*c-b*b
    if det>1e-14*a*c:
        s=(b*e-c*d)/det; t=(a*e-b*d)/det
        if 0<=s<=1 and 0<=t<=1:candidates.append(np.linalg.norm(w+s*u-t*v))
    return float(min(candidates))


def segment_hits_triangle(p,q,tri,tol=TOL):
    a,b,c=tri; n=unit(np.cross(b-a,c-a)); d=q-p; den=n@d
    if abs(den)<1e-14:return False  # coplanar cases handled by distance candidates
    t=(n@(a-p))/den
    if t < -tol or t>1+tol:return False
    x=p+np.clip(t,0,1)*d
    return np.linalg.norm(x-closest_point_triangle(x,tri))<=tol


def triangle_distance(a,b):
    edges=list(combinations(range(3),2))
    if any(segment_hits_triangle(a[i],a[j],b) or segment_hits_triangle(b[i],b[j],a) for i,j in edges):return 0.
    ds=[np.linalg.norm(p-closest_point_triangle(p,b)) for p in a]
    ds += [np.linalg.norm(p-closest_point_triangle(p,a)) for p in b]
    ds += [segment_distance(a[i],a[j],b[k],b[l]) for (i,j),(k,l) in product(edges,repeat=2)]
    return float(min(ds))


def halfspaces(tet):
    """Outward unit normals and offsets: interior satisfies n.x <= h."""
    out=[]
    for missing in range(4):
        face=np.delete(tet,missing,axis=0); a,b,c=face
        n=unit(np.cross(b-a,c-a))
        if n@(tet[missing]-a)>0:n=-n
        out.append((n,float(n@a)))
    return out


def tetra_relation(a,b,tol=TOL):
    """Convex-polytope SAT: face normals AND all 6x6 edge cross products.

    margin is minimum normalized projection overlap. Negative certifies a
    separating axis; it is NOT the Euclidean distance or a penetration volume.
    """
    edges=list(combinations(range(4),2))
    axes=[n for n,h in halfspaces(a)]+[n for n,h in halfspaces(b)]
    axes += [np.cross(a[j]-a[i],b[l]-b[k]) for (i,j),(k,l) in product(edges,repeat=2)]
    margin=float('inf')
    for ax in axes:
        if np.linalg.norm(ax)<1e-12:continue
        ax=unit(ax); pa=a@ax; pb=b@ax
        overlap=min(pa.max(),pb.max())-max(pa.min(),pb.min())
        margin=min(margin,float(overlap))
    return ('separated' if margin < -tol else 'penetrating' if margin>tol else 'touching'),margin


def segment_interior_interval(p,q,tet,tol=TOL):
    """Clip segment to the strict (tol-eroded) tetrahedron interior."""
    lo=0.; hi=1.; d=q-p
    for n,h in halfspaces(tet):
        numerator=h-tol-n@p; denominator=n@d
        if abs(denominator)<1e-14:
            if numerator<0:return None
        elif denominator>0:hi=min(hi,numerator/denominator)
        else:lo=max(lo,numerator/denominator)
        if hi<=lo:return None
    return (lo,hi) if hi-lo>1e-10 else None


def alignment(source, target, gap=0., twist=0.):
    """Map ordered triangles by proper rotation; optional twist about target normal.

    source and target must be congruent, identically ordered triangles.
    """
    def frame(t):
        e=unit(t[1]-t[0]); n=unit(np.cross(e,t[2]-t[0])); return np.column_stack([e,np.cross(n,e),n])
    R=frame(target)@frame(source).T
    c=target.mean(axis=0); R=rotation(unit(np.cross(target[1]-target[0],target[2]-target[0])),twist)@R
    return Pose(R,c-R@source.mean(axis=0)+np.asarray(gap))


def support_gap_pose(R, direction, gap):
    """Translate along direction until support planes have declared positive gap."""
    n=unit(direction); vv=np.array(list(OpenFan().vertices().values()))
    shift=(vv@n).max()-((vv@R.T)@n).min()+gap
    return Pose(R,shift*n)


@dataclass
class Arrangement:
    key: str
    label: str
    pose: Pose
    focus: tuple
    definition: str


def arrangements():
    f=OpenFan(); I=Pose.identity(); n=port(I,1)['normal']
    seam=alignment(f.corners(2),f.corners(1))
    # Exterior face is a global hull support face, not a cavity aperture.
    v=f.vertices(); face=np.array([v[k] for k in ('A','C1','C2')])
    outer_target=face[[1,0,2]]
    outer=alignment(face,outer_target)
    no=unit(np.cross(face[1]-face[0],face[2]-face[0]))
    if no@(v['B']-face[0])>0:no=-no
    out_twist=rotation(no,math.pi/3)@outer.R
    co=face.mean(axis=0)
    skew=rotation([0,0,1],math.radians(35))@rotation([0,1,0],math.radians(55))
    return [
        Arrangement('C01','Seam match',seam,(1,2),'F2_B -> F1_A, matched vertices; zero centroid gap'),
        Arrangement('C02','Seam gap',Pose(seam.R,seam.t+.15*n),(1,2),'C01 + 0.15 ell n_A1'),
        Arrangement('C03','Seam twist',alignment(f.corners(2),f.corners(1),.15*n,math.pi/3),(1,2),'C02 with 60 deg twist around face normal'),
        Arrangement('C04','Seam support-clear',support_gap_pose(seam.R,n,.15),(1,2),'C01 rotation; support-plane separation 0.15 ell along n_A1'),
        Arrangement('C05','Outer face contact',outer,(1,2),'[A C1 C2]_B -> [C1 A C2]_A; hull-face contact'),
        Arrangement('C06','Outer face gap',Pose(outer.R,outer.t+.15*no),(1,2),'C05 + 0.15 ell outward hull normal'),
        Arrangement('C07','Outer face twist',Pose(out_twist,co-out_twist@co),(1,2),'C05 twisted 60 deg about outward hull normal at centroid'),
        Arrangement('C08','Skew support-clear',support_gap_pose(skew,[1,0,0],.15),(1,2),'Rz(35 deg) Ry(55 deg); x support-plane gap 0.15 ell'),
    ]


def body_metrics(a,b):
    ta=tetrahedra(a); tb=tetrahedra(b)
    rel=[(i+1,j+1,*tetra_relation(x,y)) for i,x in enumerate(ta) for j,y in enumerate(tb)]
    penetrating=[(i,j) for i,j,s,m in rel if s=='penetrating']
    touching=[(i,j) for i,j,s,m in rel if s=='touching']
    # The fan is nonconvex: do NOT replace the union by a convex hull.
    surface_pairs=[(triangle_distance(x,y),nx,ny) for nx,x in boundary(a) for ny,y in boundary(b)]
    bd,nearest_a,nearest_b=min(surface_pairs,key=lambda r:r[0])
    return dict(body_status='penetrating' if penetrating else 'touching' if touching else 'separated',
                penetrating_pairs=len(penetrating), touching_pairs=len(touching),
                boundary_distance=bd, solid_distance=0. if penetrating or touching else bd,
                nearest_surface_A=' '.join(nearest_a), nearest_surface_B=' '.join(nearest_b),
                zero_distance_boundary_pairs=sum(d<=TOL for d,_,_ in surface_pairs),
                penetration_cells='; '.join(f'T{i}_A/T{j}_B' for i,j in penetrating)), rel


def pair_metrics(a,b,i,j):
    p=port(a,i); q=port(b,j); d=q['center']-p['center']; length=np.linalg.norm(d)
    opposite=-float(p['normal']@q['normal'])
    if length>TOL:
        direction=d/length
        facing_a=float(p['normal']@direction); facing_b=float(q['normal']@(-direction))
        blockers=[f'{u}:T{k+1}' for u,pose in [('A',a),('B',b)] for k,t in enumerate(tetrahedra(pose)) if segment_interior_interval(p['center'],q['center'],t) is not None]
        faces= facing_a>TOL and facing_b>TOL
        ray='clear' if not blockers else 'blocked'
    else:
        facing_a=facing_b=float('nan'); blockers=[]; faces=False; ray='zero-length: undefined'
    return dict(face_A=f'F{i}',face_B=f'F{j}', triangle_distance=triangle_distance(p['triangle'],q['triangle']),
                centroid_distance=float(length), normal_opposition=opposite,
                cos_A_toward_B=facing_a, cos_B_toward_A=facing_b,
                facing_hemispheres=bool(faces), straight_segment=ray, blockers='; '.join(blockers),
                normal_aligned=bool(opposite>1-1e-9))


def ordinary_state_routes(a,b,body,metrics,active_a,active_b):
    """Only a geometric straight-centerline screen; NOT fluid feasibility.

    Open F1 is assigned output, open F2 input as in section M. No area, angular
    opening, pressure, timing, contact impulse, seal or channel law is assigned.
    """
    if active_a not in (1,2) or active_b not in (1,2):raise ValueError('ordinary states have exactly one active face per fan')
    m=metrics[(active_a,active_b)]
    role=active_a!=active_b
    direction='A:F1 -> B:F2' if (active_a,active_b)==(1,2) else 'B:F1 -> A:F2' if role else 'none (same role)'
    passed=role and body['body_status']!='penetrating' and m['facing_hemispheres'] and m['straight_segment']=='clear'
    return dict(active_A=f'F{active_a}',active_B=f'F{active_b}',exclusive_state=True,
                role_compatible=role,directed_candidate=direction,geometric_centerline_pass=bool(passed),
                body_status=body['body_status'],facing_hemispheres=m['facing_hemispheres'],
                straight_segment=m['straight_segment'])


def collect(hinges=('unspecified','unspecified')):
    summaries=[]; pairs=[]; states=[]; frames=[]; cells=[]
    I=Pose.identity()
    for config in arrangements():
        b=config.pose; body,rels=body_metrics(I,b)
        summary=dict(case=config.key,label=config.label,definition=config.definition,**body)
        summary.update({f'R{r+1}{c+1}':float(b.R[r,c]) for r,c in product(range(3),repeat=2)})
        summary.update({f't_{x}':float(b.t[k]) for k,x in enumerate('xyz')})
        summary['axis_angle_deg']=math.degrees(math.acos(np.clip(abs(b.R[2,2]),-1,1)))
        metrics={(i,j):pair_metrics(I,b,i,j) for i,j in product((1,2),repeat=2)}
        for m in metrics.values():pairs.append(dict(case=config.key,**m))
        for i,j in product((1,2),repeat=2):states.append(dict(case=config.key,**ordinary_state_routes(I,b,body,metrics,i,j)))
        summary['centerline_routes']=sum(s['geometric_centerline_pass'] for s in states if s['case']==config.key)
        summaries.append(summary)
        cells.extend(dict(case=config.key,T_A=i,T_B=j,status=s,SAT_projection_margin=m) for i,j,s,m in rels)
        for label,pose in [('A',I),('B',b)]:
            for side in (1,2):
                p=port(pose,side,hinges[side-1]); row=dict(case=config.key,unit=label,face=f'F{side}',host=f'T{1 if side==1 else 5}',cavity=f'Omega{1 if side==1 else 5}',third_vertex=p['tip'],hinge=hinges[side-1])
                vecs={'center':p['center'],'normal_out':p['normal'],'role_direction':p['normal'] if side==1 else -p['normal'],'cluster_axis_B_to_A':p['cluster_axis']}
                for edge,(v,w) in p['edges'].items():vecs[f'edge_{edge}_start']=v;vecs[f'edge_{edge}_direction']=unit(w-v)
                vecs['selected_hinge_direction']=np.full(3,np.nan) if p['hinge_direction'] is None else p['hinge_direction']
                for name,vec in vecs.items():row.update({name+'_'+ax:float(vec[k]) for k,ax in enumerate('xyz')})
                frames.append(row)
    return summaries,pairs,states,frames,cells


def plot_arrangements(output, summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig=plt.figure(figsize=(18,18),facecolor='white')
    for index,cfg in enumerate(arrangements()):
        ax=fig.add_subplot(4,2,index+1,projection='3d'); all_points=[]; callouts=[]
        for name,pose,color in [('U_A',Pose.identity(),'#2379a4'),('U_B',cfg.pose,'#ce7136')]:
            vv=vertices(pose); points=np.array(list(vv.values()));all_points.extend(points)
            faces=[t for names,t in boundary(pose)]
            ax.add_collection3d(Poly3DCollection(faces,facecolors=color,edgecolors=color,alpha=.085,linewidths=.45))
            origin=pose.points([0,0,0]); ax.text(*origin,name,color=color,fontsize=9,fontweight='bold')
            axis=pose.points([[0,0,-.65],[0,0,.65]])
            ax.plot(*axis.T,color=color,linestyle='--',linewidth=1)
            ax.text(*axis[1],f'{name}: AB',fontsize=6,color=color)
            for side,fc in [(1,'#008c86'),(2,'#d99616')]:
                p=port(pose,side)
                ax.add_collection3d(Poly3DCollection([p['triangle']],facecolors=fc,edgecolors=fc,alpha=.58,linewidths=1.1))
                c=p['center'];n=p['normal']; ax.quiver(*c,*(.24*n),color=fc,arrow_length_ratio=.25,linewidth=1.1)
                # Fixed screen-space callouts remain distinct at coincident ports.
                slot=(.02 if name=='U_A' else .70, .79 if side==1 else .15)
                callouts.append((c,slot,f'{name}.F{side} / n{side}',fc,name))
            # Only label host envelopes, never equate these to actual cavity volumes.
            for k,t in enumerate(tetrahedra(pose)):
                c=t.mean(axis=0);ax.text(*c,f'T{k+1}',fontsize=5,color=color,alpha=.85)
        pts=np.array(all_points);mid=(pts.max(axis=0)+pts.min(axis=0))/2;half=max(np.ptp(pts,axis=0))*.55
        ax.set_xlim(mid[0]-half,mid[0]+half);ax.set_ylim(mid[1]-half,mid[1]+half);ax.set_zlim(mid[2]-half,mid[2]+half)
        ax.set_box_aspect((1,1,1));ax.view_init(elev=27,azim=-57)
        from mpl_toolkits.mplot3d import proj3d
        for c,slot,label,fc,name in callouts:
            px,py,_=proj3d.proj_transform(*c,ax.get_proj())
            ax.annotate(label,xy=(px,py),xycoords='data',xytext=slot,textcoords='axes fraction',
                        fontsize=8,color=fc,fontweight='bold',
                        bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1),
                        arrowprops=dict(arrowstyle='-',color=fc,lw=.7,linestyle='-' if name=='U_A' else ':'))
        ax.set_xlabel('x / ell',fontsize=7);ax.set_ylabel('y / ell',fontsize=7);ax.set_zlabel('z / ell',fontsize=7)
        ax.grid(False)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):axis.set_pane_color((1,1,1,0))
        from matplotlib.ticker import MaxNLocator
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):axis.set_major_locator(MaxNLocator(3))
        row=summaries[index]
        ax.tick_params(labelsize=6);ax.set_title(f"{cfg.key} | {cfg.label}\n{row['body_status']} | min surface distance = {row['boundary_distance']:.4f} ell",fontsize=10,loc='left')
    fig.suptitle('Two open five-tetrahedron fans | declared rigid geometric witnesses',fontsize=17,y=.987)
    fig.text(.5,.012,'F1 (T1 / Omega1): output-normal convention; F2 (T5 / Omega5): input = -normal.\nDashed AB: cluster axis, NOT an imposed hinge. T1...T5 are host envelopes; cavity shapes unspecified. No packing or flow law.',ha='center',fontsize=10)
    fig.subplots_adjust(top=.956,bottom=.06,hspace=.17,wspace=.03)
    fig.savefig(output,dpi=190);plt.close(fig)


def export(output_dir,hinges=('unspecified','unspecified')):
    import pandas as pd
    from openpyxl.styles import Alignment, Font, PatternFill
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    tables=collect(hinges)
    notes=[('Scope','Rigid geometric witnesses only; no substrate packing, fluid law or cavity-volume assignment.'),
           ('Scale','ell = 1. All distances normalized by ell; angles in degrees. A pose is identity; B pose is in Cases.'),
           ('Tolerance',f'{TOL} ell distance; near-parallel axis cutoff 1e-12; SAT is numerical, not exact certification.'),
           ('Cases','8 declared poses; neither search for nor evidence of actual substrate packing.'),
           ('Bulk','25 tetrahedron pairs per case, SAT face normals plus edge cross-products. Positive-volume overlap => penetrating.'),
           ('Distances','Triangle distances use vertices, edges and edge-plane crossing. Boundary distance can be zero during penetration.'),
           ('Normals','Outward from T1 for F1 and T5 for F2. F1 output = n1; F2 intake = -n2; directions are conventions only.'),
           ('Hinge','Default unspecified. AB/AC/BC vectors are candidate edges, not inferred hinge selections. AB B->A axis differs from edge A->B.'),
           ('One-open','Exactly one active label per unit in each of four ordinary states; closed face has no assigned flow. No opening amplitude is prescribed.'),
           ('Transition','Both-open tipping/contact transition is outside this ordinary-state enumeration, not prohibited by it.'),
           ('Screen','geometric_centerline_pass requires opposite functional roles, no bulk penetration, facing hemispheres, and no tetrahedron interior along centroid segment.'),
           ('Limit','A failed centerline screen does NOT exclude a bent/edge/field path; a passed screen does NOT prove finite aperture, fluid transfer, seal or dynamic cycle.'),
           ('Zero length','At coincident centers, ray direction and centerline screen are undefined/false, never a successful transfer.'),
           ('Cavities','Omega_i retained as identities inside hosts; actual occupied regions, walls and channels unspecified. Solid-host obstruction is a declared envelope screen.'),
           ('Input code','../tetrahedral_pair_geometry.py: OpenFan; unchanged.'),
           ('Input text','../quasicrystal_network_review_fa.md, section M (م1...م10).'),
           ('Input image','../tetrahedral_cavity_port_nomenclature.png, labels only; unfolded layout not a metric embedding.'),
           ('Reproduce','python3 -B pair_contact.py; python3 -B -m unittest discover -s . -p "test_pair_contact.py" -v'),
           ('Headings','Frames: world-frame centers, outward normals, role directions, axis and candidate edge directions. Blank selected hinge means unspecified.'),
           ('SAT margin','Minimum signed projection overlap, NOT Euclidean distance, penetration depth or overlap volume.')]
    fa_rows=[
        ('ماهیت نتیجه','این هشت آرایش، شاهد هندسیِ اعلام‌شده‌اند، نه کشف بسته‌بندی واقعی بستر. تماس و تداخل نسبت به پوش تتراهدرونی مرجع سنجیده شده است.'),
        ('نتیجهٔ تماس','C01 تا C03 با وجود مقابل‌بودن نرمال‌های منتخب، تداخل حجمیِ پوش دارند. C05 و C07 تماسِ وجه بیرونی بدون تداخل حجمی دارند.'),
        ('نتیجهٔ فاصله','C04 و C06 فاصلهٔ کمینهٔ ۰٫۱۵ طول یال دارند؛ در C08 فاصلهٔ صفحه‌های تکیه‌گاه ۰٫۱۵ است اما فاصلهٔ واقعی سطح‌ها حدود ۰٫۳۲۲۶۵۸ است.'),
        ('درگاه و نوبت','در هر واحد، F1 خروجی و F2 ورودی برچسب خورده است. چهار ترکیب نوبت عادی شمرده شده؛ فقط F1/F2 و F2/F1 از نظر نقش مکمل‌اند.'),
        ('مسیر مستقیم','در هیچ‌یک از این هشت آرایش، پاره‌خط مرکز تا مرکز همهٔ غربال‌های هندسی را نمی‌گذراند. این نتیجه دربارهٔ مسیر خمیده، لبه‌ای یا اتصال میدانی حکم نمی‌دهد.'),
        ('قید یک‌کفه‌باز','فقط نوبت‌های عادی با یک وجه فعال در هر واحد جدول شده‌اند. دامنه و سطح واقعی بازشدگی تعیین نشده؛ گذرِ هر دو باز حذف یا ممنوع نشده است.'),
        ('لولا','هیچ لولایی از تصویر تحمیل نشده است. محور خوشه از B به A، سه راستای نامزد AB و AC و BC و نرمال هر وجه در Local_frames آمده‌اند؛ لولای منتخب پیش‌فرض نامعین است.'),
        ('محفظه‌ها','هویت Omega1 تا Omega5 محفوظ است؛ فقط پوشِ میزبان‌های T1 تا T5 رسم شده است. شکل و حجم واقعی کاواک، ضخامت دیوار و کانال‌ها مشخص نشده‌اند.'),
        ('راهنمای جدول','Cases: تبدیلات صلب و خلاصهٔ تماس؛ Port_pairs: ۳۲ جفت وجه؛ Ordinary_states: ۳۲ حالت نوبت؛ Local_frames: ۳۲ چارچوب؛ Cell_pairs: هر ۲۰۰ جفت تتراهدرون.'),
        ('راهنمای بردار','مولفه‌های مرکز، نرمال، جهت قراردادی دریافت/تخلیه و لبه‌ها در دستگاه جهانی‌اند. جهت دریافت F2 منفی نرمال بیرونی آن است، نه پیش‌بینی سرعت سیال.'),
        ('حالت هم‌نهشت','در فاصلهٔ صفر مراکز، راستای پاره‌خط تعریف ندارد؛ برنامه برای آن مسیر موفق نمی‌سازد. فاصلهٔ سطح صفر نیز لزوماً به معنی تماسِ بدون تداخل نیست.'),
        ('قانون اختراع‌نشده','هیچ قانون تماس، فشار، دبی، بازشدگی، ضربه، آب‌بندی یا تحول فاز در این کار تعیین نشده است. رد یا قبولِ غربال مستقیم فقط نتیجهٔ هندسیِ مشروط است.'),
        ('بازتولید','از پوشهٔ pair-contact: python3 -B pair_contact.py ؛ آزمون: python3 -B -m unittest discover -s . -p test_pair_contact.py -v'),
        ('آزمون مستقل','۳۶ آزمون تازه؛ شامل مقایسهٔ SAT با برنامه‌ریزی خطیِ کرهٔ مشترک برای ۲۰۰ جفت و مقایسهٔ فاصلهٔ مثلث با بهینه‌سازی محدب مستقل. حدود عددی در Definitions آمده‌اند.'),
    ]
    with pd.ExcelWriter(output_dir/'pair_contact_arrangements.xlsx',engine='openpyxl') as writer:
        pd.DataFrame(fa_rows,columns=['موضوع','تفسیر و دامنه']).to_excel(writer,sheet_name='راهنما',index=False)
        writer.book['راهنما'].sheet_view.rightToLeft=True
        for name,data in zip(['Cases','Port_pairs','Ordinary_states','Local_frames','Cell_pairs'],tables):pd.DataFrame(data).to_excel(writer,sheet_name=name,index=False)
        pd.DataFrame(notes,columns=['Item','Definition']).to_excel(writer,sheet_name='Definitions',index=False)
        for ws in writer.book:
            ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions;ws.row_dimensions[1].height=32
            for number in range(2,ws.max_row+1):ws.row_dimensions[number].height=42 if ws.title in ('Cases','Definitions') else 28
            for cell in ws[1]:cell.font=Font(name='Arial',bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='24485E')
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.font=Font(name='Arial',size=10);cell.alignment=Alignment(vertical='top',wrap_text=True)
                    if isinstance(cell.value,float):cell.number_format='0.000000000'
            for col in ws.columns:
                letter=col[0].column_letter;ws.column_dimensions[letter].width=min(44,max(15,len(str(col[0].value))+2))
        writer.book['Definitions'].column_dimensions['B'].width=110
        writer.book['راهنما'].column_dimensions['A'].width=25
        writer.book['راهنما'].column_dimensions['B'].width=110
        for row in writer.book['راهنما'].iter_rows(min_row=2):
            writer.book['راهنما'].row_dimensions[row[0].row].height=50
    plot_arrangements(output_dir/'pair_contact_labelled.png',tables[0])
    for row in tables[0]:print(row['case'],row['body_status'],'penetrating pairs',row['penetrating_pairs'],'surface gap',f"{row['boundary_distance']:.12g}",'centerline routes',row['centerline_routes'])
    return tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default=str(HERE))
    parser.add_argument('--hinge-f1',choices=['unspecified','AB','AC','BC'],default='unspecified',help='Explicit reporting choice only; no flap motion or fluid law follows.')
    parser.add_argument('--hinge-f2',choices=['unspecified','AB','AC','BC'],default='unspecified')
    args=parser.parse_args();export(args.output_dir,(args.hinge_f1,args.hinge_f2))


if __name__=='__main__':main()
