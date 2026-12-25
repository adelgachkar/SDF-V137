"""Projected triangular AB-heel witnesses and a vented thin-gap inertia bound.

Uses the existing open-five-tetrahedron geometry analytically, without importing
other tracks. u**m is an ASSUMED heel-flexure witness, not a selected SDF mode.
Only symmetric squeeze is computed. The common-motion fluid inertia, exterior
end correction, compressibility, closed-network spectrum and gravity are NOT.
"""
from functools import lru_cache
import math
from numbers import Real
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def _real(x,name,positive=False):
    if isinstance(x,(bool,np.bool_)) or not isinstance(x,Real):
        raise ValueError(name+' must be a finite real scalar')
    x=float(x)
    if not math.isfinite(x) or (positive and x<=0):raise ValueError('Invalid '+name)
    return x


def face_integrals(edge=1.,degree=2):
    edge=_real(edge,'edge',True)
    if not .001<=edge<=100 or isinstance(degree,bool) or degree not in (2,3):
        raise ValueError('Reference requires .001<=edge<=100 and degree 2 or 3')
    rho=math.sqrt(3)*edge/2
    delta=2*math.pi-5*math.acos(1/3);alpha=delta/2
    area=edge*rho/2
    pressure=2*area/((degree+1)*(degree+2))
    mass_fraction=2/((2*degree+1)*(2*degree+2))
    power=2*degree-4
    bending=degree**2*(degree-1)**2/rho**4*2*area/((power+1)*(power+2))
    return {'edge':edge,'degree':degree,'radial_height':rho,'delta':delta,
            'half_gap_angle':alpha,'area':area,'pressure_area':pressure,
            'mass_fraction':mass_fraction,'bending_per_plate_rigidity':bending,
            'critical_squeeze':2*rho*math.tan(alpha)}


def graph_geometry(u,edge=1.,degree=2,closure_fraction=0.):
    f=face_integrals(edge,degree);fraction=_real(closure_fraction,'closure fraction')
    if not -.2<=fraction<=.4:raise ValueError('Keep closure fraction in [-.2,.4]; no contact bypass')
    u=np.asarray(u,dtype=float)
    if not np.isfinite(u).all() or np.any(u<0) or np.any(u>1):raise ValueError('Require 0<=u<=1')
    a=f['half_gap_angle'];r=f['radial_height'];d=fraction*f['critical_squeeze']
    psi=u**degree;dp=degree*u**(degree-1)
    x=r*math.cos(a)*u+.5*d*math.sin(a)*psi
    xu=r*math.cos(a)+.5*d*math.sin(a)*dp
    gap=2*r*math.sin(a)*u-d*math.cos(a)*psi
    gd=-math.cos(a)*psi;xd_u=.5*math.sin(a)*dp
    # Exact pullback of the depth-averaged kinetic form on this graph family.
    au=gap/xu;az=gap*xu
    aud=gd/xu-gap*xd_u/xu**2
    azd=gd*xu+gap*xd_u
    # -partial_t(gap)|x * dx/du = rho*psi*d_dot; no frozen-edge derivative.
    source_pullback=r*psi
    return {'x':x,'x_u':xu,'gap':gap,'a_u':au,'a_z':az,
            'a_u_derivative':aud,'a_z_derivative':azd,
            'source_pullback':source_pullback,'squeeze':d,'face':f}


@lru_cache(maxsize=16)
def _mesh(edge,n,order):
    ids={};nodes=[];free=[]
    for i in range(n+1):
        for j in range(n-i+1):
            ids[i,j]=len(nodes);k=n-i-j
            nodes.append((i/n,edge*(j-k)/(2*n)))
            free.append(j!=0 and k!=0)  # outer two edges vented; AB natural
    triangles=[]
    for i in range(n):
        for j in range(n-i):
            triangles.append((ids[i,j],ids[i+1,j],ids[i,j+1]))
            if j<n-i-1:triangles.append((ids[i+1,j],ids[i+1,j+1],ids[i,j+1]))
    nodes=np.array(nodes);tri=np.array(triangles,dtype=int);v=nodes[tri]
    basis=np.concatenate((np.ones((*v.shape[:2],1)),v),axis=2)
    gradients=np.linalg.inv(basis)[:,1:,:].transpose(0,2,1)
    det=np.abs(np.linalg.det(v[:,1:,:]-v[:,:1,:]))
    q,w=leggauss(order);q=(q+1)/2;w=w/2
    bary=[];weights=[]
    for r,wr in zip(q,w):
        for s,ws in zip(q,w):
            bary.append((1-r,r*(1-s),r*s));weights.append(wr*ws*r)
    bary=np.array(bary);weights=np.array(weights)
    uq=v[:,:,0]@bary.T
    return nodes,tri,np.flatnonzero(free),gradients,det,bary,weights,uq


def solve_gap(edge=1.,degree=2,closure_fraction=0.,n=32,fluid_density=1.,
              boundary='vented',quadrature_order=4):
    f=face_integrals(edge,degree);density=_real(fluid_density,'fluid density',True)
    # Check geometry before allocating a mesh.
    graph_geometry(np.array([0.,.5,1.]),edge,degree,closure_fraction)
    if boundary=='sealed':
        raise ValueError('Sealed incompressible squeeze is incompatible with nonzero total wall flux; specify compressibility or actual ports. No mean subtraction.')
    if boundary!='vented':raise ValueError('Specify vented or sealed explicitly')
    if isinstance(n,bool) or not isinstance(n,int) or n not in (4,8,16,32,64):
        raise ValueError('Reference mesh n must be 4,8,16,32 or 64')
    if isinstance(quadrature_order,bool) or not isinstance(quadrature_order,int) or not 3<=quadrature_order<=8:
        raise ValueError('Quadrature order must be integer 3..8')
    nodes,tri,free,grad,det,bary,w,uq=_mesh(float(edge),n,quadrature_order)
    g=graph_geometry(uq,edge,degree,closure_fraction)
    integrate=lambda values:det*np.sum(w*values,axis=1)
    gu=grad[:,:,0];gz=grad[:,:,1]
    local=integrate(g['a_u'])[:,None,None]*gu[:,:,None]*gu[:,None,:]
    local+=integrate(g['a_z'])[:,None,None]*gz[:,:,None]*gz[:,None,:]
    local_d=integrate(g['a_u_derivative'])[:,None,None]*gu[:,:,None]*gu[:,None,:]
    local_d+=integrate(g['a_z_derivative'])[:,None,None]*gz[:,:,None]*gz[:,None,:]
    rhs_local=det[:,None]*((g['source_pullback']*w)@bary)
    rows=np.repeat(tri,3,axis=1).ravel();cols=np.tile(tri,(1,3)).ravel()
    shape=(len(nodes),len(nodes))
    a_full=coo_matrix((local.ravel(),(rows,cols)),shape=shape).tocsr()
    a=a_full[free][:,free]
    ad=coo_matrix((local_d.ravel(),(rows,cols)),shape=shape).tocsr()[free][:,free]
    rhs=np.zeros(len(nodes));np.add.at(rhs,tri.ravel(),rhs_local.ravel())
    b=rhs[free];phi=spsolve(a,b)
    if not np.isfinite(phi).all():raise RuntimeError('Nonfinite potential solution')
    residual=float(np.linalg.norm(a@phi-b)/np.linalg.norm(b))
    if residual>1e-9:raise RuntimeError('Potential solve residual exceeded 1e-9')
    mass=float(density*b@phi);md=float(-density*phi@(ad@phi))
    values=np.zeros(len(nodes));values[free]=phi
    # Velocity is -grad(chi)*d_dot for the positive-load potential chi solved here.
    boundary_nodes=np.setdiff1d(np.arange(len(nodes)),free)
    outflow=float(np.sum((rhs-a_full@values)[boundary_nodes]))
    return {'added_mass':mass,'mass_squeeze_derivative':md,
            'normalized_mass':mass/(density*edge**3),
            'log_mass_fraction_derivative':f['critical_squeeze']*md/mass,
            'relative_residual':residual,'dofs':len(free),'triangles':len(tri),
            'source_integral':float(rhs.sum()),'total_outflow':outflow,'pressure_area':f['pressure_area'],
            'squeeze':float(g['squeeze']),'face':f,'nodes':nodes,'elements':tri,
            'potential':values,'stiffness':a,'stiffness_derivative':ad,
            'free_potential':phi,'rhs':b,
            'squeeze_mass_matrix':mass*np.array([[1.,-1.],[-1.,1.]])}


def reference_demo():
    print('TRIANGULAR SHARED-GAP SQUEEZE COMPONENT; not full fluid/SDF/EM/gravity validation')
    for degree in (2,3):
        f=face_integrals(degree=degree)
        print('\nHeel degree:',degree,'pressure area:',f['pressure_area'],
              'solid mass fraction:',f['mass_fraction'])
        for fraction in (0.,.2):
            print('Closure fraction:',fraction)
            for n in (8,16,32,64):
                r=solve_gap(degree=degree,closure_fraction=fraction,n=n)
                print('n=%d dofs=%d M/(rho*a^3)=%.12g dlogM/df=%.12g residual=%.3g' %
                      (n,r['dofs'],r['normalized_mass'],r['log_mass_fraction_derivative'],r['relative_residual']))
    print('Vented outer edges are an explicit assumption, not ports inferred from ribbon area.')
    print('Common-motion inertia and exterior/end energy are NOT set physically to zero.')


if __name__=='__main__':reference_demo()
