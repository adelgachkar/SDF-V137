"""Moving material-volume and UNIFORM-pressure work diagnostic, not a wave solver.

The gap uses the existing triangular heel witnesses. Each assumed receiver has
volume A_e times its moving projected-edge arclength, with an ideal zero-volume
junction. This is declared reduced geometry, NOT extracted SDF cavity anatomy.
Only the volume/uniform-pressure sector is derived. No nonuniform acoustic
coupling, material-frame inertia, valve cycle or phase state is replaced here.
"""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
import triangular_gap_added_mass as base


def edge_kinematics(u,edge=1.,degree=2,closure_fraction=0.):
    g=base.graph_geometry(u,edge,degree,closure_fraction)
    u=np.asarray(u,dtype=float);a=g['face']['half_gap_angle']
    psi=u**degree;dp=degree*u**(degree-1)
    xd=.5*math.sin(a)*psi;xud=.5*math.sin(a)*dp
    gd=-math.cos(a)*psi;xu=g['x_u']
    ell=np.sqrt(xu*xu+(edge/2)**2)
    ell_d=xu*xud/ell
    ell_dd=(edge/2)**2*xud*xud/ell**3
    return {**g,'x_d':xd,'x_ud':xud,'g_d':gd,
            'arc_density':ell,'arc_derivative':ell_d,'arc_second_derivative':ell_dd}


def volume_budget(edge=1.,degree=2,closure_fraction=0.,receiver_areas=None,quadrature_order=12):
    f=base.face_integrals(edge,degree)
    base.graph_geometry(0.,edge,degree,closure_fraction)  # domain checks before work
    if isinstance(quadrature_order,bool) or not isinstance(quadrature_order,int) or not 8<=quadrature_order<=32:
        raise ValueError('Quadrature order must be integer 8..32')
    areas=np.asarray((.01*edge**2,.01*edge**2) if receiver_areas is None else receiver_areas,dtype=float)
    if areas.shape!=(2,) or not np.isfinite(areas).all() or np.any(areas<=0):
        raise ValueError('Two finite positive receiver areas required')
    q,w=leggauss(quadrature_order);u=(q+1)/2;w=w/2
    g=edge_kinematics(u,edge,degree,closure_fraction)
    d=float(g['squeeze']);r=f['radial_height'];alpha=f['half_gap_angle']
    sa=math.sin(alpha);ca=math.cos(alpha);m=degree
    # Exact polynomial volume of the MOVING projected gap, not a frozen cut.
    gap=edge*r*r*sa*ca/3+edge*r*d*(m*sa*sa-ca*ca)/((m+1)*(m+2))-edge*d*d*sa*ca/(4*(2*m+1))
    gap_d=edge*r*(m*sa*sa-ca*ca)/((m+1)*(m+2))-edge*d*sa*ca/(2*(2*m+1))
    gap_dd=-edge*sa*ca/(2*(2*m+1))
    gap_quadrature=float(np.sum(w*edge*(1-u)*g['gap']*g['x_u']))
    length=float(w@g['arc_density']);length_d=float(w@g['arc_derivative']);length_dd=float(w@g['arc_second_derivative'])
    receivers=areas*length;receivers_d=areas*length_d;receivers_dd=areas*length_dd
    # Each of the two sloped boundaries has n_u ds = (edge/2) du.
    sweep=float(edge*np.sum(w*g['gap']*g['x_d']))
    sweep_d=float(edge*np.sum(w*g['g_d']*g['x_d']))
    wall=f['pressure_area']
    total=gap+float(receivers.sum());total_d=gap_d+float(receivers_d.sum())
    total_dd=gap_dd+float(receivers_dd.sum())
    identity=wall-(-gap_d+sweep)
    if abs(identity)>1e-11*edge**2:raise RuntimeError('Moving-boundary Reynolds identity failed')
    if total<=0 or not math.isfinite(total):raise RuntimeError('Unresolved positive volume')
    return {'edge':edge,'degree':degree,'closure_fraction':closure_fraction,'squeeze':d,
            'face':f,'receiver_areas':areas,'receiver_length':length,
            'receiver_length_derivative':length_d,'receiver_length_second_derivative':length_dd,
            'gap_volume':gap,'gap_volume_quadrature':gap_quadrature,
            'gap_volume_derivative':gap_d,'gap_volume_second_derivative':gap_dd,
            'receiver_volumes':receivers,'receiver_volume_derivatives':receivers_d,
            'receiver_volume_second_derivatives':receivers_dd,
            'total_volume':total,'total_volume_derivative':total_d,'total_volume_second_derivative':total_dd,
            'eulerian_wall_flux':wall,'projected_boundary_sweep':sweep,
            'boundary_sweep_derivative':sweep_d,'net_compression_area':-total_d,
            'net_compression_area_derivative':-total_dd,'reynolds_residual':identity}


def pressure_work(budget,pressure,squeeze_rate):
    p=base._real(pressure,'uniform pressure');rate=base._real(squeeze_rate,'squeeze rate')
    reaction=p*budget['net_compression_area']
    into_fluid=reaction*rate
    return {'fluid_reaction':reaction,'power_into_fluid':into_fluid,
            'power_on_body':-into_fluid,
            'omitted_geometry_power':p*(budget['eulerian_wall_flux']-budget['net_compression_area'])*rate,
            'net_compression_rate':budget['net_compression_area']*rate}


def uniform_bulk_witness(budget,reference_volume,bulk_modulus=1.):
    """Uniform thermodynamic work witness; NOT a replacement of the wave states.

    Constant positive bulk modulus B: p=-B log(V/Vref), U_V=-p.
    U is defined for the declared total material volume. This is a different,
    explicitly compressible uniform limit, not the old incompressible-gap PDE.
    """
    ref=base._real(reference_volume,'reference volume',True)
    bulk=base._real(bulk_modulus,'bulk modulus',True)
    volume=budget['total_volume'];t=(volume-ref)/ref
    logarithm=math.log1p(t)
    if abs(t)<1e-4:
        shape=sum((-1.)**k*t**k/(k*(k-1)) for k in range(2,15))
    else:shape=(1+t)*logarithm-t
    energy=bulk*ref*shape;pressure=-bulk*logarithm
    vd=budget['total_volume_derivative'];vdd=budget['total_volume_second_derivative']
    reaction=-pressure*vd
    tangent=bulk*vd*vd/volume-pressure*vdd
    return {'energy':energy,'pressure':pressure,'reaction':reaction,
            'tangent_stiffness':tangent,'reference_volume':ref,'bulk_modulus':bulk}


def reference_demo():
    print('MOVING MATERIAL VOLUME AND UNIFORM WORK ONLY; not actual SDF cavity/wave validation')
    for degree in (2,3):
        ref=volume_budget(degree=degree)['total_volume']
        for fraction in (0.,.2):
            b=volume_budget(degree=degree,closure_fraction=fraction)
            e=uniform_bulk_witness(b,ref)
            print('m=%d f=%.1f Vgap=%.12g Vreceivers=%.12g Vtotal=%.12g' %
                  (degree,fraction,b['gap_volume'],sum(b['receiver_volumes']),b['total_volume']))
            print('Hwall=%.12g sweep=%.12g receiver_Vd=%.12g Hnet=%.12g Hnet_d=%.12g' %
                  (b['eulerian_wall_flux'],b['projected_boundary_sweep'],sum(b['receiver_volume_derivatives']),
                   b['net_compression_area'],b['net_compression_area_derivative']))
            print('B=1 witness: U=%.12g p=%.12g reaction=%.12g tangent=%.12g' %
                  (e['energy'],e['pressure'],e['reaction'],e['tangent_stiffness']))
    print('No wave pressure trace chosen from this scalar constraint; no mean subtraction or phase reset.')
    print('Prior fixed-reference receiver remains unchanged. This is NOT its full moving-frame extension.')


if __name__=='__main__':reference_demo()
