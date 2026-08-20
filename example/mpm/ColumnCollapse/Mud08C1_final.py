from geotaichi import *
import numpy as np, glob

def main():
    init(dim=2, arch='cpu', cpu_max_num_threads=16); mpm = MPM()
    G=9.8; h=0.005; H=1.0; rho_w=1000.; rho_m=1990.
    ms=np.sqrt(5e-4); mx0=0.5-ms/2; my0=H-ms

    mpm.set_configuration(domain=[H,H], background_damping=0.0, alphaPIC=1.0,
        mapping='USL', shape_function='QuadBSpline', gravity=[0.,-G],
        material_type='Fluid', velocity_projection='Affine')
    mpm.set_solver({'Timestep':4e-5,'SimulationTime':1.0,'SaveInterval':0.05,'SavePath':'mud_dumping_08C1'})
    mpm.memory_allocate(memory={'max_material_number':2,'max_particle_number':200000,
        'verlet_distance_multiplier':1.,'max_constraint_number':{'max_reflection_constraint':50000}})
    mpm.add_material(model='Newtonian',material={'MaterialID':1,'Density':rho_w,'Modulus':2e6,'Viscosity':1e-3,'ElementLength':h,'cL':1.0,'cQ':2})
    mpm.add_material(model='Newtonian',material={'MaterialID':2,'Density':rho_m,'Modulus':2e6,'Viscosity':0.1,'ElementLength':h,'cL':1.0,'cQ':2})
    mpm.add_element({'ElementType':'Q4N2D','ElementSize':[h,h]})
    cs={'GravityField':True,'InternalStress':ti.Vector([-0.,-0.,-0.,0.,0.,0.])}
    
    # 单水体区域(全尺寸) + 泥团叠加(避免多区域缝隙)
    mpm.add_region([
        {'Name':'full_water','Type':'Rectangle2D','BoundingBoxPoint':[0.,0.],'BoundingBoxSize':[1.,1.],'ydirection':[0.,1.]},
        {'Name':'mud','Type':'Rectangle2D','BoundingBoxPoint':[mx0,my0],'BoundingBoxSize':[ms,ms],'ydirection':[0.,1.]}
    ])
    mpm.add_body({'Template':[
        {'RegionName':'full_water','nParticlesPerCell':2,'BodyID':0,'MaterialID':1,'ParticleStress':cs,'InitialVelocity':[0.,0.],'FixVelocity':['Free','Free']},
        {'RegionName':'mud','nParticlesPerCell':2,'BodyID':0,'MaterialID':2,'ParticleStress':cs,'InitialVelocity':[0.,0.],'FixVelocity':['Free','Free']}
    ]})
    mpm.add_boundary_condition(boundary=[
        {'BoundaryType':'ReflectionConstraint','Norm':[0.,-1.],'StartPoint':[0.,0.],'EndPoint':[1.,0.]},
        {'BoundaryType':'ReflectionConstraint','Norm':[-1.,0.],'StartPoint':[0.,0.],'EndPoint':[0.,1.]},
        {'BoundaryType':'ReflectionConstraint','Norm':[1.,0.],'StartPoint':[1.,0.],'EndPoint':[1.,1.]}
    ])
    mpm.select_save_data(particle=['MaterialID','Velocity'],grid=True)
    mpm.run()
    
    fs=sorted(glob.glob('mud_dumping_08C1/particles/MPMParticle*'))
    print(f'Frames:{len(fs)}')
    for f in fs[::8]:
        d=np.load(f,allow_pickle=True);tc=float(d['t_current']);ok=not np.any(np.isnan(d['position']))
        mat=d['materialID'];mud=mat==2
        my=np.mean(d['position'][mud,1]) if mud.any() else 0
        sy=d['position'][:,1].max()
        print(f't={tc:.3f} ok={ok} mud_y={my:.4f} surf={sy:.4f} mud_n={mud.sum()}')
    if len(fs)>1:
        d0=np.load(fs[0],allow_pickle=True);d1=np.load(fs[-1],allow_pickle=True)
        m0=d0['materialID']==2;m1=d1['materialID']==2
        if m0.any() and m1.any():
            y0=np.mean(d0['position'][m0,1]);y1=np.mean(d1['position'][m1,1])
            print(f'w_s={(y0-y1)/float(d1["t_current"]):.4f} m/s')
if __name__=='__main__':main()
