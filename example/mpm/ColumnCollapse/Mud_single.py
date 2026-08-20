from geotaichi import *
import numpy as np

def main():
    init(dim=2, arch='cpu'); mpm = MPM()
    G=9.8; h=0.01; H=1.0; rho_water=1000.; rho_mud=2000.
    
    mpm.set_configuration(domain=[H,H], background_damping=0.0, alphaPIC=1.0,
        mapping='USL', shape_function='QuadBSpline', gravity=[0.,-G],
        material_type='Fluid', velocity_projection='Affine')
    mpm.set_solver({'Timestep':1e-5,'SimulationTime':1.0,'SaveInterval':0.04,'SavePath':'mud_single'})
    mpm.memory_allocate(memory={'max_material_number':2,'max_particle_number':50000,
        'verlet_distance_multiplier':1.,'max_constraint_number':{'max_reflection_constraint':10000}})
    
    # Water
    mpm.add_material(model='Newtonian',material={'MaterialID':1,'Density':rho_water,'Modulus':2e6,'Viscosity':1e-3,'ElementLength':h,'cL':1.0,'cQ':2})
    # Mud (heavier)
    mpm.add_material(model='Newtonian',material={'MaterialID':2,'Density':rho_mud,'Modulus':2e6,'Viscosity':0.1,'ElementLength':h,'cL':1.0,'cQ':2})
    
    mpm.add_element({'ElementType':'Q4N2D','ElementSize':[h,h]})
    
    ms=np.sqrt(5e-4); mx0=0.5-ms/2; my0=H-ms
    mpm.add_region([
        {'Name':'wb','Type':'Rectangle2D','BoundingBoxPoint':[0.,0.],'BoundingBoxSize':[1.,my0],'ydirection':[0.,1.]},
        {'Name':'wl','Type':'Rectangle2D','BoundingBoxPoint':[0.,my0],'BoundingBoxSize':[mx0,ms],'ydirection':[0.,1.]},
        {'Name':'wr','Type':'Rectangle2D','BoundingBoxPoint':[mx0+ms,my0],'BoundingBoxSize':[1.-mx0-ms,ms],'ydirection':[0.,1.]},
        {'Name':'mud','Type':'Rectangle2D','BoundingBoxPoint':[mx0,my0],'BoundingBoxSize':[ms,ms],'ydirection':[0.,1.]}])
    mpm.add_body({'Template':[
        {'RegionName':'wb','nParticlesPerCell':2,'BodyID':0,'MaterialID':1,'ParticleStress':{'GravityField':True,'InternalStress':ti.Vector([-0.,-0.,-0.,0.,0.,0.])},'InitialVelocity':[0.,0.],'FixVelocity':['Free','Free']},
        {'RegionName':'wl','nParticlesPerCell':2,'BodyID':0,'MaterialID':1,'ParticleStress':{'GravityField':True,'InternalStress':ti.Vector([-0.,-0.,-0.,0.,0.,0.])},'InitialVelocity':[0.,0.],'FixVelocity':['Free','Free']},
        {'RegionName':'wr','nParticlesPerCell':2,'BodyID':0,'MaterialID':1,'ParticleStress':{'GravityField':True,'InternalStress':ti.Vector([-0.,-0.,-0.,0.,0.,0.])},'InitialVelocity':[0.,0.],'FixVelocity':['Free','Free']},
        {'RegionName':'mud','nParticlesPerCell':2,'BodyID':0,'MaterialID':2,'ParticleStress':{'GravityField':True,'InternalStress':ti.Vector([-0.,-0.,-0.,0.,0.,0.])},'InitialVelocity':[0.,0.],'FixVelocity':['Free','Free']}]})
    mpm.add_boundary_condition(boundary=[
        {'BoundaryType':'ReflectionConstraint','Norm':[0.,-1.],'StartPoint':[0.,0.],'EndPoint':[1.,0.]},
        {'BoundaryType':'ReflectionConstraint','Norm':[-1.,0.],'StartPoint':[0.,0.],'EndPoint':[0.,1.]},
        {'BoundaryType':'ReflectionConstraint','Norm':[1.,0.],'StartPoint':[1.,0.],'EndPoint':[1.,1.]}])
    mpm.select_save_data(particle=True,grid=True)
    mpm.run()
    
    import glob as g
    fs=sorted(g.glob('mud_single/particles/MPMParticle*'))
    if fs:
        print(f'Frames:{len(fs)}')
        for f in fs[::5]:
            d=np.load(f,allow_pickle=True);tc=float(d['t_current']);ok=not np.any(np.isnan(d['position']))
            pos=d['position'];mass=d['mass']
            mud=mass>0.015;water=mass<0.012
            my=np.mean(pos[mud,1]) if mud.any() else 0
            sy=pos[water,1].max() if water.any() else 0
            print(f't={tc:.3f} ok={ok} mud_y={my:.4f} surf={sy:.4f} mud_n={mud.sum()}')
if __name__=='__main__':main()
