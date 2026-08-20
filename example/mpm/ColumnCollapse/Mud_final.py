from geotaichi import *
import numpy as np, glob

@ti.kernel
def init_hydrostat(n: int, p: ti.template(), rf: float, g: float, sy: float):
    for i in range(n):
        d = sy - p[i].x[1]
        p[i].pressure = rf * g * ti.max(d, 0.0)

def main():
    init(dim=2, arch='cpu'); mpm = MPM()
    G=9.8; h=0.01; H=1.0; r=1000.; c0=10*(G*H)**0.5; fb=c0**2*r
    ms=np.sqrt(5e-4); mx0=0.5-ms/2; my0=H-ms

    mpm.set_configuration(domain=[H,H], background_damping=0.0, alphaPIC=0.02,
        mapping='USL', shape_function='QuadBSpline', gravity=[0.,-G],
        material_type='TwoPhaseSingleLayer')
    mpm.set_solver({'Timestep':0.2*h/c0,'SimulationTime':0.5,'SaveInterval':0.02,'SavePath':'mud_final'})
    mpm.memory_allocate(memory={'max_material_number':2,'max_particle_number':80000,
        'verlet_distance_multiplier':1.,'max_constraint_number':{'max_velocity_constraint':30000}})
    mpm.add_material(model='LinearElastic',material={'MaterialID':1,'SolidDensity':1.,'FluidDensity':r,'Porosity':0.999,'FluidBulkModulus':fb,'Permeability':1e-2,'YoungModulus':1e3,'PoissonRatio':0.3})
    mpm.add_material(model='LinearElastic',material={'MaterialID':2,'SolidDensity':2650.,'FluidDensity':r,'Porosity':0.394,'FluidBulkModulus':fb,'Permeability':1e-1,'YoungModulus':5e4,'PoissonRatio':0.3})
    mpm.add_element({'ElementType':'Q4N2D','ElementSize':[h,h]})
    mpm.add_region([{'Name':'wb','Type':'Rectangle2D','BoundingBoxPoint':[0.,0.],'BoundingBoxSize':[1.,my0],'ydirection':[0.,1.]},{'Name':'wl','Type':'Rectangle2D','BoundingBoxPoint':[0.,my0],'BoundingBoxSize':[mx0,ms],'ydirection':[0.,1.]},{'Name':'wr','Type':'Rectangle2D','BoundingBoxPoint':[mx0+ms,my0],'BoundingBoxSize':[1.-mx0-ms,ms],'ydirection':[0.,1.]},{'Name':'mud','Type':'Rectangle2D','BoundingBoxPoint':[mx0,my0],'BoundingBoxSize':[ms,ms],'ydirection':[0.,1.]}])
    mpm.add_body({'Template':[{'RegionName':'wb','nParticlesPerCell':2,'BodyID':0,'MaterialID':1,'InitialVelocity':[0.,0.],'FixVelocity':['Free','Free']},{'RegionName':'wl','nParticlesPerCell':2,'BodyID':0,'MaterialID':1,'InitialVelocity':[0.,0.],'FixVelocity':['Free','Free']},{'RegionName':'wr','nParticlesPerCell':2,'BodyID':0,'MaterialID':1,'InitialVelocity':[0.,0.],'FixVelocity':['Free','Free']},{'RegionName':'mud','nParticlesPerCell':2,'BodyID':0,'MaterialID':2,'InitialVelocity':[0.,0.],'FixVelocity':['Free','Free']}]})
    init_hydrostat(int(mpm.scene.particleNum[0]),mpm.scene.particle,r,G,H)
    mpm.add_boundary_condition(boundary=[{'BoundaryType':'VelocityConstraint','Velocity':[0.,0.],'StartPoint':[0.,0.],'EndPoint':[1.,0.],'NLevel':0},{'BoundaryType':'VelocityConstraint','Velocity':[0.,None],'StartPoint':[0.,0.],'EndPoint':[0.,1.]},{'BoundaryType':'VelocityConstraint','Velocity':[0.,None],'StartPoint':[1.,0.],'EndPoint':[1.,1.]}])
    mpm.select_save_data(particle=True,grid=True)
    mpm.run()
    fs=sorted(glob.glob('mud_final/particles/MPMParticle*'))
    print(f'Frames:{len(fs)}')
    for f in fs[::5]:
        d=np.load(f,allow_pickle=True);tc=float(d['t_current']);ok=not np.any(np.isnan(d['position']))
        por=d['porosity'];mud=por<0.5;water=por>0.8
        my=np.mean(d['position'][mud,1]) if mud.any() else 0
        sy=d['position'][water,1].max() if water.any() else 0
        print(f't={tc:.3f} ok={ok} mud_y={my:.4f} surf={sy:.4f} mud_n={mud.sum()}')
    if len(fs)>1:
        d0=np.load(fs[0],allow_pickle=True);d1=np.load(fs[-1],allow_pickle=True)
        m0=d0['porosity']<0.5;m1=d1['porosity']<0.5
        if m0.any() and m1.any():
            y0=np.mean(d0['position'][m0,1]);y1=np.mean(d1['position'][m1,1])
            print(f'w_s={(y0-y1)/float(d1["t_current"]):.4f}')
if __name__=='__main__':main()
