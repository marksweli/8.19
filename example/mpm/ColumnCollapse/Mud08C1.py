"""
08C1 MPM — 基于原始 GeoTaichi（验证通过 2 材料 TwoPhaseSingleLayer）
"""
from geotaichi import *
import numpy as np, glob

def main():
    init(dim=2, arch='cpu', cpu_max_num_threads=32)
    mpm = MPM()

    G = 9.8; h = 0.01; H = 1.0
    c0 = 5.0 * (G * H) ** 0.5; rho_f = 1000.0; fluid_bulk = c0**2 * rho_f
    dt = min(0.3 * h / c0, 2.0e-5)

    mud_side = 0.0224; mx0 = 0.5 - mud_side/2; mx1 = 0.5 + mud_side/2
    my1 = H; my0 = H - mud_side

    mpm.set_configuration(
        domain=[1.2, 1.2], background_damping=0.988, alphaPIC=0.02,
        mapping="USL", shape_function="QuadBSpline", gravity=[0., -G],
        material_type="TwoPhaseSingleLayer")

    mpm.set_solver({"Timestep": dt, "SimulationTime": 0.5,
                    "SaveInterval": 0.02, "SavePath": "mud_dumping_08C1"})

    mpm.memory_allocate(memory={
        "max_material_number": 2, "max_particle_number": 80000,
        "verlet_distance_multiplier": 1.0,
        "max_constraint_number": {"max_reflection_constraint": 20000}})

    mpm.add_material(model="LinearElastic", material={
        "MaterialID": 1, "SolidDensity": 1.0, "FluidDensity": rho_f,
        "Porosity": 0.999, "FluidBulkModulus": fluid_bulk, "Permeability": 5e-2,
        "YoungModulus": 1e3, "PoissonRatio": 0.30})

    mpm.add_material(model="LinearElastic", material={
        "MaterialID": 2, "SolidDensity": 2650.0, "FluidDensity": rho_f,
        "Porosity": 0.394, "FluidBulkModulus": fluid_bulk, "Permeability": 5e-2,
        "YoungModulus": 1e4, "PoissonRatio": 0.30})

    mpm.add_element({"ElementType": "Q4N2D", "ElementSize": [h, h]})

    mpm.add_region([
        {"Name": "water_below", "Type": "Rectangle2D",
         "BoundingBoxPoint": [0., 0.], "BoundingBoxSize": [1., my0], "ydirection": [0., 1.]},
        {"Name": "water_left", "Type": "Rectangle2D",
         "BoundingBoxPoint": [0., my0], "BoundingBoxSize": [mx0, mud_side], "ydirection": [0., 1.]},
        {"Name": "water_right", "Type": "Rectangle2D",
         "BoundingBoxPoint": [mx1, my0], "BoundingBoxSize": [1.-mx1, mud_side], "ydirection": [0., 1.]},
        {"Name": "mud", "Type": "Rectangle2D",
         "BoundingBoxPoint": [mx0, my0], "BoundingBoxSize": [mud_side, mud_side], "ydirection": [0., 1.]}
    ])

    mpm.add_body({"Template": [
        {"RegionName": "water_below", "nParticlesPerCell": 2, "BodyID": 0,
         "MaterialID": 1, "InitialVelocity": [0.,0.], "FixVelocity": ["Free","Free"]},
        {"RegionName": "water_left", "nParticlesPerCell": 2, "BodyID": 0,
         "MaterialID": 1, "InitialVelocity": [0.,0.], "FixVelocity": ["Free","Free"]},
        {"RegionName": "water_right", "nParticlesPerCell": 2, "BodyID": 0,
         "MaterialID": 1, "InitialVelocity": [0.,0.], "FixVelocity": ["Free","Free"]},
        {"RegionName": "mud", "nParticlesPerCell": 2, "BodyID": 0,
         "MaterialID": 2, "InitialVelocity": [0.,0.], "FixVelocity": ["Free","Free"]}
    ]})

    mpm.add_boundary_condition(boundary=[
        {"BoundaryType": "ReflectionConstraint", "Norm": [0., -1.],
         "StartPoint": [0.,0.], "EndPoint": [1.,0.]},
        {"BoundaryType": "ReflectionConstraint", "Norm": [-1., 0.],
         "StartPoint": [0.,0.], "EndPoint": [0.,1.]},
        {"BoundaryType": "ReflectionConstraint", "Norm": [1., 0.],
         "StartPoint": [1.,0.], "EndPoint": [1.,1.]}
    ])

    mpm.select_save_data(particle=True, grid=True)
    mpm.run()

    fs = sorted(glob.glob("mud_dumping_08C1/particles/MPMParticle*"))
    print(f"\n=== Results: {len(fs)} frames ===")
    for f in fs[::5]:
        d = np.load(f, allow_pickle=True)
        tc = float(d['t_current'])
        nan_pos = np.any(np.isnan(d['position']))
        por = d['porosity']; mud = por < 0.5; water = por > 0.8
        my = np.mean(d['position'][mud,1]) if mud.any() else 0
        surf = d['position'][water,1].max() if water.any() else 0
        mvy = np.mean(d['velocity'][mud,1]) if mud.any() else 0
        print(f"t={tc:.3f} NaN={nan_pos} mud_y={my:.4f} surf={surf:.4f} mud_n={mud.sum()} mud_vy={mvy:.4f}")

    if len(fs) > 1:
        d0 = np.load(fs[0], allow_pickle=True); d1 = np.load(fs[-1], allow_pickle=True)
        mud0 = d0['porosity'] < 0.5; mud1 = d1['porosity'] < 0.5
        if mud0.any() and mud1.any():
            y0 = np.mean(d0['position'][mud0,1]); y1 = np.mean(d1['position'][mud1,1])
            ws = (y0-y1)/(float(d1['t_current'])-float(d0['t_current']))
            print(f"\nSettling: {y0:.4f}->{y1:.4f}m, w_s={ws:.4f} m/s (target 0.154)")

if __name__ == "__main__":
    main()
