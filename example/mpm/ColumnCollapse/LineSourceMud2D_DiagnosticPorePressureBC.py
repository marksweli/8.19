from geotaichi import *


@ti.kernel
def apply_hydrostatic_pore_pressure_2d(particle_num: int, particle: ti.template(), rho_f: float, g: float, h_surface: float):
    for np in range(particle_num):
        depth = h_surface - particle[np].x[1]
        particle[np].pressure = rho_f * g * ti.max(depth, 0.0)


def main():
    # 诊断算例：验证自由液面孔压 Dirichlet（p_f -> 0）是否稳定工作
    init(dim=2, arch='cpu')
    mpm = MPM()

    GRAVITY_ACCELERATION = 9.8
    h = 0.01
    rho_f = 1000.0
    water_depth = 1.0

    sound_speed_multiplier = 5.0
    c0 = sound_speed_multiplier * (GRAVITY_ACCELERATION * water_depth) ** 0.5
    fluid_bulk = (c0 ** 2) * rho_f

    dt_c = 1.0e-5

    mud_area = 0.05
    mud_x_start = 0.5 - mud_area / 2.0
    mud_x_end = 0.5 + mud_area / 2.0
    mud_y_start = water_depth - mud_area
    mud_y_end = water_depth
    H_surface = mud_y_end

    # 关键诊断项：
    # 1) 启用 free_surface_detection
    # 2) 启用 pore_pressure_bc={"type":"free_surface","value":0}
    mpm.set_configuration(
        domain=[1.2, 1.2],
        background_damping=0.01,
        alphaPIC=0.02,
        mapping="USF",
        shape_function="GIMP",
        gravity=[0.0, -GRAVITY_ACCELERATION],
        material_type="TwoPhaseSingleLayer",
        free_surface_detection=True,
        pore_pressure_bc={"type": "free_surface", "value": 0.0},
        drag_factor=0.0
    )

    mpm.set_solver({
        "Timestep": dt_c,
        "SimulationTime": 2.0,
        "SaveInterval": 0.05,
        "SavePath": "water_mud_diag_pore_bc_output"
    })

    mpm.memory_allocate(memory={
        "max_material_number": 2,
        "max_particle_number": 80000,
        "verlet_distance_multiplier": 1.0,
        "max_constraint_number": {
            "max_velocity_constraint": 20000,
            "max_absorbing_constraint": 20000
        }
    })

    mpm.add_material(model="LinearElastic", material={
        "MaterialID": 1,
        "SolidDensity": 2000.0,
        "FluidDensity": rho_f,
        "Porosity": 0.90,
        "FluidBulkModulus": fluid_bulk,
        "Permeability": 5e-2,
        "YoungModulus": 5e4,
        "PoissonRatio": 0.30,
    })

    mpm.add_material(model="LinearElastic", material={
        "MaterialID": 2,
        "SolidDensity": 2600.0,
        "FluidDensity": rho_f,
        "Porosity": 0.40,
        "FluidBulkModulus": fluid_bulk,
        "Permeability": 2e-3,
        "YoungModulus": 8e6,
        "PoissonRatio": 0.30,
    })

    mpm.add_element({
        "ElementType": "Q4N2D",
        "ElementSize": [h, h]
    })

    # 水区与泥区严格不重叠
    water_below = {
        "Name": "water_below",
        "Type": "Rectangle2D",
        "BoundingBoxPoint": [0.0, 0.0],
        "BoundingBoxSize": [1.0, mud_y_start],
        "ydirection": [0.0, 1.0]
    }
    water_left = {
        "Name": "water_left",
        "Type": "Rectangle2D",
        "BoundingBoxPoint": [0.0, mud_y_start],
        "BoundingBoxSize": [mud_x_start, mud_area],
        "ydirection": [0.0, 1.0]
    }
    water_right = {
        "Name": "water_right",
        "Type": "Rectangle2D",
        "BoundingBoxPoint": [mud_x_end, mud_y_start],
        "BoundingBoxSize": [1.0 - mud_x_end, mud_area],
        "ydirection": [0.0, 1.0]
    }
    mud_region = {
        "Name": "mud",
        "Type": "Rectangle2D",
        "BoundingBoxPoint": [mud_x_start, mud_y_start],
        "BoundingBoxSize": [mud_area, mud_area],
        "ydirection": [0.0, 1.0]
    }
    mpm.add_region([water_below, water_left, water_right, mud_region])

    mpm.add_body({
        "Template": [
            {
                "RegionName": "water_below",
                "nParticlesPerCell": 2,
                "BodyID": 0,
                "MaterialID": 1,
                "ParticleStress": {"InternalStress": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                "InitialVelocity": [0.0, 0.0],
                "FixVelocity": ["Free", "Free"]
            },
            {
                "RegionName": "water_left",
                "nParticlesPerCell": 2,
                "BodyID": 0,
                "MaterialID": 1,
                "ParticleStress": {"InternalStress": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                "InitialVelocity": [0.0, 0.0],
                "FixVelocity": ["Free", "Free"]
            },
            {
                "RegionName": "water_right",
                "nParticlesPerCell": 2,
                "BodyID": 0,
                "MaterialID": 1,
                "ParticleStress": {"InternalStress": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                "InitialVelocity": [0.0, 0.0],
                "FixVelocity": ["Free", "Free"]
            },
            {
                "RegionName": "mud",
                "nParticlesPerCell": 2,
                "BodyID": 0,
                "MaterialID": 2,
                "Porosity": 0.40,
                "ParticleStress": {"InternalStress": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                "InitialVelocity": [0.0, 0.0],
                "FixVelocity": ["Free", "Free"]
            }
        ]
    })

    apply_hydrostatic_pore_pressure_2d(int(mpm.scene.particleNum[0]), mpm.scene.particle, rho_f, GRAVITY_ACCELERATION, H_surface)

    mpm.add_boundary_condition(boundary=[
        {
            "BoundaryType": "VelocityConstraint",
            "Velocity": [0.0, 0.0],
            "StartPoint": [0.0, 0.0],
            "EndPoint": [1.0, 0.0],
            "NLevel": 0
        },
        {
            "BoundaryType": "VelocityConstraint",
            "Velocity": [0.0, None],
            "StartPoint": [0.0, 0.0],
            "EndPoint": [0.0, 1.2]
        },
        {
            "BoundaryType": "VelocityConstraint",
            "Velocity": [0.0, None],
            "StartPoint": [1.0, 0.0],
            "EndPoint": [1.0, 1.2]
        }
    ])

    mpm.select_save_data(particle=["MaterialID", "Velocity"], grid=True)
    mpm.run()
    mpm.postprocessing(read_path="water_mud_diag_pore_bc_output", write_background_grid=True)


if __name__ == "__main__":
    main()
