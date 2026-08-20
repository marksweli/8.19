from src.mpm.boundaries.BoundaryCore import *
from src.mpm.engines.ULExplicitEngine import ULExplicitEngine
from src.mpm.engines.EngineKernel import *
from src.mpm.SceneManager import myScene
from src.mpm.Simulation import Simulation
from src.mpm.SpatialHashGrid import SpatialHashGrid
from src.utils.linalg import no_operation
from src.mpm.engines.FreeSurfaceDetection import *


class ULExplicitTwoPhaseEngine(ULExplicitEngine):
    def __init__(self, sims) -> None:
        super().__init__(sims)
        self._restore_step0_pressure = False
        self._step0_pressure_snapshot = None
        # Two-phase particles do not store a single velocity_gradient field, so
        # the Taylor/APIC momentum projection in the base class is not applicable.
        # Always use the two-phase P2G mapping defined below.
        self.compute_nodal_kinematic = self.compute_nodal_kinematics
        # Ensure velocity-gradient updates use the two-phase kernels that operate
        # on solid/fluid gradients instead of the single-field affine kernels.
        if sims.dimension == 2:
            if sims.stabilize == "B-Bar Method":
                self.compute_velocity_gradient = self.update_velocity_gradient_bbar_2D
            else:
                self.compute_velocity_gradient = self.update_velocity_gradient_2D
            self.calculate_velocity_gradient = self.compute_velocity_gradient
        elif sims.dimension == 3:
            self.compute_velocity_gradient = self.update_velocity_gradient
            self.calculate_velocity_gradient = self.compute_velocity_gradient

    def compute_particle_kinematics(self, sims: Simulation, scene: myScene):
        kernel_kinemaitc_g2p_twophase(scene.element.grid_nodes, sims.alphaPIC, sims.dt, int(scene.particleNum[0]), scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.node_size)

    def compute_nodal_kinematics(self, sims: Simulation, scene: myScene):
        kernel_mass_momentum_p2g_twophase(scene.element.grid_nodes, int(scene.particleNum[0]), scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.node_size)

    def compute_grid_velcity(self, sims: Simulation, scene: myScene):
        kernel_compute_grid_velocity_twophase(scene.mass_cut_off, scene.node)

    def apply_dirichlet_constraints(self, sims: Simulation, scene: myScene):
        #self.apply_reflection_constraints(sims, scene)
        self.apply_velocity_constraints(sims, scene)
    
    def compute_stress_strain(self, sims: Simulation, scene: myScene):
        self._restore_initial_pressure_if_needed(sims, scene)
        self._apply_pore_pressure_bc(sims, scene)
        for materialID in range(scene.material.mapping.shape[0] - 1):
            start_index = scene.material.mapping[materialID]
            end_index = scene.material.mapping[materialID + 1]
            kernel_compute_stress_strain_twophase(start_index, end_index, sims.dt, scene.particle, scene.material.materialID, scene.material.matProps[materialID + 1], scene.material.stateVars)
        self._apply_pore_pressure_bc(sims, scene)
        
    def compute_stress_strain_2D(self, sims: Simulation, scene: myScene):
        self._restore_initial_pressure_if_needed(sims, scene)
        self._apply_pore_pressure_bc(sims, scene)
        for materialID in range(scene.material.mapping.shape[0] - 1):
            start_index = scene.material.mapping[materialID]
            end_index = scene.material.mapping[materialID + 1]
            kernel_compute_stress_strain_twophase2D(start_index, end_index, sims.dt, scene.particle, scene.material.materialID, scene.material.matProps[materialID + 1], scene.material.stateVars)
        self._apply_pore_pressure_bc(sims, scene)
        
    def update_velocity_gradient_2D(self, sims: Simulation, scene: myScene):
        for materialID in range(scene.material.mapping.shape[0] - 1):
            start_index = scene.material.mapping[materialID]
            end_index = scene.material.mapping[materialID + 1]
            kernel_update_velocity_gradient_twophase_2D(scene.element.grid_nodes, start_index, end_index, sims.dt, scene.node, scene.particle, scene.material.materialID, scene.material.matProps[materialID + 1], scene.material.stateVars,
                                                    scene.element.LnID, scene.element.dshape_fn, scene.element.node_size)
        
    def update_velocity_gradient_bbar_2D(self, sims: Simulation, scene: myScene):
        for materialID in range(scene.material.mapping.shape[0] - 1):
            start_index = scene.material.mapping[materialID]
            end_index = scene.material.mapping[materialID + 1]
            kernel_update_velocity_gradient_bbar_twophase_2D(scene.element.grid_nodes, start_index, end_index, sims.dt, scene.node, scene.particle, scene.material.materialID, scene.material.matProps[materialID + 1], scene.material.stateVars,
                                                         scene.element.LnID, scene.element.dshape_fn, scene.element.dshape_fnc, scene.element.node_size)
    
    def update_velocity_gradient(self, sims: Simulation, scene: myScene):
        for materialID in range(scene.material.mapping.shape[0] - 1):
            start_index = scene.material.mapping[materialID]
            end_index = scene.material.mapping[materialID + 1]
            kernel_update_velocity_gradient_twophase(scene.element.grid_nodes, start_index, end_index, sims.dt, scene.node, scene.particle, scene.material.materialID, scene.material.matProps[materialID + 1], scene.material.stateVars,
                                                 scene.element.LnID, scene.element.dshape_fn, scene.element.node_size)
        
    def compute_force(self, sims: Simulation, scene: myScene):
        kernel_force_p2g_twophase(scene.element.grid_nodes, int(scene.particleNum[0]), sims.gravity, scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.dshape_fn, scene.element.node_size)
        
    def compute_force_2D(self, sims: Simulation, scene: myScene):
        kernel_force_p2g_twophase2D(scene.element.grid_nodes, int(scene.particleNum[0]), sims.gravity, scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.dshape_fn, scene.element.node_size)

    def compute_force_bbar_2D(self, sims: Simulation, scene: myScene):
        kernel_force_bbar_p2g_twophase2D(scene.element.grid_nodes, int(scene.particleNum[0]), sims.gravity, scene.node, scene.particle, scene.element.LnID, 
                                         scene.element.shape_fn, scene.element.shape_fnc, scene.element.dshape_fnc, scene.element.node_size)

    def compute_force_2DAxisy(self, sims: Simulation, scene: myScene):
        kernel_force_p2g_twophase_2DAxisy(scene.element.grid_nodes, int(scene.particleNum[0]), sims.gravity, scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.dshape_fn, scene.element.node_size)

    def compute_force_bbar_2DAxisy(self, sims: Simulation, scene: myScene):
        kernel_force_bbar_p2g_twophase_2DAxisy(scene.element.grid_nodes, int(scene.particleNum[0]), sims.gravity, scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.dshape_fn, scene.element.node_size)
        
    def compute_external_force(self, sims: Simulation, scene: myScene):
        kernel_external_force_p2g_twophase(scene.element.grid_nodes, sims.gravity, int(scene.particleNum[0]), scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.node_size)

    def compute_internal_force_2D(self, sims: Simulation, scene: myScene):
        kernel_internal_force_p2g_twophase2D(scene.element.grid_nodes, int(scene.particleNum[0]), scene.node, scene.particle, scene.element.LnID, scene.element.dshape_fn, scene.element.node_size)

    def compute_internal_force_bbar_2D(self, sims: Simulation, scene: myScene):
        kernel_internal_force_bbar_p2g_twophase2D(scene.element.grid_nodes, int(scene.particleNum[0]), scene.node, scene.particle, scene.element.LnID, scene.element.dshape_fn, scene.element.dshape_fnc, scene.element.node_size)

    def compute_grid_kinematic(self, sims: Simulation, scene: myScene):
        # Acceleration limiter for TwoPhase grid kinematics to suppress tiny-mass blow-up.
        # Use |g| as a physically scaled cap (multiplier chosen to preserve dynamics while avoiding spikes).
        gravity = sims.gravity
        gmag = (gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2]) ** 0.5
        a_limit = 100.0 * gmag
        kernel_compute_grid_kinematic_fluid(scene.mass_cut_off, sims.background_damping, a_limit, scene.node, sims.dt)
        kernel_compute_grid_kinematic_solid(scene.mass_cut_off, sims.background_damping, a_limit, scene.node, sims.dt)

    def postmapping_grid_velocity(self, sims: Simulation, scene: myScene):
        kernel_reset_grid_velocity_twophase2D(scene.node)
        kernel_postmapping_kinemaitc_twophase2D(scene.element.grid_nodes, int(scene.particleNum[0]), scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.node_size)

    def _restore_initial_pressure_if_needed(self, sims: Simulation, scene: myScene):
        if self._restore_step0_pressure and sims.current_step == 0 and self._step0_pressure_snapshot is not None:
            particle_num = int(scene.particleNum[0])
            pressure = scene.particle.pressure.to_numpy()
            pressure[:particle_num] = self._step0_pressure_snapshot
            scene.particle.pressure.from_numpy(pressure)
            self._restore_step0_pressure = False
            self._step0_pressure_snapshot = None

    def _apply_pore_pressure_bc(self, sims: Simulation, scene: myScene):
        bc = sims.pore_pressure_bc
        if not bc:
            return
        if bc["type"] == "free_surface":
            kernel_apply_pore_pressure_bc_free_surface(int(scene.particleNum[0]), bc["value"], scene.particle)

    def pre_calculation(self, sims: Simulation, scene: myScene, neighbor: SpatialHashGrid):
        scene.element.calculate_characteristic_length(sims, int(scene.particleNum[0]), scene.particle, scene.psize)
        if sims.neighbor_detection:
            grid_mass_reset(scene.mass_cut_off, scene.node)
            scene.check_in_domain(sims)
            self.find_free_surface_by_density(sims, scene)
            neighbor.place_particles(scene)
            self.compute_boundary_direction(scene, neighbor)
            self.free_surface_by_geometry(scene, neighbor)
            grid_mass_reset(scene.mass_cut_off, scene.node)
        if sims.current_step == 0:
            particle_num = int(scene.particleNum[0])
            if particle_num > 0:
                self._step0_pressure_snapshot = scene.particle.pressure.to_numpy()[:particle_num].copy()
                self._restore_step0_pressure = True
            else:
                self._step0_pressure_snapshot = None
                self._restore_step0_pressure = False
        else:
            self._step0_pressure_snapshot = None
            self._restore_step0_pressure = False
        self.limit = sims.verlet_distance * sims.verlet_distance
