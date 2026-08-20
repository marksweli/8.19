from src.mpm.boundaries.BoundaryCore import *
from src.mpm.engines.ULExplicitEngine import ULExplicitEngine
from src.mpm.engines.EngineKernel import *
from src.mpm.SceneManager import myScene
from src.mpm.Simulation import Simulation
from src.mpm.SpatialHashGrid import SpatialHashGrid
from src.utils.linalg import no_operation


class ULExplicitTwoFluidEngine(ULExplicitEngine):
    """Water-sediment two-fluid (Eulerian-Eulerian) explicit MPM engine.

    Mirrors ULExplicitTwoPhaseEngine but uses the dedicated two-fluid kernels:
    water phase (u_f) and sediment phase (u_s), coupled by Schiller-Naumann +
    Richardson-Zaki drag, with a grid-upwind sediment-concentration transport.
    """
    def __init__(self, sims) -> None:
        super().__init__(sims)
        self._ms_ref = 0.
        # Two-fluid particles carry two velocity gradients; Taylor/APIC nodal
        # projection is not applicable.
        self.compute_nodal_kinematic = self.compute_nodal_kinematics
        if sims.dimension == 2:
            self.compute_velocity_gradient = self.update_velocity_gradient_2D
            self.calculate_velocity_gradient = self.compute_velocity_gradient
        else:
            raise RuntimeError("TwoFluidSediment currently supports only 2D simulations")

    def compute_particle_kinematics(self, sims: Simulation, scene: myScene):
        kernel_kinemaitc_g2p_twofluid2D(scene.element.grid_nodes, sims.alphaPIC, sims.dt, int(scene.particleNum[0]), scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.node_size)

    def compute_nodal_kinematics(self, sims: Simulation, scene: myScene):
        kernel_mass_momentum_p2g_twofluid2D(scene.element.grid_nodes, int(scene.particleNum[0]), scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.node_size)

    def compute_grid_velcity(self, sims: Simulation, scene: myScene):
        kernel_compute_grid_velocity_twofluid2D(scene.mass_cut_off, scene.node)

    def compute_force_2D(self, sims: Simulation, scene: myScene):
        kernel_force_p2g_twofluid2D(scene.element.grid_nodes, int(scene.particleNum[0]), sims.gravity, scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.dshape_fn, scene.element.node_size)

    def compute_stress_strain_2D(self, sims: Simulation, scene: myScene):
        for materialID in range(scene.material.mapping.shape[0] - 1):
            start_index = scene.material.mapping[materialID]
            end_index = scene.material.mapping[materialID + 1]
            kernel_compute_stress_strain_twofluid2D(start_index, end_index, sims.dt, scene.particle, scene.material.materialID, scene.material.matProps[materialID + 1], scene.material.stateVars)

    def update_velocity_gradient_2D(self, sims: Simulation, scene: myScene):
        for materialID in range(scene.material.mapping.shape[0] - 1):
            start_index = scene.material.mapping[materialID]
            end_index = scene.material.mapping[materialID + 1]
            kernel_update_velocity_gradient_twofluid_2D(scene.element.grid_nodes, start_index, end_index, sims.dt, scene.node, scene.particle, scene.material.materialID, scene.material.matProps[materialID + 1], scene.material.stateVars,
                                                        scene.element.LnID, scene.element.dshape_fn, scene.element.node_size)

    def compute_grid_kinematic(self, sims: Simulation, scene: myScene):
        gravity = sims.gravity
        gmag = (gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2]) ** 0.5
        a_limit = 100.0 * gmag
        kernel_compute_grid_kinematic_twofluid_water(scene.mass_cut_off, sims.background_damping, a_limit, scene.node, sims.dt)
        kernel_compute_grid_kinematic_twofluid_sediment(scene.mass_cut_off, sims.background_damping, a_limit, scene.node, sims.dt)

    def advect_sediment(self, sims: Simulation, scene: myScene):
        # Grid upwind of sediment mass with the relative velocity u_s - u_f,
        # then re-project the advected sediment mass back to particles.
        particle_num = int(scene.particleNum[0])
        if self._ms_ref <= 0.:
            self._ms_ref = kernel_sum_sediment_mass(particle_num, scene.particle)
        kernel_sediment_upwind_twofluid2D(sims.dt, scene.element.gnum, scene.element.grid_size, scene.node)
        kernel_sediment_g2p_twofluid2D(scene.element.grid_nodes, particle_num, scene.material.matProps[1].alpha_sm, scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.node_size)
        # enforce exact sediment-mass conservation (first-order upwind + FLIP
        # back-mapping can accumulate a small round-off / overshoot drift)
        total = kernel_sum_sediment_mass(particle_num, scene.particle)
        if total > 1e-12:
            kernel_rescale_sediment_mass(particle_num, scene.particle, self._ms_ref / total)

    def compute_concentration_gradient(self, sims: Simulation, scene: myScene):
        # d alpha_s / dx on particles via grid (needed by the eps_s momentum exchange
        # and the sediment concentration-gradient viscous term).
        particle_num = int(scene.particleNum[0])
        kernel_concentration_p2g_twofluid2D(scene.element.grid_nodes, particle_num, scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.node_size)
        kernel_concentration_normalize_twofluid2D(scene.mass_cut_off, scene.node)
        kernel_concentration_gradient_g2p_twofluid2D(scene.element.grid_nodes, particle_num, scene.node, scene.particle, scene.element.LnID, scene.element.dshape_fn, scene.element.node_size)

    def hydrostatic_init(self, sims: Simulation, scene: myScene):
        mat = scene.material.matProps[1]
        g = (sims.gravity[0] ** 2 + sims.gravity[1] ** 2 + sims.gravity[2] ** 2) ** 0.5
        H = sims.domain[1]
        kernel_hydrostatic_init_twofluid2D(int(scene.particleNum[0]), mat.rho_f0, mat.rho_s, mat.c0, mat.gamma_prime, g, H, scene.particle)

    def density_filter(self, sims: Simulation, scene: myScene):
        # Shepard density filter (Eq 4.119), mass-conserving, applied every N steps to
        # suppress the non-physical acoustic pressure oscillation of the weakly-compressible
        # mixture EOS (the paper prescribes this averaging every 20 steps).
        particle_num = int(scene.particleNum[0])
        kernel_density_filter_p2g_twofluid2D(scene.element.grid_nodes, particle_num, scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.node_size)
        kernel_density_filter_normalize_twofluid2D(scene.mass_cut_off, scene.node)
        kernel_density_filter_g2p_twofluid2D(scene.element.grid_nodes, particle_num, scene.node, scene.particle, scene.element.LnID, scene.element.shape_fn, scene.element.node_size)

    def usl_updating(self, sims: Simulation, scene: myScene, neighbor=None):
        if int(sims.current_step) == 0:
            self.hydrostatic_init(sims, scene)
            # the pressure body force of the first step needs a valid particle pressure
            self.compute_stress_strains(sims, scene)
        self.calculate_interpolation(sims, scene)
        self.compute_nodal_kinematic(sims, scene)
        self.compute_grid_velcity(sims, scene)
        self.advect_sediment(sims, scene)
        self.compute_concentration_gradient(sims, scene)
        self.compute_forces(sims, scene)
        self.apply_particle_traction_constraints(sims, scene)
        self.apply_traction_constraints(sims, scene)
        self.apply_absorbing_constraints(sims, scene)
        self.compute_grid_kinematic(sims, scene)
        self.pre_contact_calculate(sims, scene)
        self.apply_kinematic_constraints(sims, scene)
        self.compute_contact_force_(sims, scene)
        self.compute_particle_kinematic(sims, scene)
        self.compute_velocity_gradient(sims, scene)
        self.compute_stress_strains(sims, scene)
        self.pressure_smoothing_(scene)
        if int(sims.current_step) % 20 == 0:
            self.density_filter(sims, scene)
