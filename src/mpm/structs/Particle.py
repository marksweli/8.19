import taichi as ti

from src.utils.constants import ZEROVEC2f, ZEROVEC3f, ZEROVEC6f
from src.utils.TypeDefination import vec2f, vec3f, vec2u8, vec3u8, vec6f, mat2x2, mat3x3
from src.utils.BitFunction import Zero2OneVector
import src.utils.GlobalVariable as GlobalVariable


@ti.dataclass
class ParticleCloud2D:      # memory usage: 108B
    particleID: int
    bodyID: ti.u8
    materialID: ti.u8
    active: ti.u8
    m: float
    vol: float
    x: vec2f
    v: vec2f
    stress: vec6f
    velocity_gradient: mat2x2
    fix_v: vec2u8

    @ti.func
    def _restart(self, bodyID, materialID, active, mass, position, velocity, volume, stress, velocity_gradient, fix_v):
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.active = ti.u8(active)
        self.m = float(mass)
        self.x = float(position)
        self.v = float(velocity)
        self.vol = float(volume)
        self.stress = float(stress)
        self.velocity_gradient = float(velocity_gradient)
        self.fix_v = ti.cast(fix_v, ti.u8)

    @ti.func
    def _set_essential(self, particleID, bodyID, materialID, density, particle_volume, position, init_v, fix_v):
        self.particleID = particleID
        self.active = ti.u8(1)
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.vol = float(particle_volume)
        self.m = float(particle_volume * density)
        self.x = float(position)
        self.v = init_v
        self.fix_v = fix_v

    @ti.func
    def _add_gravity_field(self, gamma):
        if ti.static(self.stress.n == 6):
            self.stress[0] += float(gamma[0, 0])
            self.stress[1] += float(gamma[1, 1])
            self.stress[2] += float(gamma[2, 2])
            self.stress[3] += 0.5 * float(gamma[0, 1] + gamma[1, 0])
            self.stress[4] += 0.5 * float(gamma[1, 2] + gamma[2, 1])
            self.stress[5] += 0.5 * float(gamma[0, 2] + gamma[2, 0])
        elif ti.static(self.stress.n == 3):
            self.stress += float(gamma)

    @ti.func
    def _compute_external_force(self, gravity):
        return self.m * vec2f(gravity[0], gravity[1]) 
    
    @ti.func
    def _compute_internal_force(self):
        return -self.vol * self.stress
    
    @ti.func
    def _update_particle_state(self, dt, alpha, vPIC, vFLIP):
        v0 = self.v
        flag1 = int(self.fix_v)
        flag2 = Zero2OneVector(flag1)
        self.v = (alpha * vPIC + (1 - alpha) * (vFLIP * dt[None] + v0)) * flag2 + v0 * flag1
        self.x += vPIC * dt[None] * flag2 + v0 * dt[None] * flag1
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[0] -= ti.floor(self.x[0] / GlobalVariable.MPMXSIZE) * GlobalVariable.MPMXSIZE
        if ti.static(GlobalVariable.MPMYPBC):
            self.x[1] -= ti.floor(self.x[1] / GlobalVariable.MPMYSIZE) * GlobalVariable.MPMYSIZE

    @ti.func
    def _update_stress(self, stress):
        if ti.static(self.stress.n == 6):
            self.stress += stress
        elif ti.static(self.stress.n == 3):
            self.stress += mat3x3([stress[0], stress[3], stress[5]],
                                  [stress[3], stress[1], stress[4]],
                                  [stress[5], stress[4], stress[2]])
            
    @ti.func
    def _get_mean_stress(self):
        pressure = 0.
        if ti.static(self.stress.n == 6):
            pressure = 1./3. * (self.stress[0] + self.stress[1] + self.stress[2])
        elif ti.static(self.stress.n == 3):
            pressure = 1./3. * (self.stress[0, 0] + self.stress[1, 1] + self.stress[2, 2])
        return pressure

    @ti.func
    def _update_rigid_body(self, dt):
        self.x += self.v * dt[None]
    
    @ti.func
    def _compute_particle_velocity(self, xg):
        return self.v - self.velocity_gradient @ (self.x - xg)

@ti.dataclass
class ParticleCloudIncompressible2D:      # memory usage: 108B
    particleID: int
    bodyID: ti.u8
    materialID: ti.u8
    active: ti.u8
    m: float
    vol: float
    x: vec2f
    v: vec2f
    pressure: float
    velocity_gradient: mat2x2
    fix_v: vec2u8
    xvelocity_gradient: vec2f
    yvelocity_gradient: vec2f

    @ti.func
    def _restart(self, bodyID, materialID, active, mass, position, velocity, volume, stress, velocity_gradient, fix_v):
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.active = ti.u8(active)
        self.m = float(mass)
        self.x = float(position)
        self.v = float(velocity)
        self.vol = float(volume)
        self.pressure = float(stress)
        self.velocity_gradient = float(velocity_gradient)
        self.fix_v = ti.cast(fix_v, ti.u8)

    @ti.func
    def _set_essential(self, particleID, bodyID, materialID, density, particle_volume, position, init_v, fix_v):
        self.particleID = particleID
        self.active = ti.u8(1)
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.vol = float(particle_volume)
        self.m = float(particle_volume * density)
        self.x = float(position)
        self.v = init_v
        self.fix_v = fix_v

    @ti.func
    def _add_gravity_field(self, gamma):
        self.pressure += 1./3. * float(gamma[0, 0] + gamma[1, 1] + gamma[2, 2])

    @ti.func
    def _compute_external_force(self, gravity):
        return self.m * vec2f(gravity[0], gravity[1]) 
    
    @ti.func
    def _compute_internal_force(self):
        pass
    
    @ti.func
    def _update_particle_state(self, dt, alpha, vPIC, vFLIP):
        v0 = self.v
        self.v = alpha * vPIC + (1 - alpha) * (vFLIP + v0)
        self.x += vPIC * dt[None]
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[0] -= ti.floor(self.x[0] / GlobalVariable.MPMXSIZE) * GlobalVariable.MPMXSIZE
        if ti.static(GlobalVariable.MPMYPBC):
            self.x[1] -= ti.floor(self.x[1] / GlobalVariable.MPMYSIZE) * GlobalVariable.MPMYSIZE

    @ti.func
    def _update_stress(self, stress):
        self.pressure += 1./3. * (stress[0] + stress[1] + stress[2])

    @ti.func
    def _get_mean_stress(self):
        return self.pressure

    @ti.func
    def _update_rigid_body(self, dt):
        pass
    
    @ti.func
    def _compute_particle_velocity(self, xg):
        return self.v - self.velocity_gradient @ (self.x - xg)

@ti.dataclass
class ParticleCloudTwoPhase2D:      # memory usage: 108B
    particleID: int
    bodyID: ti.u8
    materialID: ti.u8
    active: ti.u8
    m: float
    ms: float    # soild phase
    mf: float    # fluid phase
    vol: float
    porosity: float
    x: vec2f
    v: vec2f
    vs: vec2f
    vf: vec2f
    stress: vec6f
    pressure: float
    permeability: float
    drag_factor: float
    fluid_velocity_gradient: mat2x2
    solid_velocity_gradient: mat2x2
    fix_v: vec2u8

    @ti.func
    def _restart(self, bodyID, materialID, active, mass, mass_s, mass_f, position, velocity,velocity_s, velocity_f, 
                 volume, porosity, stress, pressure, permeability, fluid_velocity_gradient, solid_velocity_gradient, fix_v):
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.active = ti.u8(active)
        self.m = float(mass)
        self.ms = float(mass_s)
        self.mf = float(mass_f)
        self.x = float(position)
        self.v = float(velocity)
        self.vs = float(velocity_s)
        self.vf = float(velocity_f)
        self.vol = float(volume)
        self.porosity = float(porosity)
        self.stress = float(stress)
        self.pressure = float(pressure)
        self.permeability = float(permeability)
        self.drag_factor = 1.
        self.fluid_velocity_gradient = float(fluid_velocity_gradient)
        self.solid_velocity_gradient = float(solid_velocity_gradient)
        self.fix_v = ti.cast(fix_v, ti.u8)

    @ti.func
    def _set_essential(self, particleID, bodyID, materialID, densitys, densityf, porosity, particle_volume, position, init_v, fix_v, permeability):
        self.particleID = particleID
        self.active = ti.u8(1)
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.vol = float(particle_volume)
        self.porosity = float(porosity)
        self.ms = float(particle_volume * densitys * (1.0 - porosity))
        self.mf = float(particle_volume * densityf * porosity)
        self.m = self.ms + self.mf
        self.x = float(position)
        self.v = init_v
        self.vs = init_v
        self.vf = init_v
        self.permeability = float(permeability)
        self.drag_factor = 1.
        self.fix_v = fix_v

    @ti.func
    def _add_gravity_field(self, gamma):
        if ti.static(self.stress.n == 6):
            self.stress[0] += float(gamma[0, 0])
            self.stress[1] += float(gamma[1, 1])
            self.stress[2] += float(gamma[2, 2])
            self.stress[3] += 0.5 * float(gamma[0, 1] + gamma[1, 0])
            self.stress[4] += 0.5 * float(gamma[1, 2] + gamma[2, 1])
            self.stress[5] += 0.5 * float(gamma[0, 2] + gamma[2, 0])
        elif ti.static(self.stress.n == 3):
            self.stress += float(gamma)

    @ti.func
    def _update_stress(self, stress):
        if ti.static(self.stress.n == 6):
            self.stress += stress
        elif ti.static(self.stress.n == 3):
            self.stress += mat3x3([stress[0], stress[3], stress[5]],
                                  [stress[3], stress[1], stress[4]],
                                  [stress[5], stress[4], stress[2]])
            
    @ti.func
    def _get_mean_stress(self):
        pressure = 0.
        if ti.static(self.stress.n == 6):
            pressure = 1./3. * (self.stress[0] + self.stress[1] + self.stress[2])
        elif ti.static(self.stress.n == 3):
            pressure = 1./3. * (self.stress[0, 0] + self.stress[1, 1] + self.stress[2, 2])
        return pressure

    @ti.func   # total (solid+fluid), fluid only
    def _compute_external_force(self, gravity):
        gvec = vec2f(gravity[0], gravity[1])
        # Buoyancy: solid phase displaced fluid, reducing effective weight
        # rho_f = fluid density from particle mass and volume
        rho_f = self.mf / ti.max(self.vol * self.porosity, 1e-12)
        # Solid volume = solid_mass / solid_density
        rho_s = 2650.0  # solid grain density (kg/m^3)
        vsolid = self.ms / ti.max(rho_s, 1e-12)
        # Buoyancy force = weight of displaced fluid
        buoyancy = rho_f * vsolid * gvec
        # Total: unchanged (m*g for mixture)
        # Fluid: mf*g + buoyancy (gets reaction force from displaced fluid)
        # Solid: computed as total - fluid = ms*g - buoyancy (reduced weight)
        return self.m * gvec, self.mf * gvec + buoyancy
    
    @ti.func
    def _compute_drag_force(self, gravity):
        # Use runtime gravity magnitude and particle-carried fluid density
        # instead of hard-coded constants (9.8, 1000).
        gmag = ti.sqrt(gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2])
        rho_f = self.mf / ti.max(self.vol * self.porosity, 1e-12)
        drag_coeff = self.porosity * self.porosity * rho_f * gmag * self.vol / ti.max(self.permeability, 1e-12)
        return -self.drag_factor * drag_coeff * (self.vf - self.vs)
    
    @ti.func  # total internal force, fluid internal force
    def _compute_internal_force(self):
        fluid_pressure =  ZEROVEC6f
        fluid_pressure[0] = self.pressure
        fluid_pressure[1] = self.pressure
        fluid_pressure[2] = self.pressure
        # TwoPhaseSingleLayer pore-pressure coupling (Biot-like):
        # internal term should contribute div(sigma') - alpha * grad(p_f),
        # represented by sigma = sigma' - p_f I in the stress-like term below.
        return -self.vol * (self.stress - fluid_pressure), self.vol * self.porosity * fluid_pressure
    
    @ti.func
    def _update_particle_state(self, dt, alpha, vPIC, vFLIP, vPICs, vFLIPs, vPICf, vFLIPf):
        v0 = self.v
        v0s = self.vs
        v0f = self.vf
        flag1 = int(self.fix_v)
        flag2 = Zero2OneVector(flag1)
        self.v = (alpha * vPIC + (1 - alpha) * (vFLIP + v0)) * flag2 + v0 * flag1
        self.vs = (alpha * vPICs + (1 - alpha) * (vFLIPs + v0s)) * flag2 + v0s * flag1
        self.vf = (alpha * vPICf + (1 - alpha) * (vFLIPf + v0f)) * flag2 + v0f * flag1
        self.x += vPIC * dt[None] * flag2 + v0 * dt[None] * flag1
        # 若粒子在单步内穿越背景网格范围，立即截断位置并反射速度，避免约束失效
        if GlobalVariable.MPMXSIZE > 0.:
            if self.x[0] < 0.:
                self.x[0] = 0.
                self.v[0] = abs(self.v[0])
                self.vs[0] = abs(self.vs[0])
                self.vf[0] = abs(self.vf[0])
            elif self.x[0] > GlobalVariable.MPMXSIZE:
                self.x[0] = GlobalVariable.MPMXSIZE
                self.v[0] = -abs(self.v[0])
                self.vs[0] = -abs(self.vs[0])
                self.vf[0] = -abs(self.vf[0])
        if GlobalVariable.MPMYSIZE > 0.:
            if self.x[1] < 0.:
                self.x[1] = 0.
                self.v[1] = abs(self.v[1])
                self.vs[1] = abs(self.vs[1])
                self.vf[1] = abs(self.vf[1])
            elif self.x[1] > GlobalVariable.MPMYSIZE:
                self.x[1] = GlobalVariable.MPMYSIZE
                self.v[1] = -abs(self.v[1])
                self.vs[1] = -abs(self.vs[1])
                self.vf[1] = -abs(self.vf[1])
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[0] -= ti.floor(self.x[0] / GlobalVariable.MPMXSIZE) * GlobalVariable.MPMXSIZE
        if ti.static(GlobalVariable.MPMYPBC):
            self.x[1] -= ti.floor(self.x[1] / GlobalVariable.MPMYSIZE) * GlobalVariable.MPMYSIZE

    @ti.func
    def _update_rigid_body(self, dt):
        self.x += self.v * dt[None]
    
    @ti.func
    def _compute_particle_velocity(self, xg):
        return self.v - self.solid_velocity_gradient @ (self.x - xg)


@ti.dataclass
class ParticleCloudTwoFluid2D:
    # Water-sediment two-fluid (Eulerian-Eulerian) material point.
    # A single particle carries BOTH phases and moves at the WATER velocity u_f (== self.v).
    # self.vs is the sediment velocity u_s; self.concentration is the sediment volume
    # fraction alpha_s (alpha_f + alpha_s = 1).
    particleID: int
    bodyID: ti.u8
    materialID: ti.u8
    active: ti.u8
    m: float          # total mass = mf + ms
    mf: float         # water mass (conserved; particle advects with water velocity)
    ms: float         # sediment mass = rho_s * alpha_s * vol
    vol: float        # particle volume
    concentration: float   # alpha_s
    rho_s: float      # sediment grain density (constant)
    x: vec2f
    v: vec2f          # water velocity u_f
    vs: vec2f         # sediment velocity u_s
    stress: vec6f     # water-phase total stress  sigma_f  = -alpha_f p I + alpha_f tau_f
    stress_s: vec6f   # sediment-phase total stress sigma_s = -alpha_s p I + alpha_s tau_s
    pressure: float   # shared mixture pressure p_f (Eq 4.77)
    pressure_eff: float   # pressure actually entering the momentum equation (p_f + artificial bulk pressure)
    gamma: float      # drag coupling coefficient (Eq 4.37)
    eps_s: float      # sediment SPS diffusivity eps_s = nu_f^SPS / Sc (Eq 4.41)
    nu_s_eff: float   # sediment effective kinematic viscosity nu_s0 + nu_s^SPS
    concentration_gradient: vec2f   # spatial gradient of alpha_s (d alpha_s / dx)
    fluid_velocity_gradient: mat2x2
    sediment_velocity_gradient: mat2x2
    fix_v: vec2u8

    @ti.func
    def _restart(self, bodyID, materialID, active, mass, mass_s, mass_f, position, velocity, velocity_s,
                 volume, concentration, stress, stress_s, pressure, rho_s, fluid_velocity_gradient, sediment_velocity_gradient, fix_v):
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.active = ti.u8(active)
        self.m = float(mass)
        self.ms = float(mass_s)
        self.mf = float(mass_f)
        self.x = float(position)
        self.v = float(velocity)
        self.vs = float(velocity_s)
        self.vol = float(volume)
        self.concentration = float(concentration)
        self.stress = float(stress)
        self.stress_s = float(stress_s)
        self.pressure = float(pressure)
        self.pressure_eff = float(pressure)
        self.rho_s = float(rho_s)
        self.fluid_velocity_gradient = float(fluid_velocity_gradient)
        self.sediment_velocity_gradient = float(sediment_velocity_gradient)
        self.fix_v = ti.cast(fix_v, ti.u8)

    @ti.func
    def _set_essential(self, particleID, bodyID, materialID, densitys, densityf, concentration, particle_volume, position, init_v, fix_v):
        self.particleID = particleID
        self.active = ti.u8(1)
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.vol = float(particle_volume)
        self.concentration = float(concentration)
        self.rho_s = float(densitys)
        self.ms = float(particle_volume * densitys * concentration)
        self.mf = float(particle_volume * densityf * (1.0 - concentration))
        self.m = self.ms + self.mf
        self.x = float(position)
        self.v = init_v
        self.vs = init_v
        self.pressure = 0.
        self.pressure_eff = 0.
        self.gamma = 0.
        self.eps_s = 0.
        self.nu_s_eff = 0.
        self.concentration_gradient = ZEROVEC2f
        self.fix_v = fix_v

    @ti.func
    def _add_gravity_field(self, gamma):
        if ti.static(self.stress.n == 6):
            self.stress[0] += float(gamma[0, 0])
            self.stress[1] += float(gamma[1, 1])
            self.stress[2] += float(gamma[2, 2])
            self.stress[3] += 0.5 * float(gamma[0, 1] + gamma[1, 0])
            self.stress[4] += 0.5 * float(gamma[1, 2] + gamma[2, 1])
            self.stress[5] += 0.5 * float(gamma[0, 2] + gamma[2, 0])
        elif ti.static(self.stress.n == 3):
            self.stress += float(gamma)

    @ti.func
    def _update_stress(self, stress):
        if ti.static(self.stress.n == 6):
            self.stress += stress
        elif ti.static(self.stress.n == 3):
            self.stress += mat3x3([stress[0], stress[3], stress[5]],
                                  [stress[3], stress[1], stress[4]],
                                  [stress[5], stress[4], stress[2]])

    @ti.func
    def _get_mean_stress(self):
        pressure = 0.
        if ti.static(self.stress.n == 6):
            pressure = 1./3. * (self.stress[0] + self.stress[1] + self.stress[2])
        elif ti.static(self.stress.n == 3):
            pressure = 1./3. * (self.stress[0, 0] + self.stress[1, 1] + self.stress[2, 2])
        return pressure

    @ti.func    # (water external force, sediment external force)
    def _compute_external_force(self, gravity):
        gvec = vec2f(gravity[0], gravity[1])
        # Buoyancy is produced by the shared pressure gradient; gravity acts on each phase's own mass.
        return self.mf * gvec, self.ms * gvec

    @ti.func    # (water internal force [voigt], sediment internal force [voigt])
    def _compute_internal_force(self):
        return -self.vol * self.stress, -self.vol * self.stress_s

    @ti.func    # drag force acting on the WATER phase; sediment gets the equal-and-opposite force
    def _compute_drag_force(self):
        # gamma * alpha_s * vol * (u_f - u_s), sign convention returns the water-side force
        return -self.gamma * self.concentration * self.vol * (self.v - self.vs)

    @ti.func
    def _update_particle_state(self, dt, alpha, vPICf, vFLIPf, vPICs, vFLIPs):
        v0 = self.v
        v0s = self.vs
        flag1 = int(self.fix_v)
        flag2 = Zero2OneVector(flag1)
        self.v = (alpha * vPICf + (1. - alpha) * (vFLIPf + v0)) * flag2 + v0 * flag1
        self.vs = (alpha * vPICs + (1. - alpha) * (vFLIPs + v0s)) * flag2 + v0s * flag1
        self.x += vPICf * dt[None] * flag2 + v0 * dt[None] * flag1
        if GlobalVariable.MPMXSIZE > 0.:
            if self.x[0] < 0.:
                self.x[0] = 0.
                self.v[0] = abs(self.v[0])
                self.vs[0] = abs(self.vs[0])
            elif self.x[0] > GlobalVariable.MPMXSIZE:
                self.x[0] = GlobalVariable.MPMXSIZE
                self.v[0] = -abs(self.v[0])
                self.vs[0] = -abs(self.vs[0])
        if GlobalVariable.MPMYSIZE > 0.:
            if self.x[1] < 0.:
                self.x[1] = 0.
                self.v[1] = abs(self.v[1])
                self.vs[1] = abs(self.vs[1])
            elif self.x[1] > GlobalVariable.MPMYSIZE:
                self.x[1] = GlobalVariable.MPMYSIZE
                self.v[1] = -abs(self.v[1])
                self.vs[1] = -abs(self.vs[1])

    @ti.func
    def _update_rigid_body(self, dt):
        self.x += self.v * dt[None]

    @ti.func
    def _compute_particle_velocity(self, xg):
        return self.v - self.fluid_velocity_gradient @ (self.x - xg)


@ti.dataclass
class ParticleCloud2DAxisy:  # memory usage: 108B
    particleID: int
    bodyID: ti.u8
    materialID: ti.u8
    active: ti.u8
    m: float
    vol: float
    x: vec2f
    v: vec2f
    stress: vec6f
    velocity_gradient: mat3x3
    fix_v: vec2u8

    @ti.func
    def _restart(self, bodyID, materialID, active, mass, position, velocity, volume, stress, velocity_gradient, fix_v):
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.active = ti.u8(active)
        self.m = float(mass)
        self.x = float(position)
        self.v = float(velocity)
        self.vol = float(volume)
        self.stress = float(stress)
        self.velocity_gradient = float(velocity_gradient)
        self.fix_v = ti.cast(fix_v, ti.u8)

    @ti.func
    def _set_essential(self, particleID, bodyID, materialID, density, particle_volume, position, init_v, fix_v):
        self.particleID = particleID
        self.active = ti.u8(1)
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.vol = float(position[0] * particle_volume)
        self.m = float(position[0] * particle_volume * density)
        self.x = float(position)
        self.v = init_v
        self.fix_v = fix_v

    @ti.func
    def _add_gravity_field(self, gamma):
        if ti.static(self.stress.n == 6):
            self.stress[0] += float(gamma[0, 0])
            self.stress[1] += float(gamma[1, 1])
            self.stress[2] += float(gamma[2, 2])
            self.stress[3] += 0.5 * float(gamma[0, 1] + gamma[1, 0])
            self.stress[4] += 0.5 * float(gamma[1, 2] + gamma[2, 1])
            self.stress[5] += 0.5 * float(gamma[0, 2] + gamma[2, 0])
        elif ti.static(self.stress.n == 3):
            self.stress += float(gamma)

    @ti.func
    def _compute_external_force(self, gravity):
        return self.m * vec2f(gravity[0], gravity[1])

    @ti.func
    def _compute_internal_force(self):
        return -self.vol * self.stress

    @ti.func
    def _update_particle_state(self, dt, alpha, vPIC, vFLIP):
        v0 = self.v
        flag1 = int(self.fix_v)
        flag2 = Zero2OneVector(flag1)
        self.v = (alpha * vPIC + (1 - alpha) * (vFLIP * dt[None] + v0)) * flag2 + v0 * flag1
        self.x += vPIC * dt[None] * flag2 + v0 * dt[None] * flag1
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[0] -= ti.floor(self.x[0] / GlobalVariable.MPMXSIZE) * GlobalVariable.MPMXSIZE
        if ti.static(GlobalVariable.MPMYPBC):
            self.x[1] -= ti.floor(self.x[1] / GlobalVariable.MPMYSIZE) * GlobalVariable.MPMYSIZE

    @ti.func
    def _update_stress(self, stress):
        if ti.static(self.stress.n == 6):
            self.stress += stress
        elif ti.static(self.stress.n == 3):
            self.stress += mat3x3([stress[0], stress[3], stress[5]],
                                  [stress[3], stress[1], stress[4]],
                                  [stress[5], stress[4], stress[2]])
            
    @ti.func
    def _get_mean_stress(self):
        pressure = 0.
        if ti.static(self.stress.n == 6):
            pressure = 1./3. * (self.stress[0] + self.stress[1] + self.stress[2])
        elif ti.static(self.stress.n == 3):
            pressure = 1./3. * (self.stress[0, 0] + self.stress[1, 1] + self.stress[2, 2])
        return pressure

    @ti.func
    def _update_rigid_body(self, dt):
        self.x += self.v * dt[None]

    @ti.func
    def _compute_particle_velocity(self, xg):
        return self.v - self.velocity_gradient @ (self.x - xg)

@ti.dataclass
class LargeScaleParticle:
    # Reduced-memory particle used for G2P2G mode; still needs velocity gradient
    # support when Taylor/APIC projection is enabled.
    particleID: int
    bodyID: ti.u8
    materialID: ti.u8
    active: ti.u8
    m: float
    vol: float
    x: vec3f
    v: vec3f
    stress: vec6f
    velocity_gradient: mat3x3
    fix_v: vec3u8

    @ti.func
    def _restart(self, bodyID, materialID, active, mass, position, velocity, volume, stress, velocity_gradient, fix_v):
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.active = ti.u8(active)
        self.m = float(mass)
        self.x = vec3f(position)
        self.v = vec3f(velocity)
        self.vol = float(volume)
        self.stress = vec6f(stress)
        self.velocity_gradient = mat3x3(velocity_gradient)
        self.fix_v = vec3u8(fix_v)

    @ti.func
    def _set_essential(self, particleID, bodyID, materialID, density, particle_volume, position, init_v, fix_v):
        self.particleID = particleID
        self.active = ti.u8(1)
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.m = float(particle_volume * density)
        self.x = vec3f(position)
        self.v = vec3f(init_v)
        self.vol = float(particle_volume)
        self.fix_v = fix_v

    @ti.func
    def _add_gravity_field(self, gamma):
        if ti.static(self.stress.n == 6):
            self.stress[0] += float(gamma[0, 0])
            self.stress[1] += float(gamma[1, 1])
            self.stress[2] += float(gamma[2, 2])
            self.stress[3] += 0.5 * float(gamma[0, 1] + gamma[1, 0])
            self.stress[4] += 0.5 * float(gamma[1, 2] + gamma[2, 1])
            self.stress[5] += 0.5 * float(gamma[0, 2] + gamma[2, 0])
        elif ti.static(self.stress.n == 3):
            self.stress += float(gamma)

    @ti.func
    def _update_stress(self, stress):
        if ti.static(self.stress.n == 6):
            self.stress += stress
        elif ti.static(self.stress.n == 3):
            self.stress += mat3x3([stress[0], stress[3], stress[5]],
                                  [stress[3], stress[1], stress[4]],
                                  [stress[5], stress[4], stress[2]])
            
    @ti.func
    def _get_mean_stress(self):
        pressure = 0.
        if ti.static(self.stress.n == 6):
            pressure = 1./3. * (self.stress[0] + self.stress[1] + self.stress[2])
        elif ti.static(self.stress.n == 3):
            pressure = 1./3. * (self.stress[0, 0] + self.stress[1, 1] + self.stress[2, 2])
        return pressure

    @ti.func
    def _update_rigid_body(self, dt):
        self.x += self.v * dt[None]

    @ti.func
    def _compute_particle_velocity(self, xg):
        return self.v - self.velocity_gradient @ (self.x - xg)

@ti.dataclass
class ParticleCloud:      
    particleID: int
    bodyID: ti.u8
    materialID: ti.u8
    active: ti.u8
    m: float
    vol: float
    x: vec3f
    v: vec3f
    stress: vec6f
    velocity_gradient: mat3x3
    fix_v: vec3u8

    @ti.func
    def _restart(self, bodyID, materialID, active, mass, position, velocity, volume, stress, velocity_gradient, fix_v):
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.active = ti.u8(active)
        self.m = float(mass)
        self.x = vec3f(position)
        self.v = vec3f(velocity)
        self.vol = float(volume)
        self.stress = vec6f(stress)
        self.velocity_gradient = mat3x3(velocity_gradient)
        self.fix_v = vec3u8(fix_v)

    @ti.func
    def _set_essential(self, particleID, bodyID, materialID, density, particle_volume, position, init_v, fix_v):
        self.particleID = particleID
        self.active = ti.u8(1)
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.vol = float(particle_volume)
        self.m = float(particle_volume * density)
        self.x = float(position)
        self.v = init_v
        self.fix_v = fix_v

    @ti.func
    def _add_gravity_field(self, gamma):
        if ti.static(self.stress.n == 6):
            self.stress[0] += float(gamma[0, 0])
            self.stress[1] += float(gamma[1, 1])
            self.stress[2] += float(gamma[2, 2])
            self.stress[3] += 0.5 * float(gamma[0, 1] + gamma[1, 0])
            self.stress[4] += 0.5 * float(gamma[1, 2] + gamma[2, 1])
            self.stress[5] += 0.5 * float(gamma[0, 2] + gamma[2, 0])
        elif ti.static(self.stress.n == 3):
            self.stress += float(gamma)

    @ti.func
    def _compute_external_force(self, gravity):
        return self.m * gravity 
    
    @ti.func
    def _compute_internal_force(self):
        return -self.vol * self.stress 
    
    @ti.func
    def _update_particle_state(self, dt, alpha, vPIC, vFLIP):
        v0 = self.v
        flag1 = int(self.fix_v)
        flag2 = Zero2OneVector(flag1)
        self.v = (alpha * vPIC + (1 - alpha) * (vFLIP * dt[None] + v0)) * flag2 + v0 * flag1
        self.x += vPIC * dt[None] * flag2 + v0 * dt[None] * flag1
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[0] -= ti.floor(self.x[0] / GlobalVariable.MPMXSIZE) * GlobalVariable.MPMXSIZE
        if ti.static(GlobalVariable.MPMYPBC):
            self.x[1] -= ti.floor(self.x[1] / GlobalVariable.MPMYSIZE) * GlobalVariable.MPMYSIZE
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[2] -= ti.floor(self.x[2] / GlobalVariable.MPMZSIZE) * GlobalVariable.MPMZSIZE

    @ti.func
    def _update_stress(self, stress):
        if ti.static(self.stress.n == 6):
            self.stress += stress
        elif ti.static(self.stress.n == 3):
            self.stress += mat3x3([stress[0], stress[3], stress[5]],
                                  [stress[3], stress[1], stress[4]],
                                  [stress[5], stress[4], stress[2]])
            
    @ti.func
    def _get_mean_stress(self):
        pressure = 0.
        if ti.static(self.stress.n == 6):
            pressure = 1./3. * (self.stress[0] + self.stress[1] + self.stress[2])
        elif ti.static(self.stress.n == 3):
            pressure = 1./3. * (self.stress[0, 0] + self.stress[1, 1] + self.stress[2, 2])
        return pressure

    @ti.func
    def _update_rigid_body(self, dt):
        self.x += self.v * dt[None]
    
    @ti.func
    def _compute_particle_velocity(self, xg):
        return self.v - self.velocity_gradient @ (self.x - xg)


@ti.dataclass
class ParticleCoupling:      # memory usage: 108B
    particleID: int
    bodyID: ti.u8
    materialID: ti.u8
    active: ti.u8
    coupling: ti.u8
    m: float
    vol: float
    rad: float
    x: vec3f
    verletDisp: vec3f
    v: vec3f
    external_force: vec3f
    stress: vec6f
    velocity_gradient: mat3x3
    fix_v: vec3u8

    @ti.func
    def _restart(self, bodyID, materialID, active, mass, position, velocity, volume, stress, velocity_gradient, fix_v):
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.active = ti.u8(active)
        self.m = float(mass)
        self.x = float(position)
        self.v = float(velocity)
        self.vol = float(volume)
        self.stress = float(stress)
        self.velocity_gradient = float(velocity_gradient)
        self.fix_v = ti.cast(fix_v, ti.u8)

    @ti.func
    def _set_essential(self, particleID, bodyID, materialID, density, particle_volume, position, init_v, fix_v):
        self.particleID = particleID
        self.active = ti.u8(1)
        self.coupling = ti.u8(1)
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.vol = float(particle_volume)
        self.rad = 0.5 * float((particle_volume) ** (1./3.))
        self.m = float(particle_volume * density)
        self.x = float(position)
        self.v = init_v
        self.fix_v = fix_v

    @ti.func
    def _add_gravity_field(self, gamma):
        if ti.static(self.stress.n == 6):
            self.stress[0] += float(gamma[0, 0])
            self.stress[1] += float(gamma[1, 1])
            self.stress[2] += float(gamma[2, 2])
            self.stress[3] += 0.5 * float(gamma[0, 1] + gamma[1, 0])
            self.stress[4] += 0.5 * float(gamma[1, 2] + gamma[2, 1])
            self.stress[5] += 0.5 * float(gamma[0, 2] + gamma[2, 0])
        elif ti.static(self.stress.n == 3):
            self.stress += float(gamma)

    @ti.func
    def _reset_contact_force(self):
        self.external_force = ZEROVEC3f

    @ti.func
    def _reset_mass_density(self):
        self.mass_density = 0.

    @ti.func
    def _compute_external_force(self, gravity):
        return self.m * gravity + self.external_force
    
    @ti.func
    def _compute_internal_force(self):
        return -self.vol * self.stress 

    @ti.func
    def _update_particle_state(self, dt, alpha, vPIC, vFLIP):
        v0 = self.v
        flag1 = int(self.fix_v)
        flag2 = Zero2OneVector(flag1)
        self.v = (alpha * vPIC + (1 - alpha) * (vFLIP * dt[None] + v0)) * flag2 + v0 * flag1
        deltax = vPIC * dt[None] * flag2 + v0 * dt[None] * flag1
        self.x += deltax
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[0] -= ti.floor(self.x[0] / GlobalVariable.MPMXSIZE) * GlobalVariable.MPMXSIZE
        if ti.static(GlobalVariable.MPMYPBC):
            self.x[1] -= ti.floor(self.x[1] / GlobalVariable.MPMYSIZE) * GlobalVariable.MPMYSIZE
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[2] -= ti.floor(self.x[2] / GlobalVariable.MPMZSIZE) * GlobalVariable.MPMZSIZE
        if int(self.coupling) == 1:
            self.verletDisp += deltax
    
    @ti.func
    def _update_stress(self, stress):
        if ti.static(self.stress.n == 6):
            self.stress += stress
        elif ti.static(self.stress.n == 3):
            self.stress += mat3x3([stress[0], stress[3], stress[5]],
                                  [stress[3], stress[1], stress[4]],
                                  [stress[5], stress[4], stress[2]])
            
    @ti.func
    def _get_mean_stress(self):
        pressure = 0.
        if ti.static(self.stress.n == 6):
            pressure = 1./3. * (self.stress[0] + self.stress[1] + self.stress[2])
        elif ti.static(self.stress.n == 3):
            pressure = 1./3. * (self.stress[0, 0] + self.stress[1, 1] + self.stress[2, 2])
        return pressure

    @ti.func
    def _update_rigid_body(self, dt):
        deltax = self.v * dt[None]
        self.x += deltax
        if int(self.coupling) == 1:
            self.verletDisp += deltax
    
    @ti.func
    def _compute_particle_velocity(self, xg):
        return self.v - self.velocity_gradient @ (self.x - xg)
    
    @ti.func
    def _update_contact_interaction(self, cforce, ctorque):
        self.external_force += cforce
    
    @ti.func
    def _get_position(self): return self.x

    @ti.func
    def _get_contact_radius(self, gapn): return self.rad + gapn

    @ti.func
    def _get_radius(self): return self.rad

    @ti.func
    def _get_mass(self): return self.m

    @ti.func
    def _get_velocity(self): return self.v

    @ti.func
    def _get_angular_velocity(self): return ZEROVEC3f

@ti.dataclass
class ImplicitParticleCoupling:
    particleID: int
    bodyID: ti.u8
    materialID: ti.u8
    active: ti.u8
    coupling: ti.u8
    m: float
    vol: float
    rad: float
    x: vec3f
    a: vec3f
    verletDisp: vec3f
    v: vec3f
    external_force: vec3f
    stress: vec6f
    velocity_gradient: mat2x2
    fix_v: vec3u8

    @ti.func
    def _restart(self, bodyID, materialID, active, mass, position, velocity, volume, stress, velocity_gradient, fix_v):
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.active = ti.u8(active)
        self.m = float(mass)
        self.x = float(position)
        self.v = float(velocity)
        self.vol = float(volume)
        self.stress = float(stress)
        self.velocity_gradient = float(velocity_gradient)
        self.fix_v = ti.cast(fix_v, ti.u8)

    @ti.func
    def _set_essential(self, particleID, bodyID, materialID, density, particle_volume, position, init_v, fix_v):
        self.particleID = particleID
        self.active = ti.u8(1)
        self.coupling = ti.u8(1)
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.vol = float(particle_volume)
        self.rad = 0.5 * float((particle_volume) ** (1./3.))
        self.m = float(particle_volume * density)
        self.x = float(position)
        self.v = init_v
        self.fix_v = fix_v

    @ti.func
    def _add_gravity_field(self, gamma):
        if ti.static(self.stress.n == 6):
            self.stress[0] += float(gamma[0, 0])
            self.stress[1] += float(gamma[1, 1])
            self.stress[2] += float(gamma[2, 2])
            self.stress[3] += 0.5 * float(gamma[0, 1] + gamma[1, 0])
            self.stress[4] += 0.5 * float(gamma[1, 2] + gamma[2, 1])
            self.stress[5] += 0.5 * float(gamma[0, 2] + gamma[2, 0])
        elif ti.static(self.stress.n == 3):
            self.stress += float(gamma)

    @ti.func
    def _update_stress(self, stress):
        if ti.static(self.stress.n == 6):
            self.stress += stress
        elif ti.static(self.stress.n == 3):
            self.stress += mat3x3([stress[0], stress[3], stress[5]],
                                  [stress[3], stress[1], stress[4]],
                                  [stress[5], stress[4], stress[2]])
            
    @ti.func
    def _get_mean_stress(self):
        pressure = 0.
        if ti.static(self.stress.n == 6):
            pressure = 1./3. * (self.stress[0] + self.stress[1] + self.stress[2])
        elif ti.static(self.stress.n == 3):
            pressure = 1./3. * (self.stress[0, 0] + self.stress[1, 1] + self.stress[2, 2])
        return pressure

    @ti.func
    def _reset_contact_force(self):
        self.external_force = ZEROVEC3f

    @ti.func
    def _reset_mass_density(self):
        self.mass_density = 0.

    @ti.func
    def _compute_external_force(self, gravity):
        return self.m * gravity + self.external_force 
    
    @ti.func
    def _compute_internal_force(self):
        return -self.vol * self.stress 

    @ti.func
    def _update_particle_state(self, dt, alpha, vPIC, acc, disp):
        v0 = self.v
        flag1 = int(self.fix_v)
        flag2 = Zero2OneVector(flag1)
        vFLIP = 0.5 * (acc + self.a) * dt[None]
        self.a = acc
        self.v = (alpha * vPIC + (1 - alpha) * (vFLIP + v0)) * flag2 + v0 * flag1
        deltax = disp * flag2 + v0 * dt[None] * flag1
        self.x += deltax
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[0] -= ti.floor(self.x[0] / GlobalVariable.MPMXSIZE) * GlobalVariable.MPMXSIZE
        if ti.static(GlobalVariable.MPMYPBC):
            self.x[1] -= ti.floor(self.x[1] / GlobalVariable.MPMYSIZE) * GlobalVariable.MPMYSIZE
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[2] -= ti.floor(self.x[2] / GlobalVariable.MPMZSIZE) * GlobalVariable.MPMZSIZE
        if int(self.coupling) == 1:
            self.verletDisp += deltax

    @ti.func
    def _update_rigid_body(self, dt):
        deltax = self.v * dt[None]
        self.x += deltax
        if int(self.coupling) == 1:
            self.verletDisp += deltax
    
    @ti.func
    def _compute_particle_velocity(self, xg):
        return self.v - self.velocity_gradient @ (self.x - xg)
    
    @ti.func
    def _update_contact_interaction(self, cforce, ctorque):
        self.external_force += cforce
    
    @ti.func
    def _get_position(self): return self.x

    @ti.func
    def _get_contact_radius(self, gapn): return self.rad + gapn

    @ti.func
    def _get_radius(self): return self.rad

    @ti.func
    def _get_mass(self): return self.m

    @ti.func
    def _get_velocity(self): return self.v

    @ti.func
    def _get_angular_velocity(self): return ZEROVEC3f


@ti.dataclass
class ImplicitParticle:
    particleID: int
    bodyID: ti.u8
    materialID: ti.u8
    active: ti.u8
    m: float
    vol: float
    vol0 : float
    x: vec3f
    v: vec3f
    a: vec3f
    stress: vec6f
    stress0: vec6f
    velocity_gradient: mat3x3
    fix_v: vec3u8

    @ti.func
    def _restart(self, bodyID, materialID, active, mass, position, velocity, volume, stress, velocity_gradient, fix_v):
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.active = ti.u8(active)
        self.m = float(mass)
        self.x = float(position)
        self.v = float(velocity)
        self.vol = float(volume)
        self.vol0 = float(volume)
        self.stress = float(stress)
        self.stress0 = float(stress)
        self.velocity_gradient = float(velocity_gradient)
        self.fix_v = ti.cast(fix_v, ti.u8)

    @ti.func
    def _set_essential(self, particleID, bodyID, materialID, density, particle_volume, position, init_v, fix_v):
        self.particleID = particleID
        self.active = ti.u8(1)
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.vol = float(particle_volume)
        self.vol0 = float(particle_volume)
        self.m = float(particle_volume * density)
        self.x = float(position)
        self.v = init_v
        self.fix_v = fix_v

    @ti.func
    def _add_gravity_field(self, gamma):
        if ti.static(self.stress.n == 6):
            self.stress[0] += float(gamma[0, 0])
            self.stress[1] += float(gamma[1, 1])
            self.stress[2] += float(gamma[2, 2])
            self.stress[3] += 0.5 * float(gamma[0, 1] + gamma[1, 0])
            self.stress[4] += 0.5 * float(gamma[1, 2] + gamma[2, 1])
            self.stress[5] += 0.5 * float(gamma[0, 2] + gamma[2, 0])
        elif ti.static(self.stress.n == 3):
            self.stress += float(gamma)
        self.stress0 = self.stress

    @ti.func
    def _update_stress(self, stress):
        if ti.static(self.stress.n == 6):
            self.stress += stress
        elif ti.static(self.stress.n == 3):
            self.stress += mat3x3([stress[0], stress[3], stress[5]],
                                  [stress[3], stress[1], stress[4]],
                                  [stress[5], stress[4], stress[2]])
            
    @ti.func
    def _get_mean_stress(self):
        pressure = 0.
        if ti.static(self.stress.n == 6):
            pressure = 1./3. * (self.stress[0] + self.stress[1] + self.stress[2])
        elif ti.static(self.stress.n == 3):
            pressure = 1./3. * (self.stress[0, 0] + self.stress[1, 1] + self.stress[2, 2])
        return pressure

    @ti.func
    def _compute_external_force(self, gravity):
        return self.m * gravity 
    
    @ti.func
    def _compute_internal_force(self):
        return -self.vol * self.stress 
    
    @ti.func
    def _update_particle_state(self, dt, alpha, vPIC, acc, disp):
        v0 = self.v
        flag1 = int(self.fix_v)
        flag2 = Zero2OneVector(flag1)
        vFLIP = 0.5 * (acc + self.a) * dt[None]
        self.a = acc
        self.v = (alpha * vPIC + (1 - alpha) * (vFLIP + v0)) * flag2 + v0 * flag1
        self.x += disp * flag2 + v0 * dt[None] * flag1
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[0] -= ti.floor(self.x[0] / GlobalVariable.MPMXSIZE) * GlobalVariable.MPMXSIZE
        if ti.static(GlobalVariable.MPMYPBC):
            self.x[1] -= ti.floor(self.x[1] / GlobalVariable.MPMYSIZE) * GlobalVariable.MPMYSIZE
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[2] -= ti.floor(self.x[2] / GlobalVariable.MPMZSIZE) * GlobalVariable.MPMZSIZE

    @ti.func
    def _update_rigid_body(self, dt):
        self.x += self.v * dt[None]
    
    @ti.func
    def _compute_particle_velocity(self, xg):
        return self.v - self.velocity_gradient @ (self.x - xg)


@ti.dataclass
class ImplicitParticle2D:
    particleID: int
    bodyID: ti.u8
    materialID: ti.u8
    active: ti.u8
    m: float
    vol: float
    vol0 : float
    x: vec2f
    v: vec2f
    a: vec2f
    stress: vec6f
    stress0: vec6f
    velocity_gradient: mat2x2
    fix_v: vec2u8

    @ti.func
    def _restart(self, bodyID, materialID, active, mass, position, velocity, volume, stress, velocity_gradient, fix_v):
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.active = ti.u8(active)
        self.m = float(mass)
        self.x = float(position)
        self.v = float(velocity)
        self.vol = float(volume)
        self.vol0 = float(volume)
        self.stress = float(stress)
        self.stress0 = float(stress)
        self.velocity_gradient = float(velocity_gradient)
        self.fix_v = ti.cast(fix_v, ti.u8)

    @ti.func
    def _set_essential(self, particleID, bodyID, materialID, density, particle_volume, position, init_v, fix_v):
        self.particleID = particleID
        self.active = ti.u8(1)
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.vol = float(particle_volume)
        self.vol0 = float(particle_volume)
        self.m = float(particle_volume * density)
        self.x = float(position)
        self.v = init_v
        self.fix_v = fix_v

    @ti.func
    def _add_gravity_field(self, gamma):
        if ti.static(self.stress.n == 6):
            self.stress[0] += float(gamma[0, 0])
            self.stress[1] += float(gamma[1, 1])
            self.stress[2] += float(gamma[2, 2])
            self.stress[3] += 0.5 * float(gamma[0, 1] + gamma[1, 0])
            self.stress[4] += 0.5 * float(gamma[1, 2] + gamma[2, 1])
            self.stress[5] += 0.5 * float(gamma[0, 2] + gamma[2, 0])
        elif ti.static(self.stress.n == 3):
            self.stress += float(gamma)
        self.stress0 = self.stress

    @ti.func
    def _update_stress(self, stress):
        if ti.static(self.stress.n == 6):
            self.stress += stress
        elif ti.static(self.stress.n == 3):
            self.stress += mat3x3([stress[0], stress[3], stress[5]],
                                  [stress[3], stress[1], stress[4]],
                                  [stress[5], stress[4], stress[2]])
        self.stress0 = self.stress

    @ti.func
    def _get_mean_stress(self):
        pressure = 0.
        if ti.static(self.stress.n == 6):
            pressure = 1./3. * (self.stress[0] + self.stress[1] + self.stress[2])
        elif ti.static(self.stress.n == 3):
            pressure = 1./3. * (self.stress[0, 0] + self.stress[1, 1] + self.stress[2, 2])
        return pressure

    @ti.func
    def _set_particle_traction(self, traction):
        self.traction += float(traction)

    @ti.func
    def _compute_external_force(self, gravity):
        return self.m * vec2f(gravity[0], gravity[1]) 
    
    @ti.func
    def _compute_internal_force(self):
        return -self.vol * self.stress 
    
    @ti.func
    def _update_particle_state(self, dt, alpha, vPIC, acc, disp):
        v0 = self.v
        flag1 = int(self.fix_v)
        flag2 = Zero2OneVector(flag1)
        vFLIP = 0.5 * (acc + self.a) * dt[None]
        self.a = acc
        self.v = (alpha * vPIC + (1 - alpha) * (vFLIP + v0)) * flag2 + v0 * flag1
        self.x += disp * flag2 + v0 * dt[None] * flag1
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[0] -= ti.floor(self.x[0] / GlobalVariable.MPMXSIZE) * GlobalVariable.MPMXSIZE
        if ti.static(GlobalVariable.MPMYPBC):
            self.x[1] -= ti.floor(self.x[1] / GlobalVariable.MPMYSIZE) * GlobalVariable.MPMYSIZE

    @ti.func
    def _update_rigid_body(self, dt):
        self.x += self.v * dt[None]

@ti.dataclass
class ParticleCPDI:
    r0: vec3f
    r1: vec3f
    r2: vec3f

    @ti.func
    def _set(self, r0, r1, r2):
        self.r0 = r0
        self.r1 = r1
        self.r2 = r2

    @ti.func
    def _update(self, deformation_gradient):
        self.r0 = deformation_gradient @ self.r0
        self.r1 = deformation_gradient @ self.r1
        self.r2 = deformation_gradient @ self.r2

@ti.dataclass
class ParticleCloudIncompressible3D:      # memory usage: 108B
    particleID: int
    bodyID: ti.u8
    materialID: ti.u8
    active: ti.u8
    m: float
    vol: float
    x: vec3f
    v: vec3f
    pressure: float
    velocity_gradient: mat3x3
    fix_v: vec3u8

    @ti.func
    def _restart(self, bodyID, materialID, active, mass, position, velocity, volume, stress, velocity_gradient, fix_v):
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.active = ti.u8(active)
        self.m = float(mass)
        self.x = float(position)
        self.v = float(velocity)
        self.vol = float(volume)
        self.pressure = float(stress)
        self.velocity_gradient = float(velocity_gradient)
        self.fix_v = ti.cast(fix_v, ti.u8)

    @ti.func
    def _set_essential(self, particleID, bodyID, materialID, density, particle_volume, position, init_v, fix_v):
        self.particleID = particleID
        self.active = ti.u8(1)
        self.bodyID = ti.u8(bodyID)
        self.materialID = ti.u8(materialID)
        self.vol = float(particle_volume)
        self.m = float(particle_volume * density)
        self.x = float(position)
        self.v = init_v
        self.fix_v = fix_v

    @ti.func
    def _add_gravity_field(self, gamma):
        self.pressure += 1./3. * float(gamma[0, 0] + gamma[1, 1] + gamma[2, 2])

    @ti.func
    def _compute_external_force(self, gravity):
        return self.m * gravity
    
    @ti.func
    def _compute_internal_force(self):
        pass
    
    @ti.func
    def _update_particle_state(self, dt, alpha, vPIC, vFLIP):
        v0 = self.v
        self.v = alpha * vPIC + (1 - alpha) * (vFLIP + v0)
        self.x += vPIC * dt[None]
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[0] -= ti.floor(self.x[0] / GlobalVariable.MPMXSIZE) * GlobalVariable.MPMXSIZE
        if ti.static(GlobalVariable.MPMYPBC):
            self.x[1] -= ti.floor(self.x[1] / GlobalVariable.MPMYSIZE) * GlobalVariable.MPMYSIZE
        if ti.static(GlobalVariable.MPMXPBC):
            self.x[2] -= ti.floor(self.x[2] / GlobalVariable.MPMZSIZE) * GlobalVariable.MPMZSIZE

    @ti.func
    def _update_stress(self, stress):
        self.pressure += 1./3. * (stress[0] + stress[1] + stress[2])

    @ti.func
    def _get_mean_stress(self):
        return self.pressure

    @ti.func
    def _update_rigid_body(self, dt):
        pass
    
    @ti.func
    def _compute_particle_velocity(self, xg):
        return self.v - self.velocity_gradient @ (self.x - xg)
