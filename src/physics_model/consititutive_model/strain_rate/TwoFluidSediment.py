import taichi as ti

from src.physics_model.consititutive_model.MaterialModel import Fluid
from src.physics_model.consititutive_model.infinitesimal_strain.MaterialKernel import calculate_strain_rate2D
from src.utils.constants import EYE, ZEROVEC6f
from src.utils.ObjectIO import DictIO


@ti.data_oriented
class TwoFluidSedimentModel(Fluid):
    """Water-sediment two-fluid (Eulerian-Eulerian) constitutive model.

    Implements the closures of Shi Huabin, *水沙两相流数学模型及其应用* (Ch.4):
      - mixture equation of state                     (Eq. 4.77)
      - Schiller-Naumann + Richardson-Zaki drag       (Eq. 4.37-4.39)
      - Smagorinsky sub-particle stress (SPS)         (Eq. 4.44-4.46)
      - Ahilan-Sleath sediment molecular viscosity     (Eq. 4.32-4.33)
      - sediment turbulent diffusion eps_s            (Eq. 4.41)
    """
    def __init__(self, material_type="TwoFluidSediment", configuration="UL", solver_type="Explicit"):
        super().__init__(material_type, configuration, solver_type)
        self.rho_f0 = 1000.
        self.rho_s = 2650.
        self.dp = 0.0008
        self.nu_f0 = 1e-6
        self.cs = 0.100
        self.sc = 1.0
        self.alpha_sm = 0.65
        self.c0 = 31.3
        self.gamma_prime = 7.
        self.n = 5
        self.delta = 0.005
        self.filter_scale = 0.005
        self.concentration0 = 0.
        self.cl = 1.
        self.cq = 2.

    def model_initialize(self, material):
        rho_f0 = DictIO.GetAlternative(material, 'Density', 1000.)
        rho_s = DictIO.GetAlternative(material, 'SolidDensity', 2650.)
        dp = DictIO.GetAlternative(material, 'ParticleDiameter', 0.0008)
        nu_f0 = DictIO.GetAlternative(material, 'WaterKinematicViscosity', 1e-6)
        cs = DictIO.GetAlternative(material, 'SmagorinskyCoefficient', 0.100)
        sc = DictIO.GetAlternative(material, 'SchmidtNumber', 1.0)
        alpha_sm = DictIO.GetAlternative(material, 'MaxConcentration', 0.65)
        c0 = DictIO.GetAlternative(material, 'SoundSpeed', 31.3)
        gamma_prime = DictIO.GetAlternative(material, 'TaitExponent', 7.)
        n = DictIO.GetAlternative(material, 'DampingExponent', 5)
        delta = DictIO.GetAlternative(material, 'ElementLength', 0.005)
        filter_scale = DictIO.GetAlternative(material, 'FilterScale', delta)
        concentration0 = DictIO.GetAlternative(material, 'Concentration', 0.)
        cl = DictIO.GetAlternative(material, 'cL', 1.)
        cq = DictIO.GetAlternative(material, 'cQ', 2.)
        self.add_material(rho_f0, rho_s, dp, nu_f0, cs, sc, alpha_sm, c0, gamma_prime, n, delta, concentration0, cl, cq, filter_scale)

    def add_material(self, rho_f0, rho_s, dp, nu_f0, cs, sc, alpha_sm, c0, gamma_prime, n, delta, concentration0, cl=1., cq=2., filter_scale=None):
        self.rho_f0 = rho_f0
        self.rho_s = rho_s
        self.dp = dp
        self.nu_f0 = nu_f0
        self.cs = cs
        self.sc = sc
        self.alpha_sm = alpha_sm
        self.c0 = c0
        self.gamma_prime = gamma_prime
        self.n = n
        self.delta = delta
        self.filter_scale = filter_scale if filter_scale is not None else delta
        self.concentration0 = concentration0
        self.cl = cl
        self.cq = cq
        # mixture density at the reference concentration (used for mass cutoff / CFL)
        self.density = rho_f0 * (1. - concentration0) + rho_s * concentration0
        # mixture sound speed (Eq. 4.78) evaluated at the reference concentration:
        # this is an upper bound within the material (c_s increases with alpha_s).
        alpha_f = 1. - concentration0
        af_rho_f = rho_f0 * alpha_f
        as_rho_f0 = concentration0 * rho_f0
        rho_bar = af_rho_f + as_rho_f0
        rho_m = af_rho_f + concentration0 * rho_s
        ratio = rho_bar / rho_f0
        self.max_sound_speed = c0 * rho_bar / (af_rho_f * rho_m) ** 0.5 * ratio ** ((gamma_prime - 1.) / 2.)

    def print_message(self, materialID):
        print(" Constitutive Model Information ".center(71, '-'))
        print('Constitutive model = Water-Sediment Two-Fluid Model')
        print("Model ID: ", materialID)
        print("Water density (rho_f0) = ", self.rho_f0)
        print("Sediment density (rho_s) = ", self.rho_s)
        print("Particle diameter (dp) = ", self.dp)
        print("Water kinematic viscosity (nu_f0) = ", self.nu_f0)
        print("Smagorinsky coefficient (Cs) = ", self.cs)
        print("Schmidt number (Sc) = ", self.sc)
        print("Max concentration (alpha_sm) = ", self.alpha_sm)
        print("Sound speed (c0) = ", self.c0)
        print("Tait exponent (gamma') = ", self.gamma_prime)
        print("Default concentration (alpha_s0) = ", self.concentration0, '\n')

    def get_state_vars(self):
        if self.solver_type == 0:
            self._initialize_vars = self._initialize_vars_
        return self.define_state_vars()

    def define_state_vars(self):
        return {}

    def get_sound_speed(self, density, c0):
        return c0

    @ti.func
    def clamp_concentration(self, concentration):
        return ti.max(0., ti.min(concentration, self.alpha_sm))

    @ti.func
    def compute_mixture_pressure(self, alpha_f_rho_f, concentration):
        # Eq. 4.77
        alpha_f_rho_f = ti.max(alpha_f_rho_f, 1e-12)
        rho_bar = alpha_f_rho_f + concentration * self.rho_f0
        ratio = rho_bar / self.rho_f0
        prefactor = self.rho_f0 * self.c0 * self.c0 / self.gamma_prime
        return prefactor * (rho_bar / alpha_f_rho_f) * (ratio ** self.gamma_prime - 1.0)

    @ti.func
    def artificial_viscosity(self, volumetric_strain_rate):
        # Symmetric linear bulk viscosity (acts on BOTH compression and expansion) to
        # damp the weakly-compressible acoustic "breathing" oscillation; the quadratic
        # term stays compression-only (Von Neumann-Richtmyer shock capturing). Because
        # it acts on the divergence only, it leaves the (nearly incompressible) sediment
        # settling unaffected.
        mu_bulk = self.rho_f0 * self.cl * self.c0 * self.delta
        q = -mu_bulk * volumetric_strain_rate
        if volumetric_strain_rate < 0.:
            q += self.rho_f0 * self.cq * self.delta * self.delta * volumetric_strain_rate * volumetric_strain_rate
        return q

    @ti.func
    def strain_rate_magnitude(self, strain_rate):
        # |S| = sqrt(2 S_ij S_ij)
        return ti.sqrt(2.0 * (strain_rate[0] * strain_rate[0] + strain_rate[1] * strain_rate[1] + 2.0 * strain_rate[3] * strain_rate[3]))

    @ti.func
    def smagorinsky_viscosity(self, strain_rate, concentration):
        # Eq. 4.45 / 4.46: nu_k^SPS = (Cs Delta)^2 |S|_k [1 - alpha_s/alpha_sm]^n
        # Delta is the filter scale = SPH/MPM particle spacing (paper: 0.005 m),
        # NOT the element length.
        magnitude = self.strain_rate_magnitude(strain_rate)
        damping = ti.max(0., 1. - concentration / self.alpha_sm)
        damped = damping ** self.n
        return (self.cs * self.filter_scale) ** 2 * magnitude * damped

    @ti.func
    def compute_mixture_sound_speed(self, alpha_f_rho_f, concentration):
        # Eq. 4.78: mixture sound speed c_s = sqrt(dp/d rho_m)
        alpha_f_rho_f = ti.max(alpha_f_rho_f, 1e-12)
        rho_bar = alpha_f_rho_f + concentration * self.rho_f0
        rho_m = alpha_f_rho_f + concentration * self.rho_s
        ratio = rho_bar / self.rho_f0
        return self.c0 * rho_bar / ti.sqrt(alpha_f_rho_f * rho_m) * ratio ** ((self.gamma_prime - 1.) / 2.)

    @ti.func
    def compute_sediment_diffusivity(self, strain_rate, concentration):
        # Eq. 4.41: eps_s = nu_f^SPS / Sc
        nu_sps_f = self.smagorinsky_viscosity(strain_rate, concentration)
        return nu_sps_f / ti.max(self.sc, 1e-6)

    @ti.func
    def sediment_molecular_viscosity(self, concentration):
        # Eq. 4.32-4.33 (Ahilan-Sleath)
        concentration = ti.max(concentration, 1e-6)
        lam = 1.0 / ti.max((self.alpha_sm / concentration) ** (1. / 3.) - 1.0, 1e-6)
        return 1.2 * lam * lam * self.nu_f0 * self.rho_f0 / self.rho_s

    @ti.func
    def compute_drag_coefficient(self, concentration, u_f, u_s):
        # Eq. 4.37-4.39 (Schiller-Naumann + Richardson-Zaki)
        rel = u_f - u_s
        urel = ti.sqrt(rel[0] * rel[0] + rel[1] * rel[1])
        res = urel * self.dp / self.nu_f0
        cd = 0.44
        if res < 1000.0:
            cd = 24.0 / ti.max(res, 1e-6) * (1.0 + 0.15 * ti.max(res, 0.0) ** 0.687)
        lamd = (1.0 - concentration) ** (-1.65)
        return lamd * 3.0 * cd * self.rho_f0 / (4.0 * self.dp) * urel

    @ti.func
    def compute_water_stress(self, fluid_velocity_gradient, pressure, concentration, alpha_f_rho_f):
        # sigma_f = -alpha_f p I + alpha_f tau_f ;  tau_f = 2 mu_f_eff dev(strain_f)
        alpha_f = ti.max(1.0 - concentration, 1e-6)
        strain_f = calculate_strain_rate2D(fluid_velocity_gradient)
        nu_sps_f = self.smagorinsky_viscosity(strain_f, concentration)
        rho_f = alpha_f_rho_f / alpha_f
        mu_f = rho_f * (self.nu_f0 + nu_sps_f)
        tau_f = self.deviatoric_stress(strain_f, mu_f)
        stress = ZEROVEC6f
        stress[0] = -alpha_f * pressure + alpha_f * tau_f[0]
        stress[1] = -alpha_f * pressure + alpha_f * tau_f[1]
        stress[2] = -alpha_f * pressure + alpha_f * tau_f[2]
        stress[3] = alpha_f * tau_f[3]
        stress[4] = alpha_f * tau_f[4]
        stress[5] = alpha_f * tau_f[5]
        return stress

    @ti.func
    def compute_sediment_stress(self, sediment_velocity_gradient, pressure, concentration):
        # sigma_s = -alpha_s p I + alpha_s tau_s ; tau_s = 2 mu_s_eff dev(strain_s)
        alpha_s = self.clamp_concentration(concentration)
        strain_s = calculate_strain_rate2D(sediment_velocity_gradient)
        nu_sps_s = self.smagorinsky_viscosity(strain_s, concentration)
        nu_s0 = self.sediment_molecular_viscosity(concentration)
        mu_s = self.rho_s * (nu_s0 + nu_sps_s)
        tau_s = self.deviatoric_stress(strain_s, mu_s)
        stress = ZEROVEC6f
        stress[0] = -alpha_s * pressure + alpha_s * tau_s[0]
        stress[1] = -alpha_s * pressure + alpha_s * tau_s[1]
        stress[2] = -alpha_s * pressure + alpha_s * tau_s[2]
        stress[3] = alpha_s * tau_s[3]
        stress[4] = alpha_s * tau_s[4]
        stress[5] = alpha_s * tau_s[5]
        return stress

    @ti.func
    def deviatoric_stress(self, strain_rate, viscosity):
        mean_volumetric_strain_rate = (strain_rate[0] + strain_rate[1] + strain_rate[2]) / 3.
        sstress = ZEROVEC6f
        sstress[0] = 2. * viscosity * (strain_rate[0] - mean_volumetric_strain_rate)
        sstress[1] = 2. * viscosity * (strain_rate[1] - mean_volumetric_strain_rate)
        sstress[2] = 2. * viscosity * (strain_rate[2] - mean_volumetric_strain_rate)
        sstress[3] = 2. * viscosity * strain_rate[3]
        sstress[4] = 2. * viscosity * strain_rate[4]
        sstress[5] = 2. * viscosity * strain_rate[5]
        return sstress
