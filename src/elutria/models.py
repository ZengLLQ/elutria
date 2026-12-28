"""Typed domain models, physical constants, and configuration contracts for Elutria.

This module defines strongly typed parameter dataclasses, physical/thermodynamic
constants, invariant validators, and JSON-safe serialization utilities shared across
every downstream bioprocessing unit operation, PLC/ISA-88 automation engine, PAT
multivariate controller, and GMP batch release record.

Units Convention
----------------
- Length: meters (m) unless suffixed with ``_cm`` or ``_mm``.
- Time: seconds (s) unless suffixed with ``_min`` or ``_h``.
- Mass: grams (g) or kilograms (kg) as explicitly indicated in field docstrings.
- Concentration: g/L (equivalent to kg/m^3) for proteins; mol/L (M) or mM for ions/salts.
- Pressure: Pascals (Pa) unless suffixed with ``_bar`` or ``_mtorr``.
- Temperature: Celsius (degC) in process configs, converted internally to Kelvin (K)
  via ``KELVIN_OFFSET = 273.15`` for thermodynamic laws (Clausius-Clapeyron, Arrhenius,
  virial osmotic pressure, and Henderson-Hasselbalch corrections).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
from typing import Any, Tuple


# ---------------------------------------------------------------------------
# Physical & Thermodynamic Constants (SI / Biochemical Standard)
# ---------------------------------------------------------------------------

R_GAS: float = 8.314462618  # J / (mol * K)
FARADAY_C: float = 96485.33212  # C / mol
KELVIN_OFFSET: float = 273.15  # K
WATER_MW: float = 0.01801528  # kg / mol
MAB_DEFAULT_MW: float = 150000.0  # Da = g / mol (typical IgG1 monoclonal antibody)
ICE_DENSITY_KG_M3: float = 917.0  # kg / m^3 at -20 degC
DELTA_H_SUB_J_KG: float = 2.838e6  # J / kg latent heat of ice sublimation
DELTA_H_SUB_J_MOL: float = DELTA_H_SUB_J_KG * WATER_MW  # ~51,127 J / mol
ICE_K_THERMAL_W_MK: float = 2.30  # W / (m * K) thermal conductivity of frozen cake
PA_PER_BAR: float = 1.0e5
PA_PER_MTORR: float = 0.1333223684


class FaultScenario(str, Enum):
    """Supported plant-wide fault injection scenarios for digital-twin verification."""

    NORMAL = "normal"
    PCC_RESIN_FOULING = "pcc_resin_fouling"
    VI_BYPASS_CHANNELING = "vi_bypass_channeling"
    TFF_MEMBRANE_FOULING = "tff_membrane_fouling"
    LYO_PRESSURE_EXCURSION = "lyo_pressure_excursion"
    PLC_CIP_VALVE_CONFLICT = "plc_cip_valve_conflict"


class SkidPhase(str, Enum):
    """High-level downstream biomanufacturing unit-operation phases."""

    SIP_STERILIZATION = "SIP_STERILIZATION"
    PCC_CAPTURE = "PCC_CAPTURE"
    VIRAL_INACTIVATION = "VIRAL_INACTIVATION"
    TFF_UFDF = "TFF_UFDF"
    LYOPHILIZATION = "LYOPHILIZATION"
    CIP_CLEANING = "CIP_CLEANING"
    BATCH_RELEASE = "BATCH_RELEASE"


# ---------------------------------------------------------------------------
# Chromatography (3-Column PCC TDM-SMA) Configuration Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChromatographySpecies:
    """Biophysical & Steric Mass Action (SMA) adsorption parameters for one species.

    Attributes
    ----------
    name:
        Species identifier (e.g., ``"mAb"``, ``"HCP"``, ``"HMW"``).
    feed_conc_g_l:
        Inlet harvest concentration in g/L.
    mw_kda:
        Molecular weight in kDa (used for molar conversions and extinction scaling).
    ka_eq:
        Dimensionless SMA equilibrium binding constant :math:`K_{eq,i}`.
    nu_charge:
        Characteristic binding charge :math:`\\nu_i` (number of displaced ligands/sites).
    sigma_steric:
        Steric shielding factor :math:`\\sigma_i` (blocked neighboring ligands per bound protein).
    k_ldf_s:
        Linear Driving Force mass-transfer rate constant :math:`k_{\\text{LDF},i}` (1/s).
    uv280_ext:
        Specific UV280 absorbance coefficient (AU / (g/L * cm)).
    uv300_ext:
        Specific UV300 absorbance coefficient (AU / (g/L * cm)) distinguishing aggregates.
    """

    name: str
    feed_conc_g_l: float
    mw_kda: float
    ka_eq: float
    nu_charge: float
    sigma_steric: float
    k_ldf_s: float
    uv280_ext: float = 1.40
    uv300_ext: float = 0.08

    def validate(self) -> None:
        """Validate physical positivity and stoichiometric bounds."""
        if self.feed_conc_g_l < 0.0:
            raise ValueError(f"{self.name}: feed_conc_g_l must be non-negative")
        if self.mw_kda <= 0.0:
            raise ValueError(f"{self.name}: mw_kda must be positive")
        if self.ka_eq < 0.0 or self.nu_charge < 0.0 or self.sigma_steric < 0.0:
            raise ValueError(f"{self.name}: SMA parameters must be non-negative")
        if self.k_ldf_s <= 0.0:
            raise ValueError(f"{self.name}: k_ldf_s must be positive")


@dataclass(frozen=True)
class ChromatographyConfig:
    """Configuration for the 3-column Periodic Counter-Current (PCC) chromatography skid.

    Attributes
    ----------
    n_columns:
        Number of rotating carousel columns (default 3 for continuous capture/catch/elute).
    n_cells:
        Finite-volume axial discretization cells per column.
    column_length_m:
        Packed bed length :math:`L` in meters.
    column_diameter_m:
        Internal column diameter :math:`D` in meters.
    porosity_total:
        Total bed porosity :math:`\\varepsilon_t \\in (0, 1)`.
    ligand_capacity_g_l:
        Effective resin ligand capacity :math:`\\Lambda` (g/L packed solid phase).
    peclet_axial:
        Column axial Peclet number :math:`\\text{Pe} = u L / D_{\\text{ax}}`.
    load_velocity_m_s:
        Interstitial linear velocity during loading (m/s).
    elute_velocity_m_s:
        Interstitial linear velocity during wash/elution/regeneration (m/s).
    load_modulator_m:
        Effective modifier concentration (salt/H+ activity in M) during load/wash.
    elute_modulator_m:
        Effective modifier concentration (elution strength in M) during strip/elution.
    breakthrough_trigger_frac:
        Fraction of feed mAb concentration at primary-column outlet triggering carousel switch.
    elution_cut_start_g_l:
        UV280-equivalent mAb threshold (g/L) opening the product elution pool valve.
    elution_cut_end_g_l:
        UV280-equivalent mAb threshold (g/L) closing the product elution pool valve.
    n_cycles:
        Number of carousel switching steps to simulate.
    dt_s:
        Macroscopic logging/control step size (s); internal PDE sub-steps obey CFL stability.
    fouling_capacity_factor:
        Resin ligand availability factor (1.0 = pristine resin; < 1.0 = fouled resin).
    species:
        Tuple of competing species modeled simultaneously (mAb, HCP, HMW).
    """

    n_columns: int = 3
    n_cells: int = 24
    column_length_m: float = 0.20
    column_diameter_m: float = 0.14
    porosity_total: float = 0.42
    ligand_capacity_g_l: float = 95.0
    peclet_axial: float = 120.0
    load_velocity_m_s: float = 1.6e-3
    elute_velocity_m_s: float = 1.8e-3
    load_modulator_m: float = 0.12
    elute_modulator_m: float = 0.78
    breakthrough_trigger_frac: float = 0.35
    elution_cut_start_g_l: float = 0.30
    elution_cut_end_g_l: float = 0.18
    n_cycles: int = 3
    dt_s: float = 2.0
    fouling_capacity_factor: float = 1.0
    species: Tuple[ChromatographySpecies, ...] = (
        ChromatographySpecies(
            name="mAb",
            feed_conc_g_l=4.20,
            mw_kda=150.0,
            ka_eq=1.85,
            nu_charge=2.4,
            sigma_steric=1.4,
            k_ldf_s=0.075,
            uv280_ext=1.42,
            uv300_ext=0.04,
        ),
        ChromatographySpecies(
            name="HCP",
            feed_conc_g_l=0.45,
            mw_kda=48.0,
            ka_eq=0.045,
            nu_charge=1.1,
            sigma_steric=0.5,
            k_ldf_s=0.095,
            uv280_ext=0.95,
            uv300_ext=0.06,
        ),
        ChromatographySpecies(
            name="HMW",
            feed_conc_g_l=0.18,
            mw_kda=310.0,
            ka_eq=26.0,
            nu_charge=3.1,
            sigma_steric=2.0,
            k_ldf_s=0.055,
            uv280_ext=1.55,
            uv300_ext=0.38,
        ),
    )

    def column_volume_l(self) -> float:
        """Compute empty column volume in liters (1 m^3 = 1000 L)."""
        area = math.pi * (0.5 * self.column_diameter_m) ** 2
        return area * self.column_length_m * 1000.0

    def validate(self) -> None:
        """Validate physical consistency of chromatography configuration."""
        if self.n_columns < 3:
            raise ValueError("PCC carousel requires at least 3 columns")
        if self.n_cells < 8:
            raise ValueError("n_cells must be >= 8 for spatial accuracy")
        if not (0.1 < self.porosity_total < 0.95):
            raise ValueError("porosity_total must lie strictly inside (0.1, 0.95)")
        if self.column_length_m <= 0.0 or self.column_diameter_m <= 0.0:
            raise ValueError("Column dimensions must be strictly positive")
        if self.ligand_capacity_g_l <= 0.0 or self.fouling_capacity_factor <= 0.0:
            raise ValueError("Resin capacity and fouling factor must be positive")
        if self.peclet_axial <= 0.0:
            raise ValueError("peclet_axial must be positive")
        if self.load_velocity_m_s <= 0.0 or self.elute_velocity_m_s <= 0.0:
            raise ValueError("Linear velocities must be positive")
        if self.elute_modulator_m <= self.load_modulator_m:
            raise ValueError("elute_modulator_m must exceed load_modulator_m")
        if not (0.01 < self.breakthrough_trigger_frac < 0.95):
            raise ValueError("breakthrough_trigger_frac must be in (0.01, 0.95)")
        if len(self.species) == 0:
            raise ValueError("At least one chromatographic species is required")
        for sp in self.species:
            sp.validate()


# ---------------------------------------------------------------------------
# Viral Inactivation (Continuous Helical Tubular RTD & Titration) Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ViralReactorConfig:
    """Configuration for the continuous helical-coil low-pH viral inactivation reactor.

    Attributes
    ----------
    tube_length_m:
        Helical residence tube length (m).
    tube_diameter_m:
        Internal tube diameter (m).
    coil_diameter_m:
        Helix coil diameter (m), governing Dean secondary-flow radial mixing.
    flow_rate_l_min:
        Volumetric process flow rate (L/min).
    target_ph:
        Target low-pH inactivation setpoint (typically 3.40 - 3.60 for retroviruses).
    neutralization_ph:
        Target post-inactivation neutralized pH setpoint (typically 5.8 - 6.2).
    temperature_c:
        Operating temperature in degrees Celsius.
    feed_buffer_conc_m:
        Incoming capture eluate citrate/acetate buffer molarity (M).
    feed_ph:
        Incoming capture eluate pH before acid titration.
    acid_titrant_m:
        Strong acid titrant (HCl / phosphoric equivalent) molarity (M).
    base_titrant_m:
        Base titrant (Tris / NaOH equivalent) molarity (M).
    k_inact_ref_min:
        Reference first-order viral inactivation rate at pH 3.5, 20 degC (1/min).
    resistant_fraction:
        Fraction of resistant viral subpopulation in biphasic Weibull tail.
    weibull_beta:
        Weibull shape exponent for the resistant viral subpopulation.
    required_lrv:
        Regulatory minimum Log Reduction Value (typically >= 4.0 LRV).
    n_grid:
        Spatial grid points for Crank-Nicolson axial-dispersion RTD solver.
    bypass_channel_fraction:
        Injected channeling fault fraction bypassing directly at short residence time.
    """

    tube_length_m: float = 36.0
    tube_diameter_m: float = 0.012
    coil_diameter_m: float = 0.16
    flow_rate_l_min: float = 0.068
    target_ph: float = 3.50
    neutralization_ph: float = 6.00
    temperature_c: float = 21.0
    feed_buffer_conc_m: float = 0.050
    feed_ph: float = 4.25
    acid_titrant_m: float = 0.50
    base_titrant_m: float = 1.00
    k_inact_ref_min: float = 0.345
    resistant_fraction: float = 1.0e-6
    weibull_beta: float = 0.85
    required_lrv: float = 4.0
    n_grid: int = 80
    bypass_channel_fraction: float = 0.0

    def reactor_volume_l(self) -> float:
        """Internal helical reactor hold-up volume in liters."""
        return math.pi * (0.5 * self.tube_diameter_m) ** 2 * self.tube_length_m * 1000.0

    def mean_residence_time_min(self) -> float:
        """Theoretical plug-flow space time tau = V / Q in minutes."""
        return self.reactor_volume_l() / self.flow_rate_l_min

    def validate(self) -> None:
        """Validate geometric, flow, and pH bounds."""
        if self.tube_length_m <= 0.0 or self.tube_diameter_m <= 0.0:
            raise ValueError("Tube length and diameter must be positive")
        if self.coil_diameter_m <= self.tube_diameter_m:
            raise ValueError("coil_diameter_m must exceed tube_diameter_m")
        if self.flow_rate_l_min <= 0.0:
            raise ValueError("flow_rate_l_min must be positive")
        if not (2.5 <= self.target_ph <= 4.5):
            raise ValueError("target_ph must be in [2.5, 4.5] for low-pH viral inactivation")
        if not (5.0 <= self.neutralization_ph <= 8.0):
            raise ValueError("neutralization_ph must be in [5.0, 8.0]")
        if not (0.0 <= self.bypass_channel_fraction < 0.5):
            raise ValueError("bypass_channel_fraction must lie in [0.0, 0.5)")
        if self.n_grid < 20:
            raise ValueError("n_grid must be >= 20")


# ---------------------------------------------------------------------------
# Tangential Flow Filtration (TFF / UFDF) & Donnan Equilibrium Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TFFConfig:
    """Configuration for Tangential Flow Filtration (UF1 -> DF -> UF2) skid.

    Attributes
    ----------
    membrane_area_m2:
        Total ultrafiltration cassette membrane area :math:`A_m` (m^2).
    channel_height_m:
        Feed spacer channel half/full height (m).
    channel_length_m:
        Cassette flow-path length (m).
    initial_volume_l:
        Starting retentate pool volume (L) fed from viral inactivation.
    initial_mab_g_l:
        Starting mAb concentration (g/L).
    uf1_target_g_l:
        Intermediate diafiltration concentration target (g/L).
    uf2_target_g_l:
        Final drug-substance concentration target (g/L).
    diafiltration_volumes:
        Number of constant-volume diavolumes :math:`N_D`.
    tmp_bar:
        Controlled transmembrane pressure setpoint (bar).
    crossflow_l_min_m2:
        Crossflow recirculation flux (L / (min * m^2)).
    membrane_resistance_inv_m:
        Clean membrane hydraulic resistance :math:`R_m` (1/m).
    fouling_rate_inv_m_s:
        Irreversible cake/fouling resistance build-up rate constant.
    temperature_c:
        Process temperature (degC).
    mab_mw_da:
        Antibody molecular weight (Da).
    mab_net_charge:
        Effective mAb net electrostatic valence :math:`z_p` at formulation pH (+12 typical at pH 5.8).
    virial_b2_m3_kg2:
        Second osmotic virial coefficient :math:`B_2` (mol*m^3/kg^2 scale via RT).
    virial_b3_m6_kg3:
        Third osmotic virial coefficient :math:`B_3`.
    intrinsic_viscosity_l_g:
        Intrinsic protein viscosity :math:`[\\eta]` (L/g) for Mooney-Ross-Minton law.
    initial_salt_mm:
        Initial NaCl concentration in capture/VI pool (mM).
    dia_salt_mm:
        Target NaCl concentration in diafiltration buffer (mM).
    dia_histidine_mm:
        Target L-histidine buffer concentration in diafiltration buffer (mM).
    reflection_coeff:
        Staverman reflection coefficient :math:`\\sigma \\in (0, 1]` for mAb (typically 0.998).
    """

    membrane_area_m2: float = 0.50
    channel_height_m: float = 5.0e-4
    channel_length_m: float = 0.25
    initial_volume_l: float = 8.0
    initial_mab_g_l: float = 12.0
    uf1_target_g_l: float = 45.0
    uf2_target_g_l: float = 115.0
    diafiltration_volumes: float = 6.0
    tmp_bar: float = 1.45
    crossflow_l_min_m2: float = 5.5
    membrane_resistance_inv_m: float = 2.4e12
    fouling_rate_inv_m_s: float = 1.8e7
    temperature_c: float = 20.0
    mab_mw_da: float = MAB_DEFAULT_MW
    mab_net_charge: float = 12.0
    virial_b2_m3_kg2: float = 1.2e-4
    virial_b3_m6_kg3: float = 4.2e-7
    intrinsic_viscosity_l_g: float = 0.0068
    initial_salt_mm: float = 180.0
    dia_salt_mm: float = 20.0
    dia_histidine_mm: float = 25.0
    reflection_coeff: float = 0.998

    def validate(self) -> None:
        """Validate TFF membrane, pressure, and concentration stage ordering."""
        if self.membrane_area_m2 <= 0.0 or self.initial_volume_l <= 0.0:
            raise ValueError("membrane_area_m2 and initial_volume_l must be positive")
        if not (0.0 < self.initial_mab_g_l < self.uf1_target_g_l <= self.uf2_target_g_l):
            raise ValueError("Require 0 < initial_mab_g_l < uf1_target_g_l <= uf2_target_g_l")
        if self.diafiltration_volumes < 0.0:
            raise ValueError("diafiltration_volumes must be non-negative")
        if self.tmp_bar <= 0.0 or self.tmp_bar > 5.0:
            raise ValueError("tmp_bar must lie in (0, 5.0] bar")
        if self.membrane_resistance_inv_m <= 0.0:
            raise ValueError("membrane_resistance_inv_m must be positive")
        if not (0.5 <= self.reflection_coeff <= 1.0):
            raise ValueError("reflection_coeff must lie in [0.5, 1.0]")


# ---------------------------------------------------------------------------
# Sterile Lyophilization (Moving-Boundary Stefan PDE + Shelf MPC) Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LyophilizationConfig:
    """Configuration for primary and secondary sterile vial lyophilization.

    Attributes
    ----------
    n_vials:
        Total sterile vials loaded on freeze-dryer shelves.
    vial_outer_area_m2:
        Outer vial base heat-transfer area :math:`A_v` (m^2).
    vial_inner_area_m2:
        Inner cake sublimation cross-sectional area :math:`A_p` (m^2).
    fill_volume_ml:
        Liquid fill volume per vial (mL).
    solid_fraction:
        Volume/mass fraction of formulated mAb + lyoprotectant solids (sucrose/histidine).
    chamber_pressure_pa:
        Controlled chamber vacuum setpoint :math:`P_{\\text{ch}}` (Pa, e.g., 12 Pa ~ 90 mTorr).
    shelf_temp_init_c:
        Initial frozen shelf temperature (degC).
    shelf_temp_primary_max_c:
        Upper shelf temperature bound during primary drying (degC).
    shelf_temp_secondary_c:
        Target shelf temperature during secondary drying desorption (degC).
    collapse_temp_c:
        Amorphous cake collapse temperature :math:`T_c` / :math:`T_g'` (degC).
    safety_margin_c:
        Minimum required thermal margin :math:`T_c - T_b` enforced by shelf MPC (degC).
    kv_contact:
        Pressure-independent contact/radiative vial heat transfer :math:`K_c` (W/(m^2*K)).
    kv_gas_num:
        Gas-conduction numerator :math:`K_p` (W/(m^2*K*Pa)).
    kv_gas_den:
        Gas-conduction denominator :math:`K_d` (1/Pa).
    rp0_m_s:
        Zero-thickness cake vapor resistance :math:`R_{p0}` (Pa*m^2*s/kg).
    rp_a1:
        Linear cake resistance slope :math:`A_1` (Pa*m*s/kg).
    rp_a2:
        Cake resistance saturation parameter :math:`A_2` (1/m).
    initial_bound_moisture_frac:
        Bound moisture mass fraction remaining at primary-to-secondary transition.
    target_residual_moisture_frac:
        Final sterile cake residual moisture specification (e.g., <= 0.010 = 1.0%).
    desorption_k0_s:
        Arrhenius pre-exponential factor for bound-water desorption (1/s).
    desorption_ea_j_mol:
        Arrhenius activation energy for secondary drying desorption (J/mol).
    dt_s:
        Time integration step for Stefan sublimation and MPC horizon (s).
    use_mpc:
        When True, enables receding-horizon shelf-temperature MPC; otherwise open-loop ramp.
    pressure_excursion_pa:
        Optional chamber vacuum-leak excursion added mid-cycle (Pa) for fault testing.
    """

    n_vials: int = 2400
    vial_outer_area_m2: float = 3.80e-4
    vial_inner_area_m2: float = 3.14e-4
    fill_volume_ml: float = 3.0
    solid_fraction: float = 0.14
    chamber_pressure_pa: float = 11.5
    shelf_temp_init_c: float = -40.0
    shelf_temp_primary_max_c: float = 10.0
    shelf_temp_secondary_c: float = 28.0
    collapse_temp_c: float = -24.5
    safety_margin_c: float = 2.0
    kv_contact: float = 8.2
    kv_gas_num: float = 1.45
    kv_gas_den: float = 0.032
    rp0_m_s: float = 5.2e4
    rp_a1: float = 9.5e7
    rp_a2: float = 85.0
    initial_bound_moisture_frac: float = 0.065
    target_residual_moisture_frac: float = 0.008
    desorption_k0_s: float = 4.5e4
    desorption_ea_j_mol: float = 44500.0
    dt_s: float = 300.0
    use_mpc: bool = True
    pressure_excursion_pa: float = 0.0

    def cake_height_m(self) -> float:
        """Initial frozen cake height L_0 (m) from fill volume and vial inner area."""
        vol_m3 = self.fill_volume_ml * 1.0e-6
        return vol_m3 / self.vial_inner_area_m2

    def validate(self) -> None:
        """Validate lyophilization thermal, geometric, and pressure bounds."""
        if self.n_vials <= 0 or self.fill_volume_ml <= 0.0:
            raise ValueError("n_vials and fill_volume_ml must be positive")
        if self.vial_inner_area_m2 <= 0.0 or self.vial_outer_area_m2 < self.vial_inner_area_m2:
            raise ValueError("vial_outer_area_m2 must be >= vial_inner_area_m2 > 0")
        if not (0.01 <= self.solid_fraction <= 0.45):
            raise ValueError("solid_fraction must lie in [0.01, 0.45]")
        if not (1.0 <= self.chamber_pressure_pa <= 200.0):
            raise ValueError("chamber_pressure_pa must lie in [1.0, 200.0] Pa")
        if self.safety_margin_c < 0.0:
            raise ValueError("safety_margin_c must be non-negative")
        if self.target_residual_moisture_frac <= 0.0 or self.target_residual_moisture_frac >= 0.1:
            raise ValueError("target_residual_moisture_frac must lie in (0, 0.1)")
        if self.dt_s <= 0.0:
            raise ValueError("dt_s must be positive")


# ---------------------------------------------------------------------------
# Plant-Wide Configuration & Structured Serialization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlantConfig:
    """Master configuration uniting all downstream skids, GMP lot ID, and fault injection."""

    batch_id: str = "ELU-2026-B001"
    gtin14: str = "00312345678906"
    operator_id: str = "QA-ENG-014"
    seed: int = 42
    fault: FaultScenario = FaultScenario.NORMAL
    chromatography: ChromatographyConfig = field(default_factory=ChromatographyConfig)
    viral: ViralReactorConfig = field(default_factory=ViralReactorConfig)
    tff: TFFConfig = field(default_factory=TFFConfig)
    lyo: LyophilizationConfig = field(default_factory=LyophilizationConfig)

    def validate(self) -> None:
        """Validate all nested unit-operation configurations."""
        if not self.batch_id.strip():
            raise ValueError("batch_id cannot be empty")
        if len(self.gtin14) != 14 or not self.gtin14.isdigit():
            raise ValueError("gtin14 must be a 14-digit numeric string")
        self.chromatography.validate()
        self.viral.validate()
        self.tff.validate()
        self.lyo.validate()


def to_serializable(obj: Any) -> Any:
    """Recursively convert dataclasses, enums, and NumPy scalars/arrays into JSON-safe objects."""
    if isinstance(obj, Enum):
        return obj.value
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_serializable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def build_default_plant_config(
    fault: FaultScenario = FaultScenario.NORMAL,
    seed: int = 42,
    batch_id: str = "ELU-2026-B001",
) -> PlantConfig:
    """Create a validated ``PlantConfig`` applying an optional digital-twin fault scenario."""
    chrom = ChromatographyConfig()
    viral = ViralReactorConfig()
    tff = TFFConfig()
    lyo = LyophilizationConfig()

    if fault == FaultScenario.PCC_RESIN_FOULING:
        chrom = ChromatographyConfig(fouling_capacity_factor=0.58)
    elif fault == FaultScenario.VI_BYPASS_CHANNELING:
        viral = ViralReactorConfig(bypass_channel_fraction=0.06)
    elif fault == FaultScenario.TFF_MEMBRANE_FOULING:
        tff = TFFConfig(fouling_rate_inv_m_s=1.2e9, membrane_resistance_inv_m=1.6e13)
    elif fault == FaultScenario.LYO_PRESSURE_EXCURSION:
        lyo = LyophilizationConfig(pressure_excursion_pa=32.0, use_mpc=False)

    cfg = PlantConfig(
        batch_id=batch_id,
        seed=seed,
        fault=fault,
        chromatography=chrom,
        viral=viral,
        tff=tff,
        lyo=lyo,
    )
    cfg.validate()
    return cfg
