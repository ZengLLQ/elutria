"""Tangential Flow Filtration (TFF / UFDF) & Donnan Equilibrium Membrane Twin.

Models three-stage sterile antibody ultrafiltration-diafiltration (``UF1 -> DF -> UF2``)
by self-consistently solving:
  1. Stagnant-film concentration polarization :math:`C_w = C_b \\exp(J_v / k_m)` with
     Leveque laminar-channel mass-transfer coefficient :math:`k_m(C_b, \\gamma_w)`.
  2. Third-order virial osmotic pressure :math:`\\Pi(C) = RT(C/M_w + B_2 C^2 + B_3 C^3)`.
  3. Mooney / Ross-Minton concentration-dependent antibody viscosity :math:`\\mu(C)`.
  4. Kedem-Katchalsky / Darcy resistance-in-series transmembrane flux with dynamic cake
     fouling :math:`dR_f/dt`.
  5. Exact electrostatic **Donnan equilibrium** predicting buffer excipient exclusion
     (L-histidine depletion and chloride enrichment) and formulation pH drift during
     high-concentration antibody ultrafiltration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple

import numpy as np
from scipy.optimize import brentq

from elutria.models import KELVIN_OFFSET, PA_PER_BAR, R_GAS, TFFConfig


@dataclass(frozen=True)
class DonnanState:
    """Electroneutral Donnan partition equilibrium across a semipermeable UF membrane."""

    donnan_ratio: float  # lambda_D = C_{cation,ret} / C_{cation,perm} = C_{anion,perm} / C_{anion,ret}
    histidine_ret_mm: float
    na_ret_mm: float
    cl_ret_mm: float
    ph_shift_units: float
    charge_balance_residual_mm: float


@dataclass
class TFFResult:
    """Full UF1 -> DF -> UF2 membrane concentration, fouling, and Donnan shift telemetry."""

    times_min: np.ndarray
    stages: List[str]
    volume_l: np.ndarray
    mab_bulk_g_l: np.ndarray
    mab_wall_g_l: np.ndarray
    flux_lmh: np.ndarray  # L / (m^2 * h)
    osmotic_pressure_bar: np.ndarray
    viscosity_cp: np.ndarray
    fouling_resistance_inv_m: np.ndarray
    salt_ret_mm: np.ndarray
    histidine_ret_mm: np.ndarray
    donnan_ratio_trace: np.ndarray
    ph_shift_trace: np.ndarray
    final_volume_l: float
    final_mab_g_l: float
    final_salt_mm: float
    final_histidine_mm: float
    final_donnan_ratio: float
    final_ph_shift: float
    total_process_time_min: float
    diafiltration_buffer_l: float
    mean_flux_lmh: float
    peak_wall_conc_g_l: float
    peak_viscosity_cp: float
    wall_shear_rate_s: float
    shear_hmw_gain_pct: float
    mab_recovery_pct: float
    mass_balance_error_pct: float
    flux_residual_max: float


def compute_osmotic_pressure_pa(conc_g_l: float, cfg: TFFConfig) -> float:
    """Evaluate 3rd-order virial antibody osmotic pressure :math:`\\Pi(C)` in Pascals.

    Note: ``conc_g_l`` is numerically identical to kg/m^3.
    """
    c = max(conc_g_l, 0.0)
    t_k = cfg.temperature_c + KELVIN_OFFSET
    mw_kg_mol = cfg.mab_mw_da / 1000.0
    molar_term = c / mw_kg_mol  # mol / m^3
    virial_2 = cfg.virial_b2_m3_kg2 * (c ** 2)
    virial_3 = cfg.virial_b3_m6_kg3 * (c ** 3)
    return R_GAS * t_k * (molar_term + virial_2 + virial_3)


def compute_viscosity_pa_s(conc_g_l: float, cfg: TFFConfig) -> float:
    """Evaluate Ross-Minton / Mooney exponential mAb solution viscosity (Pa*s)."""
    c = max(conc_g_l, 0.0)
    # Base water viscosity at process temperature (approx 1.002 mPa*s at 20 degC)
    mu0 = 1.002e-3 * math.exp(-0.022 * (cfg.temperature_c - 20.0))
    eta_c = cfg.intrinsic_viscosity_l_g * c
    k_crowding = 0.24
    # Guard denominator away from crowding divergence
    denom = max(1.0 - k_crowding * eta_c, 0.12)
    exponent = min(eta_c / denom, 7.0)
    return mu0 * math.exp(exponent)


def compute_mass_transfer_coeff(
    conc_bulk_g_l: float,
    cfg: TFFConfig,
) -> Tuple[float, float]:
    """Compute Leveque laminar-channel mass-transfer coefficient :math:`k_m` (m/s) and shear rate.

    Uses Stokes-Einstein diffusivity adjusted for bulk viscosity and channel wall shear rate
    :math:`\\gamma_w = 6 u_{\\text{cf}} / h`.
    """
    # Crossflow linear velocity in cassette channel: u_cf = Q_cf / A_channel
    # Approximate channel width per m^2 area = 1 / channel_length_m
    width_m = cfg.membrane_area_m2 / cfg.channel_length_m
    q_cf_m3_s = (cfg.crossflow_l_min_m2 * cfg.membrane_area_m2) / 60000.0
    u_cf = q_cf_m3_s / max(width_m * cfg.channel_height_m, 1.0e-9)
    shear_rate = 6.0 * u_cf / cfg.channel_height_m

    # Stokes-Einstein diffusivity scaled inversely by bulk solution viscosity
    mu_bulk = compute_viscosity_pa_s(conc_bulk_g_l, cfg)
    d_base = 4.4e-11  # m^2/s for IgG in water at 20 degC
    d_eff = d_base * (1.002e-3 / mu_bulk)

    # Leveque correlation augmented by screen-spacer turbulence promoter Sherwood factor
    # (commercial Pellicon/Sartocon TFF cassettes achieve ~6-8x mass-transfer enhancement)
    spacer_sherwood_mult = 7.2
    k_m = spacer_sherwood_mult * 0.807 * (
        (shear_rate * (d_eff ** 2) / cfg.channel_length_m) ** (1.0 / 3.0)
    )
    return max(k_m, 1.0e-7), shear_rate


def solve_concentration_polarization(
    conc_bulk_g_l: float,
    rf_inv_m: float,
    cfg: TFFConfig,
) -> Tuple[float, float, float, float, float]:
    """Self-consistently solve coupled film-theory polarization and osmotic-limited Darcy flux.

    Finds :math:`J_v \\ge 0` (m/s) satisfying:

    .. math::
        J_v - \\frac{\\Delta P_{\\text{TMP}} - \\sigma [\\Pi(C_w(J_v)) - \\Pi(C_p)]}
                   {\\mu(C_w(J_v)) (R_m + R_f)} = 0,
        \\quad C_w(J_v) = C_b \\exp(J_v / k_m)

    Returns
    -------
    tuple
        ``(jv_m_s, c_wall_g_l, pi_wall_pa, mu_wall_pa_s, residual)``
    """
    tmp_pa = cfg.tmp_bar * PA_PER_BAR
    k_m, _ = compute_mass_transfer_coeff(conc_bulk_g_l, cfg)
    r_tot = cfg.membrane_resistance_inv_m + rf_inv_m
    c_perm = (1.0 - cfg.reflection_coeff) * conc_bulk_g_l
    pi_perm = compute_osmotic_pressure_pa(c_perm, cfg)
    c_gel_cap = 380.0  # physical close-packing concentration cap (g/L)

    def flux_residual(jv: float) -> float:
        exp_arg = min(jv / k_m, 12.0)
        c_w = min(conc_bulk_g_l * math.exp(exp_arg), c_gel_cap)
        pi_w = compute_osmotic_pressure_pa(c_w, cfg)
        mu_w = compute_viscosity_pa_s(c_w, cfg)
        driving = tmp_pa - cfg.reflection_coeff * (pi_w - pi_perm)
        rhs = max(driving, 0.0) / (mu_w * r_tot)
        return jv - rhs

    # Upper bracket: clean-water flux at bulk viscosity
    mu_b = compute_viscosity_pa_s(conc_bulk_g_l, cfg)
    jv_max = max(tmp_pa / (mu_b * r_tot), 1.0e-9) * 1.1
    f0 = flux_residual(0.0)
    if f0 >= 0.0:
        jv_sol = 0.0
    else:
        while flux_residual(jv_max) < 0.0 and jv_max < 1.0e-2:
            jv_max *= 2.0
        jv_sol = float(brentq(flux_residual, 0.0, jv_max, xtol=1.0e-13, rtol=1.0e-12))

    c_wall = min(conc_bulk_g_l * math.exp(min(jv_sol / k_m, 12.0)), c_gel_cap)
    pi_wall = compute_osmotic_pressure_pa(c_wall, cfg)
    mu_wall = compute_viscosity_pa_s(c_wall, cfg)
    resid = abs(flux_residual(jv_sol))
    return jv_sol, c_wall, pi_wall, mu_wall, resid


def solve_donnan_equilibrium(
    mab_conc_g_l: float,
    na_perm_mm: float,
    his_perm_mm: float,
    cfg: TFFConfig,
) -> DonnanState:
    """Solve exact monovalent Donnan electrostatic partition equilibrium across UF membrane.

    With positively charged mAb macro-ion charge density :math:`\\rho_p = z_p C_p / M_w`
    (mEq/L) and permeable monovalent cations (Na+, His+) balanced against Cl- in the
    permeate at total ionic strength :math:`I_p = [\\text{Na}^+]_p + [\\text{His}^+]_p = [\\text{Cl}^-]_p`:

    .. math::
        \\rho_p + \\lambda_D I_p - \\frac{I_p}{\\lambda_D} = 0
        \\implies \\lambda_D = \\frac{-\\rho_p + \\sqrt{\\rho_p^2 + 4 I_p^2}}{2 I_p}

    Returns exact retentate excipient concentrations, charge-balance residual, and
    Donnan-induced pH shift :math:`\\Delta\\text{pH} = -\\log_{10}(\\lambda_D)`.
    """
    # Convert g/L mAb to mM molarity: (g/L) / (g/mol) * 1000 = mM
    c_mab_mm = (max(mab_conc_g_l, 0.0) / cfg.mab_mw_da) * 1000.0
    rho_p_meq = cfg.mab_net_charge * c_mab_mm

    i_perm = max(na_perm_mm + his_perm_mm, 1.0e-6)
    disc = math.sqrt(rho_p_meq * rho_p_meq + 4.0 * i_perm * i_perm)
    lam = (-rho_p_meq + disc) / (2.0 * i_perm)

    na_ret = lam * na_perm_mm
    his_ret = lam * his_perm_mm
    cl_ret = i_perm / max(lam, 1.0e-12)

    # Proton exclusion follows identical cation Boltzmann factor: [H+]_ret / [H+]_perm = lambda_D
    # => pH_ret - pH_perm = -log10(lambda_D) > 0 for positively charged protein
    ph_shift = -math.log10(max(lam, 1.0e-12))
    cb_resid = abs(rho_p_meq + na_ret + his_ret - cl_ret)

    return DonnanState(
        donnan_ratio=lam,
        histidine_ret_mm=his_ret,
        na_ret_mm=na_ret,
        cl_ret_mm=cl_ret,
        ph_shift_units=ph_shift,
        charge_balance_residual_mm=cb_resid,
    )


def simulate_tff_ufdf(cfg: TFFConfig) -> TFFResult:
    """Simulate full 3-stage sterile TFF membrane processing (``UF1 -> DF -> UF2``).

    Tracks retentate volume, bulk and wall mAb concentrations, osmotic-limited flux,
    dynamic fouling resistance, Donnan excipient shift, pump shear stress aggregation,
    and strict protein mass conservation across retentate and permeate.
    """
    cfg.validate()

    vol_l = cfg.initial_volume_l
    mab_mass_g = cfg.initial_volume_l * cfg.initial_mab_g_l
    perm_mab_loss_g = 0.0
    rf = 0.0

    # Retentate mobile-ion pools (mM) starting in capture/VI salt before DF
    na_ret_mm = cfg.initial_salt_mm
    his_ret_mm = 2.0  # trace pre-formulation buffer
    t_s = 0.0
    dt_s = 15.0

    times_min: List[float] = []
    stages: List[str] = []
    vols: List[float] = []
    c_bulks: List[float] = []
    c_walls: List[float] = []
    fluxes_lmh: List[float] = []
    pis_bar: List[float] = []
    mus_cp: List[float] = []
    rfs: List[float] = []
    salts_mm: List[float] = []
    his_mm: List[float] = []
    donnan_ratios: List[float] = []
    ph_shifts: List[float] = []

    max_flux_resid = 0.0
    dia_vol_added_l = 0.0
    cum_shear_stress = 0.0
    last_shear_rate = 0.0

    def _record_step(stage_name: str) -> Tuple[float, float, float]:
        nonlocal max_flux_resid, last_shear_rate
        c_b = mab_mass_g / max(vol_l, 1.0e-9)
        jv, c_w, pi_w, mu_w, resid = solve_concentration_polarization(c_b, rf, cfg)
        max_flux_resid = max(max_flux_resid, resid)
        _, shear_rate = compute_mass_transfer_coeff(c_b, cfg)
        last_shear_rate = shear_rate

        # Compute instantaneous permeate cation pool consistent with current retentate ions
        # Invert Donnan partition softly using current retentate ionic strength
        c_mab_mm = (c_b / cfg.mab_mw_da) * 1000.0
        rho_p = cfg.mab_net_charge * c_mab_mm
        cat_ret = max(na_ret_mm + his_ret_mm, 1.0e-6)
        cl_ret = cat_ret + rho_p
        # From Donnan equilibrium: I_perm = sqrt(cat_ret * cl_ret)
        i_perm_eq = math.sqrt(cat_ret * max(cl_ret, 1.0e-6))
        lam_cur = cat_ret / max(i_perm_eq, 1.0e-9)
        na_perm_eq = na_ret_mm / max(lam_cur, 1.0e-9)
        his_perm_eq = his_ret_mm / max(lam_cur, 1.0e-9)
        donnan = solve_donnan_equilibrium(c_b, na_perm_eq, his_perm_eq, cfg)

        times_min.append(t_s / 60.0)
        stages.append(stage_name)
        vols.append(vol_l)
        c_bulks.append(c_b)
        c_walls.append(c_w)
        fluxes_lmh.append(jv * 3.6e6)  # m/s * 1000 L/m^3 * 3600 s/h
        pis_bar.append(pi_w / PA_PER_BAR)
        mus_cp.append(mu_w * 1000.0)
        rfs.append(rf)
        salts_mm.append(na_ret_mm)
        his_mm.append(his_ret_mm)
        donnan_ratios.append(donnan.donnan_ratio)
        ph_shifts.append(donnan.ph_shift_units)
        return jv, c_w, donnan.donnan_ratio

    # Stage 1: UF1 Concentration to uf1_target_g_l
    max_iters = 4000
    for _ in range(max_iters):
        c_b = mab_mass_g / max(vol_l, 1.0e-9)
        if c_b >= cfg.uf1_target_g_l - 1.0e-4:
            break
        jv, c_w, lam_cur = _record_step("UF1")
        dv_l = jv * cfg.membrane_area_m2 * dt_s * 1000.0
        if dv_l <= 1.0e-12:
            break
        # Clamp final UF1 step to land smoothly near target
        target_vol = mab_mass_g / cfg.uf1_target_g_l
        step_frac = 1.0
        if vol_l - dv_l < target_vol:
            step_frac = max(0.0, (vol_l - target_vol) / dv_l)
            dv_l = vol_l - target_vol
        dt_eff = dt_s * step_frac

        dm_loss = (1.0 - cfg.reflection_coeff) * c_b * dv_l
        mab_mass_g -= dm_loss
        perm_mab_loss_g += dm_loss

        # Retentate ion balance under Donnan exclusion (permeate carries na_ret / lam_cur)
        old_vol = vol_l
        vol_l = max(vol_l - dv_l, 1.0e-4)
        na_perm = na_ret_mm / max(lam_cur, 1.0e-6)
        his_perm = his_ret_mm / max(lam_cur, 1.0e-6)
        na_ret_mm = max(0.0, (na_ret_mm * old_vol - na_perm * dv_l) / vol_l)
        his_ret_mm = max(0.0, (his_ret_mm * old_vol - his_perm * dv_l) / vol_l)

        rf += cfg.fouling_rate_inv_m_s * (c_w / 100.0) * jv * dt_eff * 1.0e4
        cum_shear_stress += last_shear_rate * dt_eff
        t_s += dt_eff

    # Stage 2: Constant-Volume Diafiltration (DF) for N_D diavolumes
    df_target_vol_l = cfg.diafiltration_volumes * vol_l
    for _ in range(max_iters):
        if dia_vol_added_l >= df_target_vol_l:
            break
        jv, c_w, lam_cur = _record_step("DF")
        dv_l = jv * cfg.membrane_area_m2 * dt_s * 1000.0
        if dv_l <= 1.0e-12:
            break
        step_frac = 1.0
        if dia_vol_added_l + dv_l > df_target_vol_l:
            step_frac = max(0.0, (df_target_vol_l - dia_vol_added_l) / dv_l)
            dv_l = df_target_vol_l - dia_vol_added_l
        dt_eff = dt_s * step_frac

        c_b = mab_mass_g / max(vol_l, 1.0e-9)
        dm_loss = (1.0 - cfg.reflection_coeff) * c_b * dv_l
        mab_mass_g -= dm_loss
        perm_mab_loss_g += dm_loss

        # Constant-volume diafiltration buffer exchange with Donnan permeate ratio
        na_perm = na_ret_mm / max(lam_cur, 1.0e-6)
        his_perm = his_ret_mm / max(lam_cur, 1.0e-6)
        na_ret_mm = max(0.0, na_ret_mm + ((cfg.dia_salt_mm - na_perm) * dv_l) / vol_l)
        his_ret_mm = max(0.0, his_ret_mm + ((cfg.dia_histidine_mm - his_perm) * dv_l) / vol_l)

        dia_vol_added_l += dv_l
        rf += cfg.fouling_rate_inv_m_s * (c_w / 120.0) * jv * dt_eff * 0.6e4
        cum_shear_stress += last_shear_rate * dt_eff
        t_s += dt_eff

    # Stage 3: UF2 Final High-Concentration Polishing to uf2_target_g_l
    for _ in range(max_iters):
        c_b = mab_mass_g / max(vol_l, 1.0e-9)
        if c_b >= cfg.uf2_target_g_l - 1.0e-4:
            break
        jv, c_w, lam_cur = _record_step("UF2")
        dv_l = jv * cfg.membrane_area_m2 * dt_s * 1000.0
        if dv_l <= 1.0e-12:
            break
        target_vol = mab_mass_g / cfg.uf2_target_g_l
        step_frac = 1.0
        if vol_l - dv_l < target_vol:
            step_frac = max(0.0, (vol_l - target_vol) / dv_l)
            dv_l = vol_l - target_vol
        dt_eff = dt_s * step_frac

        dm_loss = (1.0 - cfg.reflection_coeff) * c_b * dv_l
        mab_mass_g -= dm_loss
        perm_mab_loss_g += dm_loss

        old_vol = vol_l
        vol_l = max(vol_l - dv_l, 1.0e-4)
        na_perm = na_ret_mm / max(lam_cur, 1.0e-6)
        his_perm = his_ret_mm / max(lam_cur, 1.0e-6)
        na_ret_mm = max(0.0, (na_ret_mm * old_vol - na_perm * dv_l) / vol_l)
        his_ret_mm = max(0.0, (his_ret_mm * old_vol - his_perm * dv_l) / vol_l)

        rf += cfg.fouling_rate_inv_m_s * (c_w / 100.0) * jv * dt_eff * 1.2e4
        cum_shear_stress += last_shear_rate * dt_eff
        t_s += dt_eff

    # Final snapshot
    _record_step("COMPLETE")

    init_mass_g = cfg.initial_volume_l * cfg.initial_mab_g_l
    mass_err_pct = abs(init_mass_g - (mab_mass_g + perm_mab_loss_g)) / max(init_mass_g, 1.0e-9) * 100.0
    recovery_pct = (mab_mass_g / max(init_mass_g, 1.0e-9)) * 100.0
    # Cumulative shear-induced aggregation estimator (typical 0.05-0.35% HMW growth)
    shear_hmw_gain = min(2.5, 0.04 + 1.4e-8 * cum_shear_stress)

    flux_arr = np.array(fluxes_lmh, dtype=np.float64)
    times_arr = np.array(times_min, dtype=np.float64)
    # Time-weighted mean transmembrane flux (invariant to boundary step refinement)
    if len(times_arr) > 1 and float(times_arr[-1]) > 1.0e-9:
        mean_flux = float(np.trapezoid(flux_arr, times_arr) / times_arr[-1])
    else:
        mean_flux = float(np.mean(flux_arr)) if len(flux_arr) > 0 else 0.0
    return TFFResult(
        times_min=times_arr,
        stages=stages,
        volume_l=np.array(vols, dtype=np.float64),
        mab_bulk_g_l=np.array(c_bulks, dtype=np.float64),
        mab_wall_g_l=np.array(c_walls, dtype=np.float64),
        flux_lmh=flux_arr,
        osmotic_pressure_bar=np.array(pis_bar, dtype=np.float64),
        viscosity_cp=np.array(mus_cp, dtype=np.float64),
        fouling_resistance_inv_m=np.array(rfs, dtype=np.float64),
        salt_ret_mm=np.array(salts_mm, dtype=np.float64),
        histidine_ret_mm=np.array(his_mm, dtype=np.float64),
        donnan_ratio_trace=np.array(donnan_ratios, dtype=np.float64),
        ph_shift_trace=np.array(ph_shifts, dtype=np.float64),
        final_volume_l=vol_l,
        final_mab_g_l=mab_mass_g / max(vol_l, 1.0e-9),
        final_salt_mm=na_ret_mm,
        final_histidine_mm=his_ret_mm,
        final_donnan_ratio=donnan_ratios[-1],
        final_ph_shift=ph_shifts[-1],
        total_process_time_min=t_s / 60.0,
        diafiltration_buffer_l=dia_vol_added_l,
        mean_flux_lmh=mean_flux,
        peak_wall_conc_g_l=float(np.max(c_walls)) if c_walls else 0.0,
        peak_viscosity_cp=float(np.max(mus_cp)) if mus_cp else 0.0,
        wall_shear_rate_s=last_shear_rate,
        shear_hmw_gain_pct=shear_hmw_gain,
        mab_recovery_pct=recovery_pct,
        mass_balance_error_pct=mass_err_pct,
        flux_residual_max=max_flux_resid,
    )
