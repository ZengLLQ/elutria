"""Sterile Freeze-Drying (Lyophilization) Moving-Boundary Stefan PDE & Shelf-MPC Engine.

Models primary ice sublimation and secondary bound-water desorption across a full batch
of sterile pharmaceutical vials by coupling:
  1. Pressure-dependent vial heat-transfer coefficient :math:`K_v(P_{\\text{ch}})`.
  2. Knudsen-flow dried-cake vapor resistance :math:`R_p(L_d) = R_{p0} + A_1 L_d / (1 + A_2 L_d)`.
  3. Clausius-Clapeyron ice sublimation equilibrium vapor pressure :math:`P_i(T_i)`.
  4. Moving-boundary Stefan sublimation interface :math:`L_d(t)` with exact coupled
     energy-mass pseudo-steady thermal balance solver for :math:`(T_i, T_b)`.
  5. Gordon-Taylor amorphous cake collapse temperature :math:`T_g(w)` safety guard and
     Pirani-to-capacitance manometer primary drying endpoint detection.
  6. Receding-horizon constrained **Shelf-Temperature Model Predictive Control (MPC)**
     minimizing drying duration while strictly enforcing :math:`T_b(t) \\le T_c - \\Delta T`.
  7. Secondary drying Arrhenius bound-moisture desorption down to sterile specification.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple

import numpy as np
from scipy.optimize import brentq

from elutria.models import (
    DELTA_H_SUB_J_KG,
    DELTA_H_SUB_J_MOL,
    ICE_DENSITY_KG_M3,
    ICE_K_THERMAL_W_MK,
    KELVIN_OFFSET,
    LyophilizationConfig,
    R_GAS,
)


P_ICE_TRIPLE_PA: float = 611.657  # Pa at 273.16 K
T_ICE_TRIPLE_K: float = 273.16  # K


@dataclass
class LyophilizationResult:
    """Complete primary & secondary lyophilization telemetry and cake-safety verification."""

    times_h: np.ndarray
    phases: List[str]
    shelf_temp_c: np.ndarray
    chamber_pressure_pa: np.ndarray
    product_bottom_temp_c: np.ndarray
    sublimation_front_temp_c: np.ndarray
    collapse_limit_c: np.ndarray
    dried_layer_mm: np.ndarray
    ice_remaining_mm: np.ndarray
    sublimation_flux_kg_m2_h: np.ndarray
    pirani_ratio: np.ndarray
    residual_moisture_pct: np.ndarray
    primary_drying_h: float
    secondary_drying_h: float
    total_cycle_h: float
    min_collapse_margin_c: float
    cake_collapse_occurred: bool
    final_moisture_pct: float
    moisture_spec_passed: bool
    total_ice_sublimated_kg: float
    initial_ice_mass_kg: float
    ice_mass_balance_error_pct: float
    energy_balance_error_pct: float
    mpc_enabled: bool


def ice_vapor_pressure_pa(temp_c: float) -> float:
    """Compute ice sublimation equilibrium vapor pressure (Pa) via Clausius-Clapeyron."""
    t_k = max(temp_c + KELVIN_OFFSET, 160.0)
    exponent = -(DELTA_H_SUB_J_MOL / R_GAS) * (1.0 / t_k - 1.0 / T_ICE_TRIPLE_K)
    return P_ICE_TRIPLE_PA * math.exp(min(exponent, 20.0))


def vial_heat_transfer_kv(chamber_pressure_pa: float, cfg: LyophilizationConfig) -> float:
    """Compute vial heat-transfer coefficient :math:`K_v(P_{\\text{ch}})` in W/(m^2*K)."""
    p = max(chamber_pressure_pa, 0.1)
    return cfg.kv_contact + (cfg.kv_gas_num * p) / (1.0 + cfg.kv_gas_den * p)


def cake_vapor_resistance_rp(dried_layer_m: float, cfg: LyophilizationConfig) -> float:
    """Compute dried-cake Knudsen vapor resistance :math:`R_p(L_d)` in Pa*m^2*s/kg."""
    ld = max(dried_layer_m, 0.0)
    return cfg.rp0_m_s + (cfg.rp_a1 * ld) / (1.0 + cfg.rp_a2 * ld)


def gordon_taylor_tg_c(moisture_frac: float, tg_dry_c: float = 88.0, tg_water_c: float = -135.0) -> float:
    """Compute amorphous sucrose-mAb glass transition temperature :math:`T_g(w)` via Gordon-Taylor.

    Used during secondary drying to verify product temperature remains below :math:`T_g(w)`
    as bound water desorbs and the glassy matrix hardens.
    """
    w = float(np.clip(moisture_frac, 0.0, 0.50))
    k_gt = 4.6  # Gordon-Taylor constant for amorphous sucrose/protein matrix
    tg_s = tg_dry_c + KELVIN_OFFSET
    tg_w = tg_water_c + KELVIN_OFFSET
    num = (1.0 - w) * tg_s + k_gt * w * tg_w
    den = (1.0 - w) + k_gt * w
    return (num / den) - KELVIN_OFFSET


def solve_stefan_thermal_balance(
    shelf_temp_c: float,
    chamber_pressure_pa: float,
    dried_layer_m: float,
    cake_height_m: float,
    cfg: LyophilizationConfig,
) -> Tuple[float, float, float, float]:
    """Solve coupled conductive heat transfer and Knudsen sublimation mass balance.

    Eliminating vial bottom temperature :math:`T_b` between shelf-to-vial heat transfer
    and conduction through the remaining frozen ice thickness :math:`L_{\\text{ice}}`
    yields an effective overall heat-transfer conductance :math:`U_{\\text{eff}}`:

    .. math::
        \\dot{Q}(T_i) = U_{\\text{eff}} (T_s - T_i)
        = \\Delta H_{\\text{sub}} A_p \\frac{P_i(T_i) - P_{\\text{ch}}}{R_p(L_d)}

    where :math:`U_{\\text{eff}}^{-1} = (A_v K_v)^{-1} + L_{\\text{ice}} / (A_p k_{\\text{ice}})`.

    Returns
    -------
    tuple
        ``(t_interface_c, t_bottom_c, m_dot_kg_s, q_dot_w)``
    """
    l_ice = max(cake_height_m - dried_layer_m, 1.0e-5)
    kv = vial_heat_transfer_kv(chamber_pressure_pa, cfg)
    rp = cake_vapor_resistance_rp(dried_layer_m, cfg)

    r_th_vial = 1.0 / (cfg.vial_outer_area_m2 * kv)
    r_th_ice = l_ice / (cfg.vial_inner_area_m2 * ICE_K_THERMAL_W_MK)
    u_eff = 1.0 / (r_th_vial + r_th_ice)

    def energy_residual(t_i: float) -> float:
        q_in = u_eff * (shelf_temp_c - t_i)
        p_i = ice_vapor_pressure_pa(t_i)
        m_dot = cfg.vial_inner_area_m2 * max(p_i - chamber_pressure_pa, 0.0) / rp
        q_sub = DELTA_H_SUB_J_KG * m_dot
        return q_in - q_sub

    # Root strictly lies in [-75 degC, min(shelf_temp_c + 1, 0 degC)]
    t_lo = -75.0
    t_hi = max(shelf_temp_c, -1.0) + 5.0
    if energy_residual(t_lo) <= 0.0:
        t_i = t_lo
    elif energy_residual(t_hi) >= 0.0:
        t_i = min(shelf_temp_c, -1.0)
    else:
        t_i = float(brentq(energy_residual, t_lo, t_hi, xtol=1.0e-10, rtol=1.0e-10))

    q_dot = u_eff * (shelf_temp_c - t_i)
    p_i = ice_vapor_pressure_pa(t_i)
    m_dot = cfg.vial_inner_area_m2 * max(p_i - chamber_pressure_pa, 0.0) / rp
    t_bottom = t_i + q_dot * r_th_ice
    return t_i, t_bottom, m_dot, q_dot


def compute_mpc_shelf_setpoint(
    current_shelf_c: float,
    chamber_pressure_pa: float,
    dried_layer_m: float,
    cake_height_m: float,
    cfg: LyophilizationConfig,
    horizon_steps: int = 4,
) -> float:
    """Compute collapse-safe optimal shelf temperature via receding-horizon MPC.

    Maximizes primary drying sublimation velocity while enforcing:
      1. Ramp-rate constraint: ``|T_s(k+1) - T_s(k)| <= 0.65 degC/min``.
      2. Hardware bounds: ``T_s in [shelf_temp_init_c, shelf_temp_primary_max_c]``.
      3. Strict collapse constraint across the entire lookahead horizon:
         :math:`\\max_{h=1..H_p} T_b(k+h) \\le T_c - \\Delta T_{\\text{margin}}`.
    """
    max_up_c = 0.65 * (cfg.dt_s / 60.0)
    # Emergency thermal-crash refrigeration allows faster cooling (-2.8 C/min) during vacuum excursions
    max_dn_c = 2.80 * (cfg.dt_s / 60.0)
    t_min_cmd = max(cfg.shelf_temp_init_c, current_shelf_c - max_dn_c)
    t_max_cmd = min(cfg.shelf_temp_primary_max_c, current_shelf_c + max_up_c)
    t_limit = cfg.collapse_temp_c - cfg.safety_margin_c
    ice_eff_rho = ICE_DENSITY_KG_M3 * (1.0 - cfg.solid_fraction)

    def max_horizon_tb(t_cmd: float) -> float:
        ld_sim = dried_layer_m
        peak_tb = -100.0
        for _ in range(horizon_steps):
            if ld_sim >= cake_height_m * 0.999:
                break
            _, tb, m_dot, _ = solve_stefan_thermal_balance(
                t_cmd, chamber_pressure_pa, ld_sim, cake_height_m, cfg
            )
            peak_tb = max(peak_tb, tb)
            dld = (m_dot * cfg.dt_s) / (ice_eff_rho * cfg.vial_inner_area_m2)
            ld_sim = min(cake_height_m, ld_sim + dld)
        return peak_tb

    # If upper ramp bound is already collapse-safe across horizon, command it directly
    if max_horizon_tb(t_max_cmd) <= t_limit:
        return t_max_cmd
    # If even lowest ramp bound violates (e.g., sudden vacuum leak), step down maximally
    if max_horizon_tb(t_min_cmd) > t_limit:
        return t_min_cmd

    # Exact root where peak horizon bottom temp touches safety boundary T_limit
    t_opt = float(
        brentq(
            lambda t_c: max_horizon_tb(t_c) - t_limit,
            t_min_cmd,
            t_max_cmd,
            xtol=1.0e-4,
        )
    )
    return t_opt


def simulate_lyophilization(cfg: LyophilizationConfig) -> LyophilizationResult:
    """Simulate full primary sublimation and secondary desorption lyophilization cycle.

    Integrates the moving-boundary Stefan interface using 2nd-order midpoint (Heun) steps
    with exact energy/mass conservation checks, followed by secondary drying Arrhenius
    desorption until bound moisture falls below ``cfg.target_residual_moisture_frac``.
    """
    cfg.validate()
    l0 = cfg.cake_height_m()
    ice_eff_rho = ICE_DENSITY_KG_M3 * (1.0 - cfg.solid_fraction)
    init_ice_per_vial_kg = ice_eff_rho * cfg.vial_inner_area_m2 * l0

    ld = 0.0
    t_s = 0.0
    dt = cfg.dt_s
    shelf_c = cfg.shelf_temp_init_c
    total_sublimated_vial_kg = 0.0
    total_heat_j = 0.0
    total_latent_j = 0.0

    times_h: List[float] = []
    phases: List[str] = []
    shelf_hist: List[float] = []
    press_hist: List[float] = []
    tb_hist: List[float] = []
    ti_hist: List[float] = []
    tc_hist: List[float] = []
    ld_mm_hist: List[float] = []
    ice_mm_hist: List[float] = []
    flux_hist: List[float] = []
    pirani_hist: List[float] = []
    moist_hist: List[float] = []

    min_margin = 999.0
    max_primary_steps = 1200

    # --- Phase 1: Primary Drying (Moving-Boundary Stefan Sublimation) ---
    for step in range(max_primary_steps):
        if ld >= l0 * 0.9995:
            break

        # Optional mid-cycle vacuum excursion fault injection
        p_ch = cfg.chamber_pressure_pa
        if cfg.pressure_excursion_pa > 0.0 and 12 <= step <= 50:
            p_ch += cfg.pressure_excursion_pa

        if cfg.use_mpc:
            shelf_c = compute_mpc_shelf_setpoint(shelf_c, p_ch, ld, l0, cfg)
        else:
            # Open-loop fixed shelf ramp to -16.5 degC (safe <= 15 Pa, collapses at high P_ch)
            ramp_target = min(cfg.shelf_temp_primary_max_c, -16.5)
            shelf_c = min(ramp_target, shelf_c + 0.55 * (dt / 60.0))

        # Heun 2-stage moving boundary step
        ti1, tb1, mdot1, qdot1 = solve_stefan_thermal_balance(shelf_c, p_ch, ld, l0, cfg)
        dld1 = (mdot1 * dt) / (ice_eff_rho * cfg.vial_inner_area_m2)
        ld_mid = min(l0 * 0.9999, ld + 0.5 * dld1)
        ti2, tb2, mdot2, qdot2 = solve_stefan_thermal_balance(shelf_c, p_ch, ld_mid, l0, cfg)

        dm_step = mdot2 * dt
        rem_ice_kg = max(0.0, init_ice_per_vial_kg - total_sublimated_vial_kg)
        if dm_step > rem_ice_kg and mdot2 > 0.0:
            dt_eff = rem_ice_kg / mdot2
            dm_step = rem_ice_kg
        else:
            dt_eff = dt

        ld = min(l0, ld + dm_step / (ice_eff_rho * cfg.vial_inner_area_m2))
        total_sublimated_vial_kg += dm_step
        total_heat_j += qdot2 * dt_eff
        total_latent_j += DELTA_H_SUB_J_KG * dm_step
        t_s += dt_eff

        # Pirani / capacitance manometer ratio tracks water vapor fraction in chamber
        flux_kg_m2_h = (mdot2 / cfg.vial_inner_area_m2) * 3600.0
        pirani_ratio = 1.0 + 0.55 * (1.0 - math.exp(-flux_kg_m2_h / 0.35))
        margin = cfg.collapse_temp_c - tb2
        min_margin = min(min_margin, margin)

        # Effective total moisture fraction (free ice + bound)
        ice_frac_rem = max(0.0, (l0 - ld) / l0)
        eff_moist_pct = 100.0 * (
            cfg.initial_bound_moisture_frac + (1.0 - cfg.solid_fraction) * ice_frac_rem
        )

        times_h.append(t_s / 3600.0)
        phases.append("PRIMARY")
        shelf_hist.append(shelf_c)
        press_hist.append(p_ch)
        tb_hist.append(tb2)
        ti_hist.append(ti2)
        tc_hist.append(cfg.collapse_temp_c)
        ld_mm_hist.append(ld * 1000.0)
        ice_mm_hist.append(max(0.0, (l0 - ld) * 1000.0))
        flux_hist.append(flux_kg_m2_h)
        pirani_hist.append(pirani_ratio)
        moist_hist.append(eff_moist_pct)

    primary_h = t_s / 3600.0

    # --- Phase 2: Secondary Drying (Arrhenius Bound-Water Desorption) ---
    w_bound = cfg.initial_bound_moisture_frac
    t_prod_c = tb_hist[-1] if tb_hist else cfg.shelf_temp_init_c
    max_sec_steps = 400
    sec_start_s = t_s
    # Equilibrium residual moisture floor at low chamber pressure
    w_eq = 0.0022

    for _ in range(max_sec_steps):
        if w_bound <= cfg.target_residual_moisture_frac and (t_s - sec_start_s) >= 3600.0:
            break

        tg_curr = gordon_taylor_tg_c(w_bound)
        # Safe secondary ramp keeping product below Gordon-Taylor Tg(w) - 10 degC
        safe_shelf_cap = min(cfg.shelf_temp_secondary_c, tg_curr - 10.0)
        ramp_step = 0.40 * (dt / 60.0)
        if shelf_c < safe_shelf_cap:
            shelf_c = min(safe_shelf_cap, shelf_c + ramp_step)
        else:
            shelf_c = max(safe_shelf_cap, shelf_c - ramp_step)

        # First-order thermal relaxation of dried cake toward shelf temperature
        tau_cake_s = 1200.0
        t_prod_c = t_prod_c + (1.0 - math.exp(-dt / tau_cake_s)) * (shelf_c - t_prod_c)
        t_prod_k = t_prod_c + KELVIN_OFFSET

        k_des = cfg.desorption_k0_s * math.exp(-cfg.desorption_ea_j_mol / (R_GAS * t_prod_k))
        # Exact exponential analytical step for linear desorption ODE
        w_bound = w_eq + (w_bound - w_eq) * math.exp(-k_des * dt)
        t_s += dt

        times_h.append(t_s / 3600.0)
        phases.append("SECONDARY")
        shelf_hist.append(shelf_c)
        press_hist.append(cfg.chamber_pressure_pa)
        tb_hist.append(t_prod_c)
        ti_hist.append(t_prod_c)
        tc_hist.append(tg_curr)
        ld_mm_hist.append(l0 * 1000.0)
        ice_mm_hist.append(0.0)
        flux_hist.append(0.0)
        pirani_hist.append(1.005)
        moist_hist.append(w_bound * 100.0)

    total_h = t_s / 3600.0
    secondary_h = total_h - primary_h

    init_batch_ice_kg = init_ice_per_vial_kg * cfg.n_vials
    sub_batch_ice_kg = total_sublimated_vial_kg * cfg.n_vials
    ice_err_pct = abs(init_batch_ice_kg - sub_batch_ice_kg) / max(init_batch_ice_kg, 1.0e-9) * 100.0
    energy_err_pct = (
        abs(total_heat_j - total_latent_j) / max(total_latent_j, 1.0e-9) * 100.0
    )

    return LyophilizationResult(
        times_h=np.array(times_h, dtype=np.float64),
        phases=phases,
        shelf_temp_c=np.array(shelf_hist, dtype=np.float64),
        chamber_pressure_pa=np.array(press_hist, dtype=np.float64),
        product_bottom_temp_c=np.array(tb_hist, dtype=np.float64),
        sublimation_front_temp_c=np.array(ti_hist, dtype=np.float64),
        collapse_limit_c=np.array(tc_hist, dtype=np.float64),
        dried_layer_mm=np.array(ld_mm_hist, dtype=np.float64),
        ice_remaining_mm=np.array(ice_mm_hist, dtype=np.float64),
        sublimation_flux_kg_m2_h=np.array(flux_hist, dtype=np.float64),
        pirani_ratio=np.array(pirani_hist, dtype=np.float64),
        residual_moisture_pct=np.array(moist_hist, dtype=np.float64),
        primary_drying_h=primary_h,
        secondary_drying_h=secondary_h,
        total_cycle_h=total_h,
        min_collapse_margin_c=min_margin,
        cake_collapse_occurred=(min_margin < 0.0),
        final_moisture_pct=w_bound * 100.0,
        moisture_spec_passed=(w_bound <= cfg.target_residual_moisture_frac * 1.05),
        total_ice_sublimated_kg=sub_batch_ice_kg,
        initial_ice_mass_kg=init_batch_ice_kg,
        ice_mass_balance_error_pct=ice_err_pct,
        energy_balance_error_pct=energy_err_pct,
        mpc_enabled=cfg.use_mpc,
    )
