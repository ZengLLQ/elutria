"""Continuous Helical-Coil Low-pH Viral Inactivation Reactor & Titration Engine.

Models continuous low-pH retroviral inactivation downstream of Protein-A/PCC capture
by coupling:
  1. Exact multi-protic Henderson-Hasselbalch charge-balance electroneutrality titration
     (citrate tri-protic buffer + Tris neutralization + HCl/NaOH) computing acid and base
     pump flow ratios and dilution factors.
  2. Helical-coil hydrodynamics (Reynolds, Dean secondary-vortex number, Schmidt number,
     and Saxena-Nigam coiled-flow axial dispersion enhancement).
  3. Crank-Nicolson implicit tridiagonal PDE solver for the dimensionless 1D axial
     dispersion Residence Time Distribution (RTD) :math:`E(t)` and cumulative :math:`F(t)`.
  4. Segregated-flow convolution of biphasic first-order + Weibull viral inactivation
     kinetics over :math:`E(t)` to certify effective Log Reduction Value (LRV) and
     minimum residence time :math:`t_{\\min} = F^{-1}(0.005)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq

from elutria.models import KELVIN_OFFSET, R_GAS, ViralReactorConfig


CITRATE_PKA: Tuple[float, float, float] = (3.13, 4.76, 6.40)
TRIS_PKA_20C: float = 8.07
KW_WATER: float = 1.0e-14


@dataclass(frozen=True)
class TitrationResult:
    """Exact acid-titration and post-hold neutralization chemistry result."""

    feed_ph: float
    inactivation_ph: float
    neutralized_ph: float
    acid_to_feed_ratio: float
    base_to_acidified_ratio: float
    total_dilution_factor: float
    electroneutrality_residual_m: float
    ph_shock_hmw_gain_pct: float


@dataclass
class ViralInactivationResult:
    """Full continuous helical-coil viral inactivation RTD and clearance telemetry."""

    times_min: np.ndarray
    rtd_e_per_min: np.ndarray
    cdf_f: np.ndarray
    survival_curve: np.ndarray
    reynolds_number: float
    dean_number: float
    peclet_number: float
    theoretical_tau_min: float
    mean_residence_time_min: float
    variance_dimless: float
    t_min_05pct_min: float
    t_95pct_min: float
    k_inact_effective_min: float
    lrv_segregated: float
    lrv_conservative_tmin: float
    lrv_compliant: bool
    titration: TitrationResult
    outlet_mab_conc_g_l: float
    outlet_hmw_pct: float
    rtd_integral_check: float


def _citrate_avg_charge(h_plus: float) -> float:
    """Compute average negative charge magnitude of tri-protic citric acid at [H+]."""
    k1 = 10.0 ** (-CITRATE_PKA[0])
    k2 = 10.0 ** (-CITRATE_PKA[1])
    k3 = 10.0 ** (-CITRATE_PKA[2])
    h2 = h_plus * h_plus
    h3 = h2 * h_plus
    denom = h3 + k1 * h2 + k1 * k2 * h_plus + k1 * k2 * k3
    alpha1 = (k1 * h2) / denom
    alpha2 = (k1 * k2 * h_plus) / denom
    alpha3 = (k1 * k2 * k3) / denom
    return float(alpha1 + 2.0 * alpha2 + 3.0 * alpha3)


def _tris_protonated_frac(h_plus: float, temperature_c: float) -> float:
    """Compute protonated fraction [TrisH+] / C_Tris with temperature pKa shift."""
    pka_t = TRIS_PKA_20C - 0.028 * (temperature_c - 20.0)
    ka = 10.0 ** (-pka_t)
    return float(h_plus / (h_plus + ka))


def charge_balance_residual(
    ph: float,
    citrate_m: float,
    na_plus_m: float,
    cl_minus_m: float,
    tris_m: float = 0.0,
    temperature_c: float = 20.0,
) -> float:
    """Evaluate exact aqueous electroneutrality residual (mol/L) at given pH.

    Positive residual means net excess positive charge (pH too low); negative residual
    means net excess negative charge (pH too high). Strictly decreasing in pH.
    """
    h_plus = 10.0 ** (-ph)
    oh_minus = KW_WATER / max(h_plus, 1.0e-16)
    cit_neg = citrate_m * _citrate_avg_charge(h_plus)
    tris_pos = tris_m * _tris_protonated_frac(h_plus, temperature_c)
    return float((h_plus + na_plus_m + tris_pos) - (oh_minus + cl_minus_m + cit_neg))


def solve_buffer_ph(
    citrate_m: float,
    na_plus_m: float,
    cl_minus_m: float,
    tris_m: float = 0.0,
    temperature_c: float = 20.0,
) -> Tuple[float, float]:
    """Solve exact aqueous solution pH via bracketed Brent root finding on electroneutrality."""
    ph = float(
        brentq(
            charge_balance_residual,
            0.5,
            13.5,
            args=(citrate_m, na_plus_m, cl_minus_m, tris_m, temperature_c),
            xtol=1.0e-12,
            rtol=1.0e-12,
        )
    )
    resid = abs(
        charge_balance_residual(ph, citrate_m, na_plus_m, cl_minus_m, tris_m, temperature_c)
    )
    return ph, resid


def solve_inline_titration(cfg: ViralReactorConfig) -> TitrationResult:
    """Compute exact inline acid-titration and Tris-neutralization pump flow ratios.

    Steps
    -----
    1. Determine the counter-ion [Na+] already present in the incoming citrate capture
       eluate at ``cfg.feed_ph``.
    2. Solve exact volumetric ratio ``r_acid = Q_acid / Q_feed`` of strong acid
       (``cfg.acid_titrant_m`` HCl) required to reach ``cfg.target_ph``.
    3. Solve exact volumetric ratio ``r_base = Q_base / Q_acidified`` of Tris base
       (``cfg.base_titrant_m``) required to neutralize back to ``cfg.neutralization_ph``.
    4. Estimate pH-shock mAb HMW aggregate formation from local low-pH exposure severity.
    """
    # Step 1: infer baseline Na+ counter-ion in feed citrate buffer at feed_ph
    h_feed = 10.0 ** (-cfg.feed_ph)
    oh_feed = KW_WATER / h_feed
    na_feed_m = max(
        0.0,
        oh_feed + cfg.feed_buffer_conc_m * _citrate_avg_charge(h_feed) - h_feed,
    )

    # Step 2: acid titration to target_ph
    def acid_resid(r_acid: float) -> float:
        dil = 1.0 + r_acid
        cit_d = cfg.feed_buffer_conc_m / dil
        na_d = na_feed_m / dil
        cl_d = (r_acid * cfg.acid_titrant_m) / dil
        return charge_balance_residual(
            cfg.target_ph, cit_d, na_d, cl_d, 0.0, cfg.temperature_c
        )

    if acid_resid(0.0) <= 0.0:
        r_acid = 0.0
    else:
        r_acid = float(brentq(acid_resid, 0.0, 2.0, xtol=1.0e-12, rtol=1.0e-12))

    dil1 = 1.0 + r_acid
    cit_acid = cfg.feed_buffer_conc_m / dil1
    na_acid = na_feed_m / dil1
    cl_acid = (r_acid * cfg.acid_titrant_m) / dil1
    ph_acid_check, resid_acid = solve_buffer_ph(
        cit_acid, na_acid, cl_acid, 0.0, cfg.temperature_c
    )

    # Step 3: Tris neutralization back to neutralization_ph
    def base_resid(r_base: float) -> float:
        dil2 = 1.0 + r_base
        return charge_balance_residual(
            cfg.neutralization_ph,
            cit_acid / dil2,
            na_acid / dil2,
            cl_acid / dil2,
            (r_base * cfg.base_titrant_m) / dil2,
            cfg.temperature_c,
        )

    if base_resid(0.0) >= 0.0:
        r_base = 0.0
    else:
        r_base = float(brentq(base_resid, 0.0, 4.0, xtol=1.0e-12, rtol=1.0e-12))

    dil2 = 1.0 + r_base
    ph_neut_check, resid_neut = solve_buffer_ph(
        cit_acid / dil2,
        na_acid / dil2,
        cl_acid / dil2,
        (r_base * cfg.base_titrant_m) / dil2,
        cfg.temperature_c,
    )

    # Empirical mAb low-pH aggregation penalty (sharply increases below pH 3.35)
    ph_stress = max(0.0, 3.65 - ph_acid_check)
    hmw_gain_pct = 0.08 + 0.55 * (ph_stress ** 2.2)

    return TitrationResult(
        feed_ph=cfg.feed_ph,
        inactivation_ph=ph_acid_check,
        neutralized_ph=ph_neut_check,
        acid_to_feed_ratio=r_acid,
        base_to_acidified_ratio=r_base,
        total_dilution_factor=dil1 * dil2,
        electroneutrality_residual_m=max(resid_acid, resid_neut),
        ph_shock_hmw_gain_pct=hmw_gain_pct,
    )


def compute_helical_hydrodynamics(cfg: ViralReactorConfig) -> Tuple[float, float, float]:
    """Compute Reynolds, Dean, and axial Peclet numbers for a coiled flow inverter/helix.

    Secondary Dean vortices suppress laminar parabolic Taylor dispersion by enhancing
    radial mixing, raising the effective axial Peclet number dramatically relative to
    a straight laminar tube.
    """
    rho = 1005.0  # kg / m^3
    mu = 1.02e-3  # Pa * s (dilute mAb eluate at ~20 degC)
    d_mol = 4.2e-11  # m^2 / s (IgG / viral Brownian diffusivity scale)

    area = math.pi * (0.5 * cfg.tube_diameter_m) ** 2
    q_m3_s = cfg.flow_rate_l_min / 60000.0
    vel = q_m3_s / area

    reynolds = rho * vel * cfg.tube_diameter_m / mu
    curvature = cfg.tube_diameter_m / cfg.coil_diameter_m
    dean = reynolds * math.sqrt(curvature)
    schmidt = mu / (rho * d_mol)

    # Straight-tube Taylor-Aris dispersion: D_straight = D_m + u^2 d^2 / (192 D_m)
    # Helical coil suppression factor (Saxena-Nigam / Klutz): radial Dean mixing reduces
    # effective dispersion dramatically as De increases beyond ~10.
    d_taylor = d_mol + (vel * vel * cfg.tube_diameter_m * cfg.tube_diameter_m) / (192.0 * d_mol)
    # Empirical coiled-flow inversion factor: scales ~ 1 / (1 + 0.04 * De^1.5 * Sc^0.35)
    coil_suppression = 1.0 / (1.0 + 0.045 * (max(dean, 0.1) ** 1.45) * (schmidt ** 0.30))
    d_eff = max(d_mol * 50.0, d_taylor * coil_suppression)
    peclet = (vel * cfg.tube_length_m) / d_eff
    # Clamp to realistic laboratory/GMP helical VI Peclet band [12, 180]
    peclet = float(np.clip(peclet, 12.0, 180.0))
    return reynolds, dean, peclet


def solve_axial_dispersion_rtd(
    peclet: float,
    n_grid: int = 80,
    theta_max: float = 2.6,
    n_time_steps: int = 260,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve 1D axial-dispersion RTD PDE using conservative Crank-Nicolson tridiagonal matrix.

    Solves the dimensionless closed-vessel Danckwerts advection-dispersion equation:

    .. math::
        \\frac{\\partial C}{\\partial \\theta} + \\frac{\\partial C}{\\partial \\xi}
        = \\frac{1}{\\text{Pe}} \\frac{\\partial^2 C}{\\partial \\xi^2},
        \\quad \\xi \\in [0, 1]

    with inlet flux :math:`C(0) - \\frac{1}{\\text{Pe}} C_\\xi(0) = \\delta_\\sigma(\\theta)`
    and zero-gradient outlet :math:`C_\\xi(1) = 0`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Dimensionless time vector ``theta`` and normalized exit-age density ``E(theta)``.
    """
    dz = 1.0 / float(n_grid)
    dtheta = theta_max / float(n_time_steps)
    inv_pe = 1.0 / max(peclet, 1.0)

    # Assemble finite-volume linear operator L such that dC/dtheta = L @ C + b_in(theta)
    # Upwind-weighted advection + central dispersion gives unconditionally positive M-matrix
    # behavior for any Peclet number; numerical diffusion is compensated by Pe_num adjustment:
    # Effective numerical dispersion of 1st-order upwind is dz / 2 -> subtract when Pe allows.
    d_corr = max(0.0, inv_pe - 0.5 * dz)
    alpha_diff = d_corr / (dz * dz)
    alpha_adv = 1.0 / dz

    main_l = np.zeros(n_grid, dtype=np.float64)
    upper_l = np.zeros(n_grid - 1, dtype=np.float64)
    lower_l = np.zeros(n_grid - 1, dtype=np.float64)

    for j in range(n_grid):
        # Advection: -(C_j - C_{j-1}) / dz (with inlet boundary flux at j=0 handled in b_in)
        main_l[j] -= alpha_adv
        if j > 0:
            lower_l[j - 1] += alpha_adv
            # Left interior diffusive face (zero diffusive flux at inlet j=0: Danckwerts)
            main_l[j] -= alpha_diff
            lower_l[j - 1] += alpha_diff
        if j < n_grid - 1:
            # Right interior diffusive face (zero diffusive flux at outlet j=N-1)
            main_l[j] -= alpha_diff
            upper_l[j] += alpha_diff

    # Crank-Nicolson matrices: (I - 0.5*dt*L) C^{n+1} = (I + 0.5*dt*L) C^n + 0.5*dt*(b^n + b^{n+1})
    ab_lhs = np.zeros((3, n_grid), dtype=np.float64)
    ab_lhs[0, 1:] = -0.5 * dtheta * upper_l
    ab_lhs[1, :] = 1.0 - 0.5 * dtheta * main_l
    ab_lhs[2, :-1] = -0.5 * dtheta * lower_l

    # Narrow smooth normalized inlet Dirac pulse centered at theta_0 = 2.5 * dtheta
    theta_arr = np.linspace(0.0, theta_max, n_time_steps + 1)
    pulse_sigma = max(1.5 * dtheta, 0.012)
    pulse_center = 3.0 * pulse_sigma
    raw_pulse = np.exp(-0.5 * ((theta_arr - pulse_center) / pulse_sigma) ** 2)
    pulse_area = float(np.trapezoid(raw_pulse, theta_arr))
    inlet_pulse = raw_pulse / max(pulse_area, 1.0e-12)

    c_vec = np.zeros(n_grid, dtype=np.float64)
    e_out = np.zeros(n_time_steps + 1, dtype=np.float64)

    for n in range(n_time_steps):
        # Explicit RHS: (I + 0.5*dt*L) @ c_vec
        rhs = (1.0 + 0.5 * dtheta * main_l) * c_vec
        rhs[:-1] += 0.5 * dtheta * upper_l * c_vec[1:]
        rhs[1:] += 0.5 * dtheta * lower_l * c_vec[:-1]
        # Inlet Danckwerts flux term into cell 0
        rhs[0] += 0.5 * dtheta * alpha_adv * (inlet_pulse[n] + inlet_pulse[n + 1])

        c_vec = solve_banded((1, 1), ab_lhs, rhs)
        c_vec = np.maximum(c_vec, 0.0)
        e_out[n + 1] = c_vec[-1]

    # Shift time axis by pulse_center so mean residence time aligns cleanly at theta = 1.0
    theta_shifted = np.maximum(theta_arr - pulse_center, 0.0)
    # Remove duplicate zero timestamps at the start of pulse shift
    valid = theta_arr >= pulse_center
    theta_clean = theta_shifted[valid]
    e_clean = e_out[valid]
    # Re-normalize strictly to unit integral
    area_e = float(np.trapezoid(e_clean, theta_clean))
    if area_e > 1.0e-12:
        e_clean = e_clean / area_e
    return theta_clean, e_clean


def simulate_viral_inactivation(
    cfg: ViralReactorConfig,
    inlet_mab_conc_g_l: float = 18.0,
    inlet_hmw_pct: float = 1.2,
) -> ViralInactivationResult:
    """Run the full continuous low-pH helical viral inactivation digital twin.

    Parameters
    ----------
    cfg:
        Validated ``ViralReactorConfig``.
    inlet_mab_conc_g_l:
        Incoming PCC capture eluate mAb concentration (g/L).
    inlet_hmw_pct:
        Incoming HMW aggregate percentage (%).

    Returns
    -------
    ViralInactivationResult
        Hydrodynamics, RTD/CDF curves, exact buffer titration, segregated & conservative
        LRV compliance, and diluted/neutralized outlet stream quality.
    """
    cfg.validate()
    titration = solve_inline_titration(cfg)
    reynolds, dean, peclet = compute_helical_hydrodynamics(cfg)

    tau_min = cfg.mean_residence_time_min()
    theta, e_theta = solve_axial_dispersion_rtd(peclet=peclet, n_grid=cfg.n_grid)

    # Inject optional channeling / short-circuiting bypass fault directly into E(theta)
    if cfg.bypass_channel_fraction > 0.0:
        f_b = cfg.bypass_channel_fraction
        bypass_mu = 0.14
        bypass_sig = 0.025
        bypass_pdf = np.exp(-0.5 * ((theta - bypass_mu) / bypass_sig) ** 2)
        bypass_area = float(np.trapezoid(bypass_pdf, theta))
        bypass_pdf = bypass_pdf / max(bypass_area, 1.0e-12)
        e_theta = (1.0 - f_b) * e_theta + f_b * bypass_pdf
        e_theta = e_theta / max(float(np.trapezoid(e_theta, theta)), 1.0e-12)

    times_min = theta * tau_min
    e_per_min = e_theta / tau_min

    # Cumulative distribution F(t) via cumulative trapezoidal rule
    cdf = np.zeros_like(times_min)
    if len(times_min) > 1:
        dt_arr = np.diff(times_min)
        cdf[1:] = np.cumsum(0.5 * (e_per_min[:-1] + e_per_min[1:]) * dt_arr)
    cdf = np.clip(cdf / max(float(cdf[-1]), 1.0e-12), 0.0, 1.0)

    rtd_integral = float(np.trapezoid(e_per_min, times_min))
    mean_t = float(np.trapezoid(times_min * e_per_min, times_min))
    var_t = float(np.trapezoid(((times_min - mean_t) ** 2) * e_per_min, times_min))
    var_dimless = var_t / max(mean_t * mean_t, 1.0e-12)

    t_min_05 = float(np.interp(0.005, cdf, times_min))
    t_95 = float(np.interp(0.95, cdf, times_min))

    # Effective inactivation rate modulated by pH sensitivity and Arrhenius temperature
    # Lower pH accelerates retroviral envelope destabilization sharply
    ph_factor = 10.0 ** (0.85 * (3.50 - titration.inactivation_ph))
    ea_viral = 68000.0  # J / mol
    t_k = cfg.temperature_c + KELVIN_OFFSET
    t_ref_k = 20.0 + KELVIN_OFFSET
    temp_factor = math.exp(-(ea_viral / R_GAS) * (1.0 / t_k - 1.0 / t_ref_k))
    k_eff = cfg.k_inact_ref_min * ph_factor * temp_factor

    # Biphasic survival function S(t): dominant fast population + Weibull resistant tail
    f_res = cfg.resistant_fraction
    k_slow = 0.08 * k_eff
    survival = (1.0 - f_res) * np.exp(-k_eff * times_min) + f_res * np.exp(
        -np.power(np.maximum(k_slow * times_min, 0.0), cfg.weibull_beta)
    )

    # Segregated-flow residual viral fraction: X_bar = integral S(t) E(t) dt
    surviving_frac = float(np.trapezoid(survival * e_per_min, times_min))
    lrv_segregated = -math.log10(max(surviving_frac, 1.0e-15))

    # Conservative regulatory LRV evaluated strictly at t_min (0.5th percentile RTD)
    s_tmin = (1.0 - f_res) * math.exp(-k_eff * t_min_05) + f_res * math.exp(
        -(max(k_slow * t_min_05, 0.0) ** cfg.weibull_beta)
    )
    lrv_conservative = -math.log10(max(s_tmin, 1.0e-15))
    lrv_compliant = (lrv_segregated >= cfg.required_lrv) and (
        lrv_conservative >= cfg.required_lrv
    )

    outlet_mab = inlet_mab_conc_g_l / titration.total_dilution_factor
    outlet_hmw = inlet_hmw_pct + titration.ph_shock_hmw_gain_pct

    return ViralInactivationResult(
        times_min=times_min,
        rtd_e_per_min=e_per_min,
        cdf_f=cdf,
        survival_curve=survival,
        reynolds_number=reynolds,
        dean_number=dean,
        peclet_number=peclet,
        theoretical_tau_min=tau_min,
        mean_residence_time_min=mean_t,
        variance_dimless=var_dimless,
        t_min_05pct_min=t_min_05,
        t_95pct_min=t_95,
        k_inact_effective_min=k_eff,
        lrv_segregated=lrv_segregated,
        lrv_conservative_tmin=lrv_conservative,
        lrv_compliant=lrv_compliant,
        titration=titration,
        outlet_mab_conc_g_l=outlet_mab,
        outlet_hmw_pct=outlet_hmw,
        rtd_integral_check=rtd_integral,
    )
