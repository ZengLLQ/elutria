"""Tests for continuous helical low-pH viral inactivation RTD PDE, titration & LRV."""

from __future__ import annotations

import numpy as np

from elutria.models import ViralReactorConfig
from elutria.viral_inactivation import (
    compute_helical_hydrodynamics,
    simulate_viral_inactivation,
    solve_axial_dispersion_rtd,
    solve_inline_titration,
)


def test_henderson_hasselbalch_titration_exact_electroneutrality() -> None:
    """Acidification to pH 3.50 and Tris neutralization to pH 6.00 satisfy charge balance < 1e-9 M."""
    cfg = ViralReactorConfig(feed_ph=4.25, target_ph=3.50, neutralization_ph=6.00)
    tit = solve_inline_titration(cfg)

    assert abs(tit.inactivation_ph - 3.50) < 1.0e-4
    assert abs(tit.neutralized_ph - 6.00) < 1.0e-4
    assert tit.acid_to_feed_ratio > 0.0
    assert tit.base_to_acidified_ratio > 0.0
    assert tit.total_dilution_factor > 1.0
    assert tit.electroneutrality_residual_m < 1.0e-9


def test_crank_nicolson_rtd_normalization_and_peclet_variance_scaling() -> None:
    """Crank-Nicolson RTD integrates to 1.0 and variance shrinks monotonically with higher Peclet."""
    th_low, e_low = solve_axial_dispersion_rtd(peclet=25.0, n_grid=80)
    th_hi, e_hi = solve_axial_dispersion_rtd(peclet=120.0, n_grid=80)

    area_low = float(np.trapezoid(e_low, th_low))
    area_hi = float(np.trapezoid(e_hi, th_hi))
    assert abs(area_low - 1.0) < 1.0e-4
    assert abs(area_hi - 1.0) < 1.0e-4

    mean_low = float(np.trapezoid(th_low * e_low, th_low))
    mean_hi = float(np.trapezoid(th_hi * e_hi, th_hi))
    var_low = float(np.trapezoid(((th_low - mean_low) ** 2) * e_low, th_low))
    var_hi = float(np.trapezoid(((th_hi - mean_hi) ** 2) * e_hi, th_hi))

    assert 0.85 < mean_hi < 1.15
    assert var_hi < var_low  # Higher Peclet -> narrower plug-like RTD


def test_helical_coil_dean_and_peclet_bounds() -> None:
    """Helical coil hydrodynamics yield positive Reynolds, Dean, and Peclet numbers."""
    re, de, pe = compute_helical_hydrodynamics(ViralReactorConfig())
    assert re > 10.0
    assert de > 2.0
    assert 12.0 <= pe <= 180.0


def test_viral_inactivation_nominal_passes_and_bypass_channeling_fails_lrv() -> None:
    """Nominal helical coil passes >= 4.0 LRV while 6% bypass channeling fails LRV compliance."""
    res_ok = simulate_viral_inactivation(ViralReactorConfig(bypass_channel_fraction=0.0))
    res_bad = simulate_viral_inactivation(ViralReactorConfig(bypass_channel_fraction=0.06))

    assert abs(res_ok.rtd_integral_check - 1.0) < 1.0e-3
    assert res_ok.lrv_compliant is True
    assert res_ok.lrv_conservative_tmin >= 4.0
    assert res_ok.lrv_segregated > res_ok.lrv_conservative_tmin

    assert res_bad.t_min_05pct_min < res_ok.t_min_05pct_min * 0.5
    assert res_bad.lrv_conservative_tmin < 3.0
    assert res_bad.lrv_compliant is False


def test_lower_ph_increases_lrv_and_ph_shock_aggregation() -> None:
    """Lower pH (3.30 vs 3.70) accelerates viral clearance but incurs higher pH-shock HMW gain."""
    r_acidic = simulate_viral_inactivation(ViralReactorConfig(target_ph=3.30))
    r_mild = simulate_viral_inactivation(ViralReactorConfig(target_ph=3.70))
    assert r_acidic.lrv_conservative_tmin > r_mild.lrv_conservative_tmin
    assert r_acidic.titration.ph_shock_hmw_gain_pct > r_mild.titration.ph_shock_hmw_gain_pct
