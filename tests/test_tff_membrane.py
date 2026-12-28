"""Tests for TFF UF1/DF/UF2 concentration polarization, virial osmosis, and Donnan shift."""

from __future__ import annotations

from elutria.models import TFFConfig
from elutria.tff_membrane import (
    compute_osmotic_pressure_pa,
    compute_viscosity_pa_s,
    simulate_tff_ufdf,
    solve_concentration_polarization,
    solve_donnan_equilibrium,
)


def test_osmotic_pressure_and_viscosity_monotonicity() -> None:
    """Virial osmotic pressure and Ross-Minton viscosity increase strictly with protein conc."""
    cfg = TFFConfig()
    concs = [10.0, 50.0, 100.0, 160.0]
    pis = [compute_osmotic_pressure_pa(c, cfg) for c in concs]
    mus = [compute_viscosity_pa_s(c, cfg) for c in concs]
    assert all(pis[i] < pis[i + 1] for i in range(len(concs) - 1))
    assert all(mus[i] < mus[i + 1] for i in range(len(concs) - 1))


def test_concentration_polarization_self_consistent_residual() -> None:
    """Coupled film-theory + Darcy flux root solves to < 1e-10 residual with C_w >= C_b."""
    cfg = TFFConfig()
    jv, c_w, pi_w, mu_w, resid = solve_concentration_polarization(85.0, 1.0e11, cfg)
    assert jv > 0.0
    assert c_w >= 85.0
    assert pi_w > 0.0
    assert mu_w > 1.0e-3
    assert resid < 1.0e-10


def test_donnan_equilibrium_electroneutrality_and_cation_exclusion() -> None:
    """Positively charged mAb excludes Na+/His+ (lambda_D < 1) and raises retentate pH."""
    cfg = TFFConfig(mab_net_charge=12.0)
    d_zero = solve_donnan_equilibrium(0.0, 20.0, 25.0, cfg)
    d_high = solve_donnan_equilibrium(120.0, 20.0, 25.0, cfg)

    assert abs(d_zero.donnan_ratio - 1.0) < 1.0e-12
    assert abs(d_zero.ph_shift_units) < 1.0e-12

    assert 0.5 < d_high.donnan_ratio < 1.0
    assert d_high.histidine_ret_mm < 25.0
    assert d_high.cl_ret_mm > 45.0
    assert d_high.ph_shift_units > 0.02
    assert d_high.charge_balance_residual_mm < 1.0e-10


def test_tff_uf1_df_uf2_mass_conservation_and_salt_washout() -> None:
    """Full UF1 -> DF -> UF2 hits target concentration, washes out salt, and conserves mass."""
    cfg = TFFConfig(
        initial_volume_l=8.0,
        initial_mab_g_l=12.0,
        uf1_target_g_l=45.0,
        uf2_target_g_l=115.0,
        diafiltration_volumes=6.0,
        initial_salt_mm=180.0,
        dia_salt_mm=20.0,
    )
    res = simulate_tff_ufdf(cfg)

    assert abs(res.final_mab_g_l - 115.0) < 1.5
    assert res.mass_balance_error_pct < 1.0e-4
    assert res.mab_recovery_pct > 97.0
    assert res.flux_residual_max < 1.0e-9
    assert res.final_salt_mm < 35.0  # Washed down from 180 mM toward 20 mM dia buffer
    assert res.final_histidine_mm > 15.0  # Exchanged into histidine formulation
    assert res.final_ph_shift > 0.02
    assert set(res.stages) >= {"UF1", "DF", "UF2", "COMPLETE"}


def test_tff_severe_fouling_reduces_mean_flux() -> None:
    """Elevated membrane resistance and fouling rate cut mean flux sharply."""
    r_clean = simulate_tff_ufdf(TFFConfig())
    r_foul = simulate_tff_ufdf(
        TFFConfig(membrane_resistance_inv_m=1.6e13, fouling_rate_inv_m_s=1.2e9)
    )
    assert r_foul.mean_flux_lmh < r_clean.mean_flux_lmh * 0.5
    assert r_foul.total_process_time_min > r_clean.total_process_time_min * 1.5
