"""Tests for Stefan moving-boundary lyophilization PDE, Gordon-Taylor Tg, and shelf MPC."""

from __future__ import annotations

from elutria.lyophilization import (
    cake_vapor_resistance_rp,
    gordon_taylor_tg_c,
    ice_vapor_pressure_pa,
    simulate_lyophilization,
    solve_stefan_thermal_balance,
    vial_heat_transfer_kv,
)
from elutria.models import LyophilizationConfig


def test_clausius_clapeyron_and_gordon_taylor_physics() -> None:
    """Ice vapor pressure rises sharply with T and Gordon-Taylor Tg falls with moisture."""
    p_m40 = ice_vapor_pressure_pa(-40.0)
    p_m20 = ice_vapor_pressure_pa(-20.0)
    p_0 = ice_vapor_pressure_pa(0.0)
    assert 10.0 < p_m40 < 20.0
    assert 95.0 < p_m20 < 115.0
    assert abs(p_0 - 611.657) < 2.0

    tg_dry = gordon_taylor_tg_c(0.005)
    tg_wet = gordon_taylor_tg_c(0.080)
    assert tg_dry > tg_wet
    assert tg_dry > 65.0


def test_kv_and_rp_monotonic_laws() -> None:
    """Vial heat transfer Kv rises with pressure and Knudsen Rp rises with dried cake depth."""
    cfg = LyophilizationConfig()
    assert vial_heat_transfer_kv(25.0, cfg) > vial_heat_transfer_kv(8.0, cfg)
    assert cake_vapor_resistance_rp(0.008, cfg) > cake_vapor_resistance_rp(0.001, cfg)


def test_stefan_thermal_balance_exact_energy_identity() -> None:
    """Coupled conductive-sublimation solver satisfies Q_dot == DeltaH_sub * m_dot."""
    cfg = LyophilizationConfig()
    l0 = cfg.cake_height_m()
    ti, tb, mdot, qdot = solve_stefan_thermal_balance(-15.0, 11.5, 0.003, l0, cfg)
    assert tb >= ti
    assert mdot > 0.0
    assert abs(qdot - 2.838e6 * mdot) / max(qdot, 1.0e-9) < 1.0e-6


def test_lyophilization_mpc_enforces_collapse_safety_and_conserves_ice() -> None:
    """Shelf-MPC dries batch below 0.8% moisture while maintaining >= 1.9 C collapse margin."""
    cfg = LyophilizationConfig(use_mpc=True, safety_margin_c=2.0)
    res = simulate_lyophilization(cfg)

    assert res.cake_collapse_occurred is False
    assert res.min_collapse_margin_c >= 1.90
    assert res.moisture_spec_passed is True
    assert res.final_moisture_pct <= 0.85
    assert res.ice_mass_balance_error_pct < 0.05
    assert res.energy_balance_error_pct < 0.05
    assert res.primary_drying_h > 5.0
    assert res.secondary_drying_h >= 1.0
    # Secondary drying moisture must monotonically decline
    sec_moist = [
        m for m, ph in zip(res.residual_moisture_pct, res.phases) if ph == "SECONDARY"
    ]
    assert len(sec_moist) >= 3
    assert all(sec_moist[i] >= sec_moist[i + 1] - 1.0e-9 for i in range(len(sec_moist) - 1))


def test_lyophilization_pressure_excursion_triggers_collapse_in_open_loop() -> None:
    """Open-loop drying collapses during a +32 Pa vacuum leak whereas MPC mitigates collapse."""
    r_open_leak = simulate_lyophilization(
        LyophilizationConfig(use_mpc=False, pressure_excursion_pa=32.0)
    )
    r_mpc_leak = simulate_lyophilization(
        LyophilizationConfig(use_mpc=True, pressure_excursion_pa=32.0)
    )
    assert r_open_leak.cake_collapse_occurred is True
    assert r_open_leak.min_collapse_margin_c < 0.0
    assert r_mpc_leak.min_collapse_margin_c > r_open_leak.min_collapse_margin_c
