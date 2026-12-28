"""Unit, conservation-law, and grid-refinement tests for 3-column PCC Chromatography PDEs."""

from __future__ import annotations

import numpy as np

from elutria.chromatography import (
    simulate_pcc_carousel,
    simulate_single_column_breakthrough,
    solve_sma_equilibrium,
)
from elutria.models import ChromatographyConfig


def test_sma_equilibrium_monotonicity_and_salt_desorption() -> None:
    """Competitive SMA equilibrium increases with feed concentration and decreases with salt."""
    cfg = ChromatographyConfig()
    c_low = np.array([[1.0, 4.0], [0.2, 0.2], [0.1, 0.1]], dtype=np.float64)
    mod_load = np.array([0.12, 0.12], dtype=np.float64)
    mod_elute = np.array([0.80, 0.80], dtype=np.float64)

    q_load = solve_sma_equilibrium(c_low, mod_load, cfg.species, cfg.ligand_capacity_g_l)
    q_elute = solve_sma_equilibrium(c_low, mod_elute, cfg.species, cfg.ligand_capacity_g_l)

    assert np.all(q_load >= 0.0)
    assert q_load[0, 1] > q_load[0, 0]  # Higher mAb conc -> higher solid loading
    assert np.all(q_elute[0] < q_load[0] * 0.25)  # High salt triggers clean desorption
    # HMW retains more strongly than mAb at elution salt due to higher Ka
    assert (q_elute[2, 1] / c_low[2, 1]) > (q_elute[0, 1] / c_low[0, 1])


def test_single_column_pde_positivity_and_exact_mass_conservation() -> None:
    """Single-column finite-volume TDM-LDF-SMA PDE preserves strict positivity and mass balance."""
    cfg = ChromatographyConfig(n_cells=20, dt_s=3.0)
    res = simulate_single_column_breakthrough(
        cfg, load_duration_s=450.0, wash_duration_s=90.0, elute_duration_s=320.0
    )
    assert np.all(res.outlet_conc >= 0.0)
    assert res.dbc10_g_l > 5.0
    for sp_name, err_pct in res.mass_balance_error_pct.items():
        assert err_pct < 0.05, f"{sp_name} mass balance error {err_pct:.4f}% exceeded 0.05%"


def test_single_column_spatial_grid_convergence() -> None:
    """Refining axial cells (16 -> 32) yields consistent elution mass recovery and tighter front."""
    cfg_coarse = ChromatographyConfig(n_cells=16, dt_s=3.0)
    cfg_fine = ChromatographyConfig(n_cells=32, dt_s=3.0)
    r_coarse = simulate_single_column_breakthrough(cfg_coarse, 450.0, 90.0, 320.0)
    r_fine = simulate_single_column_breakthrough(cfg_fine, 450.0, 90.0, 320.0)

    rel_diff = abs(r_coarse.total_mass_out_g["mAb"] - r_fine.total_mass_out_g["mAb"]) / max(
        r_fine.total_mass_out_g["mAb"], 1.0e-6
    )
    assert rel_diff < 0.08
    assert r_fine.mass_balance_error_pct["mAb"] < 0.05


def test_pcc_3column_carousel_switching_purity_and_conservation() -> None:
    """3-column PCC switches on breakthrough, clears HCP/HMW, and conserves all 3 species."""
    cfg = ChromatographyConfig(n_cycles=3, n_cells=20, dt_s=2.5)
    res = simulate_pcc_carousel(cfg)

    assert len(res.switch_events) == 3
    assert res.elution_pool_volume_l > 0.5
    assert res.pool_purity_pct > 97.0
    assert res.hcp_lrv > 1.8
    assert res.pool_hmw_pct < 1.5
    assert res.productivity_g_l_h > 5.0
    for sp_name, err in res.mass_balance_error_pct.items():
        assert err < 0.05, f"PCC {sp_name} mass error {err:.4f}% too high"


def test_pcc_resin_fouling_reduces_dbc10_and_triggers_earlier_switch() -> None:
    """Fouled resin (55% capacity) reduces DBC10% and triggers earlier first carousel switch."""
    r_clean = simulate_pcc_carousel(ChromatographyConfig(n_cycles=2, n_cells=18, dt_s=3.0))
    r_foul = simulate_pcc_carousel(
        ChromatographyConfig(n_cycles=2, n_cells=18, dt_s=3.0, fouling_capacity_factor=0.55)
    )
    assert r_foul.dbc10_g_l < r_clean.dbc10_g_l
    assert r_foul.switch_events[0].time_s < r_clean.switch_events[0].time_s
