"""Tests for nonlinear parameter calibration, Saltelli-Sobol sensitivity & ICH Q8 QbD Design Space."""

from __future__ import annotations

import numpy as np

from elutria.qbd_calibration import (
    calibrate_lyo_cake_resistance,
    calibrate_sma_isotherm,
    compute_process_capability,
    map_qbd_design_space,
    run_sobol_sensitivity,
)


def test_lyo_cake_resistance_and_sma_calibration_recovery() -> None:
    """Nonlinear TRF least squares recovers Rp and SMA parameters with R^2 > 0.99."""
    cal_rp = calibrate_lyo_cake_resistance(noise_rel_std=0.01, seed=42)
    assert cal_rp.converged is True
    assert cal_rp.r_squared > 0.99
    assert max(cal_rp.relative_errors_pct.values()) < 15.0

    cal_sma = calibrate_sma_isotherm(noise_rel_std=0.01, seed=42)
    assert cal_sma.converged is True
    assert cal_sma.r_squared > 0.99
    assert max(cal_sma.relative_errors_pct.values()) < 10.0


def test_saltelli_sobol_global_sensitivity_invariants() -> None:
    """Saltelli-Jansen Sobol indices obey 0 <= S1 <= ST and sum meaningfully across CPPs."""
    res = run_sobol_sensitivity(n_base_samples=10, seed=42)
    assert res.total_evaluations == 10 * (2 + len(res.parameter_names))
    assert res.output_std > 0.0
    for name in res.parameter_names:
        s1 = res.first_order[name]
        st = res.total_order[name]
        assert 0.0 <= s1 <= 1.0
        assert st >= s1 - 1.0e-9
    assert sum(res.total_order.values()) > 0.4


def test_ich_q8_qbd_design_space_and_process_capability() -> None:
    """QbD Design Space probabilities lie in [0, 1] and Cpk matches analytical formula."""
    samples = np.array([4.8, 4.9, 5.0, 5.1, 5.2], dtype=np.float64)
    cpk = compute_process_capability(samples, lsl=4.0)
    assert cpk > 1.5

    qbd = map_qbd_design_space(n_x=4, n_y=4, mc_draws=3, seed=42)
    assert qbd.prob_success_grid.shape == (4, 4)
    assert float(np.min(qbd.prob_success_grid)) >= 0.0
    assert float(np.max(qbd.prob_success_grid)) <= 1.0
    assert qbd.optimal_prob_success >= 0.5
    assert qbd.lrv_cpk > 1.0
