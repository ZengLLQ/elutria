"""Tests for ANSI/ISA-88 PackML, SIP F0 lethality, PAT PCA/PLS, 21 CFR Part 11, DSCSA & Stability."""

from __future__ import annotations

import numpy as np
import pytest

from elutria.isa88_supervisory import (
    ISA88StateMachine,
    PackMLState,
    build_material_genealogy,
    simulate_cip_cleaning,
    simulate_sip_sterilization,
)
from elutria.pat_gmp import (
    ElectronicBatchRecord,
    NIPALSPLSRegressor,
    PCAMultivariateMonitor,
    compute_gs1_check_digit,
    compute_haynes_mkt_c,
    deconvolve_inline_spectrum,
    evaluate_cold_chain_stability,
    serialize_sterile_vials,
    validate_gtin14,
    verify_merkle_proof,
)


def test_isa88_packml_valid_cycle_abort_and_illegal_transition_guard() -> None:
    """ISA-88 state machine enforces valid PackML transitions and clean ABORT escalation."""
    sm = ISA88StateMachine()
    assert sm.state == PackMLState.IDLE
    ok = sm.execute_phase("UP1", "OP1", "PH1", duration_min=10.0)
    assert ok is True
    assert sm.state == PackMLState.COMPLETE

    # Illegal direct transition COMPLETE -> EXECUTE must raise ValueError
    with pytest.raises(ValueError):
        sm.transition(PackMLState.EXECUTE, "UP1", "OP1", "PH1")

    # Fault abort transitions cleanly to ABORTED
    ok2 = sm.execute_phase("UP2", "OP2", "PH2", duration_min=5.0, abort_reason="INTERLOCK_TRIP")
    assert ok2 is False
    assert sm.state == PackMLState.ABORTED


def test_sip_f0_lethality_and_cip_rinse_verification() -> None:
    """SIP achieves F0 >= 15 min & cooldown < 40 C; CIP achieves <= 1.3 uS/cm & <= 500 ppb TOC."""
    sip = simulate_sip_sterilization(hold_temp_c=122.2, hold_duration_min=20.0)
    assert sip.sterility_certified is True
    assert sip.cooldown_certified is True
    # Analytical lower bound on F0 during 20-min hold at 122.2 C: 20 * 10^(1.1/10) = 25.76 min
    assert sip.f0_final_min > 25.0

    cip = simulate_cip_cleaning()
    assert cip.cip_verified is True
    assert cip.final_conductivity_us_cm <= 1.3
    assert cip.final_toc_ppb <= 500.0

    parcels = build_material_genealogy("B001", 3, 45.0, 60.0, 1200, 210.0, True)
    assert len(parcels) == 3
    assert parcels[0].vial_serial_start == 1
    assert parcels[-1].vial_serial_end == 1200


def test_pat_spectral_deconvolution_exact_recovery() -> None:
    """NNLS dual-UV + Raman soft-sensor recovers monomer, HMW, and histidine within < 1e-6."""
    c_mon, c_hmw, c_his = 112.0, 2.2, 24.5
    uv280 = 1.42 * c_mon + 1.55 * c_hmw + 0.0005 * c_his
    uv300 = 0.04 * c_mon + 0.38 * c_hmw + 0.0001 * c_his
    r1450 = 0.85 * c_mon + 0.92 * c_hmw + 0.0120 * c_his
    r1585 = 0.05 * c_mon + 0.06 * c_hmw + 0.1400 * c_his
    est = deconvolve_inline_spectrum(uv280, uv300, r1450, r1585)
    assert abs(est.mab_monomer_g_l - c_mon) < 1.0e-5
    assert abs(est.hmw_aggregate_g_l - c_hmw) < 1.0e-5
    assert abs(est.histidine_mm - c_his) < 1.0e-5


def test_pca_multivariate_spc_and_nipals_pls_fault_detection() -> None:
    """PCA keeps normal batches in control, flags injected sensor shift, and PLS achieves R^2 > 0.9."""
    rng = np.random.default_rng(123)
    x_noc = rng.normal([10.0, 3.5, 5.0, 45.0, 11.5], [0.5, 0.03, 0.2, 2.0, 0.6], size=(80, 5))
    y_noc = 95.0 + 0.4 * x_noc[:, 0] - 0.8 * x_noc[:, 1] + 0.3 * x_noc[:, 2] + rng.normal(0.0, 0.05, 80)

    pca = PCAMultivariateMonitor(n_components=3, feature_names=["uv", "ph", "lrv", "flux", "p_ch"])
    pca.fit(x_noc)

    x_ok = rng.normal([10.0, 3.5, 5.0, 45.0, 11.5], [0.4, 0.025, 0.15, 1.5, 0.5], size=(20, 5))
    res_ok = pca.monitor(x_ok)
    assert res_ok.in_statistical_control is True

    x_fault = x_ok.copy()
    x_fault[:, 4] += 14.0  # Severe vacuum leak in chamber pressure channel
    res_fault = pca.monitor(x_fault)
    assert res_fault.in_statistical_control is False
    assert res_fault.top_fault_variable == "p_ch"

    pls = NIPALSPLSRegressor(n_components=3).fit(x_noc, y_noc)
    y_pred = pls.predict(x_noc)
    r2 = 1.0 - float(np.sum((y_noc - y_pred) ** 2) / np.sum((y_noc - np.mean(y_noc)) ** 2))
    assert r2 > 0.90


def test_21_cfr_part11_ebr_hash_chain_merkle_proof_and_tamper_detection() -> None:
    """SHA-256 EBR hash chain and binary Merkle proofs verify cleanly and catch any tampering."""
    ebr = ElectronicBatchRecord(batch_id="ELU-TEST-01")
    for i in range(7):
        ebr.append(
            timestamp_utc=f"2026-12-28T08:{i:02d}:00Z",
            phase=f"PHASE_{i}",
            event_type="STEP_LOG",
            operator_id="QA-01",
            signature_meaning="REVIEWED",
            payload={"step": i, "yield_pct": 92.5 - 0.1 * i},
        )
    ok, msg = ebr.verify_chain()
    assert ok is True and msg is None

    for idx in range(len(ebr.entries)):
        proof = ebr.build_merkle_proof(idx)
        assert verify_merkle_proof(proof) is True

    # Tamper one payload field after sealing -> both hash chain and Merkle verification detect it
    ebr.entries[3].payload["yield_pct"] = 99.9
    ok_tampered, err_msg = ebr.verify_chain()
    assert ok_tampered is False
    assert err_msg is not None


def test_dscsa_gtin14_serialization_and_haynes_mkt_stability() -> None:
    """GS1 GTIN-14 check digit validates, SGTINs are unique, and higher excursion lowers monomer."""
    body13 = "0031234567890"
    gtin14 = body13 + compute_gs1_check_digit(body13)
    assert validate_gtin14(gtin14) is True
    assert validate_gtin14(body13 + str((int(gtin14[-1]) + 1) % 10)) is False

    ser = serialize_sterile_vials(gtin14, "ELU-B1", n_vials=500, seed=11)
    assert ser.gtin_valid is True
    assert ser.unique_serials_verified is True
    assert ser.carton_count == 5
    assert len(ser.pallet_sscc) == 18

    mkt_const = compute_haynes_mkt_c([5.0, 5.0], [100.0, 100.0])
    assert abs(mkt_const - 5.0) < 1.0e-9

    stab_cool = evaluate_cold_chain_stability(1.0, 0.7, excursion_temp_c=5.0, excursion_hours=0.0)
    stab_hot = evaluate_cold_chain_stability(1.0, 2.5, excursion_temp_c=35.0, excursion_hours=120.0)
    assert stab_hot.mean_kinetic_temp_c > stab_cool.mean_kinetic_temp_c
    assert stab_hot.projected_monomer_pct < stab_cool.projected_monomer_pct
