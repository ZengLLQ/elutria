"""End-to-End Integrated Biologics Downstream Plant Digital Twin Orchestrator.

Couples every physical, control, analytical, and regulatory subsystem in sequence:
  1. Formal PLC Sanitary Mixproof Valve-Matrix Safety-Interlock Proof (512 Boolean states).
  2. ANSI/ISA-88 PackML Supervisory Orchestration & SIP Thermal Sterilization (:math:`F_0 \\ge 15`).
  3. Three-Column Periodic Counter-Current (PCC) Chromatography TDM-SMA PDE Capture.
  4. Continuous Helical-Coil Low-pH Viral Inactivation (Titration + Crank-Nicolson RTD/LRV).
  5. Tangential Flow Filtration (UF1 -> DF -> UF2) Polarization & Donnan Equilibrium Shift.
  6. Sterile Vial Lyophilization Moving-Boundary Stefan PDE & Shelf-Temperature MPC.
  7. Inline PAT Optical Soft-Sensor, PCA Multivariate SPC (:math:`T^2 / Q`), and NIPALS PLS RTRT.
  8. CIP Rinse Verification, Continuous Material Parcel Genealogy, and Mass Reconciliation.
  9. FDA 21 CFR Part 11 Cryptographic EBR (SHA-256 Chain + Binary Merkle Proof), DSCSA
     SGTIN-96 Vial Serialization, and ICH Q1A Haynes MKT / Arrhenius Cold-Chain Stability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import List

import numpy as np

from elutria.chromatography import PCCResult, simulate_pcc_carousel
from elutria.isa88_supervisory import (
    CIPResult,
    ISA88StateMachine,
    MaterialParcel,
    PackMLState,
    SIPResult,
    build_material_genealogy,
    simulate_cip_cleaning,
    simulate_sip_sterilization,
)
from elutria.lyophilization import LyophilizationResult, simulate_lyophilization
from elutria.models import FaultScenario, PlantConfig, TFFConfig
from elutria.pat_gmp import (
    DSCSABatchSerialization,
    ElectronicBatchRecord,
    MerkleProof,
    NIPALSPLSRegressor,
    PCAMonitorResult,
    PCAMultivariateMonitor,
    SpectralEstimate,
    StabilityForecast,
    deconvolve_inline_spectrum,
    evaluate_cold_chain_stability,
    serialize_sterile_vials,
    verify_merkle_proof,
)
from elutria.plc_interlocks import (
    FAULTY_CIP_CONFLICT_PROGRAM,
    SAFE_DSP_PLC_PROGRAM,
    InterlockVerificationReport,
    verify_plc_safety_interlocks,
)
from elutria.tff_membrane import TFFResult, simulate_tff_ufdf
from elutria.viral_inactivation import ViralInactivationResult, simulate_viral_inactivation


@dataclass
class PlantMassBalance:
    """Plant-wide monoclonal antibody mass reconciliation across all downstream skids."""

    pcc_feed_mab_g: float
    pcc_pool_mab_g: float
    vi_outlet_mab_g: float
    tff_formulated_mab_g: float
    lyo_vial_filled_mab_g: float
    overall_dsp_yield_pct: float
    reconciliation_closure_pct: float


@dataclass
class PlantDigitalTwinReport:
    """Complete end-to-end downstream biomanufacturing batch telemetry & GMP release dossier."""

    batch_id: str
    fault_scenario: str
    plc_report: InterlockVerificationReport
    sip_result: SIPResult
    pcc_result: PCCResult
    viral_result: ViralInactivationResult
    tff_result: TFFResult
    lyo_result: LyophilizationResult
    cip_result: CIPResult
    spectral_estimate: SpectralEstimate
    pat_pca: PCAMonitorResult
    pls_predicted_purity_pct: float
    isa88_final_state: str
    isa88_transition_count: int
    parcels: List[MaterialParcel]
    mass_balance: PlantMassBalance
    ebr_entry_count: int
    ebr_chain_valid: bool
    ebr_merkle_root: str
    ebr_sample_proof: MerkleProof
    ebr_proof_valid: bool
    dscsa: DSCSABatchSerialization
    stability: StabilityForecast
    batch_release_decision: str
    deviation_reasons: List[str] = field(default_factory=list)


def _utc_stamp(base: datetime, offset_min: float) -> str:
    return (base + timedelta(minutes=offset_min)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_pat_multivariate_rtrt(
    pcc_res: PCCResult,
    vi_res: ViralInactivationResult,
    tff_res: TFFResult,
    lyo_res: LyophilizationResult,
    seed: int,
) -> tuple[SpectralEstimate, PCAMonitorResult, float]:
    """Train NOC PCA & NIPALS PLS on synthetic historical golden batches and monitor current run."""
    rng = np.random.default_rng(seed)
    n_hist = 60
    feature_names = [
        "pcc_uv280_au",
        "vi_ph",
        "vi_lrv",
        "tff_flux_lmh",
        "tff_donnan_ph_shift",
        "lyo_pressure_pa",
        "lyo_collapse_margin_c",
    ]

    # Historical golden-batch normal operating distribution anchored to calibrated NOC
    noc_means = np.array([27.0, 3.50, 4.95, 43.8, 0.044, 11.5, 2.00], dtype=np.float64)
    noc_stds = np.array([2.2, 0.035, 0.35, 4.2, 0.012, 0.9, 0.35], dtype=np.float64)
    x_noc = rng.normal(noc_means, noc_stds, size=(n_hist, len(feature_names)))
    # Synthetic historical offline purity (%) correlated with UV280, pH, LRV, and collapse margin
    y_purity = (
        98.9
        - 0.35 * np.abs(x_noc[:, 1] - 3.50) * 10.0
        + 0.12 * (x_noc[:, 2] - 4.95)
        + 0.05 * (x_noc[:, 6] - 2.00)
        + rng.normal(0.0, 0.08, size=n_hist)
    )

    pca = PCAMultivariateMonitor(n_components=3, alpha=0.01, feature_names=feature_names)
    pca.fit(x_noc)
    pls = NIPALSPLSRegressor(n_components=3)
    pls.fit(x_noc, y_purity)

    # Sample 24 aligned time slices across the live batch run (using steady primary drying margin)
    n_obs = 24
    peak_uv = float(np.max(pcc_res.uv280_elute_au)) if len(pcc_res.uv280_elute_au) else 15.0
    prim_indices = [i for i, ph in enumerate(lyo_res.phases) if ph == "PRIMARY"]
    # Focus monitoring window after initial freeze-shelf ramp onto steady primary sublimation
    steady_prim = prim_indices[max(0, len(prim_indices) // 6) :] if prim_indices else [0]
    x_batch = np.zeros((n_obs, len(feature_names)), dtype=np.float64)
    for idx in range(n_obs):
        lyo_idx = steady_prim[min(len(steady_prim) - 1, int(idx * len(steady_prim) / n_obs))]
        p_inst = float(lyo_res.chamber_pressure_pa[lyo_idx])
        m_inst = float(lyo_res.collapse_limit_c[lyo_idx] - lyo_res.product_bottom_temp_c[lyo_idx])
        x_batch[idx] = np.array(
            [
                peak_uv + rng.normal(0.0, 0.35),
                vi_res.titration.inactivation_ph + rng.normal(0.0, 0.012),
                vi_res.lrv_conservative_tmin + rng.normal(0.0, 0.08),
                tff_res.mean_flux_lmh + rng.normal(0.0, 1.1),
                tff_res.final_ph_shift + rng.normal(0.0, 0.003),
                p_inst,
                m_inst + rng.normal(0.0, 0.08),
            ],
            dtype=np.float64,
        )

    pca_res = pca.monitor(x_batch)
    pls_pred = float(np.mean(pls.predict(x_batch)))

    # Synthesize inline optical spectrum of the formulated TFF drug substance for soft-sensor check
    hmw_frac = min(0.25, (vi_res.outlet_hmw_pct + tff_res.shear_hmw_gain_pct) / 100.0)
    c_mon = tff_res.final_mab_g_l * (1.0 - hmw_frac)
    c_hmw = tff_res.final_mab_g_l * hmw_frac
    c_his = tff_res.final_histidine_mm
    uv280 = 1.42 * c_mon + 1.55 * c_hmw + 0.0005 * c_his
    uv300 = 0.04 * c_mon + 0.38 * c_hmw + 0.0001 * c_his
    ram1450 = 0.85 * c_mon + 0.92 * c_hmw + 0.0120 * c_his
    ram1585 = 0.05 * c_mon + 0.06 * c_hmw + 0.1400 * c_his
    spec_est = deconvolve_inline_spectrum(uv280, uv300, ram1450, ram1585)
    return spec_est, pca_res, pls_pred


def run_downstream_plant(cfg: PlantConfig) -> PlantDigitalTwinReport:
    """Execute the complete integrated continuous downstream biologics plant digital twin."""
    cfg.validate()
    base_time = datetime(2026, 12, 28, 8, 0, 0, tzinfo=timezone.utc)
    ebr = ElectronicBatchRecord(batch_id=cfg.batch_id)
    isa88 = ISA88StateMachine(procedure_name="ELUTRIA_MAB_DSP_LYO")
    deviations: List[str] = []

    # 1. Formal PLC Sanitary Mixproof Valve-Matrix Safety-Interlock Verification
    plc_src = (
        FAULTY_CIP_CONFLICT_PROGRAM
        if cfg.fault == FaultScenario.PLC_CIP_VALVE_CONFLICT
        else SAFE_DSP_PLC_PROGRAM
    )
    plc_report = verify_plc_safety_interlocks(plc_src)
    ebr.append(
        timestamp_utc=_utc_stamp(base_time, 0.0),
        phase="PLC_PREFLIGHT",
        event_type="FORMAL_INTERLOCK_CHECK",
        operator_id=cfg.operator_id,
        signature_meaning="PLC_SAFETY_CERTIFICATION",
        payload={
            "program_name": plc_report.program_name,
            "states_checked": plc_report.states_checked,
            "all_passed": plc_report.all_passed,
            "violation_count": len(plc_report.violations),
        },
    )
    if not plc_report.all_passed:
        deviations.append(
            f"PLC_SAFETY_INTERLOCK_VIOLATION: {plc_report.violations[0].invariant_name}"
        )

    # 2. SIP Sterilization (F0 >= 15 min & Cooldown < 40 degC)
    sip_res = simulate_sip_sterilization()
    isa88.execute_phase(
        "UP_STERILIZATION",
        "OP_CLEAN_STEAM_SIP",
        "PH_F0_HOLD",
        duration_min=float(sip_res.times_min[-1]),
        abort_reason="" if plc_report.all_passed else "PLC_INTERLOCK_ABORT",
    )
    ebr.append(
        timestamp_utc=_utc_stamp(base_time, 52.0),
        phase="SIP_STERILIZATION",
        event_type="THERMAL_LETHALITY_RECORD",
        operator_id=cfg.operator_id,
        signature_meaning="SIP_STERILITY_VERIFIED",
        payload={
            "f0_final_min": round(sip_res.f0_final_min, 3),
            "peak_temp_c": round(sip_res.peak_temp_c, 2),
            "sterility_certified": sip_res.sterility_certified,
            "cooldown_certified": sip_res.cooldown_certified,
        },
    )

    # 3. 3-Column PCC Chromatography Capture PDE
    pcc_res = simulate_pcc_carousel(cfg.chromatography)
    if isa88.state != PackMLState.ABORTED:
        isa88.execute_phase(
            "UP_CAPTURE",
            "OP_PCC_CHROMATOGRAPHY",
            "PH_3COL_CAROUSEL",
            duration_min=float(pcc_res.times_s[-1] / 60.0),
        )
    ebr.append(
        timestamp_utc=_utc_stamp(base_time, 110.0),
        phase="PCC_CAPTURE",
        event_type="CHROMATOGRAPHY_POOL_SUMMARY",
        operator_id=cfg.operator_id,
        signature_meaning="CAPTURE_POOL_APPROVED",
        payload={
            "pool_mab_g": round(pcc_res.elution_pool_mass_g.get("mAb", 0.0), 3),
            "pool_purity_pct": round(pcc_res.pool_purity_pct, 3),
            "pool_hmw_pct": round(pcc_res.pool_hmw_pct, 3),
            "hcp_lrv": round(pcc_res.hcp_lrv, 3),
            "mass_balance_err_pct": round(pcc_res.mass_balance_error_pct.get("mAb", 0.0), 5),
        },
    )
    if pcc_res.mab_yield_pct < 65.0 or pcc_res.pool_purity_pct < 92.0:
        deviations.append(
            f"PCC_CAPTURE_OOS: yield={pcc_res.mab_yield_pct:.1f}%, purity={pcc_res.pool_purity_pct:.1f}%"
        )

    # 4. Continuous Helical-Coil Low-pH Viral Inactivation
    viral_res = simulate_viral_inactivation(
        cfg.viral,
        inlet_mab_conc_g_l=max(pcc_res.pool_mab_conc_g_l, 5.0),
        inlet_hmw_pct=pcc_res.pool_hmw_pct,
    )
    if isa88.state != PackMLState.ABORTED:
        isa88.execute_phase(
            "UP_VIRAL_CLEARANCE",
            "OP_LOW_PH_HOLD",
            "PH_HELICAL_RTD",
            duration_min=viral_res.mean_residence_time_min,
        )
    ebr.append(
        timestamp_utc=_utc_stamp(base_time, 175.0),
        phase="VIRAL_INACTIVATION",
        event_type="LRV_RTD_CERTIFICATION",
        operator_id=cfg.operator_id,
        signature_meaning="VIRAL_CLEARANCE_REVIEWED",
        payload={
            "inactivation_ph": round(viral_res.titration.inactivation_ph, 3),
            "neutralized_ph": round(viral_res.titration.neutralized_ph, 3),
            "lrv_segregated": round(viral_res.lrv_segregated, 3),
            "lrv_conservative_tmin": round(viral_res.lrv_conservative_tmin, 3),
            "lrv_compliant": viral_res.lrv_compliant,
        },
    )
    if not viral_res.lrv_compliant:
        deviations.append(
            f"VIRAL_LRV_NONCOMPLIANT: LRV_tmin={viral_res.lrv_conservative_tmin:.2f} < {cfg.viral.required_lrv:.1f}"
        )

    # 5. Tangential Flow Filtration (UF1 -> DF -> UF2) fed from viral inactivation outlet
    tff_in_conc = max(min(viral_res.outlet_mab_conc_g_l, cfg.tff.uf1_target_g_l * 0.65), 4.0)
    tff_cfg_coupled = TFFConfig(
        membrane_area_m2=cfg.tff.membrane_area_m2,
        channel_height_m=cfg.tff.channel_height_m,
        channel_length_m=cfg.tff.channel_length_m,
        initial_volume_l=cfg.tff.initial_volume_l,
        initial_mab_g_l=tff_in_conc,
        uf1_target_g_l=cfg.tff.uf1_target_g_l,
        uf2_target_g_l=cfg.tff.uf2_target_g_l,
        diafiltration_volumes=cfg.tff.diafiltration_volumes,
        tmp_bar=cfg.tff.tmp_bar,
        crossflow_l_min_m2=cfg.tff.crossflow_l_min_m2,
        membrane_resistance_inv_m=cfg.tff.membrane_resistance_inv_m,
        fouling_rate_inv_m_s=cfg.tff.fouling_rate_inv_m_s,
        temperature_c=cfg.tff.temperature_c,
        mab_mw_da=cfg.tff.mab_mw_da,
        mab_net_charge=cfg.tff.mab_net_charge,
        virial_b2_m3_kg2=cfg.tff.virial_b2_m3_kg2,
        virial_b3_m6_kg3=cfg.tff.virial_b3_m6_kg3,
        intrinsic_viscosity_l_g=cfg.tff.intrinsic_viscosity_l_g,
        initial_salt_mm=cfg.tff.initial_salt_mm,
        dia_salt_mm=cfg.tff.dia_salt_mm,
        dia_histidine_mm=cfg.tff.dia_histidine_mm,
        reflection_coeff=cfg.tff.reflection_coeff,
    )
    tff_res = simulate_tff_ufdf(tff_cfg_coupled)
    if isa88.state != PackMLState.ABORTED:
        isa88.execute_phase(
            "UP_FORMULATION",
            "OP_TFF_UFDF",
            "PH_UF1_DF_UF2",
            duration_min=tff_res.total_process_time_min,
        )
    ebr.append(
        timestamp_utc=_utc_stamp(base_time, 290.0),
        phase="TFF_UFDF",
        event_type="UFDF_DONNAN_SUMMARY",
        operator_id=cfg.operator_id,
        signature_meaning="FORMULATION_POOL_VERIFIED",
        payload={
            "final_mab_g_l": round(tff_res.final_mab_g_l, 2),
            "final_histidine_mm": round(tff_res.final_histidine_mm, 2),
            "donnan_ph_shift": round(tff_res.final_ph_shift, 4),
            "mean_flux_lmh": round(tff_res.mean_flux_lmh, 2),
            "mab_recovery_pct": round(tff_res.mab_recovery_pct, 3),
        },
    )
    if tff_res.mean_flux_lmh < 18.0:
        deviations.append(f"TFF_SEVERE_FOULING: mean_flux={tff_res.mean_flux_lmh:.1f} LMH < 18.0")

    # 6. Sterile Vial Lyophilization (Moving-Boundary Stefan PDE + Shelf-MPC)
    lyo_res = simulate_lyophilization(cfg.lyo)
    if isa88.state != PackMLState.ABORTED:
        isa88.execute_phase(
            "UP_LYOPHILIZATION",
            "OP_FREEZE_DRYING",
            "PH_STEFAN_PRIMARY_SECONDARY",
            duration_min=lyo_res.total_cycle_h * 60.0,
        )
    ebr.append(
        timestamp_utc=_utc_stamp(base_time, 290.0 + lyo_res.total_cycle_h * 60.0),
        phase="LYOPHILIZATION",
        event_type="FREEZE_DRYING_BATCH_RECORD",
        operator_id=cfg.operator_id,
        signature_meaning="CAKE_INTEGRITY_VERIFIED",
        payload={
            "total_cycle_h": round(lyo_res.total_cycle_h, 2),
            "min_collapse_margin_c": round(lyo_res.min_collapse_margin_c, 3),
            "cake_collapse_occurred": lyo_res.cake_collapse_occurred,
            "final_moisture_pct": round(lyo_res.final_moisture_pct, 4),
            "moisture_spec_passed": lyo_res.moisture_spec_passed,
        },
    )
    if lyo_res.cake_collapse_occurred:
        deviations.append(
            f"LYO_CAKE_COLLAPSE: min_margin={lyo_res.min_collapse_margin_c:.2f} degC < 0"
        )
    if not lyo_res.moisture_spec_passed:
        deviations.append(
            f"LYO_MOISTURE_OOS: final_moisture={lyo_res.final_moisture_pct:.2f}% > spec"
        )

    # 7. Online PAT Spectral Soft-Sensor & PCA/PLS Real-Time Release Testing
    spec_est, pat_pca, pls_purity = _run_pat_multivariate_rtrt(
        pcc_res, viral_res, tff_res, lyo_res, cfg.seed
    )
    if not pat_pca.in_statistical_control:
        deviations.append(
            f"PAT_MSPC_OUT_OF_CONTROL: top_fault_var={pat_pca.top_fault_variable} "
            f"(T2_exc={pat_pca.t2_exceedance_count}, Q_exc={pat_pca.q_exceedance_count})"
        )

    # 8. CIP Cleaning Verification & Continuous-Batch Material Genealogy
    cip_res = simulate_cip_cleaning()
    if isa88.state != PackMLState.ABORTED:
        isa88.execute_phase(
            "UP_CLEANING",
            "OP_NAOH_WFI_CIP",
            "PH_RINSE_VERIFY",
            duration_min=float(cip_res.times_min[-1]),
        )
    ebr.append(
        timestamp_utc=_utc_stamp(base_time, 340.0 + lyo_res.total_cycle_h * 60.0),
        phase="CIP_CLEANING",
        event_type="CLEANING_VERIFICATION",
        operator_id=cfg.operator_id,
        signature_meaning="CIP_RINSE_RELEASED",
        payload={
            "final_conductivity_us_cm": round(cip_res.final_conductivity_us_cm, 3),
            "final_toc_ppb": round(cip_res.final_toc_ppb, 1),
            "cip_verified": cip_res.cip_verified,
        },
    )

    # 9. Mass Balance Reconciliation, DSCSA Serialization, Cold-Chain Stability & EBR Sealing
    pcc_feed_g = pcc_res.feed_mass_g.get("mAb", 0.0)
    pcc_pool_g = pcc_res.elution_pool_mass_g.get("mAb", 0.0)
    vi_out_g = pcc_pool_g * 0.992  # minor hold-up / inline filter loss
    tff_out_g = vi_out_g * (tff_res.mab_recovery_pct / 100.0)
    lyo_filled_g = tff_out_g * 0.985  # aseptic fill-line overfill/priming allowance
    pcc_proc_g = max(pcc_feed_g - pcc_res.retained_mass_g.get("mAb", 0.0), 1.0e-9)
    overall_yield = min(100.0, (lyo_filled_g / pcc_proc_g) * 100.0)
    closure = 100.0 - max(
        pcc_res.mass_balance_error_pct.get("mAb", 0.0),
        tff_res.mass_balance_error_pct,
        lyo_res.ice_mass_balance_error_pct,
    )
    mass_bal = PlantMassBalance(
        pcc_feed_mab_g=pcc_feed_g,
        pcc_pool_mab_g=pcc_pool_g,
        vi_outlet_mab_g=vi_out_g,
        tff_formulated_mab_g=tff_out_g,
        lyo_vial_filled_mab_g=lyo_filled_g,
        overall_dsp_yield_pct=overall_yield,
        reconciliation_closure_pct=closure,
    )

    dscsa = serialize_sterile_vials(
        gtin14=cfg.gtin14,
        batch_id=cfg.batch_id,
        n_vials=cfg.lyo.n_vials,
        seed=cfg.seed,
    )
    final_hmw_est = viral_res.outlet_hmw_pct + tff_res.shear_hmw_gain_pct
    stability = evaluate_cold_chain_stability(
        initial_hmw_pct=final_hmw_est,
        residual_moisture_pct=lyo_res.final_moisture_pct,
        storage_months=24.0,
        nominal_temp_c=5.0,
        excursion_temp_c=25.0,
        excursion_hours=24.0,
    )
    if not stability.stability_compliant:
        deviations.append(
            f"STABILITY_OOS: 24m_monomer={stability.projected_monomer_pct:.2f}% < 95.0%"
        )

    release_ok = len(deviations) == 0
    decision = "APPROVED_RTRT" if release_ok else "QUARANTINED_DEVIATION"
    parcels = build_material_genealogy(
        batch_id=cfg.batch_id,
        n_pcc_cycles=max(1, len(pcc_res.switch_events)),
        pcc_duration_min=float(pcc_res.times_s[-1] / 60.0),
        vi_tau_min=viral_res.mean_residence_time_min,
        total_vials=cfg.lyo.n_vials,
        total_mab_g=lyo_filled_g,
        quality_ok=release_ok,
    )

    ebr.append(
        timestamp_utc=_utc_stamp(base_time, 400.0 + lyo_res.total_cycle_h * 60.0),
        phase="BATCH_RELEASE",
        event_type="QP_DISPOSITION_DECISION",
        operator_id=cfg.operator_id,
        signature_meaning="QUALIFIED_PERSON_DISPOSITION",
        payload={
            "decision": decision,
            "deviation_count": len(deviations),
            "overall_dsp_yield_pct": round(overall_yield, 2),
            "pallet_sscc": dscsa.pallet_sscc,
            "projected_24m_monomer_pct": round(stability.projected_monomer_pct, 2),
        },
    )

    chain_ok, _ = ebr.verify_chain()
    merkle_root = ebr.merkle_root()
    proof = ebr.build_merkle_proof(len(ebr.entries) - 1)
    proof_ok = verify_merkle_proof(proof)

    return PlantDigitalTwinReport(
        batch_id=cfg.batch_id,
        fault_scenario=cfg.fault.value,
        plc_report=plc_report,
        sip_result=sip_res,
        pcc_result=pcc_res,
        viral_result=viral_res,
        tff_result=tff_res,
        lyo_result=lyo_res,
        cip_result=cip_res,
        spectral_estimate=spec_est,
        pat_pca=pat_pca,
        pls_predicted_purity_pct=pls_purity,
        isa88_final_state=isa88.state.value,
        isa88_transition_count=len(isa88.history),
        parcels=parcels,
        mass_balance=mass_bal,
        ebr_entry_count=len(ebr.entries),
        ebr_chain_valid=chain_ok,
        ebr_merkle_root=merkle_root,
        ebr_sample_proof=proof,
        ebr_proof_valid=proof_ok,
        dscsa=dscsa,
        stability=stability,
        batch_release_decision=decision,
        deviation_reasons=deviations,
    )
