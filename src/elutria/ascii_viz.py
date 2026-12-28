"""Pure 7-Bit ASCII Terminal Visualization Suite for Elutria.

Every rendering helper in this module strictly emits 7-bit ASCII characters
(ordinal range 0..127 only: ``+``, ``-``, ``|``, ``*``, ``#``, ``:``, ``.``, ``=``,
``^``, ``v``, alphanumeric labels) and validates output via ``ensure_ascii()`` so
Windows cp1252 terminals and headless CI logs never encounter ``UnicodeEncodeError``.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from elutria.chromatography import PCCResult
from elutria.lyophilization import LyophilizationResult
from elutria.pat_gmp import PCAMonitorResult
from elutria.pipeline import PlantDigitalTwinReport
from elutria.plc_interlocks import InterlockVerificationReport
from elutria.qbd_calibration import QbDDesignSpaceResult, SobolSensitivityResult
from elutria.tff_membrane import TFFResult
from elutria.viral_inactivation import ViralInactivationResult


def ensure_ascii(text: str) -> str:
    """Guarantee strict 7-bit ASCII compliance by replacing any non-ASCII byte safely."""
    return "".join(ch if ord(ch) < 128 else "?" for ch in text)


def _render_xy_plot(
    title: str,
    x: np.ndarray,
    series: Sequence[Tuple[str, np.ndarray, str]],
    x_label: str,
    y_label: str,
    width: int = 62,
    height: int = 13,
    y_bounds: Optional[Tuple[float, float]] = None,
    v_markers: Optional[Sequence[float]] = None,
    h_line: Optional[Tuple[float, str]] = None,
) -> str:
    """Render a multi-series 7-bit ASCII line chart with optional threshold/event markers."""
    if len(x) == 0 or not series:
        return ensure_ascii(f"{title}\n(no data)")

    all_y = np.concatenate([np.asarray(arr, dtype=np.float64) for _, arr, _ in series])
    if y_bounds is not None:
        y_min, y_max = y_bounds
    else:
        y_min = float(np.min(all_y))
        y_max = float(np.max(all_y))
        if h_line is not None:
            y_min = min(y_min, h_line[0])
            y_max = max(y_max, h_line[0])
    if abs(y_max - y_min) < 1.0e-9:
        y_max = y_min + 1.0

    x_min = float(x[0])
    x_max = float(x[-1])
    if abs(x_max - x_min) < 1.0e-9:
        x_max = x_min + 1.0

    canvas = [[" " for _ in range(width)] for _ in range(height)]

    # Optional vertical event markers (e.g., PCC valve switches, t_min)
    if v_markers:
        for xv in v_markers:
            col = int(round((xv - x_min) / (x_max - x_min) * (width - 1)))
            if 0 <= col < width:
                for r in range(height):
                    if canvas[r][col] == " ":
                        canvas[r][col] = "|"

    # Optional horizontal limit line (e.g., collapse temperature or UCL)
    if h_line is not None:
        yv, sym = h_line
        row = int(round((y_max - yv) / (y_max - y_min) * (height - 1)))
        if 0 <= row < height:
            for c in range(width):
                if canvas[row][c] == " ":
                    canvas[row][c] = sym[0]

    # Plot series points
    for _, y_arr, marker in series:
        y_vec = np.asarray(y_arr, dtype=np.float64)
        ch = marker[0]
        for i in range(len(x)):
            col = int(round((float(x[i]) - x_min) / (x_max - x_min) * (width - 1)))
            row = int(round((y_max - float(y_vec[i])) / (y_max - y_min) * (height - 1)))
            if 0 <= row < height and 0 <= col < width:
                canvas[row][col] = ch

    lines: List[str] = [title, "=" * (width + 12)]
    for r in range(height):
        y_tick = y_max - (y_max - y_min) * (r / max(height - 1, 1))
        label = f"{y_tick:8.2f} |" if r in (0, height // 2, height - 1) else "         |"
        lines.append(f"{label}{''.join(canvas[r])}|")
    lines.append("         +" + "-" * width + "+")
    lines.append(f"          {x_min:<10.2f}{x_label:^{width - 20}}{x_max:>10.2f}")
    legend = "  ".join(f"[{m[0]}]={lbl}" for lbl, _, m in series)
    if h_line is not None:
        legend += f"  [{h_line[1][0]}]=Limit({h_line[0]:.2f})"
    if v_markers:
        legend += "  [|]=Event"
    lines.append(f"  Y: {y_label} | Legend: {legend}")
    return ensure_ascii("\n".join(lines))


def render_pcc_chromatogram(res: PCCResult) -> str:
    """Render 3-column PCC breakthrough and elution chromatogram with mass-balance summary."""
    t_min = res.times_s / 60.0
    sw_times = [ev.time_s / 60.0 for ev in res.switch_events]
    chart = _render_xy_plot(
        title="3-COLUMN PCC CHROMATOGRAPHY BREAKTHROUGH & ELUTION PROFILE",
        x=t_min,
        series=[
            ("Primary_mAb", res.primary_outlet_mab_g_l, "."),
            ("Elute_mAb", res.regen_outlet_mab_g_l, "M"),
            ("Elute_HMW", res.regen_outlet_hmw_g_l * 5.0, "A"),
        ],
        x_label="Time (min)",
        y_label="Conc (g/L; HMW x5)",
        v_markers=sw_times,
    )
    summary = [
        chart,
        "-" * 74,
        (
            f"  Switches: {len(res.switch_events)} | Pool Vol: {res.elution_pool_volume_l:.2f} L | "
            f"Pool mAb: {res.pool_mab_conc_g_l:.2f} g/L | Yield: {res.mab_yield_pct:.2f}%"
        ),
        (
            f"  Purity: {res.pool_purity_pct:.2f}% | HMW: {res.pool_hmw_pct:.2f}% | "
            f"HCP LRV: {res.hcp_lrv:.2f} | Productivity: {res.productivity_g_l_h:.2f} g/L/h"
        ),
        (
            f"  DBC10%: {res.dbc10_g_l:.2f} g/L | Mass Balance Err (mAb/HCP/HMW): "
            f"{res.mass_balance_error_pct.get('mAb', 0.0):.4f}% / "
            f"{res.mass_balance_error_pct.get('HCP', 0.0):.4f}% / "
            f"{res.mass_balance_error_pct.get('HMW', 0.0):.4f}%"
        ),
    ]
    return ensure_ascii("\n".join(summary))


def render_viral_rtd_chart(res: ViralInactivationResult) -> str:
    """Render continuous helical-coil RTD E(t) density curve and LRV compliance banner."""
    chart = _render_xy_plot(
        title="CONTINUOUS HELICAL VIRAL INACTIVATION RTD E(t) & t_min GUARD",
        x=res.times_min,
        series=[
            ("E(t)_1/min", res.rtd_e_per_min, "*"),
        ],
        x_label="Residence Time (min)",
        y_label="Exit-Age Density E(t)",
        v_markers=[res.t_min_05pct_min, res.mean_residence_time_min],
    )
    status = "PASS (COMPLIANT)" if res.lrv_compliant else "FAIL (NON-COMPLIANT)"
    lines = [
        chart,
        "-" * 74,
        (
            f"  Re={res.reynolds_number:.1f} | De={res.dean_number:.1f} | "
            f"Pe={res.peclet_number:.1f} | tau={res.theoretical_tau_min:.1f} min | "
            f"t_min(0.5%)={res.t_min_05pct_min:.1f} min"
        ),
        (
            f"  Titration pH: {res.titration.feed_ph:.2f} -> {res.titration.inactivation_ph:.2f} -> "
            f"{res.titration.neutralized_ph:.2f} | Dilution={res.titration.total_dilution_factor:.3f}x | "
            f"CB_res={res.titration.electroneutrality_residual_m:.2e} M"
        ),
        (
            f"  LRV(segregated)={res.lrv_segregated:.2f} | LRV(t_min)={res.lrv_conservative_tmin:.2f} | "
            f"Status: {status}"
        ),
    ]
    return ensure_ascii("\n".join(lines))


def render_tff_curves(res: TFFResult) -> str:
    """Render TFF UF1/DF/UF2 flux, concentration polarization, and Donnan excipient report."""
    chart = _render_xy_plot(
        title="TFF UF1 -> DF -> UF2 CONCENTRATION & TRANSMEMBRANE FLUX",
        x=res.times_min,
        series=[
            ("Flux_LMH", res.flux_lmh, "*"),
            ("mAb_Bulk_g/L", res.mab_bulk_g_l, "C"),
        ],
        x_label="Process Time (min)",
        y_label="LMH / g/L",
    )
    lines = [
        chart,
        "-" * 74,
        (
            f"  Final mAb: {res.final_mab_g_l:.1f} g/L in {res.final_volume_l:.2f} L | "
            f"Recovery: {res.mab_recovery_pct:.2f}% | Mass Err: {res.mass_balance_error_pct:.5f}%"
        ),
        (
            f"  Mean Flux: {res.mean_flux_lmh:.1f} LMH | Peak Wall Cw: {res.peak_wall_conc_g_l:.1f} g/L | "
            f"Peak Visc: {res.peak_viscosity_cp:.2f} cP | Time: {res.total_process_time_min:.1f} min"
        ),
        (
            f"  Donnan Shift: lambda_D={res.final_donnan_ratio:.4f} | "
            f"Histidine={res.final_histidine_mm:.2f} mM | NaCl={res.final_salt_mm:.2f} mM | "
            f"d_pH=+{res.final_ph_shift:.3f}"
        ),
    ]
    return ensure_ascii("\n".join(lines))


def render_lyo_trajectory(res: LyophilizationResult) -> str:
    """Render lyophilization shelf/product thermal trajectory vs collapse limit and moisture."""
    # Focus primary + early secondary collapse limit cleanly on chart
    tc_clipped = np.minimum(res.collapse_limit_c, 35.0)
    chart = _render_xy_plot(
        title="LYOPHILIZATION STEFAN SUBLIMATION & SHELF-MPC THERMAL PROFILE",
        x=res.times_h,
        series=[
            ("Shelf_Ts", res.shelf_temp_c, "S"),
            ("Prod_Tb", res.product_bottom_temp_c, "P"),
            ("Limit_Tc/Tg", tc_clipped, "="),
        ],
        x_label="Cycle Time (h)",
        y_label="Temp (degC)",
        v_markers=[res.primary_drying_h],
    )
    cake_flag = "COLLAPSE_DETECTED" if res.cake_collapse_occurred else "INTACT_CAKE"
    mode_lbl = "SHELF_MPC" if res.mpc_enabled else "OPEN_LOOP"
    lines = [
        chart,
        "-" * 74,
        (
            f"  Control: {mode_lbl} | Primary: {res.primary_drying_h:.2f} h | "
            f"Secondary: {res.secondary_drying_h:.2f} h | Total: {res.total_cycle_h:.2f} h"
        ),
        (
            f"  Min Collapse Margin: {res.min_collapse_margin_c:+.2f} degC ({cake_flag}) | "
            f"Final Moisture: {res.final_moisture_pct:.3f}% | Spec: {'PASS' if res.moisture_spec_passed else 'FAIL'}"
        ),
        (
            f"  Sublimated Ice: {res.total_ice_sublimated_kg:.3f} kg | "
            f"Ice Mass Err: {res.ice_mass_balance_error_pct:.4f}% | "
            f"Energy Balance Err: {res.energy_balance_error_pct:.4f}%"
        ),
    ]
    return ensure_ascii("\n".join(lines))


def render_valve_matrix_and_plc(report: InterlockVerificationReport) -> str:
    """Render sanitary mixproof piping topology, formal verification certificate, and LD diagram."""
    verdict = (
        "CERTIFIED SAFE (0 VIOLATIONS)"
        if report.all_passed
        else f"REJECTED ({len(report.violations)} VIOLATIONS)"
    )
    lines = [
        "HYGIENIC MIXPROOF VALVE-MATRIX TOPOLOGY & FORMAL PLC SAFETY CERTIFICATE",
        "=" * 74,
        "  [MAB_FEED]--------(XV_PROD_IN)---+---(XV_PROD_OUT)---->[STERILE_POOL]",
        "                                   |",
        "  [NAOH_CIP_1M]-----(XV_CIP_IN)----+---(XV_CIP_DRAIN)--->[DRAIN_WASTE]",
        "                                   |   [SKID_MANIFOLD]",
        "  [CLEAN_STEAM]-----(XV_SIP_STEAM)-+---(XV_SIP_COND)---->[DRAIN_WASTE]",
        "                                   |",
        "                                   +---(XV_RELIEF)------>[RELIEF_HEADER]",
        "-" * 74,
        f"  Program: {report.program_name} | States Checked: {report.states_checked} (2^9 exact)",
        f"  Verdict: {verdict} | Backup Ladder Verified: {report.ladder_verified}",
    ]
    if report.violations:
        v0 = report.violations[0]
        lines.append(f"  Counterexample Invariant : {v0.invariant_name}")
        lines.append(f"  Contamination Path       : {' '.join(v0.contamination_path)}")
        lines.append(f"  Detail                   : {v0.detail}")
    lines.append("")
    lines.append(report.ladder_ascii)
    return ensure_ascii("\n".join(lines))


def render_pat_control_chart(pca: PCAMonitorResult) -> str:
    """Render PAT Hotelling T^2 multivariate SPC chart and fault contribution bar chart."""
    idx = np.arange(1, len(pca.t2_values) + 1, dtype=np.float64)
    chart = _render_xy_plot(
        title="PAT MULTIVARIATE SPC: HOTELLING T^2 TRAJECTORY",
        x=idx,
        series=[("T2_stat", pca.t2_values, "#")],
        x_label="Batch Sample Index",
        y_label="Hotelling T^2",
        h_line=(pca.t2_ucl, "-"),
    )
    lines = [
        chart,
        "-" * 74,
        (
            f"  T^2 UCL={pca.t2_ucl:.2f} (exc={pca.t2_exceedance_count}) | "
            f"Q-SPE UCL={pca.q_ucl:.2f} (exc={pca.q_exceedance_count}) | "
            f"Control: {'IN_CONTROL' if pca.in_statistical_control else 'FAULT_DETECTED'}"
        ),
        f"  Top Fault Contributor: {pca.top_fault_variable}",
    ]
    for name, share in sorted(pca.variable_contributions.items(), key=lambda kv: kv[1], reverse=True):
        bar = "#" * int(round(share * 32))
        lines.append(f"    {name:<24s} |{bar:<32s}| {share * 100.0:5.1f}%")
    return ensure_ascii("\n".join(lines))


def render_qbd_design_space(
    qbd: QbDDesignSpaceResult,
    sobol: SobolSensitivityResult,
) -> str:
    """Render ICH Q8 2D QbD Design-Space probability heatmap and Saltelli-Sobol bars."""
    ramp = " .:+*#"
    lines = [
        "ICH Q8 QUALITY-BY-DESIGN (QbD) 2D DESIGN SPACE PROBABILITY MAP",
        "=" * 74,
        f"  Y-Axis: {qbd.y_name} | X-Axis: {qbd.x_name} | Legend: ' '<20% '.'<40% ':'<60% '+'<80% '*'<95% '#'>=95%",
    ]
    n_y, n_x = qbd.prob_success_grid.shape
    for iy in range(n_y - 1, -1, -1):
        row_cells = []
        for ix in range(n_x):
            p = float(qbd.prob_success_grid[iy, ix])
            r_idx = min(len(ramp) - 1, int(p * len(ramp)))
            row_cells.append(f" {ramp[r_idx]}{p * 100.0:3.0f}% ")
        lines.append(f"  pH {qbd.y_grid[iy]:4.2f} |" + "|".join(row_cells) + "|")
    x_hdr = " ".join(f"{xv:5.1f}Pa" for xv in qbd.x_grid)
    lines.append(f"          {x_hdr}")
    lines.append("-" * 74)
    lines.append(
        f"  Design Space Coverage (>=85% PoS): {qbd.design_space_coverage_pct:.1f}% | "
        f"Optimal CPP: P={qbd.optimal_cpp['lyo_chamber_pressure_pa']:.1f} Pa, "
        f"pH={qbd.optimal_cpp['vi_target_ph']:.2f}"
    )
    lines.append(
        f"  NOR Capability Indices: LRV Cpk={qbd.lrv_cpk:.2f} | "
        f"Collapse Margin Cpk={qbd.margin_cpk:.2f} | Moisture Cpk={qbd.moisture_cpk:.2f}"
    )
    lines.append("")
    lines.append(f"SALTELLI-JANSEN SOBOL GLOBAL SENSITIVITY ({sobol.total_evaluations} EVALS)")
    lines.append("-" * 74)
    for pname in sobol.parameter_names:
        s1 = sobol.first_order[pname]
        st = sobol.total_order[pname]
        b1 = "#" * int(round(min(s1, 1.0) * 24))
        bt = "=" * int(round(min(st, 1.0) * 24))
        lines.append(f"  {pname:<18s} S1={s1:4.2f} |{b1:<24s}| ST={st:4.2f} |{bt:<24s}|")
    return ensure_ascii("\n".join(lines))


def render_plant_executive_dashboard(report: PlantDigitalTwinReport) -> str:
    """Render the executive end-to-end downstream biologics GMP batch release dashboard."""
    lines = [
        "+" + "=" * 72 + "+",
        "| ELUTRIA CONTINUOUS BIOLOGICS DSP & LYOPHILIZATION DIGITAL TWIN         |",
        f"| Batch: {report.batch_id:<18s} Fault: {report.fault_scenario:<22s}      |",
        f"| Disposition: {report.batch_release_decision:<26s} ISA-88: {report.isa88_final_state:<12s} |",
        "+" + "=" * 72 + "+",
        f"  [1] PLC Interlocks : {'PASS' if report.plc_report.all_passed else 'FAIL'} "
        f"({report.plc_report.states_checked} states verified, {len(report.plc_report.violations)} violations)",
        f"  [2] SIP Sterility  : F0={report.sip_result.f0_final_min:.1f} min "
        f"(Peak={report.sip_result.peak_temp_c:.1f} C, Cool={report.sip_result.final_cooldown_temp_c:.1f} C)",
        f"  [3] 3-Col PCC      : Yield={report.pcc_result.mab_yield_pct:.1f}% | "
        f"Purity={report.pcc_result.pool_purity_pct:.2f}% | HCP_LRV={report.pcc_result.hcp_lrv:.2f} | "
        f"Err={report.pcc_result.mass_balance_error_pct.get('mAb', 0.0):.4f}%",
        f"  [4] Viral Inact.   : LRV(t_min)={report.viral_result.lrv_conservative_tmin:.2f} | "
        f"LRV(seg)={report.viral_result.lrv_segregated:.2f} | "
        f"pH={report.viral_result.titration.inactivation_ph:.2f}->{report.viral_result.titration.neutralized_ph:.2f}",
        f"  [5] TFF UF1/DF/UF2 : Final={report.tff_result.final_mab_g_l:.1f} g/L | "
        f"Flux={report.tff_result.mean_flux_lmh:.1f} LMH | "
        f"Donnan d_pH=+{report.tff_result.final_ph_shift:.3f} | Rec={report.tff_result.mab_recovery_pct:.2f}%",
        f"  [6] Lyophilization : Cycle={report.lyo_result.total_cycle_h:.1f} h | "
        f"Margin={report.lyo_result.min_collapse_margin_c:+.2f} C | "
        f"Moisture={report.lyo_result.final_moisture_pct:.3f}%",
        f"  [7] PAT RTRT/SPC   : PCA={'OK' if report.pat_pca.in_statistical_control else 'FAULT'} | "
        f"PLS_Purity={report.pls_predicted_purity_pct:.2f}% | "
        f"SoftSensor_HMW={report.spectral_estimate.hmw_pct:.2f}%",
        f"  [8] CIP & Mass Bal : CIP={'PASS' if report.cip_result.cip_verified else 'FAIL'} "
        f"({report.cip_result.final_conductivity_us_cm:.2f} uS/cm) | "
        f"Overall Yield={report.mass_balance.overall_dsp_yield_pct:.1f}% | "
        f"Closure={report.mass_balance.reconciliation_closure_pct:.3f}%",
        f"  [9] 21CFR11/DSCSA  : Chain={'OK' if report.ebr_chain_valid else 'FAIL'} | "
        f"MerkleProof={'OK' if report.ebr_proof_valid else 'FAIL'} | "
        f"Root={report.ebr_merkle_root[:20]}...",
        f"      Pallet SSCC    : {report.dscsa.pallet_sscc} ({report.dscsa.vial_count} vials / "
        f"{report.dscsa.carton_count} cartons, GTIN_OK={report.dscsa.gtin_valid})",
        f" [10] ICH Q1A 24m    : MKT={report.stability.mean_kinetic_temp_c:.2f} C | "
        f"Monomer@24m={report.stability.projected_monomer_pct:.2f}% | "
        f"ShelfLife={report.stability.shelf_life_months_to_95pct:.1f} mo",
        "+" + "=" * 72 + "+",
    ]
    if report.deviation_reasons:
        lines.append("  DEVIATIONS FLAGGED:")
        for dev in report.deviation_reasons:
            lines.append(f"    - {dev}")
    return ensure_ascii("\n".join(lines))
