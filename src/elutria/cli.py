"""Command-Line Interface for the Elutria Biologics Downstream Digital Twin.

Supports 7 operational subcommands runnable via ``elutria <cmd>`` or
``python -m elutria.cli <cmd>``:
  - ``pcc``   : 3-column Periodic Counter-Current chromatography PDE simulation.
  - ``viral`` : Continuous helical-coil low-pH viral inactivation RTD & titration.
  - ``tff``   : Tangential Flow Filtration (UF1 -> DF -> UF2) & Donnan shift.
  - ``lyo``   : Moving-boundary Stefan lyophilization & shelf-temperature MPC.
  - ``plc``   : IEC 61131-3 ST compiler, Ladder evaluator & formal valve-matrix proof.
  - ``qbd``   : Parameter calibration, Saltelli-Sobol sensitivity & ICH Q8 Design Space.
  - ``plant`` : Full integrated downstream plant digital twin with PAT/21 CFR Part 11/DSCSA.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, List, Optional

from elutria.ascii_viz import (
    render_lyo_trajectory,
    render_pat_control_chart,
    render_pcc_chromatogram,
    render_plant_executive_dashboard,
    render_qbd_design_space,
    render_tff_curves,
    render_valve_matrix_and_plc,
    render_viral_rtd_chart,
)
from elutria.chromatography import simulate_pcc_carousel
from elutria.lyophilization import simulate_lyophilization
from elutria.models import (
    ChromatographyConfig,
    FaultScenario,
    LyophilizationConfig,
    TFFConfig,
    ViralReactorConfig,
    build_default_plant_config,
    to_serializable,
)
from elutria.pipeline import run_downstream_plant
from elutria.plc_interlocks import (
    FAULTY_CIP_CONFLICT_PROGRAM,
    SAFE_DSP_PLC_PROGRAM,
    verify_plc_safety_interlocks,
)
from elutria.qbd_calibration import (
    calibrate_lyo_cake_resistance,
    calibrate_sma_isotherm,
    map_qbd_design_space,
    run_sobol_sensitivity,
)
from elutria.tff_membrane import simulate_tff_ufdf
from elutria.viral_inactivation import simulate_viral_inactivation


def _write_json_if_requested(path_str: Optional[str], payload: Any) -> None:
    if path_str:
        out_path = Path(path_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(to_serializable(payload), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )


def build_parser() -> argparse.ArgumentParser:
    """Build top-level ``argparse`` parser with all 7 Elutria subcommands."""
    parser = argparse.ArgumentParser(
        prog="elutria",
        description="Elutria: Continuous Biologics Downstream Purification & Lyophilization Digital Twin.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. pcc
    p_pcc = sub.add_parser("pcc", help="Run 3-column PCC chromatography TDM-SMA PDE simulation.")
    p_pcc.add_argument("--cycles", type=int, default=3, help="Number of carousel switches.")
    p_pcc.add_argument("--cells", type=int, default=24, help="Axial finite-volume grid cells.")
    p_pcc.add_argument("--fouling", type=float, default=1.0, help="Resin capacity factor (0-1).")
    p_pcc.add_argument("--json-out", type=str, default=None, help="Optional JSON telemetry path.")

    # 2. viral
    p_vi = sub.add_parser("viral", help="Run continuous helical low-pH viral inactivation RTD twin.")
    p_vi.add_argument("--ph", type=float, default=3.50, help="Target low-pH setpoint.")
    p_vi.add_argument("--flow", type=float, default=0.068, help="Flow rate in L/min.")
    p_vi.add_argument("--bypass", type=float, default=0.0, help="Injected channeling bypass frac.")
    p_vi.add_argument("--json-out", type=str, default=None, help="Optional JSON telemetry path.")

    # 3. tff
    p_tff = sub.add_parser("tff", help="Run TFF UF1/DF/UF2 concentration polarization & Donnan twin.")
    p_tff.add_argument("--tmp", type=float, default=1.45, help="Transmembrane pressure (bar).")
    p_tff.add_argument("--diavolumes", type=float, default=6.0, help="Constant-volume diavolumes.")
    p_tff.add_argument("--target-g-l", type=float, default=115.0, help="Final UF2 mAb target (g/L).")
    p_tff.add_argument("--json-out", type=str, default=None, help="Optional JSON telemetry path.")

    # 4. lyo
    p_lyo = sub.add_parser("lyo", help="Run moving-boundary Stefan lyophilization & shelf-MPC twin.")
    p_lyo.add_argument("--pressure", type=float, default=11.5, help="Chamber vacuum (Pa).")
    p_lyo.add_argument("--open-loop", action="store_true", help="Disable shelf MPC (use open-loop).")
    p_lyo.add_argument("--excursion", type=float, default=0.0, help="Mid-cycle vacuum leak (Pa).")
    p_lyo.add_argument("--json-out", type=str, default=None, help="Optional JSON telemetry path.")

    # 5. plc
    p_plc = sub.add_parser("plc", help="Verify IEC 61131-3 ST program & sanitary valve-matrix interlocks.")
    p_plc.add_argument(
        "--faulty",
        action="store_true",
        help="Verify the intentionally defective CIP-conflict ST program to demonstrate counterexample.",
    )
    p_plc.add_argument("--json-out", type=str, default=None, help="Optional JSON telemetry path.")

    # 6. qbd
    p_qbd = sub.add_parser("qbd", help="Run calibration, Saltelli-Sobol sensitivity & ICH Q8 Design Space.")
    p_qbd.add_argument("--sobol-n", type=int, default=16, help="Base Saltelli sample count.")
    p_qbd.add_argument("--grid", type=int, default=5, help="QbD 2D Design Space grid resolution.")
    p_qbd.add_argument("--mc-draws", type=int, default=6, help="Monte Carlo draws per grid node.")
    p_qbd.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_qbd.add_argument("--json-out", type=str, default=None, help="Optional JSON telemetry path.")

    # 7. plant
    p_pl = sub.add_parser("plant", help="Run full integrated downstream biologics plant & GMP release.")
    p_pl.add_argument(
        "--fault",
        type=str,
        default="normal",
        choices=[f.value for f in FaultScenario],
        help="Optional plant-wide fault injection scenario.",
    )
    p_pl.add_argument("--batch-id", type=str, default="ELU-2026-B001", help="GMP batch identifier.")
    p_pl.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    p_pl.add_argument("--detailed", action="store_true", help="Print unit-op ASCII plots as well.")
    p_pl.add_argument("--json-out", type=str, default=None, help="Optional JSON dossier path.")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point returning POSIX exit code 0 on completion."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "pcc":
        cfg = ChromatographyConfig(
            n_cycles=args.cycles,
            n_cells=args.cells,
            fouling_capacity_factor=args.fouling,
        )
        res = simulate_pcc_carousel(cfg)
        print(render_pcc_chromatogram(res))
        _write_json_if_requested(args.json_out, res)
        return 0

    if args.command == "viral":
        cfg_v = ViralReactorConfig(
            target_ph=args.ph,
            flow_rate_l_min=args.flow,
            bypass_channel_fraction=args.bypass,
        )
        res_v = simulate_viral_inactivation(cfg_v)
        print(render_viral_rtd_chart(res_v))
        _write_json_if_requested(args.json_out, res_v)
        return 0

    if args.command == "tff":
        cfg_t = TFFConfig(
            tmp_bar=args.tmp,
            diafiltration_volumes=args.diavolumes,
            uf2_target_g_l=args.target_g_l,
        )
        res_t = simulate_tff_ufdf(cfg_t)
        print(render_tff_curves(res_t))
        _write_json_if_requested(args.json_out, res_t)
        return 0

    if args.command == "lyo":
        cfg_l = LyophilizationConfig(
            chamber_pressure_pa=args.pressure,
            use_mpc=(not args.open_loop),
            pressure_excursion_pa=args.excursion,
        )
        res_l = simulate_lyophilization(cfg_l)
        print(render_lyo_trajectory(res_l))
        _write_json_if_requested(args.json_out, res_l)
        return 0

    if args.command == "plc":
        src = FAULTY_CIP_CONFLICT_PROGRAM if args.faulty else SAFE_DSP_PLC_PROGRAM
        rep = verify_plc_safety_interlocks(src)
        print(render_valve_matrix_and_plc(rep))
        _write_json_if_requested(args.json_out, rep)
        return 0

    if args.command == "qbd":
        cal_rp = calibrate_lyo_cake_resistance(seed=args.seed)
        cal_sma = calibrate_sma_isotherm(seed=args.seed)
        sobol = run_sobol_sensitivity(n_base_samples=args.sobol_n, seed=args.seed)
        qbd = map_qbd_design_space(
            n_x=args.grid, n_y=args.grid, mc_draws=args.mc_draws, seed=args.seed
        )
        print("PARAMETER CALIBRATION DIAGNOSTICS")
        print("=" * 74)
        print(
            f"  [1] {cal_rp.model_name}: R^2={cal_rp.r_squared:.5f} | "
            f"MaxRelErr={max(cal_rp.relative_errors_pct.values()):.2f}% | Converged={cal_rp.converged}"
        )
        print(
            f"  [2] {cal_sma.model_name}: R^2={cal_sma.r_squared:.5f} | "
            f"MaxRelErr={max(cal_sma.relative_errors_pct.values()):.2f}% | Converged={cal_sma.converged}"
        )
        print("")
        print(render_qbd_design_space(qbd, sobol))
        _write_json_if_requested(
            args.json_out,
            {"cal_rp": cal_rp, "cal_sma": cal_sma, "sobol": sobol, "qbd": qbd},
        )
        return 0

    if args.command == "plant":
        fault_enum = FaultScenario(args.fault)
        cfg_p = build_default_plant_config(
            fault=fault_enum, seed=args.seed, batch_id=args.batch_id
        )
        report = run_downstream_plant(cfg_p)
        print(render_plant_executive_dashboard(report))
        if args.detailed:
            print("")
            print(render_pcc_chromatogram(report.pcc_result))
            print("")
            print(render_viral_rtd_chart(report.viral_result))
            print("")
            print(render_tff_curves(report.tff_result))
            print("")
            print(render_lyo_trajectory(report.lyo_result))
            print("")
            print(render_pat_control_chart(report.pat_pca))
            print("")
            print(render_valve_matrix_and_plc(report.plc_report))
        _write_json_if_requested(args.json_out, report)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
