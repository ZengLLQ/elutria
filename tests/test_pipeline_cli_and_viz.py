"""End-to-end integration tests for plant pipeline, fault scenarios, 7-bit ASCII viz, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
from elutria.cli import main as cli_main
from elutria.models import FaultScenario, build_default_plant_config
from elutria.pipeline import run_downstream_plant
from elutria.qbd_calibration import map_qbd_design_space, run_sobol_sensitivity


def test_end_to_end_normal_plant_approves_rtrt_release_and_pure_ascii() -> None:
    """Normal plant run passes every unit-op, PLC, PAT, EBR, DSCSA & stability gate."""
    cfg = build_default_plant_config(fault=FaultScenario.NORMAL, seed=42)
    report = run_downstream_plant(cfg)

    assert report.plc_report.all_passed is True
    assert report.sip_result.sterility_certified is True
    assert report.viral_result.lrv_compliant is True
    assert report.lyo_result.cake_collapse_occurred is False
    assert report.lyo_result.moisture_spec_passed is True
    assert report.pat_pca.in_statistical_control is True
    assert report.ebr_chain_valid is True
    assert report.ebr_proof_valid is True
    assert report.dscsa.gtin_valid is True
    assert report.stability.stability_compliant is True
    assert report.batch_release_decision == "APPROVED_RTRT"
    assert len(report.deviation_reasons) == 0
    assert report.mass_balance.reconciliation_closure_pct > 99.5

    # Verify every single visualizer produces strictly 7-bit ASCII output
    renders = [
        render_plant_executive_dashboard(report),
        render_pcc_chromatogram(report.pcc_result),
        render_viral_rtd_chart(report.viral_result),
        render_tff_curves(report.tff_result),
        render_lyo_trajectory(report.lyo_result),
        render_pat_control_chart(report.pat_pca),
        render_valve_matrix_and_plc(report.plc_report),
    ]
    for block in renders:
        assert len(block) > 100
        assert all(ord(ch) < 128 for ch in block)


@pytest.mark.parametrize(
    "fault,expected_tag",
    [
        (FaultScenario.VI_BYPASS_CHANNELING, "VIRAL_LRV_NONCOMPLIANT"),
        (FaultScenario.TFF_MEMBRANE_FOULING, "TFF_SEVERE_FOULING"),
        (FaultScenario.LYO_PRESSURE_EXCURSION, "LYO_CAKE_COLLAPSE"),
        (FaultScenario.PLC_CIP_VALVE_CONFLICT, "PLC_SAFETY_INTERLOCK_VIOLATION"),
    ],
)
def test_plant_fault_injection_triggers_quarantine_and_deviation(
    fault: FaultScenario,
    expected_tag: str,
) -> None:
    """Every critical fault scenario quarantines the batch with an explicit root-cause tag."""
    cfg = build_default_plant_config(fault=fault, seed=42)
    report = run_downstream_plant(cfg)
    assert report.batch_release_decision == "QUARANTINED_DEVIATION"
    assert any(expected_tag in reason for reason in report.deviation_reasons)
    if fault == FaultScenario.PLC_CIP_VALVE_CONFLICT:
        assert report.isa88_final_state == "ABORTED"


def test_qbd_visualizer_is_strictly_7bit_ascii() -> None:
    """QbD Design Space + Sobol sensitivity renderer emits strictly 7-bit ASCII."""
    sobol = run_sobol_sensitivity(n_base_samples=6, seed=7)
    qbd = map_qbd_design_space(n_x=4, n_y=4, mc_draws=2, seed=7)
    rendered = render_qbd_design_space(qbd, sobol)
    assert "ICH Q8" in rendered
    assert "SOBOL" in rendered
    assert all(ord(ch) < 128 for ch in rendered)


def test_cli_all_seven_subcommands_and_json_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """All 7 CLI subcommands execute cleanly, emit pure 7-bit ASCII, and write valid JSON."""
    json_out = tmp_path / "plant_report.json"
    commands = [
        ["pcc", "--cycles", "2", "--cells", "16"],
        ["viral", "--ph", "3.50"],
        ["tff", "--diavolumes", "4.0"],
        ["lyo", "--pressure", "11.5"],
        ["plc"],
        ["plc", "--faulty"],
        ["qbd", "--sobol-n", "6", "--grid", "4", "--mc-draws", "2"],
        ["plant", "--fault", "normal", "--json-out", str(json_out)],
    ]
    for cmd in commands:
        rc = cli_main(cmd)
        assert rc == 0
        captured = capsys.readouterr()
        assert len(captured.out) > 80
        assert all(ord(ch) < 128 for ch in captured.out)

    assert json_out.exists()
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["batch_release_decision"] == "APPROVED_RTRT"
