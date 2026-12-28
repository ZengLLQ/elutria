"""Tests for IEC 61131-3 ST compiler, Ladder Logic evaluator & formal valve-matrix verification."""

from __future__ import annotations

import pytest

from elutria.plc_interlocks import (
    FAULTY_CIP_CONFLICT_PROGRAM,
    SAFE_DSP_PLC_PROGRAM,
    build_default_valve_matrix,
    build_safety_ladder_network,
    verify_plc_safety_interlocks,
)
from elutria.plc_runtime import (
    PLCController,
    STSyntaxError,
    compile_st_program,
)


def test_st_compiler_executes_control_flow_timers_counters_and_pid() -> None:
    """IEC 61131-3 ST runtime accurately runs IF/ELSIF, CASE, FOR, TON, CTU, SR, and PID."""
    src = """
    PROGRAM ControlSuite
    VAR_INPUT
        TRIG : BOOL := FALSE;
        MODE : INT := 1;
        PV_VAL : REAL := 1.0;
    END_VAR
    VAR_OUTPUT
        ACCUM : INT := 0;
        TIMER_Q : BOOL := FALSE;
        COUNT_CV : INT := 0;
        LATCH_Q : BOOL := FALSE;
        PID_OUT : REAL := 0.0;
        MODE_TAG : INT := 0;
    END_VAR
    VAR
        I : INT := 0;
        T1 : TON;
        C1 : CTU;
        L1 : SR;
        P1 : PID;
    END_VAR
    ACCUM := 0;
    FOR I := 1 TO 5 DO
        ACCUM := ACCUM + I;
    END_FOR;
    CASE MODE OF
        1: MODE_TAG := 10;
        2, 3: MODE_TAG := 25;
    ELSE
        MODE_TAG := 99;
    END_CASE;
    T1(IN := TRIG, PT := 0.25);
    TIMER_Q := T1.Q;
    C1(CU := TRIG, R := FALSE, PV := 2);
    COUNT_CV := C1.CV;
    L1(S1 := TRIG, R1 := FALSE);
    LATCH_Q := L1.Q1;
    P1(SP := 2.0, PV := PV_VAL, KP := 20.0, KI := 5.0, KD := 1.0, OUT_MIN := 0.0, OUT_MAX := 100.0, EN := TRUE);
    PID_OUT := P1.OUT;
    END_PROGRAM
    """
    ast = compile_st_program(src)
    plc = PLCController(ast, scan_period_s=0.1)

    tel1 = plc.scan({"TRIG": True, "MODE": 1, "PV_VAL": 1.0})
    assert tel1.watchdog_ok is True
    assert tel1.outputs["ACCUM"] == 15
    assert tel1.outputs["MODE_TAG"] == 10
    assert tel1.outputs["TIMER_Q"] is False
    assert tel1.outputs["COUNT_CV"] == 1
    assert tel1.outputs["LATCH_Q"] is True
    assert tel1.outputs["PID_OUT"] > 20.0

    # Two more scans with TRIG=True -> 0.3s >= 0.25s => TON fires Q=True
    plc.scan({"TRIG": True, "MODE": 2, "PV_VAL": 1.5})
    tel3 = plc.scan({"TRIG": True, "MODE": 3, "PV_VAL": 1.8})
    assert tel3.outputs["TIMER_Q"] is True
    assert tel3.outputs["MODE_TAG"] == 25

    # Toggle TRIG low then high -> CTU increments to 2
    plc.scan({"TRIG": False, "MODE": 9, "PV_VAL": 1.9})
    tel5 = plc.scan({"TRIG": True, "MODE": 9, "PV_VAL": 1.9})
    assert tel5.outputs["COUNT_CV"] == 2
    assert tel5.outputs["MODE_TAG"] == 99


def test_st_compiler_raises_syntax_error_on_malformed_program() -> None:
    """Malformed Structured Text triggers STSyntaxError cleanly."""
    with pytest.raises(STSyntaxError):
        compile_st_program("PROGRAM Bad VAR X : BOOL; X := 1 END_PROGRAM")


def test_sanitary_valve_matrix_detects_cip_to_product_contamination_path() -> None:
    """BFS piping reachability detects open path from NAOH_CIP_1M to MAB_FEED/STERILE_POOL."""
    matrix = build_default_valve_matrix()
    safe_state = {"XV_PROD_IN": True, "XV_PROD_OUT": True, "XV_CIP_IN": False, "XV_SIP_STEAM": False}
    unsafe_state = {"XV_PROD_IN": True, "XV_PROD_OUT": False, "XV_CIP_IN": True, "XV_SIP_STEAM": False}

    assert matrix.find_open_path("NAOH_CIP_1M", {"MAB_FEED", "STERILE_POOL"}, safe_state) is None
    path = matrix.find_open_path("NAOH_CIP_1M", {"MAB_FEED", "STERILE_POOL"}, unsafe_state)
    assert path is not None
    assert "NAOH_CIP_1M" in path and "MAB_FEED" in path


def test_formal_verifier_certifies_safe_dsp_program_across_all_512_states() -> None:
    """Exhaustive 2^9 formal verification proves zero safety violations on SAFE_DSP_PLC_PROGRAM."""
    report = verify_plc_safety_interlocks(SAFE_DSP_PLC_PROGRAM)
    assert report.states_checked == 512
    assert report.all_passed is True
    assert report.ladder_verified is True
    assert len(report.violations) == 0
    assert "LADDER LOGIC" in report.ladder_ascii


def test_formal_verifier_catches_faulty_cip_conflict_program_with_counterexample() -> None:
    """Formal verifier rejects FAULTY_CIP_CONFLICT_PROGRAM and returns exact violation paths."""
    report = verify_plc_safety_interlocks(FAULTY_CIP_CONFLICT_PROGRAM)
    assert report.states_checked == 512
    assert report.all_passed is False
    assert len(report.violations) >= 1
    invariants_hit = {v.invariant_name for v in report.violations}
    assert "INV1_NO_CIP_TO_PRODUCT_PATH" in invariants_hit or "INV3_SIP_THERMAL_ADMISSION_GATE" in invariants_hit


def test_backup_ladder_logic_truth_table_and_ascii_safety() -> None:
    """Hardware-wired Ladder Logic enforces production/CIP exclusion and renders pure 7-bit ASCII."""
    ld = build_safety_ladder_network()
    out_conflict = ld.evaluate(
        {
            "ESTOP_OK": True,
            "OVERPRESSURE_TRIP": False,
            "SIP_COMPLETE": True,
            "TEMP_SAFE_COOLDOWN": True,
            "CMD_PROD_RUN": True,
            "CMD_CIP_RUN": True,
            "CMD_SIP_RUN": False,
            "DOOR_OPEN_CMD": True,
            "LYO_VACUUM_ACTIVE": True,
        }
    )
    assert out_conflict["XV_PROD_IN"] is False
    assert out_conflict["XV_CIP_IN"] is False
    assert out_conflict["LYO_DOOR_UNLOCK"] is False
    ascii_diag = ld.render_ascii(out_conflict)
    assert all(ord(ch) < 128 for ch in ascii_diag)
