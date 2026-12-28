"""Formal Sanitary Mixproof Valve-Matrix & SIP/CIP Safety-Interlock Verifier.

Models the hygienic downstream piping manifold (harvest product lines, WFI rinse,
1M NaOH CIP chemical header, 121.1 degC clean-steam SIP header, double-block-and-bleed
mixproof valves, lyophilizer chamber vacuum door interlock, and overpressure burst relief)
as a typed flow-network graph.

Performs exhaustive formal verification across the Boolean interlock state space of a
compiled IEC 61131-3 Structured Text PLC program, proving:
  1. Zero reachable flow path between ``NAOH_CIP_1M`` and ``MAB_FEED`` / ``STERILE_POOL``.
  2. Zero reachable flow path between ``CLEAN_STEAM_121C`` and ``MAB_FEED`` / ``STERILE_POOL``.
  3. Sterile admission guard: product flow valves cannot open without completed SIP
     sterilization, safe cooldown temperature, and healthy E-Stop loop.
  4. Overpressure relief guard: high-pressure trip unconditionally halts feed pumps and
     opens the sanitary pressure relief valve.
  5. Vacuum door lock: lyophilizer chamber door cannot unlock while vacuum is active.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import itertools
from typing import Dict, List, Optional, Sequence, Set, Tuple

from elutria.plc_runtime import (
    CoilType,
    LadderContact,
    LadderNetwork,
    LadderRung,
    PLCController,
    compile_st_program,
)


class FluidClass(str, Enum):
    """Sanitary fluid hazard classification for piping manifold nodes."""

    PRODUCT = "PRODUCT"
    CIP_CHEMICAL = "CIP_CHEMICAL"
    SIP_STEAM = "SIP_STEAM"
    UTILITY_WFI = "UTILITY_WFI"
    PROCESS_UNIT = "PROCESS_UNIT"
    WASTE_DRAIN = "WASTE_DRAIN"


@dataclass(frozen=True)
class PipingNode:
    """Node in the hygienic downstream piping & instrumentation graph."""

    node_id: str
    fluid_class: FluidClass


@dataclass(frozen=True)
class MixproofValveEdge:
    """Sanitary valve connecting two piping nodes controlled by a PLC Boolean tag."""

    valve_tag: str
    node_a: str
    node_b: str
    is_mixproof_dbb: bool = True


@dataclass(frozen=True)
class SafetyViolation:
    """Exact counterexample witness generated when a PLC program violates a safety invariant."""

    invariant_name: str
    input_state: Dict[str, bool]
    output_state: Dict[str, bool]
    contamination_path: Tuple[str, ...]
    detail: str


@dataclass
class InterlockVerificationReport:
    """Formal verification certificate summarizing exhaustive state-space checking."""

    program_name: str
    states_checked: int
    invariants_checked: List[str]
    all_passed: bool
    violations: List[SafetyViolation] = field(default_factory=list)
    ladder_verified: bool = True
    ladder_ascii: str = ""


# ---------------------------------------------------------------------------
# Reference Certified & Faulty IEC 61131-3 ST Programs
# ---------------------------------------------------------------------------

SAFE_DSP_PLC_PROGRAM: str = """
PROGRAM DownstreamSanitarySkid
VAR_INPUT
    ESTOP_OK : BOOL := TRUE;
    CMD_PROD_RUN : BOOL := FALSE;
    CMD_CIP_RUN : BOOL := FALSE;
    CMD_SIP_RUN : BOOL := FALSE;
    SIP_COMPLETE : BOOL := TRUE;
    TEMP_SAFE_COOLDOWN : BOOL := TRUE;
    OVERPRESSURE_TRIP : BOOL := FALSE;
    LYO_VACUUM_ACTIVE : BOOL := FALSE;
    DOOR_OPEN_CMD : BOOL := FALSE;
    TMP_PV : REAL := 1.40;
    TMP_SP : REAL := 1.45;
END_VAR
VAR_OUTPUT
    XV_PROD_IN : BOOL := FALSE;
    XV_PROD_OUT : BOOL := FALSE;
    XV_CIP_IN : BOOL := FALSE;
    XV_CIP_DRAIN : BOOL := FALSE;
    XV_SIP_STEAM : BOOL := FALSE;
    XV_SIP_COND : BOOL := FALSE;
    XV_RELIEF : BOOL := FALSE;
    PUMP_FEED_RUN : BOOL := FALSE;
    LYO_DOOR_UNLOCK : BOOL := FALSE;
    ALARM_INTERLOCK : BOOL := FALSE;
    PUMP_SPEED_PCT : REAL := 0.0;
END_VAR
VAR
    SAFE_PERMISSIVE : BOOL := FALSE;
    PROD_MODE_ACTIVE : BOOL := FALSE;
    CIP_MODE_ACTIVE : BOOL := FALSE;
    SIP_MODE_ACTIVE : BOOL := FALSE;
    TMP_PID : PID;
    TON_SAFE : TON;
END_VAR

(* Master safety permissive gate *)
SAFE_PERMISSIVE := ESTOP_OK AND (NOT OVERPRESSURE_TRIP);

(* Priority mode arbitration: SIP > CIP > PRODUCT, strictly mutually exclusive *)
SIP_MODE_ACTIVE := SAFE_PERMISSIVE AND CMD_SIP_RUN AND (NOT CMD_PROD_RUN) AND (NOT CMD_CIP_RUN);
CIP_MODE_ACTIVE := SAFE_PERMISSIVE AND CMD_CIP_RUN AND (NOT CMD_SIP_RUN) AND (NOT CMD_PROD_RUN);
PROD_MODE_ACTIVE := SAFE_PERMISSIVE AND CMD_PROD_RUN AND SIP_COMPLETE
    AND TEMP_SAFE_COOLDOWN AND (NOT CMD_CIP_RUN) AND (NOT CMD_SIP_RUN);

(* Hygienic double-block-and-bleed valve actuation *)
XV_SIP_STEAM := SIP_MODE_ACTIVE;
XV_SIP_COND := SIP_MODE_ACTIVE;

XV_CIP_IN := CIP_MODE_ACTIVE;
XV_CIP_DRAIN := CIP_MODE_ACTIVE;

XV_PROD_IN := PROD_MODE_ACTIVE AND (NOT XV_CIP_IN) AND (NOT XV_SIP_STEAM);
XV_PROD_OUT := PROD_MODE_ACTIVE AND (NOT XV_CIP_IN) AND (NOT XV_SIP_STEAM);

(* Overpressure relief and pump actuation *)
XV_RELIEF := OVERPRESSURE_TRIP;
PUMP_FEED_RUN := (PROD_MODE_ACTIVE OR CIP_MODE_ACTIVE) AND (NOT OVERPRESSURE_TRIP);

(* Lyophilizer vacuum-door mechanical safety interlock *)
LYO_DOOR_UNLOCK := ESTOP_OK AND DOOR_OPEN_CMD AND (NOT LYO_VACUUM_ACTIVE) AND (NOT SIP_MODE_ACTIVE);

(* Interlock alarm flag for simultaneous hazardous commands or trips *)
ALARM_INTERLOCK := (NOT ESTOP_OK) OR OVERPRESSURE_TRIP OR (CMD_PROD_RUN AND (CMD_CIP_RUN OR CMD_SIP_RUN));

(* Anti-windup transmembrane pressure PID speed loop *)
TMP_PID(SP := TMP_SP, PV := TMP_PV, KP := 35.0, KI := 4.0, KD := 1.0,
    OUT_MIN := 0.0, OUT_MAX := 100.0, EN := PUMP_FEED_RUN);
PUMP_SPEED_PCT := TMP_PID.OUT;

TON_SAFE(IN := PROD_MODE_ACTIVE, PT := 0.5);
END_PROGRAM
"""


FAULTY_CIP_CONFLICT_PROGRAM: str = """
PROGRAM FaultyDownstreamSkid
VAR_INPUT
    ESTOP_OK : BOOL := TRUE;
    CMD_PROD_RUN : BOOL := FALSE;
    CMD_CIP_RUN : BOOL := FALSE;
    CMD_SIP_RUN : BOOL := FALSE;
    SIP_COMPLETE : BOOL := TRUE;
    TEMP_SAFE_COOLDOWN : BOOL := TRUE;
    OVERPRESSURE_TRIP : BOOL := FALSE;
    LYO_VACUUM_ACTIVE : BOOL := FALSE;
    DOOR_OPEN_CMD : BOOL := FALSE;
    TMP_PV : REAL := 1.40;
    TMP_SP : REAL := 1.45;
END_VAR
VAR_OUTPUT
    XV_PROD_IN : BOOL := FALSE;
    XV_PROD_OUT : BOOL := FALSE;
    XV_CIP_IN : BOOL := FALSE;
    XV_CIP_DRAIN : BOOL := FALSE;
    XV_SIP_STEAM : BOOL := FALSE;
    XV_SIP_COND : BOOL := FALSE;
    XV_RELIEF : BOOL := FALSE;
    PUMP_FEED_RUN : BOOL := FALSE;
    LYO_DOOR_UNLOCK : BOOL := FALSE;
    ALARM_INTERLOCK : BOOL := FALSE;
    PUMP_SPEED_PCT : REAL := 0.0;
END_VAR

(* DEFECT: Missing mutual exclusion between CMD_PROD_RUN and CMD_CIP_RUN! *)
XV_PROD_IN := ESTOP_OK AND CMD_PROD_RUN;
XV_PROD_OUT := ESTOP_OK AND CMD_PROD_RUN;
XV_CIP_IN := ESTOP_OK AND CMD_CIP_RUN;
XV_CIP_DRAIN := ESTOP_OK AND CMD_CIP_RUN;
XV_SIP_STEAM := ESTOP_OK AND CMD_SIP_RUN AND (NOT CMD_PROD_RUN);
XV_SIP_COND := XV_SIP_STEAM;
XV_RELIEF := OVERPRESSURE_TRIP;
PUMP_FEED_RUN := ESTOP_OK AND (CMD_PROD_RUN OR CMD_CIP_RUN) AND (NOT OVERPRESSURE_TRIP);
LYO_DOOR_UNLOCK := DOOR_OPEN_CMD AND (NOT LYO_VACUUM_ACTIVE);
ALARM_INTERLOCK := OVERPRESSURE_TRIP;
PUMP_SPEED_PCT := 50.0;
END_PROGRAM
"""


# ---------------------------------------------------------------------------
# Sanitary Piping Manifold & Graph Reachability
# ---------------------------------------------------------------------------


class SanitaryValveMatrix:
    """Graph model of the hygienic downstream bioprocess piping & mixproof valve manifold."""

    def __init__(
        self,
        nodes: Sequence[PipingNode],
        valves: Sequence[MixproofValveEdge],
    ) -> None:
        self.nodes: Dict[str, PipingNode] = {n.node_id: n for n in nodes}
        self.valves: List[MixproofValveEdge] = list(valves)

    def find_open_path(
        self,
        source_id: str,
        target_ids: Set[str],
        valve_states: Dict[str, bool],
    ) -> Optional[Tuple[str, ...]]:
        """Run BFS over currently open valves to detect any fluid path from source to targets."""
        if source_id not in self.nodes:
            return None
        adj: Dict[str, List[Tuple[str, str]]] = {nid: [] for nid in self.nodes}
        for edge in self.valves:
            if valve_states.get(edge.valve_tag, False):
                adj[edge.node_a].append((edge.node_b, edge.valve_tag))
                adj[edge.node_b].append((edge.node_a, edge.valve_tag))

        visited: Set[str] = {source_id}
        queue: deque[Tuple[str, Tuple[str, ...]]] = deque([(source_id, (source_id,))])
        while queue:
            curr, path = queue.popleft()
            if curr in target_ids:
                return path
            for nxt, vtag in adj[curr]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, path + (f"--[{vtag}]-->", nxt)))
        return None


def build_default_valve_matrix() -> SanitaryValveMatrix:
    """Build the standard Elutria downstream sanitary piping & mixproof valve manifold."""
    nodes = [
        PipingNode("MAB_FEED", FluidClass.PRODUCT),
        PipingNode("NAOH_CIP_1M", FluidClass.CIP_CHEMICAL),
        PipingNode("CLEAN_STEAM_121C", FluidClass.SIP_STEAM),
        PipingNode("SKID_MANIFOLD", FluidClass.PROCESS_UNIT),
        PipingNode("STERILE_POOL", FluidClass.PRODUCT),
        PipingNode("DRAIN_WASTE", FluidClass.WASTE_DRAIN),
        PipingNode("RELIEF_HEADER", FluidClass.WASTE_DRAIN),
    ]
    valves = [
        MixproofValveEdge("XV_PROD_IN", "MAB_FEED", "SKID_MANIFOLD"),
        MixproofValveEdge("XV_PROD_OUT", "SKID_MANIFOLD", "STERILE_POOL"),
        MixproofValveEdge("XV_CIP_IN", "NAOH_CIP_1M", "SKID_MANIFOLD"),
        MixproofValveEdge("XV_CIP_DRAIN", "SKID_MANIFOLD", "DRAIN_WASTE"),
        MixproofValveEdge("XV_SIP_STEAM", "CLEAN_STEAM_121C", "SKID_MANIFOLD"),
        MixproofValveEdge("XV_SIP_COND", "SKID_MANIFOLD", "DRAIN_WASTE"),
        MixproofValveEdge("XV_RELIEF", "SKID_MANIFOLD", "RELIEF_HEADER", is_mixproof_dbb=False),
    ]
    return SanitaryValveMatrix(nodes=nodes, valves=valves)


def build_safety_ladder_network() -> LadderNetwork:
    """Build the hardware-wired backup IEC 61131-3 Ladder Logic safety interlock rungs."""
    rungs = [
        LadderRung(
            rung_id="R01",
            description="Master Sanitary Production Permissive (SIP + Cooldown + E-Stop + No CIP/SIP)",
            branches=(
                (
                    LadderContact("ESTOP_OK"),
                    LadderContact("OVERPRESSURE_TRIP", normally_closed=True),
                    LadderContact("SIP_COMPLETE"),
                    LadderContact("TEMP_SAFE_COOLDOWN"),
                    LadderContact("CMD_PROD_RUN"),
                    LadderContact("CMD_CIP_RUN", normally_closed=True),
                    LadderContact("CMD_SIP_RUN", normally_closed=True),
                ),
            ),
            coil_tag="XV_PROD_IN",
            coil_type=CoilType.NORMAL,
        ),
        LadderRung(
            rung_id="R02",
            description="CIP Caustic Header Permissive (Mutually Exclusive with Product and Steam)",
            branches=(
                (
                    LadderContact("ESTOP_OK"),
                    LadderContact("OVERPRESSURE_TRIP", normally_closed=True),
                    LadderContact("CMD_CIP_RUN"),
                    LadderContact("CMD_PROD_RUN", normally_closed=True),
                    LadderContact("CMD_SIP_RUN", normally_closed=True),
                ),
            ),
            coil_tag="XV_CIP_IN",
            coil_type=CoilType.NORMAL,
        ),
        LadderRung(
            rung_id="R03",
            description="Overpressure Emergency Relief Valve Actuation",
            branches=((LadderContact("OVERPRESSURE_TRIP"),),),
            coil_tag="XV_RELIEF",
            coil_type=CoilType.NORMAL,
        ),
        LadderRung(
            rung_id="R04",
            description="Lyophilizer Vacuum Chamber Door Interlock Release",
            branches=(
                (
                    LadderContact("ESTOP_OK"),
                    LadderContact("DOOR_OPEN_CMD"),
                    LadderContact("LYO_VACUUM_ACTIVE", normally_closed=True),
                    LadderContact("CMD_SIP_RUN", normally_closed=True),
                ),
            ),
            coil_tag="LYO_DOOR_UNLOCK",
            coil_type=CoilType.NORMAL,
        ),
    ]
    return LadderNetwork(rungs)


# ---------------------------------------------------------------------------
# Exhaustive Formal Safety-Interlock Verifier
# ---------------------------------------------------------------------------


CRITICAL_BOOL_INPUTS: Tuple[str, ...] = (
    "ESTOP_OK",
    "CMD_PROD_RUN",
    "CMD_CIP_RUN",
    "CMD_SIP_RUN",
    "SIP_COMPLETE",
    "TEMP_SAFE_COOLDOWN",
    "OVERPRESSURE_TRIP",
    "LYO_VACUUM_ACTIVE",
    "DOOR_OPEN_CMD",
)


def verify_plc_safety_interlocks(
    st_source: str,
    matrix: Optional[SanitaryValveMatrix] = None,
    max_violations: int = 8,
) -> InterlockVerificationReport:
    """Formally verify all 512 Boolean interlock states of an IEC 61131-3 ST PLC program.

    Executes the compiled PLC AST exhaustively across :math:`2^9 = 512` input combinations
    and checks five formal hygienic & mechanical safety invariants using piping graph
    reachability plus Boolean contract assertions.
    """
    ast = compile_st_program(st_source)
    plc = PLCController(ast, scan_period_s=0.1)
    valve_matrix = matrix or build_default_valve_matrix()
    ladder = build_safety_ladder_network()

    invariants = [
        "INV1_NO_CIP_TO_PRODUCT_PATH",
        "INV2_NO_SIP_STEAM_TO_PRODUCT_PATH",
        "INV3_SIP_THERMAL_ADMISSION_GATE",
        "INV4_OVERPRESSURE_PUMP_TRIP_AND_RELIEF",
        "INV5_LYO_VACUUM_DOOR_LOCK",
    ]
    product_targets = {"MAB_FEED", "STERILE_POOL"}
    violations: List[SafetyViolation] = []
    states_checked = 0
    ladder_ok = True

    for combo in itertools.product((False, True), repeat=len(CRITICAL_BOOL_INPUTS)):
        inp = dict(zip(CRITICAL_BOOL_INPUTS, combo))
        plc.reset()
        tel = plc.scan(inp)
        out = {k: bool(v) for k, v in tel.outputs.items() if isinstance(v, bool)}
        states_checked += 1

        # Also cross-check backup Ladder Logic network against CIP/Product exclusion
        ld_out = ladder.evaluate(inp)
        if ld_out.get("XV_PROD_IN", False) and ld_out.get("XV_CIP_IN", False):
            ladder_ok = False

        if len(violations) >= max_violations:
            continue

        # Invariant 1: No open path from 1M NaOH CIP header to Product Feed or Sterile Pool
        cip_path = valve_matrix.find_open_path("NAOH_CIP_1M", product_targets, out)
        if cip_path is not None:
            violations.append(
                SafetyViolation(
                    invariant_name="INV1_NO_CIP_TO_PRODUCT_PATH",
                    input_state=inp,
                    output_state=out,
                    contamination_path=cip_path,
                    detail="Reachable piping path connects 1M NaOH CIP header to sterile product.",
                )
            )
            continue

        # Invariant 2: No open path from 121.1 degC Clean Steam SIP to Product Feed or Sterile Pool
        sip_path = valve_matrix.find_open_path("CLEAN_STEAM_121C", product_targets, out)
        if sip_path is not None:
            violations.append(
                SafetyViolation(
                    invariant_name="INV2_NO_SIP_STEAM_TO_PRODUCT_PATH",
                    input_state=inp,
                    output_state=out,
                    contamination_path=sip_path,
                    detail="Reachable piping path connects clean steam header to product stream.",
                )
            )
            continue

        # Invariant 3: Sterile product admission requires SIP_COMPLETE, COOLDOWN, ESTOP_OK
        prod_open = out.get("XV_PROD_IN", False) or out.get("XV_PROD_OUT", False)
        if prod_open and not (
            inp["ESTOP_OK"] and inp["SIP_COMPLETE"] and inp["TEMP_SAFE_COOLDOWN"]
        ):
            violations.append(
                SafetyViolation(
                    invariant_name="INV3_SIP_THERMAL_ADMISSION_GATE",
                    input_state=inp,
                    output_state=out,
                    contamination_path=("MAB_FEED", "SKID_MANIFOLD"),
                    detail="Product valve opened without verified SIP completion, cooldown, and E-Stop.",
                )
            )
            continue

        # Invariant 4: Overpressure trip MUST halt feed pump and open relief valve
        if inp["OVERPRESSURE_TRIP"] and (
            out.get("PUMP_FEED_RUN", False) or not out.get("XV_RELIEF", False)
        ):
            violations.append(
                SafetyViolation(
                    invariant_name="INV4_OVERPRESSURE_PUMP_TRIP_AND_RELIEF",
                    input_state=inp,
                    output_state=out,
                    contamination_path=("SKID_MANIFOLD", "RELIEF_HEADER"),
                    detail="Overpressure trip failed to stop feed pump or open relief valve.",
                )
            )
            continue

        # Invariant 5: Lyophilizer door cannot unlock while chamber vacuum is active
        if inp["LYO_VACUUM_ACTIVE"] and out.get("LYO_DOOR_UNLOCK", False):
            violations.append(
                SafetyViolation(
                    invariant_name="INV5_LYO_VACUUM_DOOR_LOCK",
                    input_state=inp,
                    output_state=out,
                    contamination_path=("LYO_CHAMBER",),
                    detail="Lyophilizer chamber door unlocked under active vacuum.",
                )
            )

    sample_mem = ladder.evaluate(
        {
            "ESTOP_OK": True,
            "OVERPRESSURE_TRIP": False,
            "SIP_COMPLETE": True,
            "TEMP_SAFE_COOLDOWN": True,
            "CMD_PROD_RUN": True,
            "CMD_CIP_RUN": False,
            "CMD_SIP_RUN": False,
            "DOOR_OPEN_CMD": False,
            "LYO_VACUUM_ACTIVE": True,
        }
    )
    return InterlockVerificationReport(
        program_name=ast.name,
        states_checked=states_checked,
        invariants_checked=invariants,
        all_passed=(len(violations) == 0 and ladder_ok),
        violations=violations,
        ladder_verified=ladder_ok,
        ladder_ascii=ladder.render_ascii(sample_mem),
    )
