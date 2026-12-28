"""Example 04: IEC 61131-3 Sanitary PLC Formal Verification, ISA-88 SIP/CIP & 21 CFR Part 11.

Compiles and formally verifies 512 Boolean interlock states of both the certified and
faulty CIP-conflict Structured Text programs, simulates SIP F0 sterilization & CIP rinse,
and demonstrates SHA-256 Merkle Electronic Batch Record tamper detection.
"""

from __future__ import annotations

from elutria.ascii_viz import render_valve_matrix_and_plc
from elutria.isa88_supervisory import (
    ISA88StateMachine,
    simulate_cip_cleaning,
    simulate_sip_sterilization,
)
from elutria.pat_gmp import ElectronicBatchRecord, verify_merkle_proof
from elutria.plc_interlocks import (
    FAULTY_CIP_CONFLICT_PROGRAM,
    SAFE_DSP_PLC_PROGRAM,
    verify_plc_safety_interlocks,
)


def main() -> None:
    print("=== EXAMPLE 04: IEC 61131-3 PLC FORMAL INTERLOCK PROOF & 21 CFR PART 11 ===")
    safe_rep = verify_plc_safety_interlocks(SAFE_DSP_PLC_PROGRAM)
    fault_rep = verify_plc_safety_interlocks(FAULTY_CIP_CONFLICT_PROGRAM)

    print(render_valve_matrix_and_plc(safe_rep))
    print("")
    print(
        f"Faulty Program Audit ({fault_rep.program_name}): "
        f"Passed={fault_rep.all_passed} | Violations={len(fault_rep.violations)}"
    )
    if fault_rep.violations:
        v0 = fault_rep.violations[0]
        print(f"  First Counterexample: {v0.invariant_name} -> {' '.join(v0.contamination_path)}")

    sip = simulate_sip_sterilization()
    cip = simulate_cip_cleaning()
    sm = ISA88StateMachine("ELUTRIA_SANITARY_DEMO")
    sm.execute_phase("UP_SIP", "OP_STEAM", "PH_F0", float(sip.times_min[-1]))
    sm.execute_phase("UP_CIP", "OP_RINSE", "PH_WFI", float(cip.times_min[-1]))
    print(
        f"\nISA-88 Final State: {sm.state.value} ({len(sm.history)} transitions) | "
        f"SIP F0={sip.f0_final_min:.1f} min | CIP Cond={cip.final_conductivity_us_cm:.2f} uS/cm"
    )

    ebr = ElectronicBatchRecord("ELU-AUDIT-04")
    ebr.append("2026-12-28T09:00:00Z", "SIP", "F0_CERT", "QA-01", "APPROVED", {"f0": sip.f0_final_min})
    ebr.append("2026-12-28T10:00:00Z", "CIP", "RINSE_CERT", "QA-01", "APPROVED", {"cond": cip.final_conductivity_us_cm})
    proof = ebr.build_merkle_proof(1)
    print(
        f"21 CFR Part 11 EBR: ChainOK={ebr.verify_chain()[0]} | "
        f"MerkleProofOK={verify_merkle_proof(proof)} | Root={ebr.merkle_root()[:24]}..."
    )


if __name__ == "__main__":
    main()
