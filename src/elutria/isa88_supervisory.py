"""ANSI/ISA-88 PackML Procedural Control, SIP/CIP State Machine & Material Genealogy.

Implements:
  1. Strict ANSI/ISA-88 / PackML 14-state procedural controller (``IDLE -> STARTING ->
     EXECUTE -> COMPLETING -> COMPLETE``, ``HOLDING/HELD``, ``STOPPING/STOPPED``,
     ``ABORTING/ABORTED``) with formal transition validation and hierarchical
     ``Procedure -> UnitProcedure -> Operation -> Phase`` execution audit trails.
  2. Physical **Steam-In-Place (SIP)** sterilization simulator integrating thermal
     lethality :math:`F_0 = \\int 10^{(T_{\\text{cold}}(t) - 121.1) / 10} \\, dt` across
     cold-spot thermocouple probes and verifying cooldown below 40 degC.
  3. Physical **Clean-In-Place (CIP)** caustic wash and WFI rinse simulator verifying
     final rinse conductivity (<= 1.3 uS/cm) and Total Organic Carbon (TOC <= 500 ppb).
  4. Continuous-to-batch **Material Parcel Genealogy Tracker** mapping residence-time
     parcels from continuous PCC/VI/TFF streams to discrete sterile lyophilized vial ranges.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Dict, List, Set, Tuple

import numpy as np


class PackMLState(str, Enum):
    """Standard ANSI/ISA-88 / PackML unit-mode procedural states."""

    IDLE = "IDLE"
    STARTING = "STARTING"
    EXECUTE = "EXECUTE"
    COMPLETING = "COMPLETING"
    COMPLETE = "COMPLETE"
    HOLDING = "HOLDING"
    HELD = "HELD"
    UNHOLDING = "UNHOLDING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    ABORTING = "ABORTING"
    ABORTED = "ABORTED"
    CLEARING = "CLEARING"
    RESETTING = "RESETTING"


# Valid PackML state transitions (every state except ABORTED/ABORTING can escalate to ABORTING)
PACKML_TRANSITIONS: Dict[PackMLState, Set[PackMLState]] = {
    PackMLState.IDLE: {PackMLState.STARTING, PackMLState.STOPPING, PackMLState.ABORTING},
    PackMLState.STARTING: {PackMLState.EXECUTE, PackMLState.STOPPING, PackMLState.ABORTING},
    PackMLState.EXECUTE: {
        PackMLState.COMPLETING,
        PackMLState.HOLDING,
        PackMLState.STOPPING,
        PackMLState.ABORTING,
    },
    PackMLState.COMPLETING: {PackMLState.COMPLETE, PackMLState.STOPPING, PackMLState.ABORTING},
    PackMLState.COMPLETE: {PackMLState.RESETTING, PackMLState.STOPPING, PackMLState.ABORTING},
    PackMLState.HOLDING: {PackMLState.HELD, PackMLState.STOPPING, PackMLState.ABORTING},
    PackMLState.HELD: {PackMLState.UNHOLDING, PackMLState.STOPPING, PackMLState.ABORTING},
    PackMLState.UNHOLDING: {PackMLState.EXECUTE, PackMLState.STOPPING, PackMLState.ABORTING},
    PackMLState.STOPPING: {PackMLState.STOPPED, PackMLState.ABORTING},
    PackMLState.STOPPED: {PackMLState.RESETTING, PackMLState.ABORTING},
    PackMLState.ABORTING: {PackMLState.ABORTED},
    PackMLState.ABORTED: {PackMLState.CLEARING},
    PackMLState.CLEARING: {PackMLState.STOPPED, PackMLState.ABORTING},
    PackMLState.RESETTING: {PackMLState.IDLE, PackMLState.STOPPING, PackMLState.ABORTING},
}


@dataclass(frozen=True)
class StateTransitionEvent:
    """Auditable ISA-88 state machine transition record."""

    timestamp_min: float
    from_state: PackMLState
    to_state: PackMLState
    unit_procedure: str
    operation: str
    phase: str
    reason: str


@dataclass(frozen=True)
class SIPResult:
    """Steam-In-Place sterilization lethality (F0) and cooldown verification telemetry."""

    times_min: np.ndarray
    cold_spot_temp_c: np.ndarray
    f0_cumulative_min: np.ndarray
    f0_final_min: float
    peak_temp_c: float
    final_cooldown_temp_c: float
    sterility_certified: bool
    cooldown_certified: bool


@dataclass(frozen=True)
class CIPResult:
    """Clean-In-Place caustic wash and WFI rinse verification telemetry."""

    times_min: np.ndarray
    conductivity_us_cm: np.ndarray
    toc_ppb: np.ndarray
    final_conductivity_us_cm: float
    final_toc_ppb: float
    cip_verified: bool


@dataclass(frozen=True)
class MaterialParcel:
    """Traceable material parcel linking continuous DSP time windows to sterile vial IDs."""

    parcel_id: str
    pcc_cycle: int
    pcc_elute_window_min: Tuple[float, float]
    vi_exit_window_min: Tuple[float, float]
    tff_pool_id: str
    vial_serial_start: int
    vial_serial_end: int
    mab_mass_g: float
    quality_status: str


class ISA88StateMachine:
    """Strict ANSI/ISA-88 / PackML procedural batch supervisor."""

    def __init__(self, procedure_name: str = "MAB_CONTINUOUS_DSP_LYO") -> None:
        self.procedure_name = procedure_name
        self.state: PackMLState = PackMLState.IDLE
        self.history: List[StateTransitionEvent] = []
        self._clock_min: float = 0.0

    def transition(
        self,
        target: PackMLState,
        unit_procedure: str,
        operation: str,
        phase: str,
        reason: str = "NORMAL_STEP",
        dt_min: float = 0.5,
    ) -> None:
        """Execute a validated PackML state transition and append to the audit log."""
        allowed = PACKML_TRANSITIONS.get(self.state, set())
        if target not in allowed:
            raise ValueError(
                f"Illegal ISA-88 transition {self.state.value} -> {target.value} "
                f"(allowed: {[s.value for s in sorted(allowed, key=lambda x: x.value)]})"
            )
        prev = self.state
        self.state = target
        self._clock_min += max(dt_min, 0.0)
        self.history.append(
            StateTransitionEvent(
                timestamp_min=self._clock_min,
                from_state=prev,
                to_state=target,
                unit_procedure=unit_procedure,
                operation=operation,
                phase=phase,
                reason=reason,
            )
        )

    def execute_phase(
        self,
        unit_procedure: str,
        operation: str,
        phase: str,
        duration_min: float,
        abort_reason: str = "",
    ) -> bool:
        """Run one ISA-88 phase from IDLE through COMPLETE, or escalate cleanly to ABORTED."""
        if self.state == PackMLState.COMPLETE:
            self.transition(PackMLState.RESETTING, unit_procedure, operation, phase, "RESET_NEXT", 0.2)
            self.transition(PackMLState.IDLE, unit_procedure, operation, phase, "READY", 0.2)

        self.transition(PackMLState.STARTING, unit_procedure, operation, phase, "START_PHASE", 0.3)
        self.transition(PackMLState.EXECUTE, unit_procedure, operation, phase, "RUNNING", 0.2)
        if abort_reason:
            self.transition(
                PackMLState.ABORTING,
                unit_procedure,
                operation,
                phase,
                abort_reason,
                max(duration_min * 0.2, 0.5),
            )
            self.transition(
                PackMLState.ABORTED,
                unit_procedure,
                operation,
                phase,
                "SAFE_STATE_REACHED",
                0.5,
            )
            return False

        self.transition(
            PackMLState.COMPLETING,
            unit_procedure,
            operation,
            phase,
            "PHASE_DONE",
            duration_min,
        )
        self.transition(PackMLState.COMPLETE, unit_procedure, operation, phase, "VERIFIED", 0.2)
        return True


def simulate_sip_sterilization(
    hold_temp_c: float = 122.2,
    hold_duration_min: float = 22.0,
    z_value_c: float = 10.0,
    t_ref_c: float = 121.1,
    f0_required_min: float = 15.0,
    dt_min: float = 0.5,
) -> SIPResult:
    """Simulate clean-steam SIP cycle and compute exact cold-spot thermal lethality :math:`F_0`.

    Thermal lethality integral:

    .. math::
        F_0 = \\int_{0}^{t_{\\text{end}}} 10^{(T_{\\text{cold}}(t) - 121.1) / z} \\, dt
    """
    heatup_min = 12.0
    cooldown_min = 18.0
    total_min = heatup_min + hold_duration_min + cooldown_min
    n_steps = max(10, int(round(total_min / dt_min)))
    times = np.linspace(0.0, total_min, n_steps + 1)
    temps = np.zeros_like(times)

    t_ambient = 24.0
    for i, t in enumerate(times):
        if t <= heatup_min:
            # Sigmoidal heat-up at cold spot
            frac = 1.0 - math.exp(-3.4 * (t / heatup_min))
            norm = 1.0 - math.exp(-3.4)
            temps[i] = t_ambient + (hold_temp_c - t_ambient) * (frac / norm)
        elif t <= heatup_min + hold_duration_min:
            temps[i] = hold_temp_c
        else:
            dt_cool = t - (heatup_min + hold_duration_min)
            temps[i] = t_ambient + (hold_temp_c - t_ambient) * math.exp(-0.145 * dt_cool)

    # Accumulate lethal rate strictly above 100 degC per PDA TR-1 convention
    lethal_rate = np.where(temps >= 100.0, np.power(10.0, (temps - t_ref_c) / z_value_c), 0.0)
    f0_cum = np.zeros_like(times)
    f0_cum[1:] = np.cumsum(0.5 * (lethal_rate[:-1] + lethal_rate[1:]) * np.diff(times))

    f0_final = float(f0_cum[-1])
    final_temp = float(temps[-1])
    return SIPResult(
        times_min=times,
        cold_spot_temp_c=temps,
        f0_cumulative_min=f0_cum,
        f0_final_min=f0_final,
        peak_temp_c=float(np.max(temps)),
        final_cooldown_temp_c=final_temp,
        sterility_certified=(f0_final >= f0_required_min),
        cooldown_certified=(final_temp < 40.0),
    )


def simulate_cip_cleaning(
    caustic_wash_min: float = 20.0,
    wfi_rinse_min: float = 25.0,
    dt_min: float = 0.5,
) -> CIPResult:
    """Simulate 1M NaOH CIP wash and WFI rinse decay to USP <645> conductivity & TOC specs."""
    total_min = caustic_wash_min + wfi_rinse_min
    n_steps = max(10, int(round(total_min / dt_min)))
    times = np.linspace(0.0, total_min, n_steps + 1)
    cond = np.zeros_like(times)
    toc = np.zeros_like(times)

    for i, t in enumerate(times):
        if t <= caustic_wash_min:
            # 1M NaOH high conductivity plateau (~180,000 uS/cm) removing organic residue
            cond[i] = 180000.0
            toc[i] = 45000.0 * math.exp(-0.14 * t) + 1200.0
        else:
            dt_r = t - caustic_wash_min
            # Exponential WFI plug/CSTR rinse washout down to USP <645> WFI baseline (~0.85 uS/cm)
            cond[i] = 0.85 + 180000.0 * math.exp(-0.56 * dt_r)
            toc[i] = 65.0 + 3800.0 * math.exp(-0.24 * dt_r)

    final_cond = float(cond[-1])
    final_toc = float(toc[-1])
    return CIPResult(
        times_min=times,
        conductivity_us_cm=cond,
        toc_ppb=toc,
        final_conductivity_us_cm=final_cond,
        final_toc_ppb=final_toc,
        cip_verified=(final_cond <= 1.3 and final_toc <= 500.0),
    )


def build_material_genealogy(
    batch_id: str,
    n_pcc_cycles: int,
    pcc_duration_min: float,
    vi_tau_min: float,
    total_vials: int,
    total_mab_g: float,
    quality_ok: bool,
) -> List[MaterialParcel]:
    """Construct continuous-to-batch material parcel genealogy linking PCC cycles to sterile vials."""
    n_parcels = max(1, n_pcc_cycles)
    cycle_len = pcc_duration_min / float(n_parcels)
    vials_per_parcel = total_vials // n_parcels
    mass_per_parcel = total_mab_g / float(n_parcels)

    parcels: List[MaterialParcel] = []
    for k in range(n_parcels):
        p_start = k * cycle_len
        p_end = (k + 1) * cycle_len
        v_start = k * vials_per_parcel + 1
        v_end = total_vials if k == n_parcels - 1 else (k + 1) * vials_per_parcel
        parcels.append(
            MaterialParcel(
                parcel_id=f"{batch_id}-P{k + 1:02d}",
                pcc_cycle=k + 1,
                pcc_elute_window_min=(round(p_start, 2), round(p_end, 2)),
                vi_exit_window_min=(round(p_start + vi_tau_min, 2), round(p_end + vi_tau_min, 2)),
                tff_pool_id=f"{batch_id}-UFDF-01",
                vial_serial_start=v_start,
                vial_serial_end=v_end,
                mab_mass_g=mass_per_parcel,
                quality_status="RELEASE_ELIGIBLE" if quality_ok else "QUARANTINED",
            )
        )
    return parcels
