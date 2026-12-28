"""Elutria: Continuous Biologics Downstream Purification & Sterile Lyophilization Digital Twin."""

from __future__ import annotations

from elutria.chromatography import PCCResult, simulate_pcc_carousel, solve_sma_equilibrium
from elutria.isa88_supervisory import (
    ISA88StateMachine,
    PackMLState,
    simulate_cip_cleaning,
    simulate_sip_sterilization,
)
from elutria.lyophilization import LyophilizationResult, simulate_lyophilization
from elutria.models import (
    ChromatographyConfig,
    ChromatographySpecies,
    FaultScenario,
    LyophilizationConfig,
    PlantConfig,
    TFFConfig,
    ViralReactorConfig,
    build_default_plant_config,
)
from elutria.pat_gmp import (
    ElectronicBatchRecord,
    NIPALSPLSRegressor,
    PCAMultivariateMonitor,
    evaluate_cold_chain_stability,
    serialize_sterile_vials,
    verify_merkle_proof,
)
from elutria.pipeline import PlantDigitalTwinReport, run_downstream_plant
from elutria.plc_interlocks import (
    FAULTY_CIP_CONFLICT_PROGRAM,
    SAFE_DSP_PLC_PROGRAM,
    verify_plc_safety_interlocks,
)
from elutria.plc_runtime import PLCController, compile_st_program
from elutria.qbd_calibration import (
    calibrate_lyo_cake_resistance,
    calibrate_sma_isotherm,
    map_qbd_design_space,
    run_sobol_sensitivity,
)
from elutria.tff_membrane import TFFResult, simulate_tff_ufdf, solve_donnan_equilibrium
from elutria.viral_inactivation import ViralInactivationResult, simulate_viral_inactivation

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ChromatographyConfig",
    "ChromatographySpecies",
    "ElectronicBatchRecord",
    "FAULTY_CIP_CONFLICT_PROGRAM",
    "FaultScenario",
    "ISA88StateMachine",
    "LyophilizationConfig",
    "LyophilizationResult",
    "NIPALSPLSRegressor",
    "PCAMultivariateMonitor",
    "PCCResult",
    "PLCController",
    "PackMLState",
    "PlantConfig",
    "PlantDigitalTwinReport",
    "SAFE_DSP_PLC_PROGRAM",
    "TFFConfig",
    "TFFResult",
    "ViralInactivationResult",
    "ViralReactorConfig",
    "build_default_plant_config",
    "calibrate_lyo_cake_resistance",
    "calibrate_sma_isotherm",
    "compile_st_program",
    "evaluate_cold_chain_stability",
    "map_qbd_design_space",
    "run_downstream_plant",
    "run_sobol_sensitivity",
    "serialize_sterile_vials",
    "simulate_cip_cleaning",
    "simulate_lyophilization",
    "simulate_pcc_carousel",
    "simulate_sip_sterilization",
    "simulate_tff_ufdf",
    "simulate_viral_inactivation",
    "solve_donnan_equilibrium",
    "solve_sma_equilibrium",
    "verify_merkle_proof",
    "verify_plc_safety_interlocks",
]
