# Elutria

[![CI](https://github.com/ZengLLQ/elutria/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengLLQ/elutria/actions/workflows/ci.yml)
![Version](https://img.shields.io/badge/version-0.1.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Domain](https://img.shields.io/badge/domain-Biologics%20DSP%20%26%20GMP%20Automation-teal)

**Elutria** is a continuous biologics downstream purification and sterile lyophilization digital twin integrating coupled first-principles transport PDEs, receding-horizon Model Predictive Control (MPC), formal IEC 61131-3 Programmable Logic Controller (PLC) sanitary valve-matrix safety verification, ANSI/ISA-88 procedural orchestration, multivariate Process Analytical Technology (PAT), and FDA 21 CFR Part 11 cryptographic batch traceability.

---

## Table of Contents

1. [Executive Scientific & Engineering Overview](#1-executive-scientific--engineering-overview)
2. [System Architecture & Execution Flow](#2-system-architecture--execution-flow)
3. [Mathematical, Physical & Control Formulations](#3-mathematical-physical--control-formulations)
4. [Subsystem-by-Subsystem Breakdown](#4-subsystem-by-subsystem-breakdown)
5. [Installation & Quick Start](#5-installation--quick-start)
6. [CLI Reference & Python SDK Walkthroughs](#6-cli-reference--python-sdk-walkthroughs)
7. [Quantitative Benchmarks, Conservation Laws & Calibration](#7-quantitative-benchmarks-conservation-laws--calibration)
8. [7-Bit ASCII Visualization Output Samples](#8-7-bit-ascii-visualization-output-samples)
9. [Architectural Trade-Offs, Assumptions & Regulatory Disclaimers](#9-architectural-trade-offs-assumptions--regulatory-disclaimers)

---

## 1. Executive Scientific & Engineering Overview

Modern monoclonal antibody (mAb) biomanufacturing is transitioning from disconnected batch stainless-steel trains toward integrated **continuous downstream purification (DSP)** and **Model Predictive Control (MPC)** sterile formulation. Designing, qualifying, and releasing a continuous biologics train requires coupling phenomena across six distinct engineering disciplines:

1. **Multi-Column Periodic Counter-Current (PCC) Chromatography**: Finite-volume TVD Transport-Dispersive Model (TDM) + Linear Driving Force (LDF) + multi-component competitive Steric Mass Action (SMA) PDEs separating mAb monomer, Host Cell Proteins (HCP), and High-Molecular-Weight (HMW) aggregates across three synchronized carousel columns.
2. **Continuous Helical-Coil Low-pH Viral Inactivation**: Exact tri-protic citrate/Tris Henderson-Hasselbalch electroneutrality titration paired with Dean-vortex coiled-flow axial dispersion (Crank-Nicolson implicit tridiagonal PDE) and biphasic Weibull segregated-flow retroviral Log Reduction Value (LRV) certification.
3. **Tangential Flow Filtration (TFF / UFDF) & Donnan Equilibrium**: Self-consistent stagnant-film concentration polarization, third-order virial osmotic pressure, Ross-Minton exponential antibody viscosity, dynamic fouling resistance, and exact electrostatic Donnan buffer exclusion (`UF1 -> DF -> UF2`).
4. **Sterile Vial Lyophilization (Freeze-Drying) & Shelf-MPC**: 1D moving-boundary Stefan ice-sublimation model with pressure-dependent vial heat transfer $K_v(P_{\text{ch}})$, Knudsen dried-cake vapor resistance $R_p(L_d)$, Gordon-Taylor amorphous glass-transition guard $T_g(w)$, receding-horizon collapse-safe shelf-temperature MPC, and Arrhenius secondary bound-water desorption.
5. **Hygienic Skid Automation & Formal Safety Verification**: Full IEC 61131-3 Structured Text (ST) lexer/parser/AST compiler, standard timers/counters/latches/anti-windup PID blocks, hardware-wired Ladder Logic (LD) network evaluator, deterministic `OB1` scan runtime, and exhaustive $2^9 = 512$-state graph-reachability formal verification of double-block-and-bleed (DBB) sanitary mixproof valves under ANSI/ISA-88 PackML supervision.
6. **PAT Real-Time Release Testing (RTRT), 21 CFR Part 11 & ICH Q8/Q1A Compliance**: Inline dual-UV + Raman NNLS spectral deconvolution, SVD PCA Hotelling $T^2$ & Jackson-Mudholkar $Q$-SPE fault detection, NIPALS PLS CQA prediction, SHA-256 hash-chained & binary Merkle-tree Electronic Batch Records (EBR), DSCSA GS1 GTIN-14/SGTIN-96 sterile vial serialization, Haynes Mean Kinetic Temperature (MKT) Arrhenius stability forecasting, Saltelli-Jansen Sobol global sensitivity, and ICH Q8 QbD 2D Design Space mapping.

---

## 2. System Architecture & Execution Flow

### 2.1 End-to-End Biologics Downstream Plant & Control Topology

```mermaid
flowchart LR
    subgraph Automation["Sanitary PLC & ISA-88 Supervisory Layer"]
        PLC["IEC 61131-3 ST Compiler<br/>& Ladder Logic Runtime"]
        VER["Formal 512-State Mixproof<br/>Valve-Matrix Verifier"]
        ISA["ANSI/ISA-88 PackML<br/>SIP F0 & CIP Supervisor"]
        PLC --> VER --> ISA
    end

    subgraph DSP["Continuous Biologics Downstream Physics Train"]
        PCC["3-Column PCC Capture<br/>TDM-LDF-SMA PDEs"]
        VI["Helical Low-pH Viral Inact.<br/>Titration + Crank-Nicolson RTD"]
        TFF["TFF UF1/DF/UF2 Skid<br/>Polarization + Donnan Shift"]
        LYO["Sterile Lyophilizer<br/>Stefan Moving-Front + Shelf MPC"]
        PCC -->|"Elution Cut<br/>(mAb, HCP, HMW)"| VI
        VI -->|"Neutralized Pool<br/>(LRV >= 4.0)"| TFF
        TFF -->|"115 g/L mAb<br/>Histidine Buffer"| LYO
    end

    subgraph GMP["PAT, QbD & 21 CFR Part 11 Release Layer"]
        PAT["UV280/UV300 + Raman<br/>PCA T2/Q-SPE & NIPALS PLS"]
        EBR["21 CFR Part 11 EBR<br/>SHA-256 Chain + Merkle Root"]
        DSCSA["DSCSA SGTIN-96 Vials<br/>& ICH Q1A Cold-Chain Stability"]
        QBD["ICH Q8 QbD Design Space<br/>& Saltelli-Sobol Sensitivity"]
    end

    ISA --> PCC
    ISA --> VI
    ISA --> TFF
    ISA --> LYO
    DSP --> PAT
    PAT --> EBR
    VER --> EBR
    ISA --> EBR
    LYO --> DSCSA
    DSP -.->|"CPP/CQA Calib."| QBD
```

### 2.2 ANSI/ISA-88 PackML Procedural State Machine & Interlock Escalation

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> STARTING: Start Phase
    STARTING --> EXECUTE: Permissives OK
    EXECUTE --> COMPLETING: Target Reached
    COMPLETING --> COMPLETE: CQA Verified
    COMPLETE --> RESETTING: Next Unit Op
    RESETTING --> IDLE: Ready

    EXECUTE --> HOLDING: Operator Hold
    HOLDING --> HELD
    HELD --> UNHOLDING
    UNHOLDING --> EXECUTE

    IDLE --> ABORTING: PLC Interlock Trip
    STARTING --> ABORTING: Valve Conflict / E-Stop
    EXECUTE --> ABORTING: Overpressure / Collapse
    ABORTING --> ABORTED: Safe State Latched
    ABORTED --> CLEARING: QA Clearance
    CLEARING --> STOPPED
    STOPPED --> RESETTING
```

### 2.3 Package Module Dependency Map (`src/elutria/`)

```mermaid
flowchart TD
    M["models.py<br/>Dataclasses, Constants, Fault Presets"]
    C["chromatography.py<br/>3-Col PCC TDM-SMA PDE"]
    V["viral_inactivation.py<br/>Titration & Crank-Nicolson RTD"]
    T["tff_membrane.py<br/>Film Polarization & Donnan"]
    L["lyophilization.py<br/>Stefan Sublimation & MPC"]
    PR["plc_runtime.py<br/>IEC 61131-3 ST/LD & OB1"]
    PI["plc_interlocks.py<br/>Valve-Matrix Formal Verifier"]
    IS["isa88_supervisory.py<br/>PackML, SIP F0, CIP, Genealogy"]
    PG["pat_gmp.py<br/>PCA/PLS, 21CFR11 Merkle, DSCSA, MKT"]
    QB["qbd_calibration.py<br/>TRF Calibration, Sobol, ICH Q8"]
    PL["pipeline.py<br/>Integrated Plant Orchestrator"]
    VZ["ascii_viz.py<br/>Pure 7-Bit ASCII Renderer"]
    CL["cli.py / __main__.py<br/>7-Subcommand CLI"]

    M --> C & V & T & L & PG & PL
    PR --> PI
    C & V & T & L --> QB
    C & V & T & L & PI & IS & PG --> PL
    C & V & T & L & PI & PG & QB & PL --> VZ
    VZ & PL & QB & PI --> CL
```

---

## 3. Mathematical, Physical & Control Formulations

### 3.1 Three-Column PCC Chromatography (TDM-LDF-SMA PDEs)

Each column axial coordinate $z \in [0, L]$ is discretized into $N_z$ conservative finite-volume cells. For every species $i \in \{\text{mAb}, \text{HCP}, \text{HMW}\}$ and mobile-phase salt/pH modifier $I(z, t)$, the **Transport-Dispersive Model (TDM)** coupled to **Linear Driving Force (LDF)** solid-phase transfer obeys:

$$\frac{\partial C_i}{\partial t} + u \frac{\partial C_i}{\partial z} = D_{\text{ax}} \frac{\partial^2 C_i}{\partial z^2} - \frac{1 - \varepsilon_t}{\varepsilon_t} \frac{\partial q_i}{\partial t}, \qquad \frac{\partial q_i}{\partial t} = k_{\text{LDF},i} \left( q_i^{\text{eq}}(\mathbf{C}, I) - q_i \right)$$

where $D_{\text{ax}} = u L / \text{Pe}_{\text{ax}}$. Competitive multi-component **Steric Mass Action (SMA)** equilibrium reduces to a strictly monotonic scalar equation in the dimensionless free-ligand fraction $\theta = \bar{q}_0 / \Lambda_{\text{eff}} \in (0, 1]$:

$$\theta + \sum_{k} \frac{\nu_k + \sigma_k}{\Lambda_{\text{norm}}} K_{a,k} C_k \left(\frac{I_{\text{ref}}}{I}\right)^{\nu_k} \theta^{\nu_k} = 1, \qquad q_i^{\text{eq}} = \frac{\Lambda_{\text{eff}}}{\Lambda_{\text{norm}}} K_{a,i} C_i \left(\frac{I_{\text{ref}}}{I}\right)^{\nu_i} \theta^{\nu_i}$$

Solved simultaneously across all spatial cells via bracket-safeguarded vectorized Newton-Raphson to $< 10^{-11}$ residual. Spatial fluxes use 2nd-order MUSCL reconstruction with the **van Leer TVD limiter** $\phi(r) = (r + |r|)/(1 + |r|)$ and exact Danckwerts boundary conditions ($F_{-1/2} = u C_{\text{in}}$, $F_{N-1/2} = u C_{N-1}$), integrated by CFL-adaptive SSP-RK2 (Heun) steps that conserve discrete species mass to floating-point precision ($< 10^{-4}\%$).

### 3.2 Continuous Helical-Coil Viral Inactivation (Titration & Crank-Nicolson RTD)

Inline acidification and Tris neutralization solve the exact aqueous **electroneutrality balance** across tri-protic citric acid ($\text{p}K_a = 3.13, 4.76, 6.40$), Tris ($\text{p}K_a(T) = 8.07 - 0.028(T - 20)$), water autoprotolysis ($K_w = 10^{-14}$), and strong ions ($\text{Na}^+, \text{Cl}^-$):

$$[\text{H}^+] + [\text{Na}^+] + C_{\text{Tris}} \frac{[\text{H}^+]}{[\text{H}^+] + K_{a,\text{Tris}}} - \frac{K_w}{[\text{H}^+]} - [\text{Cl}^-] - C_{\text{Cit}} \sum_{m=1}^{3} m \, \alpha_m([\text{H}^+]) = 0$$

Helical coil curvature suppresses laminar Taylor dispersion via secondary **Dean vortices** ($\text{De} = \text{Re}\sqrt{d/D_c}$). The dimensionless closed-vessel Danckwerts axial-dispersion PDE:

$$\frac{\partial E}{\partial \theta} + \frac{\partial E}{\partial \xi} = \frac{1}{\text{Pe}} \frac{\partial^2 E}{\partial \xi^2}, \qquad \xi \in [0, 1]$$

is integrated with an implicit **Crank-Nicolson tridiagonal solver** (`scipy.linalg.solve_banded`). Segregated-flow retroviral survival convolves biphasic first-order + Weibull resistant kinetics over $E(t)$:

$$S(t) = (1 - f_r) e^{-k_{\text{eff}}(\text{pH}, T) t} + f_r e^{-(k_{\text{slow}} t)^\beta}, \qquad \text{LRV}_{\text{seg}} = -\log_{10} \int_0^\infty S(t) E(t) \, dt$$

Regulatory compliance additionally certifies the conservative minimum residence time $t_{\min} = F^{-1}(0.005)$ satisfies $\text{LRV}(t_{\min}) \ge 4.0$.

### 3.3 Tangential Flow Filtration (TFF / UFDF) & Donnan Electrostatic Exclusion

At every step of `UF1 -> DF -> UF2`, transmembrane flux $J_v$ is solved self-consistently against stagnant-film concentration polarization ($C_w = C_b \exp(J_v / k_m)$), 3rd-order virial osmotic pressure $\Pi(C)$, and Ross-Minton concentration-dependent antibody viscosity $\mu(C)$:

$$J_v = \frac{\Delta P_{\text{TMP}} - \sigma \left[\Pi(C_w) - \Pi(C_p)\right]}{\mu(C_w)(R_m + R_f(t))}, \qquad \Pi(C) = R T \left(\frac{C}{M_w} + B_2 C^2 + B_3 C^3\right), \qquad \mu(C) = \mu_0 \exp\!\left(\frac{[\eta] C}{1 - k_M [\eta] C}\right)$$

Electrostatic **Donnan equilibrium** across the semipermeable membrane with mAb macro-ion valence density $\rho_p = z_p C_p / M_w$ yields the exact cation partition factor $\lambda_D$ and retentate pH shift:

$$\lambda_D = \frac{[\text{His}^+]_r}{[\text{His}^+]_p} = \frac{[\text{Na}^+]_r}{[\text{Na}^+]_p} = \frac{[\text{Cl}^-]_p}{[\text{Cl}^-]_r} = \frac{-\rho_p + \sqrt{\rho_p^2 + 4 I_p^2}}{2 I_p}, \qquad \Delta \text{pH}_{\text{Donnan}} = -\log_{10}(\lambda_D)$$

### 3.4 Sterile Lyophilization Stefan Sublimation & Receding-Horizon Shelf-MPC

Primary ice sublimation tracks the moving interface $L_d(t) \in [0, L_0]$ by coupling pressure-dependent vial heat transfer $K_v(P_{\text{ch}}) = K_c + K_p P_{\text{ch}} / (1 + K_d P_{\text{ch}})$, conduction through frozen ice $L_{\text{ice}} = L_0 - L_d$, Clausius-Clapeyron vapor pressure $P_i(T_i)$, and Knudsen dried-cake resistance $R_p(L_d) = R_{p0} + A_1 L_d / (1 + A_2 L_d)$:

$$\dot{Q} = U_{\text{eff}}(L_{\text{ice}}, P_{\text{ch}}) (T_s - T_i) = \Delta H_{\text{sub}} A_p \frac{P_i(T_i) - P_{\text{ch}}}{R_p(L_d)}, \qquad \frac{d L_d}{dt} = \frac{\dot{m}_{\text{sub}}}{\rho_{\text{ice}}(1 - \phi_s) A_p}$$

Receding-horizon **Shelf-Temperature MPC** maximizes sublimation rate subject to ramp-rate limits and strict lookahead collapse safety $\max_{h=1..H_p} T_b(k+h) \le T_c - \Delta T_{\text{margin}}$. Secondary drying integrates Arrhenius desorption $\frac{dw}{dt} = -k_{d0} e^{-E_a / (R T_p)} (w - w_{\text{eq}})$ while staying below the **Gordon-Taylor** glass transition curve $T_g(w)$.

### 3.5 Formal Sanitary Valve-Matrix Verification, PAT MSPC & 21 CFR Part 11

- **Formal PLC Safety Verification**: Exhaustively evaluates all $2^9 = 512$ Boolean interlock states of the compiled IEC 61131-3 ST AST and executes BFS piping reachability to prove $\text{Path}(\text{NAOH\_CIP\_1M} \leadsto \{\text{MAB\_FEED}, \text{STERILE\_POOL}\}) = \emptyset$, $\text{Path}(\text{CLEAN\_STEAM\_121C} \leadsto \{\text{MAB\_FEED}, \text{STERILE\_POOL}\}) = \emptyset$, SIP thermal admission gating, overpressure pump trip + relief actuation, and lyophilizer vacuum-door locking.
- **SIP Thermal Lethality**: $F_0 = \int_{T \ge 100^\circ\text{C}} 10^{(T_{\text{cold}}(t) - 121.1)/10}\,dt \ge 15.0\text{ min}$.
- **PAT Multivariate SPC**: Hotelling $T^2_i = \mathbf{t}_i^\top \mathbf{\Lambda}^{-1} \mathbf{t}_i$ against exact $F_{k, n-k; 1-\alpha}$ UCL and SPE $Q_i = \|\mathbf{z}_i - \hat{\mathbf{z}}_i\|_2^2$ against Jackson-Mudholkar $\chi^2$ UCL.
- **21 CFR Part 11 Merkle EBR**: Each signed entry hashes $h_k = \text{SHA256}(\text{canonical\_json}(e_k \| h_{k-1}))$, aggregated into a binary SHA-256 Merkle root with $O(\log N)$ inclusion proofs.
- **ICH Q1A Haynes MKT**: $T_K = \frac{\Delta H / R}{-\ln\!\left(\sum w_i e^{-\Delta H / (R T_i)} / \sum w_i\right)}$.

---

## 4. Subsystem-by-Subsystem Breakdown

| Module | Core Classes / Functions | Engineering Responsibility & Key Invariants |
|---|---|---|
| `elutria.models` | `ChromatographyConfig`, `ViralReactorConfig`, `TFFConfig`, `LyophilizationConfig`, `PlantConfig`, `FaultScenario` | Strictly typed SI parameter schemas, invariant boundary validators, fault-injection presets, JSON-safe recursive serializer. |
| `elutria.chromatography` | `solve_sma_equilibrium`, `step_column_pde`, `simulate_single_column_breakthrough`, `simulate_pcc_carousel` | 3-column PCC finite-volume van Leer TVD TDM-LDF-SMA PDE engine with UV280/UV300 peak cutting and exact discrete mass conservation ($< 10^{-4}\%$). |
| `elutria.viral_inactivation` | `solve_inline_titration`, `compute_helical_hydrodynamics`, `solve_axial_dispersion_rtd`, `simulate_viral_inactivation` | Tri-protic citrate/Tris electroneutrality root-finder ($< 10^{-12}\text{ M}$), Dean-vortex dispersion, Crank-Nicolson tridiagonal RTD, and biphasic LRV compliance. |
| `elutria.tff_membrane` | `solve_concentration_polarization`, `solve_donnan_equilibrium`, `simulate_tff_ufdf` | Coupled stagnant-film polarization + virial osmosis + Ross-Minton viscosity + Donnan ion exclusion across `UF1 -> DF -> UF2` ($< 10^{-10}$ flux residual). |
| `elutria.lyophilization` | `solve_stefan_thermal_balance`, `compute_mpc_shelf_setpoint`, `gordon_taylor_tg_c`, `simulate_lyophilization` | Moving-boundary Stefan sublimation, Knudsen $R_p(L_d)$, receding-horizon collapse-safe shelf MPC, Pirani endpoint detection, secondary Arrhenius desorption. |
| `elutria.plc_runtime` | `tokenize_st`, `STParser`, `compile_st_program`, `PLCController`, `LadderNetwork`, `TimerBlock`, `DiscretePIDBlock` | Complete IEC 61131-3 ST compiler (`IF/ELSIF`, `CASE`, `FOR`, `WHILE`, `TON/TOF/TP`, `CTU/CTD`, `SR/RS`, anti-windup `PID`), Ladder Logic evaluator, and `OB1` watchdog runtime. |
| `elutria.plc_interlocks` | `SanitaryValveMatrix`, `verify_plc_safety_interlocks`, `SAFE_DSP_PLC_PROGRAM`, `FAULTY_CIP_CONFLICT_PROGRAM` | Formal $2^9 = 512$-state exhaustive PLC safety verifier using piping graph BFS reachability to prove zero CIP/SIP-to-product paths or emit counterexample witnesses. |
| `elutria.isa88_supervisory` | `ISA88StateMachine`, `PackMLState`, `simulate_sip_sterilization`, `simulate_cip_cleaning`, `build_material_genealogy` | Strict 14-state ANSI/ISA-88 PackML supervisor, SIP $F_0$ lethality & cooldown simulator, CIP conductivity/TOC verifier, and continuous-to-vial parcel genealogy. |
| `elutria.pat_gmp` | `deconvolve_inline_spectrum`, `PCAMultivariateMonitor`, `NIPALSPLSRegressor`, `ElectronicBatchRecord`, `serialize_sterile_vials`, `evaluate_cold_chain_stability` | NNLS UV/Raman optical soft-sensor, PCA $T^2$/$Q$-SPE fault isolation, NIPALS PLS RTRT, 21 CFR Part 11 SHA-256 hash chain + Merkle proofs, GS1 GTIN-14/SGTIN-96 serialization, Haynes MKT stability. |
| `elutria.qbd_calibration` | `calibrate_lyo_cake_resistance`, `calibrate_sma_isotherm`, `run_sobol_sensitivity`, `map_qbd_design_space` | Bounded TRF nonlinear least-squares calibration, Saltelli-Jansen Sobol global sensitivity ($S_i, S_{Ti}$), ICH Q8 2D Design Space PoS grid, and $C_{pk}$ capability analysis. |
| `elutria.pipeline` | `run_downstream_plant`, `PlantDigitalTwinReport`, `PlantMassBalance` | Master orchestrator chaining all 6 skids, PAT RTRT, mass-balance reconciliation, 21 CFR Part 11 EBR sealing, and Qualified Person disposition (`APPROVED_RTRT` / `QUARANTINED_DEVIATION`). |
| `elutria.ascii_viz` | `render_pcc_chromatogram`, `render_viral_rtd_chart`, `render_tff_curves`, `render_lyo_trajectory`, `render_valve_matrix_and_plc`, `render_pat_control_chart`, `render_qbd_design_space`, `render_plant_executive_dashboard` | Strict 7-bit ASCII (0–127) terminal plotting and telemetry dashboard suite immune to Windows cp1252 encoding failures. |
| `elutria.cli` | `build_parser`, `main` | 7-subcommand `argparse` CLI (`pcc`, `viral`, `tff`, `lyo`, `plc`, `qbd`, `plant`) with `--json-out` telemetry export. |

---

## 5. Installation & Quick Start

Requires Python `3.11+` with `numpy` and `scipy` (zero native C++/CUDA build toolchains required):

```bash
git clone https://github.com/ZengLLQ/elutria.git
cd elutria
python -m pip install -e ".[dev]"
```

Run the complete test suite and end-to-end digital twin immediately:

```bash
python -m pytest -v
elutria plant --fault normal --detailed
```

---

## 6. CLI Reference & Python SDK Walkthroughs

### 6.1 CLI Subcommands (`elutria` / `python -m elutria`)

| Command | Purpose | Key Flags |
|---|---|---|
| `elutria pcc` | 3-Column PCC chromatography TDM-SMA PDE carousel simulation | `--cycles 3`, `--cells 24`, `--fouling 1.0`, `--json-out` |
| `elutria viral` | Continuous helical-coil low-pH viral inactivation RTD & titration | `--ph 3.50`, `--flow 0.068`, `--bypass 0.0`, `--json-out` |
| `elutria tff` | Tangential Flow Filtration (`UF1 -> DF -> UF2`) & Donnan shift | `--tmp 1.45`, `--diavolumes 6.0`, `--target-g-l 115.0`, `--json-out` |
| `elutria lyo` | Primary/secondary freeze-drying Stefan PDE & shelf-MPC | `--pressure 11.5`, `--open-loop`, `--excursion 0.0`, `--json-out` |
| `elutria plc` | Compile IEC 61131-3 ST & run 512-state formal valve-matrix proof | `--faulty` (runs defective CIP-conflict program), `--json-out` |
| `elutria qbd` | Nonlinear calibration, Saltelli-Sobol sensitivity & ICH Q8 map | `--sobol-n 16`, `--grid 5`, `--mc-draws 6`, `--seed 42` |
| `elutria plant` | Full integrated biologics downstream plant & GMP batch release | `--fault {normal,pcc_resin_fouling,vi_bypass_channeling,tff_membrane_fouling,lyo_pressure_excursion,plc_cip_valve_conflict}`, `--detailed`, `--json-out` |

### 6.2 Python SDK Example: Integrated Plant + Fault Detection + Merkle Audit

```python
from elutria import (
    FaultScenario,
    build_default_plant_config,
    run_downstream_plant,
    verify_merkle_proof,
)

# 1. Execute golden-batch continuous biologics run
cfg_ok = build_default_plant_config(fault=FaultScenario.NORMAL, batch_id="ELU-2026-B001")
rep_ok = run_downstream_plant(cfg_ok)
assert rep_ok.batch_release_decision == "APPROVED_RTRT"
assert rep_ok.ebr_chain_valid and verify_merkle_proof(rep_ok.ebr_sample_proof)

# 2. Inject an unsafe PLC valve-conflict defect and confirm ISA-88 ABORTED quarantine
cfg_bad = build_default_plant_config(fault=FaultScenario.PLC_CIP_VALVE_CONFLICT)
rep_bad = run_downstream_plant(cfg_bad)
assert rep_bad.plc_report.all_passed is False
assert rep_bad.isa88_final_state == "ABORTED"
assert rep_bad.batch_release_decision == "QUARANTINED_DEVIATION"
```

### 6.3 Standalone Runnable Workflows (`examples/`)

- [`examples/01_pcc_chromatography_capture.py`](examples/01_pcc_chromatography_capture.py) — Pristine vs fouled 3-column PCC breakthrough, elution selectivity, and species mass conservation.
- [`examples/02_viral_inactivation_and_tff_donnan.py`](examples/02_viral_inactivation_and_tff_donnan.py) — Helical RTD/LRV compliance, 6% bypass channeling fault detection, and TFF UF1/DF/UF2 Donnan excipient exclusion.
- [`examples/03_lyophilization_stefan_mpc.py`](examples/03_lyophilization_stefan_mpc.py) — Shelf-MPC vs open-loop lyophilization under nominal vacuum and a +32 Pa chamber vacuum leak.
- [`examples/04_plc_valve_matrix_and_isa88_audit.py`](examples/04_plc_valve_matrix_and_isa88_audit.py) — Exhaustive 512-state IEC 61131-3 valve-matrix verification, ISA-88 SIP/CIP execution, and 21 CFR Part 11 Merkle audit.
- [`examples/05_qbd_design_space_and_full_plant.py`](examples/05_qbd_design_space_and_full_plant.py) — TRF calibration ($R_p$, SMA), Saltelli-Jansen Sobol global sensitivity, ICH Q8 Design Space, and end-to-end batch release.

---

## 7. Quantitative Benchmarks, Conservation Laws & Calibration

### 7.1 Physical Conservation Laws & Numerical Accuracy Verification

| Subsystem | Conservation / Accuracy Invariant | Verified Value | Tolerance |
|---|---|---|---|
| **3-Column PCC Chromatography** | Discrete species mass balance error (`mAb` / `HCP` / `HMW`) | `0.0000%` / `0.0000%` / `0.0000%` ($< 10^{-12}\%$) | `< 0.05%` |
| **Viral Inactivation Titration** | Multi-protic aqueous electroneutrality residual | `2.78e-17 mol/L` | `< 1.0e-9 mol/L` |
| **Helical Coil RTD PDE** | Crank-Nicolson normalized area $\int E(t)\,dt$ | `1.0000` | `1.0 +/- 1e-3` |
| **TFF Concentration Polarization** | Coupled film-Darcy flux root residual | `1.04e-13 m/s` | `< 1.0e-9 m/s` |
| **TFF UF1/DF/UF2 Mass Balance** | Total mAb retentate + permeate mass error | `1.48e-14%` | `< 1.0e-4%` |
| **Lyophilization Stefan PDE** | Batch ice mass error / latent energy balance error | `0.0000%` / `7.87e-10%` | `< 0.05%` |
| **PLC Safety Verifier** | Exhaustive Boolean interlock states checked ($2^9$) | `512 / 512` (`0` violations safe; `8` caught faulty) | `100%` |
| **TRF Calibration (`Rp` & `SMA`)** | Noisy experimental recovery goodness-of-fit ($R^2$) | `0.99899` (`Lyo Rp`) / `0.99922` (`SMA`) | `> 0.99` |

### 7.2 Lyophilization Shelf-MPC vs Open-Loop Benchmark (`Example 03`)

| Control Strategy | Chamber Condition | Total Cycle (h) | Min Collapse Margin (degC) | Cake Collapse | Final Moisture (%) |
|---|---|---|---|---|---|
| **Receding-Horizon Shelf-MPC** | Nominal (11.5 Pa) | **21.79** | **+2.00** | No | **0.682** |
| Fixed Open-Loop Shelf Ramp | Nominal (11.5 Pa) | 23.96 | +1.51 | No | 0.740 |
| Fixed Open-Loop Shelf Ramp | +32 Pa Vacuum Leak | 24.24 | -0.96 | Yes | 0.740 |
| **Receding-Horizon Shelf-MPC** | +32 Pa Vacuum Leak | **24.10** | **-0.21** *(78% excursion cut)* | Yes (mitigated) | **0.736** |

### 7.3 End-to-End Fault Injection & Root-Cause Quarantine Matrix (`elutria plant`)

| Scenario (`--fault`) | ISA-88 Final State | PAT PCA Status | Disposition | Primary Deviation Triggered |
|---|---|---|---|---|
| `normal` | `COMPLETE` | `IN_CONTROL` (`exc=0`) | **`APPROVED_RTRT`** | None (all 10 gates passed) |
| `vi_bypass_channeling` | `COMPLETE` | `FAULT_DETECTED` | `QUARANTINED_DEVIATION` | `VIRAL_LRV_NONCOMPLIANT` (`LRV_tmin = 1.04 < 4.0`) |
| `tff_membrane_fouling` | `COMPLETE` | `FAULT_DETECTED` | `QUARANTINED_DEVIATION` | `TFF_SEVERE_FOULING` (`mean_flux < 18.0 LMH`) |
| `lyo_pressure_excursion` | `COMPLETE` | `FAULT_DETECTED` (`lyo_pressure_pa`) | `QUARANTINED_DEVIATION` | `LYO_CAKE_COLLAPSE` (`min_margin < 0.0 degC`) |
| `plc_cip_valve_conflict` | **`ABORTED`** | `IN_CONTROL` | `QUARANTINED_DEVIATION` | `PLC_SAFETY_INTERLOCK_VIOLATION` (caught pre-batch) |

---

## 8. 7-Bit ASCII Visualization Output Samples

All terminal visualizers strictly emit 7-bit ASCII (character codes `0..127`) for guaranteed cross-platform compatibility on Windows `cp1252`, macOS, and Linux headless CI runners.

### 8.1 End-to-End GMP Plant Release Dashboard (`elutria plant --fault normal`)

```text
+========================================================================+
| ELUTRIA CONTINUOUS BIOLOGICS DSP & LYOPHILIZATION DIGITAL TWIN         |
| Batch: ELU-2026-B001      Fault: normal                                |
| Disposition: APPROVED_RTRT              ISA-88: COMPLETE               |
+========================================================================+
  [1] PLC Interlocks : PASS (512 states verified, 0 violations)
  [2] SIP Sterility  : F0=32.0 min (Peak=122.2 C, Cool=31.2 C)
  [3] 3-Col PCC      : Yield=66.6% | Purity=99.95% | HCP_LRV=2.34 | Err=0.0000%
  [4] Viral Inact.   : LRV(t_min)=4.94 | LRV(seg)=6.29 | pH=3.50->6.00
  [5] TFF UF1/DF/UF2 : Final=115.0 g/L | Flux=43.8 LMH | Donnan d_pH=+0.044 | Rec=98.26%
  [6] Lyophilization : Cycle=21.8 h | Margin=+2.00 C | Moisture=0.682%
  [7] PAT RTRT/SPC   : PCA=OK | PLS_Purity=98.79% | SoftSensor_HMW=0.15%
  [8] CIP & Mass Bal : CIP=PASS (1.00 uS/cm) | Overall Yield=63.9% | Closure=100.000%
  [9] 21CFR11/DSCSA  : Chain=OK | MerkleProof=OK | Root=8ff1741b2b386ae91bee...
      Pallet SSCC    : 003123450000000424 (2400 vials / 24 cartons, GTIN_OK=True)
 [10] ICH Q1A 24m    : MKT=5.11 C | Monomer@24m=98.29% | ShelfLife=76.3 mo
+========================================================================+
```

### 8.2 3-Column PCC Chromatogram & ICH Q8 QbD Design Space Map

```text
3-COLUMN PCC CHROMATOGRAPHY BREAKTHROUGH & ELUTION PROFILE
==========================================================================
   18.99 |                |      M         |     M         |     M      |
         |                |     MM         |     M         |     MM     |
         |                |     MM         |     M         |     MM     |
         |                |     MM         |     MM        |     MM     |
    9.49 |                |     M M        |     MM        |     MMM    |
         |                |     M M   AA   |    M MM  AA   |     M M   A|
         |                |MMM  M  M  AA   MMMM M  MM AA   |MMM  M MM AA|
    0.00 |AAAAAAAAAAAAAAAAAAAAAAAAAAAAAMAAAAAAAAAAAAAAAMAAAAAAAAAAAAAAAM|
         +--------------------------------------------------------------+
          0.03                      Time (min)                     51.67
  Y: Conc (g/L; HMW x5) | Legend: [.]=Primary_mAb  [M]=Elute_mAb  [A]=Elute_HMW  [|]=Event

ICH Q8 QUALITY-BY-DESIGN (QbD) 2D DESIGN SPACE PROBABILITY MAP
==========================================================================
  pH 3.82 |    0% |    0% |    0% |    0% |    0% |
  pH 3.70 |    0% |    0% |    0% |    0% |    0% |
  pH 3.58 | * 75% | . 25% | . 25% |    0% |    0% |
  pH 3.47 | #100% | #100% |    0% |    0% |    0% |
  pH 3.35 | #100% | #100% |    0% |    0% |    0% |
            8.0Pa  12.5Pa  17.0Pa  21.5Pa  26.0Pa
```

---

## 9. Architectural Trade-Offs, Assumptions & Regulatory Disclaimers

1. **Zero-Blocker Portability vs Compiled Extensions**: All PDE kernels, SMA Newton solvers, Crank-Nicolson banded linear solves, and IEC 61131-3 compilers run in pure vectorized NumPy/SciPy without requiring native C++, Fortran, or CUDA toolkits. This guarantees fast, deterministic execution across Linux, macOS, and Windows CI matrices at the trade-off of targeting lab-to-pilot column discretizations ($N_z \le 128$) rather than 3D CFD vial-array meshes.
2. **1D Pseudo-Steady Lyophilization Interface**: Primary drying assumes a flat 1D axial sublimation front per representative vial without radial edge-vial radiation heterogeneity; secondary drying uses lumped first-order Arrhenius desorption rather than multi-site BET sorption isotherms.
3. **Boolean Abstraction in Formal PLC Verification**: Exhaustive $2^9 = 512$-state verification checks exact discrete valve-matrix safety and piping reachability across all critical interlock flags while analog loops (such as the anti-windup TMP PID) are evaluated at nominal operating points during static verification and dynamically during `OB1` scans.
4. **Regulatory & Safety Scope Disclaimer**: **Elutria** is a computational bioprocess engineering, process automation research, and educational simulation toolkit. It is **not** a GAMP 5 validated commercial automation system, medical device, or FDA 21 CFR Part 11 certified GMP production release system, and must not be used directly to control physical pharmaceutical equipment or release clinical/commercial drug product.
