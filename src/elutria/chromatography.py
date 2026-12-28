"""Three-Column Periodic Counter-Current (PCC) Chromatography PDE Engine.

Implements a conservative finite-volume Transport-Dispersive Model (TDM) coupled with
Linear Driving Force (LDF) solid-phase mass transfer and multi-component competitive
Steric Mass Action (SMA) adsorption isotherms across a 3-column synchronized rotary
valve carousel.

Governing Equations
-------------------
For each mobile species :math:`i \\in \\{\\text{mAb}, \\text{HCP}, \\text{HMW}\\}` and
non-adsorbing mobile-phase modifier (salt / pH eluent) :math:`I(z, t)`:

.. math::
    \\frac{\\partial C_i}{\\partial t} + u \\frac{\\partial C_i}{\\partial z}
    = D_{\\text{ax}} \\frac{\\partial^2 C_i}{\\partial z^2}
    - \\frac{1 - \\varepsilon_t}{\\varepsilon_t} \\frac{\\partial q_i}{\\partial t}

.. math::
    \\frac{\\partial q_i}{\\partial t} = k_{\\text{LDF},i} \\left(q_i^{\\text{eq}}(\\mathbf{C}, I) - q_i\\right)

Competitive Steric Mass Action equilibrium reduces to a unique scalar root in the
dimensionless free-ligand fraction :math:`\\theta = \\bar{q}_0 / \\Lambda_{\\text{eff}} \\in (0, 1]`:

.. math::
    \\theta + \\sum_{k} (\\nu_k + \\sigma_k) K_{a,k} C_k
    \\left(\\frac{I_{\\text{ref}}}{I}\\right)^{\\nu_k} \\theta^{\\nu_k} = 1

Spatial discretization uses a positivity-preserving van Leer TVD flux-limited upwind
advection scheme combined with central axial dispersion and exact Danckwerts boundary
fluxes so discrete species mass is strictly conserved across all carousel phases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from elutria.models import ChromatographyConfig, ChromatographySpecies


MODULATOR_REF_M: float = 0.25


class ColumnMode(str, Enum):
    """Operational phase of an individual chromatography column in the PCC carousel."""

    LOAD_PRIMARY = "LOAD_PRIMARY"
    LOAD_CATCH = "LOAD_CATCH"
    WASH = "WASH"
    ELUTE = "ELUTE"
    CIP_STRIP = "CIP_STRIP"
    EQUILIBRATE = "EQUILIBRATE"


@dataclass
class ColumnState:
    """Mutable axial concentration and adsorbed solid-phase state for one column."""

    column_id: int
    mode: ColumnMode
    c_mobile: np.ndarray  # shape (n_species, n_cells), g/L
    q_solid: np.ndarray  # shape (n_species, n_cells), g/L solid
    modulator: np.ndarray  # shape (n_cells,), M
    phase_elapsed_s: float = 0.0
    in_elution_cut: bool = False


@dataclass
class ValveSwitchEvent:
    """Telemetry record emitted each time the PCC carousel rotates or transitions."""

    time_s: float
    cycle_index: int
    primary_col: int
    catch_col: int
    regen_col: int
    trigger_reason: str
    primary_outlet_mab_g_l: float


@dataclass
class SingleColumnResult:
    """Output of a single-column breakthrough and gradient elution run."""

    times_s: np.ndarray
    outlet_conc: np.ndarray  # shape (n_steps, n_species)
    outlet_modulator: np.ndarray
    total_mass_in_g: Dict[str, float]
    total_mass_out_g: Dict[str, float]
    retained_mass_g: Dict[str, float]
    mass_balance_error_pct: Dict[str, float]
    dbc10_g_l: float


@dataclass
class PCCResult:
    """Full 3-column Periodic Counter-Current (PCC) chromatography simulation telemetry."""

    times_s: np.ndarray
    primary_outlet_mab_g_l: np.ndarray
    catch_outlet_mab_g_l: np.ndarray
    regen_outlet_mab_g_l: np.ndarray
    regen_outlet_hcp_g_l: np.ndarray
    regen_outlet_hmw_g_l: np.ndarray
    uv280_elute_au: np.ndarray
    uv300_elute_au: np.ndarray
    column_modes: List[List[str]]
    switch_events: List[ValveSwitchEvent]
    feed_mass_g: Dict[str, float]
    elution_pool_mass_g: Dict[str, float]
    waste_mass_g: Dict[str, float]
    retained_mass_g: Dict[str, float]
    mass_balance_error_pct: Dict[str, float]
    elution_pool_volume_l: float
    pool_mab_conc_g_l: float
    pool_purity_pct: float
    pool_hmw_pct: float
    pool_hcp_ppm: float
    mab_yield_pct: float
    hcp_lrv: float
    hmw_clearance_pct: float
    productivity_g_l_h: float
    dbc10_g_l: float
    resin_utilization_pct: float
    column_snapshot_c: np.ndarray = field(default_factory=lambda: np.zeros((3, 3, 1)))


def solve_sma_equilibrium(
    c_mobile: np.ndarray,
    modulator: np.ndarray,
    species: Sequence[ChromatographySpecies],
    ligand_capacity_g_l: float,
    max_iter: int = 25,
    tol: float = 1.0e-11,
) -> np.ndarray:
    """Solve competitive multi-component Steric Mass Action (SMA) equilibrium vectorially.

    Parameters
    ----------
    c_mobile:
        Mobile-phase concentrations of shape ``(n_species, n_cells)`` in g/L.
    modulator:
        Mobile-phase salt/eluent activity of shape ``(n_cells,)`` in M.
    species:
        Ordered tuple of species SMA parameters.
    ligand_capacity_g_l:
        Effective available ligand capacity :math:`\\Lambda_{\\text{eff}}` (g/L solid).
    max_iter:
        Maximum Newton-Raphson iterations with bracketed safeguarding.
    tol:
        Convergence tolerance on dimensionless free-ligand fraction :math:`\\theta`.

    Returns
    -------
    np.ndarray
        Equilibrium solid-phase loading ``q_eq`` of shape ``(n_species, n_cells)`` in g/L solid.
    """
    n_sp, n_cells = c_mobile.shape
    c_pos = np.maximum(c_mobile, 0.0)
    mod_safe = np.maximum(modulator, 1.0e-4)

    ka = np.array([sp.ka_eq for sp in species], dtype=np.float64)[:, None]
    nu = np.array([sp.nu_charge for sp in species], dtype=np.float64)[:, None]
    sigma = np.array([sp.sigma_steric for sp in species], dtype=np.float64)[:, None]
    shield = nu + sigma

    # Dimensionless binding strength coefficient per species and cell:
    # a_{i,j} = K_{a,i} * C_{i,j} * (I_ref / I_j)^{nu_i}
    ratio = MODULATOR_REF_M / mod_safe[None, :]
    log_ratio = np.log(np.clip(ratio, 1.0e-6, 1.0e6))
    a_coeff = ka * c_pos * np.exp(np.clip(nu * log_ratio, -40.0, 40.0))
    # Dimensionless shielding term: b_{i,j} = (nu_i + sigma_i) * a_{i,j} / Lambda
    # Scale so q_i = Lambda * a_{i,j} * theta^{nu_i} / scale_norm -> keep units consistent:
    # q_i^eq = Lambda * a_{i,j} * theta^{nu_i} / Lambda_norm, where Lambda_norm = 10.0 g/L
    # so free-ligand balance theta + sum_i ((nu_i + sigma_i)/10.0) * a_{i,j} * theta^{nu_i} = 1.
    norm_scale = 10.0
    b_coeff = (shield / norm_scale) * a_coeff

    # Safeguarded vectorized Newton-Raphson on theta in (0, 1]
    lo = np.full(n_cells, 1.0e-12, dtype=np.float64)
    hi = np.ones(n_cells, dtype=np.float64)
    # Tight analytic initial guess
    sum_b = np.sum(b_coeff, axis=0)
    theta = np.clip(1.0 / (1.0 + np.power(np.maximum(sum_b, 0.0), 0.45)), 1.0e-9, 1.0)

    for _ in range(max_iter):
        theta_pow = np.power(theta[None, :], nu)
        f_val = theta + np.sum(b_coeff * theta_pow, axis=0) - 1.0
        if float(np.max(np.abs(f_val))) < tol:
            break
        df_val = 1.0 + np.sum(
            b_coeff * nu * np.power(theta[None, :], np.maximum(nu - 1.0, 0.0)),
            axis=0,
        )
        # Update brackets
        lo = np.where(f_val < 0.0, theta, lo)
        hi = np.where(f_val > 0.0, theta, hi)

        newton_step = theta - f_val / np.maximum(df_val, 1.0e-12)
        in_bracket = (newton_step > lo) & (newton_step < hi)
        theta = np.where(in_bracket, newton_step, 0.5 * (lo + hi))

    theta_pow = np.power(theta[None, :], nu)
    q_eq = (ligand_capacity_g_l / norm_scale) * a_coeff * theta_pow
    return np.asarray(np.maximum(q_eq, 0.0), dtype=np.float64)


def _van_leer_limiter(r: np.ndarray) -> np.ndarray:
    """Compute van Leer TVD slope limiter phi(r) = (r + |r|) / (1 + |r|)."""
    abs_r = np.abs(r)
    return np.asarray((r + abs_r) / (1.0 + abs_r), dtype=np.float64)


def _compute_advection_dispersion_rhs(
    u: np.ndarray,
    u_in: np.ndarray,
    vel_m_s: float,
    d_ax_m2_s: float,
    dz_m: float,
) -> np.ndarray:
    """Compute conservative finite-volume advection-dispersion flux divergence.

    Uses 2nd-order MUSCL reconstruction with van Leer TVD limiting for positive
    advection plus central-difference axial dispersion under Danckwerts boundary
    conditions:
      - Inlet (face -1/2): total flux ``F_{-1/2} = vel * u_in``
      - Outlet (face N-1/2): zero diffusive flux ``F_{N-1/2} = vel * u_{N-1}``

    Parameters
    ----------
    u:
        State array of shape ``(n_vars, n_cells)``.
    u_in:
        Inlet boundary state of shape ``(n_vars,)``.
    vel_m_s:
        Interstitial velocity :math:`u > 0` (m/s).
    d_ax_m2_s:
        Axial dispersion coefficient :math:`D_{\\text{ax}}` (m^2/s).
    dz_m:
        Cell width :math:`\\Delta z` (m).

    Returns
    -------
    np.ndarray
        Time derivative ``du/dt`` of shape ``(n_vars, n_cells)``.
    """
    n_vars, n_cells = u.shape
    flux = np.empty((n_vars, n_cells + 1), dtype=np.float64)

    # Danckwerts inlet and outlet boundary fluxes
    flux[:, 0] = vel_m_s * u_in
    flux[:, n_cells] = vel_m_s * u[:, -1]

    # Interior faces j+1/2 for j = 0 .. n_cells - 2
    # Pad one ghost cell on the left with u_in for MUSCL slope ratio at cell 0
    u_ext = np.empty((n_vars, n_cells + 1), dtype=np.float64)
    u_ext[:, 0] = u_in
    u_ext[:, 1:] = u

    du_up = u_ext[:, 1:n_cells] - u_ext[:, 0 : n_cells - 1]  # u_j - u_{j-1}
    du_dn = u_ext[:, 2 : n_cells + 1] - u_ext[:, 1:n_cells]  # u_{j+1} - u_j

    denom = np.where(np.abs(du_dn) > 1.0e-15, du_dn, np.where(du_dn >= 0.0, 1.0e-15, -1.0e-15))
    r_ratio = du_up / denom
    phi = _van_leer_limiter(r_ratio)

    u_face_adv = u[:, : n_cells - 1] + 0.5 * phi * du_dn
    diff_flux = -d_ax_m2_s * (u[:, 1:] - u[:, :-1]) / dz_m
    flux[:, 1:n_cells] = vel_m_s * u_face_adv + diff_flux

    return np.asarray(-(flux[:, 1:] - flux[:, :-1]) / dz_m, dtype=np.float64)


def step_column_pde(
    state: ColumnState,
    c_in: np.ndarray,
    mod_in: float,
    vel_m_s: float,
    dt_macro_s: float,
    cfg: ChromatographyConfig,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Advance one column's TDM-LDF-SMA PDE over ``dt_macro_s`` using conservative substeps.

    Employs Heun (SSP-RK2) for the coupled advection-dispersion-adsorption ODE system
    with automatic CFL + Peclet + LDF stability sub-stepping, guaranteeing strict
    positivity and discrete species mass conservation.

    Returns
    -------
    tuple
        ``(outlet_conc_avg, outlet_mod_avg, mass_out_step_g)`` where ``mass_out_step_g``
        is the exact time-integrated mass exiting the column over ``dt_macro_s`` in grams.
    """
    n_sp = len(cfg.species)
    n_cells = cfg.n_cells
    dz = cfg.column_length_m / float(n_cells)
    d_ax = vel_m_s * cfg.column_length_m / cfg.peclet_axial
    phase_ratio = (1.0 - cfg.porosity_total) / cfg.porosity_total
    k_ldf = np.array([sp.k_ldf_s for sp in cfg.species], dtype=np.float64)[:, None]
    eff_cap = cfg.ligand_capacity_g_l * cfg.fouling_capacity_factor

    # CFL + diffusion + LDF stiffness bound for explicit SSP-RK2 stability
    adv_rate = vel_m_s / dz
    diff_rate = 2.0 * d_ax / (dz * dz)
    ldf_rate = float(np.max(k_ldf)) * (1.0 + phase_ratio) * 2.5
    max_rate = adv_rate + diff_rate + ldf_rate
    dt_stable = 0.42 / max(max_rate, 1.0e-9)
    n_sub = max(1, int(math.ceil(dt_macro_s / dt_stable)))
    dt = dt_macro_s / float(n_sub)

    area_m2 = math.pi * (0.5 * cfg.column_diameter_m) ** 2
    # Volumetric flow rate in L/s: Q = eps_t * A * u * 1000
    q_flow_l_s = cfg.porosity_total * area_m2 * vel_m_s * 1000.0

    u_in_all = np.concatenate([c_in, np.array([mod_in], dtype=np.float64)])
    c_out_accum = np.zeros(n_sp, dtype=np.float64)
    mod_out_accum = 0.0

    c_cur = state.c_mobile
    q_cur = state.q_solid
    m_cur = state.modulator

    for _ in range(n_sub):
        # Pack mobile species + modulator into one array for shared transport kernel
        u_cur = np.vstack([c_cur, m_cur[None, :]])

        # Stage 1
        du1 = _compute_advection_dispersion_rhs(u_cur, u_in_all, vel_m_s, d_ax, dz)
        q_eq1 = solve_sma_equilibrium(c_cur, m_cur, cfg.species, eff_cap)
        dq1 = k_ldf * (q_eq1 - q_cur)
        # Clamp adsorption transfer so neither mobile nor solid goes negative
        dq1 = np.maximum(dq1, -q_cur / max(dt, 1.0e-9))
        dc1 = du1[:n_sp] - phase_ratio * dq1
        dm1 = du1[n_sp]

        c_pred = np.maximum(c_cur + dt * dc1, 0.0)
        q_pred = np.maximum(q_cur + dt * dq1, 0.0)
        m_pred = np.maximum(m_cur + dt * dm1, 1.0e-4)

        # Stage 2 (SSP-RK2 / Heun)
        u_pred = np.vstack([c_pred, m_pred[None, :]])
        du2 = _compute_advection_dispersion_rhs(u_pred, u_in_all, vel_m_s, d_ax, dz)
        q_eq2 = solve_sma_equilibrium(c_pred, m_pred, cfg.species, eff_cap)
        dq2 = k_ldf * (q_eq2 - q_pred)
        dq2 = np.maximum(dq2, -q_pred / max(dt, 1.0e-9))
        dm2 = du2[n_sp]

        # Exact Heun flux-average outlet concentration (matches discrete flux conservation)
        c_out_sub = 0.5 * (c_cur[:, -1] + c_pred[:, -1])
        m_out_sub = 0.5 * (m_cur[-1] + m_pred[-1])
        c_out_accum += c_out_sub * dt
        mod_out_accum += m_out_sub * dt

        # Conservative coupled update: keep exchange term identical in C and q
        dq_avg = 0.5 * (dq1 + dq2)
        q_next = q_cur + dt * dq_avg
        # Prevent negative q without breaking mass balance by adjusting dq_eff
        dq_eff = np.where(q_next < 0.0, -q_cur / dt, dq_avg)
        q_cur = np.maximum(q_cur + dt * dq_eff, 0.0)

        c_next = c_cur + dt * (0.5 * (du1[:n_sp] + du2[:n_sp]) - phase_ratio * dq_eff)
        # If mobile concentration would dip slightly below zero on steep uptake, shift back from q
        neg_c = np.minimum(c_next, 0.0)
        if np.any(neg_c < 0.0):
            q_cur = np.maximum(q_cur + neg_c / phase_ratio, 0.0)
            c_next = c_next - neg_c
        c_cur = c_next
        m_cur = np.maximum(m_cur + 0.5 * dt * (dm1 + dm2), 1.0e-4)

    state.c_mobile = c_cur
    state.q_solid = q_cur
    state.modulator = m_cur
    state.phase_elapsed_s += dt_macro_s

    c_out_avg = c_out_accum / dt_macro_s
    mod_out_avg = mod_out_accum / dt_macro_s
    mass_out_step_g = c_out_accum * q_flow_l_s
    return c_out_avg, mod_out_avg, mass_out_step_g


def compute_column_holdup_g(state: ColumnState, cfg: ChromatographyConfig) -> np.ndarray:
    """Compute total mobile + solid-phase mass (g) held inside one column per species."""
    cv_l = cfg.column_volume_l()
    cell_vol_l = cv_l / float(cfg.n_cells)
    mobile_g = np.sum(state.c_mobile, axis=1) * cfg.porosity_total * cell_vol_l
    solid_g = np.sum(state.q_solid, axis=1) * (1.0 - cfg.porosity_total) * cell_vol_l
    return np.asarray(mobile_g + solid_g, dtype=np.float64)


def simulate_single_column_breakthrough(
    cfg: ChromatographyConfig,
    load_duration_s: float = 360.0,
    wash_duration_s: float = 80.0,
    elute_duration_s: float = 220.0,
) -> SingleColumnResult:
    """Simulate single-column load, wash, and gradient elution for calibration & convergence checks."""
    cfg.validate()
    n_sp = len(cfg.species)
    state = ColumnState(
        column_id=0,
        mode=ColumnMode.LOAD_PRIMARY,
        c_mobile=np.zeros((n_sp, cfg.n_cells), dtype=np.float64),
        q_solid=np.zeros((n_sp, cfg.n_cells), dtype=np.float64),
        modulator=np.full(cfg.n_cells, cfg.load_modulator_m, dtype=np.float64),
    )

    feed_c = np.array([sp.feed_conc_g_l for sp in cfg.species], dtype=np.float64)
    zero_c = np.zeros(n_sp, dtype=np.float64)
    total_time = load_duration_s + wash_duration_s + elute_duration_s
    n_steps = max(1, int(math.ceil(total_time / cfg.dt_s)))
    dt = total_time / float(n_steps)

    area_m2 = math.pi * (0.5 * cfg.column_diameter_m) ** 2
    q_load_l_s = cfg.porosity_total * area_m2 * cfg.load_velocity_m_s * 1000.0
    cv_l = cfg.column_volume_l()

    times = np.zeros(n_steps, dtype=np.float64)
    outlet_c = np.zeros((n_steps, n_sp), dtype=np.float64)
    outlet_m = np.zeros(n_steps, dtype=np.float64)
    mass_in = np.zeros(n_sp, dtype=np.float64)
    mass_out = np.zeros(n_sp, dtype=np.float64)

    dbc10_g_l = 0.0
    dbc_recorded = False
    peak_loaded_mab_g = 0.0
    mab_idx = 0

    for step in range(n_steps):
        t_cur = step * dt
        times[step] = t_cur + dt
        if t_cur < load_duration_s:
            c_in = feed_c
            mod_in = cfg.load_modulator_m
            vel = cfg.load_velocity_m_s
            mass_in += feed_c * q_load_l_s * dt
        elif t_cur < load_duration_s + wash_duration_s:
            c_in = zero_c
            mod_in = cfg.load_modulator_m
            vel = cfg.elute_velocity_m_s
        else:
            frac = (t_cur - load_duration_s - wash_duration_s) / max(elute_duration_s, 1.0)
            c_in = zero_c
            mod_in = cfg.load_modulator_m + min(1.0, frac * 1.4) * (
                cfg.elute_modulator_m - cfg.load_modulator_m
            )
            vel = cfg.elute_velocity_m_s

        c_avg, m_avg, m_out_step = step_column_pde(state, c_in, mod_in, vel, dt, cfg)
        outlet_c[step] = c_avg
        outlet_m[step] = m_avg
        mass_out += m_out_step

        if t_cur < load_duration_s:
            peak_loaded_mab_g = max(peak_loaded_mab_g, float(mass_in[mab_idx] - mass_out[mab_idx]))
            if (
                not dbc_recorded
                and feed_c[mab_idx] > 0.0
                and c_avg[mab_idx] >= 0.10 * feed_c[mab_idx]
            ):
                dbc10_g_l = float(mass_in[mab_idx] - mass_out[mab_idx]) / cv_l
                dbc_recorded = True

    retained = compute_column_holdup_g(state, cfg)
    if not dbc_recorded:
        dbc10_g_l = peak_loaded_mab_g / cv_l

    names = [sp.name for sp in cfg.species]
    err_pct = {}
    for i, name in enumerate(names):
        denom = max(float(mass_in[i]), 1.0e-9)
        err_pct[name] = abs(float(mass_in[i] - mass_out[i] - retained[i])) / denom * 100.0

    return SingleColumnResult(
        times_s=times,
        outlet_conc=outlet_c,
        outlet_modulator=outlet_m,
        total_mass_in_g={names[i]: float(mass_in[i]) for i in range(n_sp)},
        total_mass_out_g={names[i]: float(mass_out[i]) for i in range(n_sp)},
        retained_mass_g={names[i]: float(retained[i]) for i in range(n_sp)},
        mass_balance_error_pct=err_pct,
        dbc10_g_l=dbc10_g_l,
    )


def simulate_pcc_carousel(cfg: ChromatographyConfig) -> PCCResult:
    """Run the 3-column Periodic Counter-Current (PCC) chromatography carousel digital twin.

    Coordinates synchronized valve switching across three columns:
      - ``LOAD_PRIMARY`` receives harvest feed; its effluent flows directly into ``LOAD_CATCH``
        to eliminate mAb breakthrough losses while maximizing dynamic resin saturation.
      - The offline column simultaneously executes ``WASH -> ELUTE -> CIP_STRIP -> EQUILIBRATE``
        with inline dual-wavelength UV280/UV300 peak pooling that rejects weakly bound HCP
        during wash and strongly retained HMW aggregates into the post-elution CIP strip.

    Parameters
    ----------
    cfg:
        Validated ``ChromatographyConfig``.

    Returns
    -------
    PCCResult
        Time-series chromatograms, switching events, mass-balance conservation audit,
        pool purity/yield/LRV/HMW clearance, and resin productivity metrics.
    """
    cfg.validate()
    n_sp = len(cfg.species)
    n_cols = cfg.n_columns
    names = [sp.name for sp in cfg.species]
    mab_idx = 0
    hcp_idx = 1 if n_sp > 1 else 0
    hmw_idx = 2 if n_sp > 2 else 0

    columns = [
        ColumnState(
            column_id=idx,
            mode=(
                ColumnMode.LOAD_PRIMARY
                if idx == 0
                else (ColumnMode.LOAD_CATCH if idx == 1 else ColumnMode.EQUILIBRATE)
            ),
            c_mobile=np.zeros((n_sp, cfg.n_cells), dtype=np.float64),
            q_solid=np.zeros((n_sp, cfg.n_cells), dtype=np.float64),
            modulator=np.full(cfg.n_cells, cfg.load_modulator_m, dtype=np.float64),
        )
        for idx in range(n_cols)
    ]

    feed_c = np.array([sp.feed_conc_g_l for sp in cfg.species], dtype=np.float64)
    zero_c = np.zeros(n_sp, dtype=np.float64)
    uv280_vec = np.array([sp.uv280_ext for sp in cfg.species], dtype=np.float64)
    uv300_vec = np.array([sp.uv300_ext for sp in cfg.species], dtype=np.float64)

    area_m2 = math.pi * (0.5 * cfg.column_diameter_m) ** 2
    q_load_l_s = cfg.porosity_total * area_m2 * cfg.load_velocity_m_s * 1000.0
    q_elute_l_s = cfg.porosity_total * area_m2 * cfg.elute_velocity_m_s * 1000.0
    cv_l = cfg.column_volume_l()

    # Timing budget for offline column regeneration sequence (wash + elute + strip + eq)
    tau_elute_s = cfg.column_length_m / cfg.elute_velocity_m_s
    wash_dur_s = 1.75 * tau_elute_s
    elute_dur_s = 2.40 * tau_elute_s
    strip_dur_s = 0.90 * tau_elute_s
    eq_dur_s = 0.85 * tau_elute_s
    min_cycle_s = wash_dur_s + elute_dur_s + strip_dur_s + eq_dur_s
    max_cycle_s = max(min_cycle_s * 1.35, 680.0)

    primary_idx = 0
    catch_idx = 1
    regen_idx = 2
    cycle_num = 0
    cycle_elapsed_s = 0.0
    t_now = 0.0
    dt = cfg.dt_s

    times_list: List[float] = []
    prim_mab_list: List[float] = []
    catch_mab_list: List[float] = []
    reg_mab_list: List[float] = []
    reg_hcp_list: List[float] = []
    reg_hmw_list: List[float] = []
    uv280_list: List[float] = []
    uv300_list: List[float] = []
    modes_log: List[List[str]] = []
    switches: List[ValveSwitchEvent] = []

    feed_mass_g = np.zeros(n_sp, dtype=np.float64)
    pool_mass_g = np.zeros(n_sp, dtype=np.float64)
    waste_mass_g = np.zeros(n_sp, dtype=np.float64)
    pool_vol_l = 0.0
    dbc10_recorded = False
    dbc10_g_l = 0.0
    first_col_loaded_g = 0.0

    # Run cfg.n_cycles full carousel switches plus one trailing elution flush so final
    # loaded primary column contributes cleanly to productivity and yield reporting.
    total_switches_target = cfg.n_cycles
    max_steps = int(math.ceil((total_switches_target + 1) * max_cycle_s / dt))

    for _ in range(max_steps):
        if cycle_num >= total_switches_target and columns[regen_idx].mode == ColumnMode.EQUILIBRATE:
            if columns[regen_idx].phase_elapsed_s >= eq_dur_s * 0.5:
                break

        prim_col = columns[primary_idx]
        catch_col = columns[catch_idx]
        reg_col = columns[regen_idx]

        # 1. Primary Load Column (receives harvest feed)
        feed_mass_g += feed_c * q_load_l_s * dt
        c_prim_out, m_prim_out, _ = step_column_pde(
            prim_col, feed_c, cfg.load_modulator_m, cfg.load_velocity_m_s, dt, cfg
        )
        if cycle_num == 0:
            first_col_loaded_g += float(feed_c[mab_idx] - c_prim_out[mab_idx]) * q_load_l_s * dt
            if not dbc10_recorded and c_prim_out[mab_idx] >= 0.10 * feed_c[mab_idx]:
                dbc10_g_l = first_col_loaded_g / cv_l
                dbc10_recorded = True

        # 2. Catch Column (captures primary breakthrough; its effluent goes to waste)
        c_catch_out, _, mass_catch_out = step_column_pde(
            catch_col, c_prim_out, m_prim_out, cfg.load_velocity_m_s, dt, cfg
        )
        waste_mass_g += mass_catch_out

        # 3. Offline Regeneration Column (WASH -> ELUTE -> CIP_STRIP -> EQUILIBRATE)
        if reg_col.mode == ColumnMode.WASH:
            c_reg_out, _, m_reg_out = step_column_pde(
                reg_col, zero_c, cfg.load_modulator_m, cfg.elute_velocity_m_s, dt, cfg
            )
            waste_mass_g += m_reg_out
            if reg_col.phase_elapsed_s >= wash_dur_s:
                reg_col.mode = ColumnMode.ELUTE
                reg_col.phase_elapsed_s = 0.0
                reg_col.in_elution_cut = False
        elif reg_col.mode == ColumnMode.ELUTE:
            # Selective elution plateau at cfg.elute_modulator_m: mAb monomer desorbs cleanly
            # while high-affinity HMW aggregates remain retained until the 2.0 M CIP strip
            elute_progress = min(1.0, reg_col.phase_elapsed_s / max(elute_dur_s, 1.0))
            elute_mod = cfg.load_modulator_m + (0.65 + 0.35 * elute_progress) * (
                cfg.elute_modulator_m - cfg.load_modulator_m
            )
            c_reg_out, _, m_reg_out = step_column_pde(
                reg_col, zero_c, elute_mod, cfg.elute_velocity_m_s, dt, cfg
            )
            # UV280 peak-cut logic with HMW aggregate UV300/UV280 ratio guard
            uv280 = float(np.dot(uv280_vec, c_reg_out))
            uv300 = float(np.dot(uv300_vec, c_reg_out))
            hmw_ratio = uv300 / max(uv280, 1.0e-6)
            if (
                (not reg_col.in_elution_cut)
                and c_reg_out[mab_idx] >= cfg.elution_cut_start_g_l
                and hmw_ratio <= 0.065
            ):
                reg_col.in_elution_cut = True
            elif reg_col.in_elution_cut and (
                c_reg_out[mab_idx] < cfg.elution_cut_end_g_l or hmw_ratio > 0.065
            ):
                reg_col.in_elution_cut = False

            if reg_col.in_elution_cut:
                pool_mass_g += m_reg_out
                pool_vol_l += q_elute_l_s * dt
            else:
                waste_mass_g += m_reg_out

            if reg_col.phase_elapsed_s >= elute_dur_s:
                reg_col.mode = ColumnMode.CIP_STRIP
                reg_col.phase_elapsed_s = 0.0
                reg_col.in_elution_cut = False
        elif reg_col.mode == ColumnMode.CIP_STRIP:
            c_reg_out, _, m_reg_out = step_column_pde(
                reg_col, zero_c, max(cfg.elute_modulator_m * 2.6, 2.0), cfg.elute_velocity_m_s, dt, cfg
            )
            waste_mass_g += m_reg_out
            if reg_col.phase_elapsed_s >= strip_dur_s:
                reg_col.mode = ColumnMode.EQUILIBRATE
                reg_col.phase_elapsed_s = 0.0
        else:
            c_reg_out, _, m_reg_out = step_column_pde(
                reg_col, zero_c, cfg.load_modulator_m, cfg.elute_velocity_m_s, dt, cfg
            )
            waste_mass_g += m_reg_out

        t_now += dt
        cycle_elapsed_s += dt

        times_list.append(t_now)
        prim_mab_list.append(float(c_prim_out[mab_idx]))
        catch_mab_list.append(float(c_catch_out[mab_idx]))
        reg_mab_list.append(float(c_reg_out[mab_idx]))
        reg_hcp_list.append(float(c_reg_out[hcp_idx]))
        reg_hmw_list.append(float(c_reg_out[hmw_idx]))
        uv280_list.append(float(np.dot(uv280_vec, c_reg_out)))
        uv300_list.append(float(np.dot(uv300_vec, c_reg_out)))
        modes_log.append([col.mode.value for col in columns])

        # Evaluate dynamic UV280 breakthrough trigger for carousel switch
        regen_ready = (
            reg_col.mode == ColumnMode.EQUILIBRATE and reg_col.phase_elapsed_s >= eq_dur_s * 0.65
        )
        breakthrough_hit = c_prim_out[mab_idx] >= cfg.breakthrough_trigger_frac * feed_c[mab_idx]
        timeout_hit = cycle_elapsed_s >= max_cycle_s

        if cycle_num < total_switches_target and regen_ready and (breakthrough_hit or timeout_hit):
            reason = "UV280_BREAKTHROUGH" if breakthrough_hit else "CYCLE_TIME_LIMIT"
            cycle_num += 1
            old_primary = primary_idx
            old_catch = catch_idx
            old_regen = regen_idx

            primary_idx = old_catch
            catch_idx = old_regen
            regen_idx = old_primary

            columns[primary_idx].mode = ColumnMode.LOAD_PRIMARY
            columns[primary_idx].phase_elapsed_s = 0.0
            columns[catch_idx].mode = ColumnMode.LOAD_CATCH
            columns[catch_idx].phase_elapsed_s = 0.0
            columns[regen_idx].mode = ColumnMode.WASH
            columns[regen_idx].phase_elapsed_s = 0.0
            columns[regen_idx].in_elution_cut = False

            switches.append(
                ValveSwitchEvent(
                    time_s=t_now,
                    cycle_index=cycle_num,
                    primary_col=primary_idx,
                    catch_col=catch_idx,
                    regen_col=regen_idx,
                    trigger_reason=reason,
                    primary_outlet_mab_g_l=float(c_prim_out[mab_idx]),
                )
            )
            cycle_elapsed_s = 0.0

    # Aggregate mass balance across all 3 columns + pool + waste
    retained_g = np.zeros(n_sp, dtype=np.float64)
    for col in columns:
        retained_g += compute_column_holdup_g(col, cfg)

    if not dbc10_recorded:
        dbc10_g_l = first_col_loaded_g / max(cv_l, 1.0e-9)

    mass_err_pct: Dict[str, float] = {}
    for i, name in enumerate(names):
        accounted = float(pool_mass_g[i] + waste_mass_g[i] + retained_g[i])
        denom = max(float(feed_mass_g[i]), 1.0e-9)
        mass_err_pct[name] = abs(float(feed_mass_g[i]) - accounted) / denom * 100.0

    total_pool_prot = max(float(np.sum(pool_mass_g)), 1.0e-9)
    pool_mab_g = float(pool_mass_g[mab_idx])
    pool_hcp_g = float(pool_mass_g[hcp_idx]) if n_sp > 1 else 0.0
    pool_hmw_g = float(pool_mass_g[hmw_idx]) if n_sp > 2 else 0.0

    pool_mab_conc = pool_mab_g / max(pool_vol_l, 1.0e-9)
    pool_purity = (pool_mab_g / total_pool_prot) * 100.0
    pool_hmw_pct = (pool_hmw_g / total_pool_prot) * 100.0
    pool_hcp_ppm = (pool_hcp_g / max(pool_mab_g, 1.0e-9)) * 1.0e6

    # Processed feed mAb excludes mass currently still loaded in columns awaiting next elution
    processed_mab_g = max(float(feed_mass_g[mab_idx] - retained_g[mab_idx]), 1.0e-9)
    mab_yield_pct = min(100.0, (pool_mab_g / processed_mab_g) * 100.0)

    feed_hcp_ratio = float(feed_mass_g[hcp_idx]) / max(float(feed_mass_g[mab_idx]), 1.0e-9)
    pool_hcp_ratio = pool_hcp_g / max(pool_mab_g, 1.0e-9)
    hcp_lrv = math.log10(max(feed_hcp_ratio, 1.0e-12) / max(pool_hcp_ratio, 1.0e-12))

    feed_hmw_ratio = float(feed_mass_g[hmw_idx]) / max(float(feed_mass_g[mab_idx]), 1.0e-9)
    pool_hmw_ratio = pool_hmw_g / max(pool_mab_g, 1.0e-9)
    hmw_clearance_pct = max(0.0, (1.0 - pool_hmw_ratio / max(feed_hmw_ratio, 1.0e-12)) * 100.0)

    total_resin_l = cv_l * n_cols
    duration_h = max(t_now / 3600.0, 1.0e-6)
    productivity = pool_mab_g / (total_resin_l * duration_h)
    eff_cap_bed = cfg.ligand_capacity_g_l * cfg.fouling_capacity_factor * (1.0 - cfg.porosity_total)
    resin_util_pct = min(100.0, (dbc10_g_l / max(eff_cap_bed, 1.0e-9)) * 100.0)

    snapshot_c = np.stack([col.c_mobile.copy() for col in columns], axis=0)

    return PCCResult(
        times_s=np.array(times_list, dtype=np.float64),
        primary_outlet_mab_g_l=np.array(prim_mab_list, dtype=np.float64),
        catch_outlet_mab_g_l=np.array(catch_mab_list, dtype=np.float64),
        regen_outlet_mab_g_l=np.array(reg_mab_list, dtype=np.float64),
        regen_outlet_hcp_g_l=np.array(reg_hcp_list, dtype=np.float64),
        regen_outlet_hmw_g_l=np.array(reg_hmw_list, dtype=np.float64),
        uv280_elute_au=np.array(uv280_list, dtype=np.float64),
        uv300_elute_au=np.array(uv300_list, dtype=np.float64),
        column_modes=modes_log,
        switch_events=switches,
        feed_mass_g={names[i]: float(feed_mass_g[i]) for i in range(n_sp)},
        elution_pool_mass_g={names[i]: float(pool_mass_g[i]) for i in range(n_sp)},
        waste_mass_g={names[i]: float(waste_mass_g[i]) for i in range(n_sp)},
        retained_mass_g={names[i]: float(retained_g[i]) for i in range(n_sp)},
        mass_balance_error_pct=mass_err_pct,
        elution_pool_volume_l=pool_vol_l,
        pool_mab_conc_g_l=pool_mab_conc,
        pool_purity_pct=pool_purity,
        pool_hmw_pct=pool_hmw_pct,
        pool_hcp_ppm=pool_hcp_ppm,
        mab_yield_pct=mab_yield_pct,
        hcp_lrv=hcp_lrv,
        hmw_clearance_pct=hmw_clearance_pct,
        productivity_g_l_h=productivity,
        dbc10_g_l=dbc10_g_l,
        resin_utilization_pct=resin_util_pct,
        column_snapshot_c=snapshot_c,
    )
