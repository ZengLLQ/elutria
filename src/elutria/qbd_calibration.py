"""ICH Q8 QbD Design-Space Calibration, Saltelli-Sobol Sensitivity & Capability Analysis.

Provides parameter identification, global variance-based sensitivity decomposition,
and Quality-by-Design (QbD) probabilistic Design Space mapping for continuous
biologics downstream purification and lyophilization:
  1. Nonlinear bounded least-squares calibration of lyophilization Knudsen cake
     resistance :math:`R_p(L_d) = R_{p0} + A_1 L_d / (1 + A_2 L_d)`.
  2. Nonlinear bounded least-squares calibration of Steric Mass Action (SMA) mAb
     adsorption parameters :math:`(K_a, \\nu)` from batch equilibrium salt-sweep data.
  3. **Saltelli-Jansen Sobol Global Sensitivity Analysis** estimating first-order
     (:math:`S_i`) and total-order (:math:`S_{Ti}`) variance contributions of CPPs.
  4. **ICH Q8 QbD 2D Design Space Mapper** computing Monte Carlo joint Probability
     of Success :math:`P(\\text{all CQAs in spec} \\mid \\text{CPP})` and process
     capability indices (:math:`C_p, C_{pk}, P_{pk}`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

from elutria.chromatography import solve_sma_equilibrium
from elutria.lyophilization import (
    cake_vapor_resistance_rp,
    simulate_lyophilization,
)
from elutria.models import (
    ChromatographyConfig,
    ChromatographySpecies,
    LyophilizationConfig,
    TFFConfig,
    ViralReactorConfig,
)
from elutria.tff_membrane import simulate_tff_ufdf
from elutria.viral_inactivation import simulate_viral_inactivation


@dataclass(frozen=True)
class CalibrationFitResult:
    """Nonlinear parameter estimation diagnostics against noisy experimental data."""

    model_name: str
    true_params: Dict[str, float]
    fitted_params: Dict[str, float]
    relative_errors_pct: Dict[str, float]
    rmse: float
    r_squared: float
    n_observations: int
    converged: bool


@dataclass(frozen=True)
class SobolSensitivityResult:
    """Saltelli-Jansen first-order (S_i) and total-order (S_Ti) Sobol sensitivity indices."""

    output_name: str
    parameter_names: Tuple[str, ...]
    first_order: Dict[str, float]
    total_order: Dict[str, float]
    n_base_samples: int
    total_evaluations: int
    output_mean: float
    output_std: float


@dataclass
class QbDDesignSpaceResult:
    """ICH Q8 2D Quality-by-Design probabilistic Design Space map and capability metrics."""

    x_name: str
    y_name: str
    x_grid: np.ndarray
    y_grid: np.ndarray
    prob_success_grid: np.ndarray  # shape (len(y_grid), len(x_grid)), values in [0, 1]
    design_space_coverage_pct: float
    optimal_cpp: Dict[str, float]
    optimal_prob_success: float
    lrv_cpk: float
    margin_cpk: float
    moisture_cpk: float
    mc_draws_per_point: int


def calibrate_lyo_cake_resistance(
    cfg: LyophilizationConfig | None = None,
    noise_rel_std: float = 0.015,
    n_obs: int = 18,
    seed: int = 42,
) -> CalibrationFitResult:
    """Calibrate Knudsen dried-cake vapor resistance parameters ``(rp0, a1, a2)`` via TRF least squares."""
    base = cfg or LyophilizationConfig()
    rng = np.random.default_rng(seed)
    l0 = base.cake_height_m()
    ld_obs = np.linspace(0.0002, l0 * 0.95, n_obs)
    rp_true = np.array([cake_vapor_resistance_rp(float(x), base) for x in ld_obs], dtype=np.float64)
    rp_noisy = rp_true * (1.0 + rng.normal(0.0, noise_rel_std, size=n_obs))

    # Optimize normalized dimensionless scales for conditioning
    scale_vec = np.array([1.0e4, 1.0e7, 10.0], dtype=np.float64)
    p0 = np.array([base.rp0_m_s * 1.25, base.rp_a1 * 0.78, base.rp_a2 * 1.30]) / scale_vec

    def residuals(p_norm: np.ndarray) -> np.ndarray:
        rp0, a1, a2 = p_norm * scale_vec
        pred = rp0 + (a1 * ld_obs) / (1.0 + a2 * ld_obs)
        return np.asarray((pred - rp_noisy) / np.maximum(rp_noisy, 1.0), dtype=np.float64)

    res = least_squares(
        residuals,
        p0,
        bounds=(np.array([0.5, 0.5, 0.1]), np.array([50.0, 50.0, 60.0])),
        ftol=1.0e-12,
        xtol=1.0e-12,
    )
    rp0_f, a1_f, a2_f = (res.x * scale_vec).tolist()
    pred_f = rp0_f + (a1_f * ld_obs) / (1.0 + a2_f * ld_obs)

    rmse = float(np.sqrt(np.mean((pred_f - rp_noisy) ** 2)))
    ss_res = float(np.sum((rp_noisy - pred_f) ** 2))
    ss_tot = max(float(np.sum((rp_noisy - np.mean(rp_noisy)) ** 2)), 1.0e-12)
    r2 = 1.0 - ss_res / ss_tot

    true_d = {"rp0_m_s": base.rp0_m_s, "rp_a1": base.rp_a1, "rp_a2": base.rp_a2}
    fit_d = {"rp0_m_s": rp0_f, "rp_a1": a1_f, "rp_a2": a2_f}
    rel_err = {
        k: abs(fit_d[k] - true_d[k]) / max(abs(true_d[k]), 1.0e-12) * 100.0 for k in true_d
    }
    return CalibrationFitResult(
        model_name="Lyophilization_Knudsen_Rp",
        true_params=true_d,
        fitted_params=fit_d,
        relative_errors_pct=rel_err,
        rmse=rmse,
        r_squared=r2,
        n_observations=n_obs,
        converged=bool(res.success),
    )


def calibrate_sma_isotherm(
    cfg: ChromatographyConfig | None = None,
    noise_rel_std: float = 0.015,
    seed: int = 42,
) -> CalibrationFitResult:
    """Calibrate mAb Steric Mass Action ``(ka_eq, nu_charge, sigma_steric)`` from isotherm data."""
    base = cfg or ChromatographyConfig()
    sp0 = base.species[0]
    rng = np.random.default_rng(seed)

    # Multi-salt, multi-concentration batch equilibrium binding grid
    c_grid = np.array([0.4, 1.0, 2.5, 4.5, 8.0], dtype=np.float64)
    m_grid = np.array([0.10, 0.20, 0.40, 0.70], dtype=np.float64)
    c_pts, m_pts = np.meshgrid(c_grid, m_grid)
    c_flat = c_pts.ravel()[None, :]
    m_flat = m_pts.ravel()
    n_obs = len(m_flat)

    q_true = solve_sma_equilibrium(
        c_flat, m_flat, (sp0,), base.ligand_capacity_g_l
    )[0]
    q_noisy = np.maximum(q_true * (1.0 + rng.normal(0.0, noise_rel_std, size=n_obs)), 1.0e-4)

    def residuals(params: np.ndarray) -> np.ndarray:
        ka_v, nu_v, sig_v = float(params[0]), float(params[1]), float(params[2])
        cand = ChromatographySpecies(
            name=sp0.name,
            feed_conc_g_l=sp0.feed_conc_g_l,
            mw_kda=sp0.mw_kda,
            ka_eq=ka_v,
            nu_charge=nu_v,
            sigma_steric=sig_v,
            k_ldf_s=sp0.k_ldf_s,
        )
        q_pred = solve_sma_equilibrium(c_flat, m_flat, (cand,), base.ligand_capacity_g_l)[0]
        return np.asarray((q_pred - q_noisy) / np.maximum(q_noisy, 0.5), dtype=np.float64)

    p0 = np.array([sp0.ka_eq * 1.35, sp0.nu_charge * 0.80, sp0.sigma_steric * 1.35], dtype=np.float64)
    res = least_squares(
        residuals,
        p0,
        bounds=(np.array([0.1, 0.5, 0.05]), np.array([15.0, 8.0, 10.0])),
        ftol=1.0e-11,
        xtol=1.0e-11,
    )
    ka_f, nu_f, sig_f = float(res.x[0]), float(res.x[1]), float(res.x[2])
    cand_f = ChromatographySpecies(
        name=sp0.name,
        feed_conc_g_l=sp0.feed_conc_g_l,
        mw_kda=sp0.mw_kda,
        ka_eq=ka_f,
        nu_charge=nu_f,
        sigma_steric=sig_f,
        k_ldf_s=sp0.k_ldf_s,
    )
    q_pred_f = solve_sma_equilibrium(c_flat, m_flat, (cand_f,), base.ligand_capacity_g_l)[0]
    rmse = float(np.sqrt(np.mean((q_pred_f - q_noisy) ** 2)))
    ss_res = float(np.sum((q_noisy - q_pred_f) ** 2))
    ss_tot = max(float(np.sum((q_noisy - np.mean(q_noisy)) ** 2)), 1.0e-12)
    r2 = 1.0 - ss_res / ss_tot

    true_d = {"ka_eq": sp0.ka_eq, "nu_charge": sp0.nu_charge, "sigma_steric": sp0.sigma_steric}
    fit_d = {"ka_eq": ka_f, "nu_charge": nu_f, "sigma_steric": sig_f}
    rel_err = {k: abs(fit_d[k] - true_d[k]) / max(abs(true_d[k]), 1.0e-12) * 100.0 for k in true_d}

    return CalibrationFitResult(
        model_name="Chromatography_SMA_Isotherm",
        true_params=true_d,
        fitted_params=fit_d,
        relative_errors_pct=rel_err,
        rmse=rmse,
        r_squared=r2,
        n_observations=n_obs,
        converged=bool(res.success),
    )


def _evaluate_downstream_cqa_score(x_unit: np.ndarray) -> float:
    """Evaluate a scalar composite downstream CQA quality index over 4 normalized CPPs in [0, 1].

    Parameters mapped from ``x_unit``:
      - ``x[0]``: Viral Inactivation flow rate in [0.055, 0.095] L/min
      - ``x[1]``: Viral Inactivation target pH in [3.30, 3.72]
      - ``x[2]``: TFF TMP setpoint in [1.05, 1.95] bar
      - ``x[3]``: Lyophilization chamber pressure in [8.0, 22.0] Pa

    Returns a continuous composite CQA index combining viral LRV clearance, TFF throughput
    recovery, and lyophilization collapse safety margin.
    """
    vi_flow = 0.055 + float(x_unit[0]) * (0.095 - 0.055)
    vi_ph = 3.30 + float(x_unit[1]) * (3.72 - 3.30)
    tff_tmp = 1.05 + float(x_unit[2]) * (1.95 - 1.05)
    lyo_p = 8.0 + float(x_unit[3]) * (22.0 - 8.0)

    vi_res = simulate_viral_inactivation(
        ViralReactorConfig(flow_rate_l_min=vi_flow, target_ph=vi_ph, n_grid=36)
    )
    tff_res = simulate_tff_ufdf(
        TFFConfig(tmp_bar=tff_tmp, initial_volume_l=4.0, diafiltration_volumes=4.0)
    )
    lyo_res = simulate_lyophilization(
        LyophilizationConfig(
            chamber_pressure_pa=lyo_p,
            dt_s=600.0,
            use_mpc=False,
        )
    )

    # Dimensionless CQA desirability index
    lrv_term = min(vi_res.lrv_conservative_tmin, 8.0) / 5.0
    hmw_penalty = 0.35 * (vi_res.outlet_hmw_pct - 1.0)
    tff_term = 0.015 * tff_res.mean_flux_lmh
    lyo_margin_term = 0.40 * lyo_res.min_collapse_margin_c
    return float(lrv_term - hmw_penalty + tff_term + lyo_margin_term)


def run_sobol_sensitivity(
    n_base_samples: int = 24,
    seed: int = 42,
) -> SobolSensitivityResult:
    """Run Saltelli-Jansen Sobol variance-based global sensitivity across 4 downstream CPPs.

    Uses Saltelli independent matrices ``A`` and ``B`` of size ``(N, k)`` and cross-matrices
    ``AB_i`` (all columns from ``A`` except column ``i`` from ``B``), applying the unbiased
    Saltelli-2010 first-order and Jansen-1999 total-order estimators:

    .. math::
        S_i = \\frac{\\frac{1}{N} \\sum y_B (y_{AB_i} - y_A)}{\\text{Var}(y)},
        \\qquad
        S_{Ti} = \\frac{\\frac{1}{2N} \\sum (y_A - y_{AB_i})^2}{\\text{Var}(y)}
    """
    names = ("vi_flow_l_min", "vi_target_ph", "tff_tmp_bar", "lyo_pressure_pa")
    k = len(names)
    rng = np.random.default_rng(seed)

    # Stratified Latin-Hypercube sampling for low-discrepancy variance reduction
    def lhs_matrix(n: int, dim: int) -> np.ndarray:
        mat = np.zeros((n, dim), dtype=np.float64)
        for d in range(dim):
            perm = rng.permutation(n)
            mat[:, d] = (perm + rng.uniform(0.0, 1.0, size=n)) / float(n)
        return mat

    a_mat = lhs_matrix(n_base_samples, k)
    b_mat = lhs_matrix(n_base_samples, k)

    y_a = np.array([_evaluate_downstream_cqa_score(a_mat[r]) for r in range(n_base_samples)])
    y_b = np.array([_evaluate_downstream_cqa_score(b_mat[r]) for r in range(n_base_samples)])

    y_all = np.concatenate([y_a, y_b])
    var_y = max(float(np.var(y_all, ddof=1)), 1.0e-12)

    s1_map: Dict[str, float] = {}
    st_map: Dict[str, float] = {}
    total_evals = 2 * n_base_samples

    for i, pname in enumerate(names):
        ab_i = a_mat.copy()
        ab_i[:, i] = b_mat[:, i]
        y_ab = np.array([_evaluate_downstream_cqa_score(ab_i[r]) for r in range(n_base_samples)])
        total_evals += n_base_samples

        s1_raw = float(np.mean(y_b * (y_ab - y_a))) / var_y
        st_raw = float(0.5 * np.mean((y_a - y_ab) ** 2)) / var_y
        s1_clamped = float(np.clip(s1_raw, 0.0, 1.0))
        st_clamped = float(np.clip(max(st_raw, s1_clamped), 0.0, 1.25))
        s1_map[pname] = s1_clamped
        st_map[pname] = st_clamped

    return SobolSensitivityResult(
        output_name="Composite_Downstream_CQA_Index",
        parameter_names=names,
        first_order=s1_map,
        total_order=st_map,
        n_base_samples=n_base_samples,
        total_evaluations=total_evals,
        output_mean=float(np.mean(y_all)),
        output_std=float(np.std(y_all, ddof=1)),
    )


def compute_process_capability(
    samples: np.ndarray,
    lsl: float | None = None,
    usl: float | None = None,
) -> float:
    """Compute one-sided or two-sided process capability index :math:`C_{pk}`."""
    arr = np.asarray(samples, dtype=np.float64)
    mean = float(np.mean(arr))
    std = max(float(np.std(arr, ddof=1)), 1.0e-6)
    vals: List[float] = []
    if lsl is not None:
        vals.append((mean - lsl) / (3.0 * std))
    if usl is not None:
        vals.append((usl - mean) / (3.0 * std))
    if not vals:
        raise ValueError("At least one specification limit (lsl or usl) must be provided")
    return float(min(vals))


def map_qbd_design_space(
    n_x: int = 7,
    n_y: int = 7,
    mc_draws: int = 8,
    seed: int = 42,
) -> QbDDesignSpaceResult:
    """Map ICH Q8 2D Design Space over ``(lyo_chamber_pressure_pa, vi_target_ph)``.

    At every grid node, evaluates Monte Carlo process variability (+/- 0.05 pH sensor
    jitter, +/- 1.5 Pa vacuum jitter, +/- 6% flow/resistance variability) and scores
    joint CQA pass probability:
      - Viral Inactivation conservative LRV >= 4.0
      - Lyophilization cake collapse margin >= 0.5 degC (zero collapse)
      - Final residual moisture <= 1.0%
    """
    rng = np.random.default_rng(seed)
    x_grid = np.linspace(8.0, 26.0, n_x)  # chamber pressure (Pa)
    y_grid = np.linspace(3.35, 3.82, n_y)  # viral inactivation target pH

    prob_grid = np.zeros((n_y, n_x), dtype=np.float64)
    best_p = -1.0
    best_cpp = {"lyo_chamber_pressure_pa": 11.5, "vi_target_ph": 3.50}

    for iy, ph_nom in enumerate(y_grid):
        for ix, p_nom in enumerate(x_grid):
            passes = 0
            for _ in range(mc_draws):
                ph_j = float(np.clip(ph_nom + rng.normal(0.0, 0.045), 3.10, 4.10))
                flow_j = float(np.clip(0.068 * (1.0 + rng.normal(0.0, 0.06)), 0.04, 0.12))
                p_j = float(np.clip(p_nom + rng.normal(0.0, 1.4), 5.0, 45.0))
                rp_mult = float(np.clip(1.0 + rng.normal(0.0, 0.07), 0.75, 1.30))

                vi_r = simulate_viral_inactivation(
                    ViralReactorConfig(flow_rate_l_min=flow_j, target_ph=ph_j, n_grid=30)
                )
                lyo_r = simulate_lyophilization(
                    LyophilizationConfig(
                        chamber_pressure_pa=p_j,
                        rp_a1=9.5e7 * rp_mult,
                        dt_s=600.0,
                        use_mpc=False,
                    )
                )
                if (
                    vi_r.lrv_conservative_tmin >= 4.0
                    and lyo_r.min_collapse_margin_c >= 0.5
                    and lyo_r.final_moisture_pct <= 1.0
                ):
                    passes += 1
            prob = passes / float(mc_draws)
            prob_grid[iy, ix] = prob
            if prob > best_p:
                best_p = prob
                best_cpp = {
                    "lyo_chamber_pressure_pa": float(p_nom),
                    "vi_target_ph": float(ph_nom),
                }

    # Evaluate process capability C_pk at optimal Normal Operating Range (NOR) with MPC active
    n_cap = 20
    lrv_samps = np.zeros(n_cap, dtype=np.float64)
    margin_samps = np.zeros(n_cap, dtype=np.float64)
    moist_samps = np.zeros(n_cap, dtype=np.float64)
    for k in range(n_cap):
        ph_k = float(np.clip(best_cpp["vi_target_ph"] + rng.normal(0.0, 0.03), 3.20, 3.80))
        flow_k = float(np.clip(0.068 * (1.0 + rng.normal(0.0, 0.04)), 0.045, 0.095))
        p_k = float(np.clip(best_cpp["lyo_chamber_pressure_pa"] + rng.normal(0.0, 0.8), 6.0, 20.0))
        vi_k = simulate_viral_inactivation(
            ViralReactorConfig(flow_rate_l_min=flow_k, target_ph=ph_k, n_grid=32)
        )
        lyo_k = simulate_lyophilization(
            LyophilizationConfig(chamber_pressure_pa=p_k, dt_s=600.0, use_mpc=True)
        )
        lrv_samps[k] = vi_k.lrv_conservative_tmin
        margin_samps[k] = lyo_k.min_collapse_margin_c
        moist_samps[k] = lyo_k.final_moisture_pct

    coverage = float(np.mean(prob_grid >= 0.85)) * 100.0
    return QbDDesignSpaceResult(
        x_name="lyo_chamber_pressure_pa",
        y_name="vi_target_ph",
        x_grid=x_grid,
        y_grid=y_grid,
        prob_success_grid=prob_grid,
        design_space_coverage_pct=coverage,
        optimal_cpp=best_cpp,
        optimal_prob_success=best_p,
        lrv_cpk=compute_process_capability(lrv_samps, lsl=4.0),
        margin_cpk=compute_process_capability(margin_samps, lsl=0.0),
        moisture_cpk=compute_process_capability(moist_samps, usl=1.0),
        mc_draws_per_point=mc_draws,
    )
