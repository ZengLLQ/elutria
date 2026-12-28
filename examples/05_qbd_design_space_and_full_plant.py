"""Example 05: ICH Q8 QbD Design Space, Saltelli-Sobol Sensitivity & Full Plant GMP Release.

Executes nonlinear parameter calibration (Knudsen Rp & SMA isotherm), Saltelli-Jansen
Sobol sensitivity, ICH Q8 2D Design Space probability mapping, and a complete end-to-end
sterile mAb downstream manufacturing batch with PAT RTRT, DSCSA serialization, and
24-month ICH Q1A cold-chain stability forecasting.
"""

from __future__ import annotations

from elutria.ascii_viz import (
    render_pat_control_chart,
    render_plant_executive_dashboard,
    render_qbd_design_space,
)
from elutria.models import FaultScenario, build_default_plant_config
from elutria.pipeline import run_downstream_plant
from elutria.qbd_calibration import (
    calibrate_lyo_cake_resistance,
    calibrate_sma_isotherm,
    map_qbd_design_space,
    run_sobol_sensitivity,
)


def main() -> None:
    print("=== EXAMPLE 05: ICH Q8 QbD DESIGN SPACE & INTEGRATED PLANT GMP RELEASE ===")
    cal_rp = calibrate_lyo_cake_resistance(seed=42)
    cal_sma = calibrate_sma_isotherm(seed=42)
    print(
        f"Calibrations: Lyo_Rp R^2={cal_rp.r_squared:.5f} | "
        f"SMA_Isotherm R^2={cal_sma.r_squared:.5f}"
    )

    sobol = run_sobol_sensitivity(n_base_samples=10, seed=42)
    qbd = map_qbd_design_space(n_x=5, n_y=5, mc_draws=4, seed=42)
    print("")
    print(render_qbd_design_space(qbd, sobol))
    print("")

    cfg = build_default_plant_config(fault=FaultScenario.NORMAL, seed=42)
    report = run_downstream_plant(cfg)
    print(render_plant_executive_dashboard(report))
    print("")
    print(render_pat_control_chart(report.pat_pca))


if __name__ == "__main__":
    main()
