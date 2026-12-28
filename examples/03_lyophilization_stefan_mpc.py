"""Example 03: Sterile Vial Lyophilization Moving-Boundary Stefan PDE & Shelf-MPC Study.

Contrasts receding-horizon collapse-safe Shelf-MPC against open-loop shelf ramps under
both nominal vacuum (11.5 Pa) and a mid-cycle chamber vacuum excursion (+32 Pa),
quantifying cycle time, collapse margin, residual moisture, and energy conservation.
"""

from __future__ import annotations

from elutria.ascii_viz import render_lyo_trajectory
from elutria.lyophilization import simulate_lyophilization
from elutria.models import LyophilizationConfig


def main() -> None:
    print("=== EXAMPLE 03: LYOPHILIZATION STEFAN PDE & SHELF-TEMPERATURE MPC ===")
    mpc_nom = simulate_lyophilization(LyophilizationConfig(use_mpc=True))
    open_nom = simulate_lyophilization(LyophilizationConfig(use_mpc=False))
    open_leak = simulate_lyophilization(
        LyophilizationConfig(use_mpc=False, pressure_excursion_pa=32.0)
    )
    mpc_leak = simulate_lyophilization(
        LyophilizationConfig(use_mpc=True, pressure_excursion_pa=32.0)
    )

    print(render_lyo_trajectory(mpc_nom))
    print("")
    print("SHELF CONTROL STRATEGY BENCHMARK")
    print("-" * 74)
    rows = [
        ("Nominal Shelf-MPC", mpc_nom),
        ("Nominal Open-Loop", open_nom),
        ("Vacuum Leak Open-Loop", open_leak),
        ("Vacuum Leak Shelf-MPC", mpc_leak),
    ]
    for label, res in rows:
        print(
            f"  {label:<22s} | Cycle={res.total_cycle_h:5.2f} h | "
            f"MinMargin={res.min_collapse_margin_c:+6.2f} C | "
            f"Collapse={str(res.cake_collapse_occurred):<5s} | "
            f"Moisture={res.final_moisture_pct:5.3f}%"
        )


if __name__ == "__main__":
    main()
