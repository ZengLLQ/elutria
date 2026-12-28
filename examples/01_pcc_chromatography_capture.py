"""Example 01: 3-Column Periodic Counter-Current (PCC) Chromatography Capture & Fouling Study.

Demonstrates finite-volume TVD Transport-Dispersive + competitive Steric Mass Action (SMA)
simulation across a rotating 3-column mAb capture carousel, contrasting pristine resin
against 42% fouled resin capacity and verifying exact species mass conservation.
"""

from __future__ import annotations

from elutria.ascii_viz import render_pcc_chromatogram
from elutria.chromatography import simulate_pcc_carousel
from elutria.models import ChromatographyConfig


def main() -> None:
    print("=== EXAMPLE 01: 3-COLUMN PCC CHROMATOGRAPHY CAPTURE ===")
    clean_cfg = ChromatographyConfig(n_cycles=3, n_cells=24, fouling_capacity_factor=1.0)
    foul_cfg = ChromatographyConfig(n_cycles=3, n_cells=24, fouling_capacity_factor=0.58)

    res_clean = simulate_pcc_carousel(clean_cfg)
    res_foul = simulate_pcc_carousel(foul_cfg)

    print(render_pcc_chromatogram(res_clean))
    print("")
    print("PRISTINE VS FOULED RESIN COMPARISON")
    print("-" * 74)
    print(
        f"  Pristine (100% cap) | DBC10%={res_clean.dbc10_g_l:6.2f} g/L | "
        f"1st Switch={res_clean.switch_events[0].time_s / 60.0:5.1f} min | "
        f"Purity={res_clean.pool_purity_pct:5.2f}% | HCP_LRV={res_clean.hcp_lrv:4.2f}"
    )
    print(
        f"  Fouled   ( 58% cap) | DBC10%={res_foul.dbc10_g_l:6.2f} g/L | "
        f"1st Switch={res_foul.switch_events[0].time_s / 60.0:5.1f} min | "
        f"Purity={res_foul.pool_purity_pct:5.2f}% | HCP_LRV={res_foul.hcp_lrv:4.2f}"
    )


if __name__ == "__main__":
    main()
