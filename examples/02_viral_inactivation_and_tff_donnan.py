"""Example 02: Continuous Helical Viral Inactivation RTD/LRV & TFF Donnan Formulation.

Couples continuous low-pH retroviral clearance (exact Henderson-Hasselbalch citrate/Tris
titration + Crank-Nicolson axial-dispersion RTD) directly into 3-stage TFF (UF1 -> DF -> UF2)
membrane concentration, highlighting bypass channeling failure and Donnan excipient shift.
"""

from __future__ import annotations

from elutria.ascii_viz import render_tff_curves, render_viral_rtd_chart
from elutria.models import TFFConfig, ViralReactorConfig
from elutria.tff_membrane import simulate_tff_ufdf
from elutria.viral_inactivation import simulate_viral_inactivation


def main() -> None:
    print("=== EXAMPLE 02: HELICAL VIRAL INACTIVATION & TFF DONNAN FORMULATION ===")
    vi_ok = simulate_viral_inactivation(ViralReactorConfig(target_ph=3.50))
    vi_bypass = simulate_viral_inactivation(
        ViralReactorConfig(target_ph=3.50, bypass_channel_fraction=0.06)
    )

    print(render_viral_rtd_chart(vi_ok))
    print("")
    print(
        f"  Channeling Fault Check (6% bypass): t_min dropped "
        f"{vi_ok.t_min_05pct_min:.1f} -> {vi_bypass.t_min_05pct_min:.1f} min, "
        f"LRV(t_min) dropped {vi_ok.lrv_conservative_tmin:.2f} -> "
        f"{vi_bypass.lrv_conservative_tmin:.2f} (Compliant={vi_bypass.lrv_compliant})"
    )
    print("")

    tff_cfg = TFFConfig(
        initial_mab_g_l=max(vi_ok.outlet_mab_conc_g_l, 10.0),
        uf1_target_g_l=45.0,
        uf2_target_g_l=120.0,
        diafiltration_volumes=6.0,
    )
    tff_res = simulate_tff_ufdf(tff_cfg)
    print(render_tff_curves(tff_res))


if __name__ == "__main__":
    main()
