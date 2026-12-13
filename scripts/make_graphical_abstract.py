#!/usr/bin/env python3
"""Generate CMAME Graphical Abstract (1800 x 720 px @ 300 dpi) for Paper 13.

Colorblind-safe Okabe-Ito palette, distinct visual synthesis (not copied from Figs 1-6),
zero 'Graphical Abstract' header text inside the artwork.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent
SUB_DIR = PAPER_DIR / "submission"
SUB_DIR.mkdir(parents=True, exist_ok=True)


def _fmt_sci_tex(val: float, digits: int = 2) -> str:
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return f"{mant:.{digits}f}{{\\times}}10^{{{exp}}}"

OI_BLUE = "#0072B2"
OI_VERM = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_BLACK = "#1E293B"
SLATE_BG = "#F8FAFC"


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "mathtext.fontset": "stixsans",
        }
    )

    # 10.0 x 4.0 in at 300 dpi -> 3000 x 1200 px (>= 1328 x 531 CMAME spec)
    fig, ax = plt.subplots(figsize=(10.0, 4.0), dpi=300)
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 4.8)
    ax.axis("off")

    # Outer subtle framing cards for 3-column story: Input Hazards -> Unified Engine -> Certified Outputs
    cards = [
        (0.18, 0.22, 3.32, 4.36, OI_VERM, "#FFF7F4", "Dirty CAD & Variational Crimes"),
        (3.92, 0.22, 4.16, 4.36, OI_BLUE, "#F2F8FD", "Certified D-THB Poset Engine"),
        (8.50, 0.22, 3.32, 4.36, OI_GREEN, "#F2FBF7", "Exact Topology & $\\mathcal{O}(h^{p+1})$"),
    ]
    for x0, y0, w, h, col, bg, heading in cards:
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.16",
                facecolor=bg,
                edgecolor=col,
                linewidth=1.8,
            )
        )
        ax.text(
            x0 + 0.5 * w,
            y0 + h - 0.26,
            heading,
            ha="center",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color=col,
        )

    # --- Left Panel: 3 Failure Icons ---
    # 1. Curved normal crime + gap bridge
    th = np.linspace(0.25 * np.pi, 0.75 * np.pi, 40)
    ax.plot(1.05 + 0.65 * np.cos(th), 2.80 + 0.65 * np.sin(th), color=OI_BLUE, lw=2.2)
    ax.plot([1.05 + 0.65 * np.cos(0.75 * np.pi), 1.05, 1.05 + 0.65 * np.cos(0.25 * np.pi)],
            [2.80 + 0.65 * np.sin(0.75 * np.pi), 3.32, 2.80 + 0.65 * np.sin(0.25 * np.pi)],
            color=OI_VERM, lw=1.6, ls="--")
    ax.text(1.88, 3.35, "Flat normals $\\mathbf{n}_h$\n& gap bridging\n($-1$ $L^2$ order)", fontsize=8.5, va="center", color=OI_BLACK)

    # 2. Dirty B-rep septa / cavities
    ax.add_patch(Circle((1.05, 2.12), 0.42, facecolor="#FDE6D8", edgecolor=OI_VERM, lw=1.7))
    ax.plot([0.65, 1.45], [2.12, 2.12], color=OI_ORANGE, lw=2.0)
    ax.text(1.88, 2.12, "Septa, micro-slits\n& inverted cavities\n(broken Gauss parity)", fontsize=8.5, va="center", color=OI_BLACK)

    # 3. Sub-cell hole collapse + fasteners
    for gx in np.linspace(0.68, 1.42, 3):
        ax.plot([gx, gx], [0.65, 1.38], color="#94A3B8", lw=0.9)
    for gy in np.linspace(0.65, 1.38, 3):
        ax.plot([0.68, 1.42], [gy, gy], color="#94A3B8", lw=0.9)
    ax.add_patch(Circle((1.05, 1.02), 0.16, facecolor="white", edgecolor=OI_VERM, lw=1.6))
    ax.text(1.88, 1.02, "Off-grid collapse\n$b_k^{\\mathrm{disc}} \\to 0$ &\nspurious cocycles", fontsize=8.5, va="center", color=OI_BLACK)

    # --- Center Panel: 4 Certified Pipeline Blocks ---
    blocks = [
        (3.28, OI_VERM, "1. 6-Step Arbitrary-Genus Healing", "Pre-fin slit stitch, open-sheet $C_{\\mathrm{seam}}$\nsepta, nesting depth, local shift $\\tilde{\\mathbf{x}}$"),
        (2.34, OI_BLUE, "2. Certified NURBS Trimming", "$\\tau_{\\mathrm{geom},K}\\leq\\min(c_{\\mathrm{fid}}h_K^{p+1},0.25\\delta_{\\min})$,\n$\\tau_{\\mathbf{n},K}^{\\mathrm{weak}}\\leq c_{\\mathbf{n}}h_K^{p+1}$ (Strang exact)"),
        (1.40, OI_PURPLE, "3. 3-Stage $L_{\\mathrm{throat}}$ & Scale Gate", "18-plane winding + ray-bounce BFS\n$L_{\\mathrm{throat}}-2\\tau_{\\mathrm{geom},K}>\\sqrt{k}(p+1)h_K$"),
        (0.46, OI_GREEN, "4. 2D/3D Fixed-Point Mokriš Closure", "Support-complement acyclicity, $d$-form\ncontainment & unconditional child align"),
    ]
    for y_b, col, tit, sub in blocks:
        ax.add_patch(
            FancyBboxPatch(
                (4.12, y_b),
                3.76,
                0.76,
                boxstyle="round,pad=0.03,rounding_size=0.10",
                facecolor="white",
                edgecolor=col,
                linewidth=1.4,
            )
        )
        ax.text(4.24, y_b + 0.56, tit, fontsize=8.6, fontweight="bold", color=col, va="center")
        ax.text(4.24, y_b + 0.22, sub, fontsize=7.6, color=OI_BLACK, va="center", linespacing=1.18)

    for y_arr in (3.28, 2.34, 1.40):
        ax.annotate("", xy=(6.00, y_arr - 0.17), xytext=(6.00, y_arr - 0.02),
                    arrowprops=dict(arrowstyle="->", color=OI_BLACK, lw=1.4))

    # --- Connecting Big Arrows ---
    ax.annotate("", xy=(3.90, 2.40), xytext=(3.53, 2.40),
                arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.18", color=OI_BLUE, lw=2.4), zorder=5)
    ax.annotate("", xy=(8.48, 2.40), xytext=(8.11, 2.40),
                arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.18", color=OI_GREEN, lw=2.4), zorder=5)

    res = json.loads((PAPER_DIR / "generated" / "p13_results.json").read_text(encoding="utf-8"))
    bm1 = res["bm1"]
    bm2 = res["bm2"]
    bm4 = res["bm4"]
    bm5 = res["bm5"]

    slip_p4 = bm1["annulus_2d"]["vector_slip"]["p4"]
    slip_ratio = slip_p4["b1_flat"]["last_l2"] / slip_p4["b2_nurbs_n"]["last_l2"]
    slip_l2_nurbs = slip_p4["b2_nurbs_n"]["last_l2"]
    slip_rate_nurbs = slip_p4["b2_nurbs_n"]["last_l2_rate"]
    far_loc_div = bm2["cell_clipping"]["sphere_far_origin"]["max_div_loc_over_h2"]

    db_res = bm4["cases_2d"]["m1_diag_bar_8x8"]
    ring_res = bm4["cases_3d"]["interior_torus_ring"]
    max_cochain = max(db_res["res"], ring_res["res"])
    exp_cochain = int(round(math.log10(max_cochain))) if max_cochain > 0 else -14

    sc_max = bm5["fastener_scaling"][-1]
    n_roi = sc_max["selective_ROI_leaves"]
    n_inert = sc_max["N_inert"]
    ratio_adapt = sc_max["adaptive_global_leaves"] / n_roi
    ratio_unif = sc_max["uniform_global_leaves"] / n_roi

    # --- Right Panel: 3 Quantitative Triumphs (JSON-driven) ---
    # Metric 1: Quartic vector slip
    ax.add_patch(FancyBboxPatch((8.68, 3.04), 2.96, 1.00, boxstyle="round,pad=0.03,rounding_size=0.10",
                                facecolor="white", edgecolor=OI_BLUE, lw=1.3))
    ax.text(10.16, 3.79, f"{int(round(slip_ratio)):,}$\\times$ Lower Vector-Slip Error", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=OI_BLUE)
    ax.text(10.16, 3.36, f"Quartic $L^2$: ${_fmt_sci_tex(slip_l2_nurbs)}$ (rate {slip_rate_nurbs:.2f})\nGauss parity: ${_fmt_sci_tex(far_loc_div)}h_K^2$",
            ha="center", va="center", fontsize=8.0, color=OI_BLACK, linespacing=1.28)

    # Metric 2: Exact Betti numbers
    ax.add_patch(FancyBboxPatch((8.68, 1.77), 2.96, 1.00, boxstyle="round,pad=0.03,rounding_size=0.10",
                                facecolor="white", edgecolor=OI_GREEN, lw=1.3))
    ax.text(10.16, 2.52, "Exact 2D & 3D Cohomology ($b_k$)", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=OI_GREEN)
    ax.text(10.16, 2.09, f"2D bar $b_1: {db_res['raw_b'][1]}\\!\\to\\!{db_res['closed_b'][1]}$; 3D ring $b_2: {ring_res['raw_b'][2]}\\!\\to\\!{ring_res['closed_b'][2]}$\nAll spurious $b_k$ cleared ($\\|D^{{k+1}}D^k\\|\\!\\sim\\!10^{{{exp_cochain}}}$)",
            ha="center", va="center", fontsize=8.0, color=OI_BLACK, linespacing=1.28)

    # Metric 3: Selective ROI fastener scaling
    ax.add_patch(FancyBboxPatch((8.68, 0.50), 2.96, 1.00, boxstyle="round,pad=0.03,rounding_size=0.10",
                                facecolor="white", edgecolor=OI_PURPLE, lw=1.3))
    ax.text(10.16, 1.25, f"{ratio_adapt:.1f}$\\times$ Fewer Leaves vs Adaptive", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=OI_PURPLE)
    ax.text(10.16, 0.82, f"Flat {n_roi} leaves across {n_inert} fasteners\n({ratio_unif:.1f}$\\times$ vs uniform) via $>p\\,h_0$ buffer",
            ha="center", va="center", fontsize=8.0, color=OI_BLACK, linespacing=1.28)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(SUB_DIR / "graphical_abstract.png", dpi=300)
    fig.savefig(SUB_DIR / "graphical_abstract.pdf")
    plt.close(fig)
    print("Generated submission/graphical_abstract.{png,pdf}")


if __name__ == "__main__":
    main()
