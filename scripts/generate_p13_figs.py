#!/usr/bin/env python3
"""Generate 6 publication-quality vector PDF figures for Paper 13 from verified generated/p13_results.json."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Wedge
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PAPER_DIR / "generated" / "p13_results.json"
FIGS_DIR = PAPER_DIR / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERM = "#D55E00"
OI_GREEN = "#009E73"
OI_PURPLE = "#CC79A7"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_BLACK = "#1A1A1A"
OI_GREY = "#7F7F7F"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "figure.titlesize": 10.5,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.5,
    "pdf.fonttype": 42,
})


def load_data() -> dict:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 1: Unified Coupled Failure Modes & 4-Stage Pipeline Schematic
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Coupled Geometric & Topological Hazards on a Cut Grid
    ax1.set_xlim(0, 4)
    ax1.set_ylim(0, 3.2)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("(a) Coupled Geometric Crimes & Scale-Separation Failures", fontweight="bold", pad=6)

    # Background Cartesian grid
    for gx in np.linspace(0.2, 3.8, 7):
        ax1.plot([gx, gx], [0.2, 3.0], color="#D8DEE9", lw=0.7, zorder=0)
    for gy in np.linspace(0.2, 3.0, 6):
        ax1.plot([0.2, 3.8], [gy, gy], color="#D8DEE9", lw=0.7, zorder=0)

    # Left hazard: Narrow curved gap bridged by coarse planar facets
    th = np.linspace(-0.55, 0.55, 80)
    r_in, r_out = 0.85, 0.98
    cx_g, cy_g = 0.25, 1.65
    ax1.plot(cx_g + r_in * np.cos(th), cy_g + r_in * np.sin(th), color=OI_BLUE, lw=1.8, label="Exact NURBS shells")
    ax1.plot(cx_g + r_out * np.cos(th), cy_g + r_out * np.sin(th), color=OI_BLUE, lw=1.8)
    # Coarse chord bridging gap
    th_c = np.array([-0.52, 0.0, 0.52])
    ax1.plot(cx_g + r_out * np.cos(th_c), cy_g + r_out * np.sin(th_c), "--", color=OI_VERM, lw=1.5, label="Coarse facet chord")
    ax1.scatter([cx_g + r_out * math.cos(0.0) - 0.14], [cy_g], color=OI_VERM, s=28, zorder=5)
    ax1.annotate("Gap bridged\n($\\tau_{\\mathrm{geom}} > 0.5\\,\\delta_{\\min}$)", xy=(1.10, 1.65), xytext=(0.30, 2.52),
                 arrowprops=dict(arrowstyle="->", color=OI_VERM, lw=1.0), fontsize=7.5, color=OI_VERM, fontweight="bold")

    # Right-top hazard: Off-grid circular hole wrapped around by p>=2 spline support
    hx, hy, hr = 2.65, 2.25, 0.34
    hole = Circle((hx, hy), hr, facecolor="#FCEAE6", edgecolor=OI_VERM, lw=1.5, zorder=3)
    ax1.add_patch(hole)
    # Spline support box (p+1)h wrapping around hole
    supp = patches.Rectangle((hx - 0.60, hy - 0.60), 1.20, 1.20, facecolor="none", edgecolor=OI_PURPLE, ls="-.", lw=1.4, zorder=4)
    ax1.add_patch(supp)
    ax1.text(hx, hy, "$L_{\\mathrm{throat}}$", ha="center", va="center", fontsize=7.5, color=OI_VERM, fontweight="bold", zorder=5)
    ax1.text(2.65, 1.46, "Wrap-around ($p\\,h_\\ell > L_{\\mathrm{throat}}$)\n$\\Rightarrow b_1^{\\mathrm{disc}} \\to 0$", ha="center", va="top", fontsize=7.3, color=OI_PURPLE)

    # Right-bottom hazard: C0 crease + vector slip normal mismatch
    cx_b, cy_b = 2.55, 0.45
    arc_x = np.linspace(1.9, 3.2, 50)
    arc_y = cy_b + 0.35 * np.sin(np.pi * (arc_x - 1.9) / 1.3)
    ax1.plot(arc_x, arc_y, color=OI_GREEN, lw=1.8)
    ax1.scatter([1.9, 3.2], [cy_b, cy_b], color=OI_ORANGE, s=35, zorder=5)
    ax1.annotate("$C^0$ crease\n(patch-split)", xy=(1.9, cy_b), xytext=(1.35, 0.25),
                 arrowprops=dict(arrowstyle="->", color=OI_ORANGE, lw=0.9), fontsize=7.2, color=OI_ORANGE)
    ax1.annotate("NURBS $\\mathbf{n}$ vs flat $\\mathbf{n}_h$\n($\\mathcal{O}(h^{-1}\\tau_{\\mathbf{n}}^2)$ slip crime)", xy=(2.55, cy_b + 0.35), xytext=(2.48, 0.90),
                 arrowprops=dict(arrowstyle="->", color=OI_GREEN, lw=0.9), fontsize=7.2, color=OI_GREEN, ha="center")

    # Panel (b): 4-Stage Certified Pipeline
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("(b) Certified NURBS-to-Scale-Separated D-THB Pipeline", fontweight="bold", pad=6)

    stages = [
        (8.0, OI_VERM, "1. Arbitrary-Genus B-Rep Healing",
         "KD-tree weld $\\to$ dup collapse $\\to$ slit stitch $\\to$ fin/septum\nremoval ($g\\geq 0$) $\\to$ parity flip ($d(C_k)$ odd) $\\to$ local clip"),
        (5.6, OI_BLUE, "2. 3-Stage Local $L_{\\mathrm{throat}}$ Detector",
         "Genus/volume filter $\\to$ vertex-normal + fan rays $\\to$\n2D slice-loop winding + local throat $2r_{\\mathrm{medial}}(\\mathbf{x})$"),
        (3.2, OI_GREEN, "3. Crease-Conforming NURBS & ROI Marking",
         "Finest-leaf $\\Omega_h$ w/ $\\tau_{\\mathrm{geom},K} \\leq \\min(c_{\\mathrm{fid}}h_K^{p+1}, 0.25\\delta_{\\min})$\n+ $L_{\\mathrm{throat}} - 2\\tau_{\\mathrm{geom},K} > \\sqrt{k}(p+1)h_K$ on $\\Omega_{\\mathrm{ROI}}$"),
        (0.8, OI_PURPLE, "4. Bottom-Up Poset & 2D/3D Mokriš Closure",
         "Bottom-up $(G_\\ell^h, \\pi_\\ell^h)$ + local support-complement\nacyclicity & $p$-cell wall/filament closure $\\to b_k^{\\mathrm{disc}} = b_k$"),
    ]
    for y0, col, title, body in stages:
        box = FancyBboxPatch((0.4, y0), 9.2, 1.75, boxstyle="round,pad=0.15,rounding_size=0.25",
                             facecolor="#F8FAFC", edgecolor=col, linewidth=1.4)
        ax2.add_patch(box)
        ax2.text(0.7, y0 + 1.30, title, fontsize=8.3, fontweight="bold", color=col, va="center")
        ax2.text(0.7, y0 + 0.55, body, fontsize=7.2, color=OI_BLACK, va="center", linespacing=1.25)
    for y_arr in (8.0, 5.6, 3.2):
        ax2.annotate("", xy=(5.0, y_arr - 0.58), xytext=(5.0, y_arr - 0.04),
                     arrowprops=dict(arrowstyle="->", color=OI_BLACK, lw=1.3))

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig1_unified_pipeline_and_crimes.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Strang Variational Crime & Normal-Consistency Dichotomy (BM1)
# ---------------------------------------------------------------------------
def make_fig2(data: dict) -> None:
    bm1 = data["bm1"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.55))

    # Panel (a): 2D Annulus Scalar Dirichlet L2 (p=2,3,4)
    ax = axes[0]
    styles = [
        ("a1_fixed", OI_GREY, ":", "s", "Fixed coarse"),
        ("a2_oh2", OI_VERM, "--", "^", "$\\mathcal{O}(h^2)$ facets"),
        ("b2_nurbs_n", OI_BLUE, "-", "o", "$\\tau_g\\leq c h^{p+1}$"),
        ("c_exact", OI_GREEN, "-", "D", "Exact NURBS"),
    ]
    # Plot p=2 and p=4 cleanly to keep legend readable, plus p=3 dashed/lighter or all 3 for b2/a2
    for p, alpha_v, lbl_sfx in [(2, 0.55, "$p=2$"), (4, 1.0, "$p=4$")]:
        for reg, col, ls, mk, name in styles:
            if reg == "a1_fixed" and p == 2:
                continue
            rows = bm1["annulus_2d"]["dirichlet"][f"p{p}"][reg]["rows"]
            hs = [r["h"] for r in rows]
            errs = [r["rel_l2"] for r in rows]
            lbl = f"{name} ({lbl_sfx})" if not (reg == "a1_fixed") else "Fixed coarse ($p=4$)"
            ax.loglog(hs, errs, linestyle=ls, color=col, marker=mk, alpha=alpha_v, label=lbl, markersize=3.8)
    ax.set_xlabel("Grid size $h$")
    ax.set_ylabel("Relative $L^2$ error")
    ax.set_title("(a) 2D Annulus Scalar Dirichlet", fontweight="bold")
    ax.set_ylim(1e-8, 8e-2)
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    ax.legend(loc="lower left", fontsize=6.0, ncol=1, frameon=True, framealpha=0.92)
    ax.invert_xaxis()

    # Panel (b): 2D Annulus Vector Slip Nitsche L2 (p=2,3,4) - Flat vs NURBS Normals!
    ax = axes[1]
    p_cols = {2: OI_SKY, 3: OI_BLUE, 4: OI_BLACK}
    for p in (2, 3, 4):
        rows_f = bm1["annulus_2d"]["vector_slip"][f"p{p}"]["b1_flat"]["rows"]
        rows_n = bm1["annulus_2d"]["vector_slip"][f"p{p}"]["b2_nurbs_n"]["rows"]
        hs = [r["h"] for r in rows_f]
        ax.loglog(hs, [r["rel_l2"] for r in rows_f], "--s", color=OI_VERM, alpha=0.45 + 0.2 * (p - 2),
                  markersize=3.8, label=f"Flat $\\mathbf{{n}}_h$, $p={p}$ (rate {bm1['annulus_2d']['vector_slip'][f'p{p}']['b1_flat']['last_l2_rate']:.2f})")
        ax.loglog(hs, [r["rel_l2"] for r in rows_n], "-o", color=p_cols[p],
                  markersize=3.8, label=f"NURBS $\\mathbf{{n}}$, $p={p}$ (rate {bm1['annulus_2d']['vector_slip'][f'p{p}']['b2_nurbs_n']['last_l2_rate']:.2f})")
    ratio_p4 = (
        bm1["annulus_2d"]["vector_slip"]["p4"]["b1_flat"]["last_l2"]
        / bm1["annulus_2d"]["vector_slip"]["p4"]["b2_nurbs_n"]["last_l2"]
    )
    ax.annotate(f"${int(round(ratio_p4)):,}\\times$ gap\n($p=4$, 1 order lost)", xy=(2.0 / 24, 2.5e-5), xytext=(0.115, 0.14),
                ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=OI_VERM, lw=1.0), fontsize=6.6, color=OI_VERM, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=OI_VERM, lw=0.6, alpha=0.95))
    ax.set_xlabel("Grid size $h$")
    ax.set_ylabel("Relative $L^2$ error")
    ax.set_title("(b) Vector Slip Nitsche ($\\mathbf{u}\\cdot\\mathbf{n}=g_n$)", fontweight="bold")
    ax.set_ylim(1e-7, 0.85)
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    ax.legend(loc="lower left", fontsize=5.9, frameon=True, framealpha=0.92)
    ax.invert_xaxis()

    # Panel (c): 3D Creased Curved Cylinder Convergence (p=2,3)
    ax = axes[2]
    cyl = bm1["cylinder_3d"]
    for p, col_n, col_o in [(2, OI_SKY, OI_ORANGE), (3, OI_BLUE, OI_VERM)]:
        rn = cyl[f"p{p}"]["curved_nurbs"]["rows"]
        ro = cyl[f"p{p}"]["planar_oh2"]["rows"]
        ax.loglog([r["h"] for r in ro], [r["rel_l2"] for r in ro], "--^", color=col_o, markersize=4.0,
                  label=f"3D $\\mathcal{{O}}(h^2)$ facets, $p={p}$ (rate {cyl[f'p{p}']['planar_oh2']['rates_l2'][-1]:.2f})")
        ax.loglog([r["h"] for r in rn], [r["rel_l2"] for r in rn], "-o", color=col_n, markersize=4.2,
                  label=f"3D curved NURBS, $p={p}$ (rate {cyl[f'p{p}']['curved_nurbs']['rates_l2'][-1]:.2f})")
    rf = cyl["p3"]["planar_fixed"]["rows"]
    ax.loglog([r["h"] for r in rf], [r["rel_l2"] for r in rf], ":s", color=OI_GREY, markersize=3.8, label="3D fixed coarse STL ($p=3$)")
    ax.set_xlabel("Grid size $h$")
    ax.set_ylabel("Relative $L^2$ error")
    ax.set_title("(c) 3D $C^0$-Creased Cylinder ($L^2$)", fontweight="bold")
    ax.set_ylim(2e-5, 6e-2)
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    ax.legend(loc="lower left", fontsize=5.9, frameon=True, framealpha=0.92)
    ax.invert_xaxis()

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig2_strang_variational_crime.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Topological Gap Bridging & Dirty B-Rep Healing (BM1 + BM2)
# ---------------------------------------------------------------------------
def make_fig3(data: dict) -> None:
    bm1 = data["bm1"]
    bm2 = data["bm2"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.55))

    # Panel (a): Gap bridging phase transition
    ax = axes[0]
    sw = bm1["gap_bridging"]["sweep"]
    ratios = [r["tau_over_delta"] for r in sw]
    b0_sol = [r["solids_b0"] for r in sw]
    b0_ch = [r["channel_b0"] for r in sw]
    ax.axvspan(0.0, 0.25, color="#E6F5F0", alpha=0.9, label="Certified ($\\tau\\leq 0.25\\,\\delta_{\\min}$)")
    ax.axvline(0.50, color=OI_VERM, ls="--", lw=1.2, label="Bridging threshold ($0.50\\,\\delta_{\\min}$)")
    ax.plot(ratios, b0_sol, "-o", color=OI_BLUE, label="Two solids $b_0$ (exact=2)")
    ax.plot(ratios, b0_ch, "-s", color=OI_ORANGE, label="Thin channel $b_0$ (exact=1)")
    ax.set_xlabel("$\\tau_{\\mathrm{geom}} / \\delta_{\\min}$")
    ax.set_ylabel("Graph components $b_0(G_\\ell)$")
    ax.set_title("(a) Concentric Gap-Bridging Cliff", fontweight="bold")
    ax.set_ylim(0, 26)
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    ax.legend(loc="upper right", fontsize=6.3, frameon=True, framealpha=0.95)

    # Panel (b): Dirty B-Rep Healing Faults — Separate Consistent Sub-Axes (Div Residual & Rel Volume Err)
    # Remove axes[1] and replace column 1 with stacked subgridspec so metrics are never mixed.
    pos_b = axes[1].get_position()
    axes[1].remove()
    gs_b = fig.add_gridspec(2, 1, left=pos_b.x0, right=pos_b.x1, bottom=pos_b.y0, top=pos_b.y1, hspace=0.42)
    ax_div = fig.add_subplot(gs_b[0])
    ax_vol = fig.add_subplot(gs_b[1])

    sh = bm2["surface_healing"]
    labels = ["Sphere\n(slit+flips)", "Hollow Shell\n(parity)", "Sept. Torus\n(genus $1$)"]
    x = np.arange(len(labels))
    w = 0.34

    naive_div = [sh["sphere_naive_div"], sh["shell_naive_div"], sh["torus_naive_div"]]
    cert_div = [sh["sphere_cert_div"], sh["shell_cert_div"], sh["torus_cert_div"]]
    ax_div.bar(x - w / 2, [max(1e-17, v) for v in naive_div], width=w, color=OI_VERM, label="Naive / Unhealed")
    ax_div.bar(x + w / 2, [max(1e-17, v) for v in cert_div], width=w, color=OI_GREEN, label="Certified 6-Step")
    ax_div.set_yscale("log")
    ax_div.set_ylim(1e-17, 1e5)
    ax_div.set_xlim(-0.55, 2.65)
    ax_div.set_xticks(x)
    ax_div.set_xticklabels(["", "", ""])
    ax_div.set_ylabel("Div. residual", fontsize=7.5)
    ax_div.set_title("(b) Arbitrary-Genus Healing Metrics", fontweight="bold")
    ax_div.annotate(
        f"{sh['torus_septum_removed']}/{sh['torus_septum_injected']}\nsept. rem.",
        xy=(2 + w / 2, max(1e-17, sh["torus_cert_div"])),
        xytext=(2.18, 2e-10),
        ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", color=OI_GREEN, lw=0.85),
        fontsize=5.8, color=OI_GREEN, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=OI_GREEN, lw=0.5, alpha=0.95),
    )
    ax_div.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)
    ax_div.legend(loc="upper center", fontsize=5.8, frameon=True, ncol=2)

    naive_vol = [sh["sphere_naive_vol_err"], sh["shell_naive_vol_err"], sh["torus_naive_vol_err"]]
    cert_vol = [sh["sphere_cert_vol_err"], sh["shell_cert_vol_err"], sh["torus_cert_vol_err"]]
    ax_vol.bar(x - w / 2, [max(1e-10, v) for v in naive_vol], width=w, color=OI_VERM)
    ax_vol.bar(x + w / 2, [max(1e-10, v) for v in cert_vol], width=w, color=OI_GREEN)
    ax_vol.set_yscale("log")
    ax_vol.set_ylim(5e-11, 2e4)
    ax_vol.set_xlim(-0.55, 2.65)
    ax_vol.set_xticks(x)
    ax_vol.set_xticklabels(labels, fontsize=6.9)
    ax_vol.set_ylabel("Rel. vol. err.", fontsize=7.5)
    shell_pct = int(round(100.0 * sh["shell_naive_vol_err"]))
    ax_vol.text(1 - w / 2, 18.0, f"{shell_pct:,}%\nflip", ha="center", va="bottom", fontsize=5.8, color=OI_VERM, fontweight="bold")
    ax_vol.text(2.0, 4e-9, f"vol=0\n({sh['torus_naive_nonmanif']} non-manif.)", ha="center", va="bottom", fontsize=5.6, color=OI_BLACK)
    ax_vol.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)

    # Panel (c): Per-Cell CellPiecePolyhedron Shifted vs Global Gauss Parity
    ax = axes[2]
    cc = bm2["cell_clipping"]
    clabels = ["Hollow Shell\n($\\delta/h=0.08$)", "Stepped Shaft\n(coplanar $z=0$)", "Far Sphere\n$(10^3,2{\\cdot}10^3,-500)$"]
    keys = ["hollow_shell", "shaft_coplanar_z0", "sphere_far_origin"]
    loc_v = [cc[k]["max_div_loc_over_h2"] for k in keys]
    glob_v = [cc[k]["max_div_glob_over_h2"] for k in keys]
    x = np.arange(len(clabels))
    ax.bar(x - w / 2, glob_v, width=w, color=OI_ORANGE, label="Global coordinates")
    ax.bar(x + w / 2, loc_v, width=w, color=OI_BLUE, label="Cell-local $\\tilde{\\mathbf{x}}=\\mathbf{x}-\\mathbf{x}_K$")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1e-7)
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=7.3)
    ax.set_ylabel("$\\max_K \\|\\sum\\int \\mathbf{n}\\,dS\\|_\\infty / h_K^2$")
    ax.set_title("(c) Cell-Piece Gauss Parity", fontweight="bold")
    drop_ratio = glob_v[2] / max(loc_v[2], 1e-30)
    drop_exp = int(math.floor(math.log10(drop_ratio)))
    drop_mant = drop_ratio / (10.0 ** drop_exp)
    ax.annotate(f"${drop_mant:.1f}{{\\times}}10^{{{drop_exp}}}\\times$ drop", xy=(2 + w / 2, loc_v[2]), xytext=(0.68, 5e-11),
                arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.0), fontsize=7.0, color=OI_BLUE, fontweight="bold")
    ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)
    ax.legend(loc="upper left", fontsize=6.8, frameon=True)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.17, wspace=0.33)
    # Re-align stacked Panel (b) to the finalized subplots positions of axes[0] and axes[2]
    p0 = axes[0].get_position()
    p2 = axes[2].get_position()
    b_left = p0.x1 + 0.065
    b_right = p2.x0 - 0.065
    gs_b_top_y0 = p0.y0 + 0.56 * p0.height
    ax_div.set_position([b_left, gs_b_top_y0, b_right - b_left, p0.y1 - gs_b_top_y0])
    ax_vol.set_position([b_left, p0.y0, b_right - b_left, 0.44 * p0.height])
    fig.savefig(FIGS_DIR / "fig3_gap_bridging_and_healing.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Local L_throat Detection & Scale-Separation Parity Law (BM3)
# ---------------------------------------------------------------------------
def make_fig4(data: dict) -> None:
    bm3 = data["bm3"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.55))

    # Panel (a): Adversarial 3D L_throat Benchmark Geometries & Accuracy
    ax = axes[0]
    det = bm3["detector_3d"]
    names = ["Thin\nTorus", "Ultra-Thin\nTorus", "Overhang\nNotch", "Helmholtz\nNeck", "Dumbbell\nNeck", "Enc. Torus\n(Eye)", "Enc. Torus\n(Void)"]
    exact_d = [2.80, 5.40, 1.00, 0.30, 0.40, 0.40, 3.00]
    meas_d = [
        det["thin_torus"]["L_tunnel_min"],
        det["ultrathin_torus"]["L_tunnel_min"],
        det["cyl_overhang_notch005"]["L_tunnel_min"],
        det["helmholtz_barrel"]["L_tunnel_min"],
        det["dumbbell_cavity"]["L_void_min"],
        det["enclosed_torus_b111"]["L_tunnel_min"],
        det["enclosed_torus_b111"]["L_void_min"],
    ]
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, exact_d, width=w, color=OI_GREY, alpha=0.75, label="Exact throat $L_{\\mathrm{throat}}$")
    ax.bar(x + w / 2, meas_d, width=w, color=OI_BLUE, label="3-Stage detector $L_{\\mathrm{min}}$")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=5.3)
    ax.set_ylabel("Throat diameter")
    ax.set_ylim(0, 7.2)
    ax.set_title("(a) 3D Local Throat Recovery", fontweight="bold")
    n_rej = det["cyl_overhang_notch005"]["rejected_notch_rays"]
    ax.text(2, 1.45, f"{n_rej} notch\nrays rej.", ha="center", fontsize=6.4, color=OI_VERM, fontweight="bold")
    ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)
    ax.legend(loc="upper left", fontsize=6.7, frameon=True)

    # Panel (b): Exact Off-Grid Parity Law D_crit/h vs shift delta (p=1..4)
    ax = axes[1]
    deltas = np.linspace(0.0, 0.5, 100)
    cols_p = {1: OI_GREY, 2: OI_BLUE, 3: OI_GREEN, 4: OI_VERM}
    for p in (1, 2, 3, 4):
        if p % 2 == 1:
            dcrit = (p + 1) - 2.0 * deltas
        else:
            dcrit = p + 2.0 * deltas
        ax.plot(deltas, dcrit, color=cols_p[p], lw=1.6, label=f"$p={p}$ (sup $= {p+1}\\,h$)")
    ax.scatter([0.5], [3.00], color=OI_VERM, zorder=6, s=34)
    ax.annotate("$D=3.00h \\Rightarrow b_1=0$\n$D=3.05h \\Rightarrow b_1=1$", xy=(0.5, 3.00), xytext=(0.04, 0.72),
                ha="left", va="bottom",
                arrowprops=dict(arrowstyle="->", color=OI_VERM, lw=1.0), fontsize=6.6, color=OI_VERM, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=OI_VERM, lw=0.6, alpha=0.95))
    ax.set_xlabel("Symmetric off-grid shift $\\delta_x = \\delta_y \\in [0, 0.5]$")
    ax.set_ylabel("Critical hole diameter $D_{\\mathrm{crit}}^{b_1} / h_\\ell$")
    ax.set_title("(b) Off-Grid $b_1$ Parity Law", fontweight="bold")
    ax.set_ylim(0.55, 5.5)
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    ax.legend(loc="upper left", fontsize=6.8, frameon=True)

    # Panel (c): 3D Spherical Cavity (b2) & tau_geom Shrinkage Summary
    ax = axes[2]
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(c) Verified $b_1$/$b_2$ Collapse & Recovery Gates", fontweight="bold")

    sub_res = bm3['scale_thresholds']['subcell_L3_res']
    sub_exp = int(math.floor(math.log10(sub_res)))
    sub_mant = sub_res / (10.0 ** sub_exp)
    cards = [
        (7.4, OI_BLUE, "Sub-Cell Puncture ($r=0.18$, $p=2$)",
         f"$L=0$ ($2\\times 2$): $b_1={bm3['scale_thresholds']['subcell_L0_b1']}$  $\\to$  $L=3$: $b_1={bm3['scale_thresholds']['subcell_L3_b1']}$ ($\\|D^1D^0\\|_\\infty={sub_mant:.2f}\\times 10^{{{sub_exp}}}$)"),
        (5.0, OI_VERM, "$\\tau_{\\mathrm{geom}}$ Shrinkage Gate ($D=3.04h$, $p=2$)",
         f"Exact circle: $b_1={bm3['scale_thresholds']['p2_exact_304'][1]}$  vs  12-gon ($\\tau_g={bm3['scale_thresholds']['p2_poly12_304'][2]:.4f}h$): $b_1={bm3['scale_thresholds']['p2_poly12_304'][1]}$"),
        (2.6, OI_GREEN, "3D Spherical Void ($b_2$, $p=2$, cell center)",
         f"$D=4.20h$ ($<3\\sqrt{{2}}h$): $b_2={bm3['scale_thresholds']['p2_sphere_d420'][2]}$  $\\to$  $D=4.30h$: $b_2={bm3['scale_thresholds']['p2_sphere_d430'][2]}$ ($>3\\sqrt{{2}}h$)"),
        (0.3, OI_BLACK, "Unified Scale-Separation Criterion",
         "$L_{\\mathrm{throat}}(\\mathbf{x}) - 2\\tau_{\\mathrm{geom},K} > \\sqrt{k}\\,(p+1)\\,h_K$  ($k\\in\\{1,2\\}$)"),
    ]
    for y0, col, title, desc in cards:
        box = FancyBboxPatch((0.2, y0), 10.2, 1.95, boxstyle="round,pad=0.12,rounding_size=0.25",
                             facecolor="#F8FAFC", edgecolor=col, lw=1.2)
        ax.add_patch(box)
        ax.text(0.50, y0 + 1.35, title, fontsize=7.4, fontweight="bold", color=col, va="center")
        ax.text(0.50, y0 + 0.55, desc, fontsize=6.5, color=OI_BLACK, va="center")

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig4_lthroat_scale_separation.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: 2D & 3D Graph-Local Mokris Support-Overlap Closure (BM4)
# ---------------------------------------------------------------------------
def make_fig5(data: dict) -> None:
    bm4 = data["bm4"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.55))

    # Panel (a): 2D m=1 Interior Diagonal Bar & Disconnected Support Split
    ax = axes[0]
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    for i in range(8):
        for j in range(8):
            in_bar = (1 <= i <= 6 and 1 <= j <= 6 and 0 <= i - j <= 2)
            col = "#CBE4F9" if in_bar else "#F8FAFC"
            ax.add_patch(patches.Rectangle((i, j), 1, 1, facecolor=col, edgecolor="#B0BAC5", lw=0.6))
    # Highlight a split 3x3 coarse 0-form support around diagonal bar
    ax.add_patch(patches.Rectangle((2, 1), 3, 3, facecolor="none", edgecolor=OI_VERM, lw=1.8, ls="--"))
    raw_bar_b1 = bm4["cases_2d"]["m1_diag_bar_8x8"]["raw_b"][1]
    prom_bar = bm4["cases_2d"]["m1_diag_bar_8x8"]["promoted"]
    ax.text(3.5, 6.9, f"Connected complement ($n_{{\\mathrm{{comp}}}}=1$)\nRaw $b_1^{{\\mathrm{{disc}}}}={raw_bar_b1}$", ha="center", fontsize=7.2, color=OI_VERM, fontweight="bold")
    ax.annotate("Split $3{\\times}3$\nsupport $\\beta$", xy=(4.9, 1.5), xytext=(5.4, 0.5),
                arrowprops=dict(arrowstyle="->", color=OI_VERM, lw=1.0), fontsize=7.0, color=OI_VERM)
    ax.set_xticks(range(0, 9, 2))
    ax.set_yticks(range(0, 9, 2))
    ax.set_title(f"(a) 2D $n_{{\\mathrm{{comp}}}}=1$ Diagonal Bar ($+{prom_bar}$ cells)", fontweight="bold")

    # Panel (b): 3D 1x1x6 Refined Pillar Local Loop Diagram (slice + isometric sketch)
    ax = axes[1]
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    for i in range(6):
        for j in range(6):
            is_pil = (i == 2 and j == 2)
            is_supp = (1 <= i <= 3 and 1 <= j <= 3)
            col = OI_VERM if is_pil else ("#E6F5F0" if is_supp else "#F8FAFC")
            ax.add_patch(patches.Rectangle((i, j), 1, 1, facecolor=col, edgecolor="#B0BAC5", lw=0.6))
    # Draw cycle loop around (2,2) inside 3x3 slice
    th = np.linspace(0, 2 * np.pi, 60)
    ax.plot(2.5 + 1.05 * np.cos(th), 2.5 + 1.05 * np.sin(th), color=OI_BLUE, lw=1.8)
    ax.text(3.0, 5.25, "3D $1{\\times}1{\\times}6$ pillar ($z$-slice)\n$b_1(\\mathrm{supp}\\setminus R_\\ell)=1 \\Rightarrow b_2^{\\mathrm{disc}}=1$",
            ha="center", fontsize=7.0, color=OI_BLUE, fontweight="bold")
    ax.text(2.5, 2.5, "$R_\\ell$", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax.set_xticks(range(0, 7, 2))
    ax.set_yticks(range(0, 7, 2))
    prom_pil = bm4["cases_3d"]["pillar_1x1x6"]["promoted"]
    b2_pil_closed = bm4["cases_3d"]["pillar_1x1x6"]["closed_b"][2]
    ax.set_title(f"(b) 3D $1{{\\times}}1{{\\times}}6$ Pillar ($+{prom_pil}$ cells $\\to b_2={b2_pil_closed}$)", fontweight="bold")

    # Panel (c): Spurious Cocycle Elimination Summary (Raw vs Closed)
    ax = axes[2]
    c_names = ["Island\n($6{\\times}6$)", "Diag. Bar\n($n_{\\mathrm{comp}}=1$)", "Stair.\n($w=3$)", "Vert.\nStrip", "Slit\nStrip", "3D\nPillar", "3D\nRing"]
    raw_spurious = [
        bm4["cases_2d"]["annular_island_6x6"]["raw_b"][1],
        bm4["cases_2d"]["m1_diag_bar_8x8"]["raw_b"][1],
        bm4["cases_2d"]["diag_stair_w3_8x8"]["raw_b"][1],
        bm4["cases_2d"]["vert_strip_w1_8x8"]["raw_b"][1],
        bm4["cases_2d"]["slit_top_strip_6x6"]["raw_b"][1],
        bm4["cases_3d"]["pillar_1x1x6"]["raw_b"][2],
        bm4["cases_3d"]["interior_torus_ring"]["raw_b"][2],
    ]
    cl_spurious = [
        bm4["cases_2d"]["annular_island_6x6"]["closed_b"][1],
        bm4["cases_2d"]["m1_diag_bar_8x8"]["closed_b"][1],
        bm4["cases_2d"]["diag_stair_w3_8x8"]["closed_b"][1],
        bm4["cases_2d"]["vert_strip_w1_8x8"]["closed_b"][1],
        bm4["cases_2d"]["slit_top_strip_6x6"]["closed_b"][1],
        bm4["cases_3d"]["pillar_1x1x6"]["closed_b"][2],
        bm4["cases_3d"]["interior_torus_ring"]["closed_b"][2],
    ]
    x = np.arange(len(c_names))
    w = 0.36
    ax.bar(x - w / 2, raw_spurious, width=w, color=OI_VERM, label="Raw (unclosed)")
    ax.bar(x + w / 2, cl_spurious, width=w, color=OI_GREEN, label="Mokriš closed")
    ax.set_xticks(x)
    ax.set_xticklabels(c_names, fontsize=5.9)
    ax.set_ylabel("Spurious cocycles ($b_1$ or $b_2$)")
    ax.set_title("(c) Spurious Cocycle Elimination", fontweight="bold")
    ax.set_ylim(0, 6.0)
    ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)
    ax.legend(loc="upper right", fontsize=6.8, frameon=True)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig5_mokris_closure_2d3d.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Post-Closure Selective ROI Buffer & Fastener Complexity (BM5)
# ---------------------------------------------------------------------------
def make_fig6(data: dict) -> None:
    bm5 = data["bm5"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.55))

    # Panel (a): Two-tier algebraic decoupling vs d_box / h0
    ax = axes[0]
    alg = bm5["algebraic_decoupling"]
    for p, col, mk in [(2, OI_BLUE, "o"), (3, OI_VERM, "s")]:
        rows = alg[f"p={p}"]
        ax.plot([r["d_box_h0"] for r in rows], [r["shared_V0_dofs"] for r in rows], f"-{mk}", color=col, label=f"$p={p}$ (vanishes $> {p}\\,h_0$)")
    ax.axvline(2.0, color=OI_BLUE, ls=":", lw=1.0)
    ax.axvline(3.0, color=OI_VERM, ls=":", lw=1.0)
    ax.set_xlabel("Post-closure clearance $\\operatorname{dist}_\\infty / h_0$")
    ax.set_ylabel("Shared active $V^0$ DOFs")
    ax.set_title("(a) Algebraic Buffer Threshold", fontweight="bold")
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)

    # Panel (b): Selective ROI vs Adaptive Global vs Uniform Global Leaves
    ax = axes[1]
    sc = bm5["fastener_scaling"]
    ns = [r["N_inert"] for r in sc]
    row_max = sc[-1]
    n_unif = row_max["uniform_global_leaves"]
    n_roi = row_max["selective_ROI_leaves"]
    n_adapt = row_max["adaptive_global_leaves"]
    ratio_adapt = n_adapt / n_roi
    ax.loglog(ns, [r["uniform_global_leaves"] for r in sc], ":^", color=OI_GREY, label=f"Uniform global (${n_unif:,}$)".replace(",", "{,}"))
    ax.loglog(ns, [r["adaptive_global_leaves"] for r in sc], "--s", color=OI_VERM, label="Adaptive global $2{:}1$")
    ax.loglog(ns, [r["selective_ROI_leaves"] for r in sc], "-o", color=OI_GREEN, label=f"Selective ROI (${n_roi}$)")
    ax.annotate(f"${ratio_adapt:.1f}\\times$ fewer\nvs adaptive global", xy=(row_max["N_inert"], n_roi), xytext=(4.3, 215),
                ha="left", va="bottom",
                arrowprops=dict(arrowstyle="->", color=OI_GREEN, lw=1.1), fontsize=6.5, color=OI_GREEN, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))
    ax.set_xlabel("Number of non-ROI fastener holes $N_{\\mathrm{inert}}$")
    ax.set_ylabel("Active mesh leaves")
    ax.set_title("(b) Fastener-Array Scaling ($p=2$)", fontweight="bold")
    ax.set_ylim(75, 1.4e5)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    ax.legend(loc=(0.44, 0.28), fontsize=6.2, frameon=True, framealpha=0.96)

    # Panel (c): Unified Curved Port + 16 Inert Fasteners Plate Geometry
    ax = axes[2]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.add_patch(patches.Rectangle((0, 0), 1, 1, facecolor="#F8FAFC", edgecolor=OI_BLACK, lw=1.2))
    # Coarse grid 4x4
    for k in np.linspace(0, 1, 5):
        ax.plot([k, k], [0, 1], color="#CBD5E1", lw=0.7)
        ax.plot([0, 1], [k, k], color="#CBD5E1", lw=0.7)
    # ROI refined zone [0.10, 0.50] x [0.30, 0.70]
    ax.add_patch(patches.Rectangle((0.0, 0.25), 0.50, 0.50, facecolor="#E6F5F0", edgecolor=OI_GREEN, lw=1.3, ls="--"))
    for k in np.linspace(0.0, 0.50, 9):
        ax.plot([k, k], [0.25, 0.75], color=OI_GREEN, lw=0.45, alpha=0.65)
    for k in np.linspace(0.25, 0.75, 9):
        ax.plot([0.0, 0.50], [k, k], color=OI_GREEN, lw=0.45, alpha=0.65)
    # Active curved port
    ax.add_patch(Circle((0.30, 0.50), 0.125, facecolor="white", edgecolor=OI_BLUE, lw=1.6, zorder=4))
    ax.text(0.30, 0.50, "ROI\nport", ha="center", va="center", fontsize=6.8, color=OI_BLUE, fontweight="bold", zorder=5)
    # 16 inert fasteners
    for i in range(4):
        for j in range(4):
            ax.add_patch(Circle((0.74 + 0.06 * i, 0.15 + 0.22 * j), 0.014, facecolor="white", edgecolor=OI_VERM, lw=0.9, zorder=4))
    ax.text(0.83, 0.93, "16 inert holes\n(coarse)", ha="center", va="top", fontsize=6.8, color=OI_VERM, fontweight="bold")
    uni_res = bm5['unified_plate']['res']
    uni_exp = int(math.floor(math.log10(uni_res)))
    uni_mant = uni_res / (10.0 ** uni_exp)
    ax.text(0.25, 0.08, f"$b_1^{{\\mathrm{{disc}}}} = {bm5['unified_plate']['b1']}$, $\\|D^1D^0\\|_\\infty = {uni_mant:.2f}\\times 10^{{{uni_exp}}}$",
            ha="center", fontsize=7.0, color=OI_BLACK, fontweight="bold")
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_title("(c) Unified Curved Port + Fasteners", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig6_selective_roi_buffer.pdf")
    plt.close(fig)


def main() -> None:
    data = load_data()
    make_fig1()
    make_fig2(data)
    make_fig3(data)
    make_fig4(data)
    make_fig5(data)
    make_fig6(data)
    print("Generated 6 vector PDF figures in figs/.")


if __name__ == "__main__":
    main()
