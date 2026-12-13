#!/usr/bin/env python3
"""Master S2 Deterministic Benchmark Suite & Manifest Generator for Paper 13
(`dthb-paper13-curved-nurbs-scale`).

Executes all 5 unified benchmarks (with OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4):
  BM1: Curved 2D/3D NURBS vs Planar/STL Facet Variational Crime (p=1,2,3,4), Vector Slip
       Dichotomy, 3D Creased Rational-NURBS vs STL Cylinder, 3D Schwarz's Lantern
       Analytical Scaling, & Topological Gap-Bridging / delta_grid Isomorphism
  BM2: Arbitrary-Genus Dirty B-Rep Healing (GEO-04/GEO-06), Torus Naive vs Certified,
       Un-Snapped Coplanar Clipping, & Cell-Local CellPiecePolyhedron Clipping
  BM3: Local Medial-Throat L_throat Detection (14 3D geometries incl. enclosed torus
       eye vs void tube), sqrt(k)*(p+1)*h_K Off-Grid/3D Recovery, Dumbbell h_2=5/12,
       & tau_geom Hole-Shrinkage Unification
  BM4: 2D & 3D Graph-Local Mokris Support-Overlap & Relative-Cohomology Closure
       (including single-cell top-form 2D/3D, L=2 p=5, and L=2 partial-child 2:1 ring)
  BM5: Post-Closure Selective ROI vs Global Fastener-Array Refinement & Genuine
       Coupled End-to-End 3D Pipeline (heal -> L_throat -> extract_cell_pieces_and_adjacency
       -> bottom-up GraphPoset3D -> Mokris closure -> 3D D-THB Poisson Nitsche PDE solve)

Writes generated/p13_results.json and auto-generates generated/macros.tex.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parent
REPO_DIR = PAPER_DIR.parent
LEDGER_DIR = Path(os.environ.get("P13_LEDGER_DIR", str(Path.home() / "work" / "sci-ledger")))

for p in (str(SCRIPT_DIR), str(PAPER_DIR), str(REPO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import p13_3d_curved_nurbs as m_3d
import p13_coupled_bm5 as m_bm5
import p13_healing as m_heal
import p13_lhole_detector as m_lh
import p13_mokris_closure as m_mok
import exp1_strang_nitsche_curved as ra_exp1
import exp2_gap_bridging_graph_iso as ra_exp2
import exp1_scale_separation as rb_exp1
import exp4_roi_fasteners as rb_exp4
import exp4b_corrupt_test as rb_exp4b

from sim.exact_graph import (
    CellVertex3D,
    Domain2D,
    GraphPoset3D,
    LevelGraph3D,
    build_bottom_up_poset_2d,
    build_box_poset_3d,
    build_graph_poset_2d,
)
from sim.p2_complex import build_dthb_complex_2d


def _git_commit(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "0" * 40


def _make_run_key(case_id: str, params: Dict[str, Any], git_sha: str) -> str:
    payload = json.dumps({"project": "dthb_paper13", "case_id": case_id, "params": params, "git": git_sha}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fmt_sci_tex(val: float, sig: int = 2) -> str:
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if abs(mant - 10.0) < 1e-9:
        mant /= 10.0
        exp += 1
    if -2 <= exp <= 2:
        return f"{val:.{max(0, sig - exp)}f}" if exp < 0 else f"{val:.2f}"
    return f"{mant:.{sig}f} \\times 10^{{{exp}}}"


def run_bm1() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """BM1: Curved 2D/3D NURBS vs Planar-Facet/STL Variational Crime & Gap Bridging."""
    print("\n=== BM1: Curved NURBS vs Planar/STL Facets, Vector Slip, 3D Cylinder, Lantern & Gap Bridging ===")
    out: Dict[str, Any] = {}

    # 1A: 2D Curved Annulus — Scalar Dirichlet & Mixed Neumann (p=2,3,4); Vector Slip (p=1,2,3,4)
    out["annulus_2d"] = {}
    meshes_2d = (6, 8, 12, 16, 24)
    for bvp in ("dirichlet", "mixed"):
        bvp_d = {}
        for p in (2, 3, 4):
            p_d = {}
            for reg in ("a1_fixed", "a2_oh2", "b1_flat", "b2_nurbs_n", "c_exact"):
                rows = [ra_exp1.solve_scalar_annulus(n_el, p, reg, bvp=bvp) for n_el in meshes_2d]
                rl2 = [round(math.log(rows[k]["rel_l2"] / rows[k + 1]["rel_l2"]) / math.log(rows[k]["h"] / rows[k + 1]["h"]), 2) for k in range(len(rows) - 1)]
                rh1 = [round(math.log(rows[k]["rel_h1"] / rows[k + 1]["rel_h1"]) / math.log(rows[k]["h"] / rows[k + 1]["h"]), 2) for k in range(len(rows) - 1)]
                p_d[reg] = {
                    "rows": rows,
                    "last_l2": rows[-1]["rel_l2"],
                    "last_h1": rows[-1]["rel_h1"],
                    "last_l2_rate": rl2[-1],
                    "last_h1_rate": rh1[-1],
                }
            bvp_d[f"p{p}"] = p_d
        out["annulus_2d"][bvp] = bvp_d

    slip_d = {}
    for p in (1, 2, 3, 4):
        p_d = {}
        for reg in ("a2_oh2", "b1_flat", "b2_nurbs_n", "c_exact"):
            rows = [ra_exp1.solve_vector_slip_annulus(n_el, p, reg) for n_el in meshes_2d]
            rl2 = [round(math.log(rows[k]["rel_l2"] / rows[k + 1]["rel_l2"]) / math.log(rows[k]["h"] / rows[k + 1]["h"]), 2) for k in range(len(rows) - 1)]
            rh1 = [round(math.log(rows[k]["rel_h1"] / rows[k + 1]["rel_h1"]) / math.log(rows[k]["h"] / rows[k + 1]["h"]), 2) for k in range(len(rows) - 1)]
            p_d[reg] = {
                "rows": rows,
                "last_l2": rows[-1]["rel_l2"],
                "last_h1": rows[-1]["rel_h1"],
                "last_l2_rate": rl2[-1],
                "last_h1_rate": rh1[-1],
            }
        slip_d[f"p{p}"] = p_d
    out["annulus_2d"]["vector_slip"] = slip_d

    # 1B: 3D Curved Crease-Conforming Rational-NURBS vs Real 3D STL Cylinder (p=2,3)
    out["cylinder_3d"] = m_3d.run_3d_study()

    # 1C: 3D Schwarz's Lantern & Regular Facet Count (analytical geometric scaling)
    lantern_rows = []
    for p in (2, 3, 4):
        for h in (0.125, 0.0625, 0.03125):
            tau_g_req = 0.25 * (h ** (p + 1))
            M = max(4, int(math.ceil(math.pi / math.sqrt(2.0 * tau_g_req))))
            dphi = 2.0 * math.pi / M
            tau_real = 1.0 - math.cos(0.5 * dphi)
            N_ax = max(2, int(round(1.0 / tau_real)))
            dy = 1.0 / N_ax
            area_h = 2.0 * M * N_ax * math.sin(0.5 * dphi) * math.hypot(dy, tau_real)
            # Equilateral triangle of side s = sqrt(8 * tau_real) has area (sqrt(3)/4) * s^2 = 2*sqrt(3)*tau_real
            n_tri_cell = (h * h) / ((math.sqrt(3.0) / 4.0) * 8.0 * tau_real)
            lantern_rows.append({
                "p": p, "h": h, "M": M, "N_ax": N_ax,
                "analytical_scaling_only": True,
                "tau_geom": tau_real,
                "tau_n": abs(2.0 * math.sin(0.5 * math.atan(tau_real / dy))),
                "area_ratio": area_h / (2.0 * math.pi),
                "n_tri_per_cell_reg": n_tri_cell,
            })
    out["schwarz_lantern_3d"] = lantern_rows

    # 1D: Gap-Bridging & Transversality Counterexample
    R1, R2, R3 = 0.43, 0.47, 0.85
    delta_min = R2 - R1
    n_el_gap, n_sub_gap = 8, 128

    def _ex_solids(x, y):
        r = np.hypot(x, y)
        return (r < R1) | ((r > R2) & (r < R3))

    def _ex_chan(x, y):
        r = np.hypot(x, y)
        return (r > R1) & (r < R2)

    vs_ex, es_ex, _ = ra_exp2.build_cell_component_graph_2d(_ex_solids, -1.0, 1.0, n_el_gap, n_sub=n_sub_gap)
    vc_ex, ec_ex, _ = ra_exp2.build_cell_component_graph_2d(_ex_chan, -1.0, 1.0, n_el_gap, n_sub=n_sub_gap)

    gap_sweep = []
    for ratio in (0.05, 0.15, 0.25, 0.40, 0.48, 0.54, 0.65, 0.85, 1.10):
        n_seg = max(4, int(round(math.pi / math.acos(max(-0.999, 1.0 - ratio * delta_min / R2)))))
        tau_out = R2 * (1.0 - math.cos(math.pi / n_seg))
        tau_in = R1 * (1.0 / math.cos(math.pi / n_seg) - 1.0)
        tau_max = max(tau_in, tau_out)
        ph_in = math.pi / n_seg

        def _ap_solids(x, y, _ns=n_seg, _pi=ph_in):
            r = np.hypot(x, y)
            th = np.arctan2(y, x)
            r_in = ra_exp2.poly_radius_at_angle(R1, _ns, th, inscribed=False, phase=_pi)
            r_out = ra_exp2.poly_radius_at_angle(R2, _ns, th, inscribed=True, phase=0.0)
            return (r < r_in) | ((r > r_out) & (r < R3))

        def _ap_chan(x, y, _ns=n_seg, _pi=ph_in):
            r = np.hypot(x, y)
            th = np.arctan2(y, x)
            r_in = ra_exp2.poly_radius_at_angle(R1, _ns, th, inscribed=False, phase=_pi)
            r_out = ra_exp2.poly_radius_at_angle(R2, _ns, th, inscribed=True, phase=0.0)
            return (r > r_in) & (r < r_out)

        vs, es, _ = ra_exp2.build_cell_component_graph_2d(_ap_solids, -1.0, 1.0, n_el_gap, n_sub=n_sub_gap)
        b0s, _ = ra_exp2.graph_betti_0_and_components(len(vs), es)
        vc, ec, _ = ra_exp2.build_cell_component_graph_2d(_ap_chan, -1.0, 1.0, n_el_gap, n_sub=n_sub_gap)
        b0c, _ = ra_exp2.graph_betti_0_and_components(len(vc), ec)
        iso_ok = (len(vs) == len(vs_ex) and len(es) == len(es_ex) and len(vc) == len(vc_ex) and len(ec) == len(ec_ex) and b0s == 2 and b0c == 1)
        gap_sweep.append({
            "n_seg": n_seg,
            "tau_over_delta": tau_max / delta_min,
            "solids_b0": b0s,
            "solids_V": len(vs),
            "channel_b0": b0c,
            "iso_exact": iso_ok,
        })

    # Transversality counterexample (R = 0.5005, n_sub = 512 resolves 0.0005 sliver cleanly for 108-gon!)
    vs_tr_ex, _, _ = ra_exp2.build_cell_component_graph_2d(lambda x, y: np.hypot(x, y) < 0.5005, -1.0, 1.0, 8, n_sub=512)
    vs_tr_48, _, _ = ra_exp2.build_cell_component_graph_2d(
        lambda x, y: np.hypot(x, y) < ra_exp2.poly_radius_at_angle(0.5005, 48, np.arctan2(y, x), inscribed=True, phase=0.0),
        -1.0, 1.0, 8, n_sub=512,
    )
    vs_tr_108, _, _ = ra_exp2.build_cell_component_graph_2d(
        lambda x, y: np.hypot(x, y) < ra_exp2.poly_radius_at_angle(0.5005, 108, np.arctan2(y, x), inscribed=True, phase=0.0),
        -1.0, 1.0, 8, n_sub=512,
    )
    tau_48 = 0.5005 * (1.0 - math.cos(math.pi / 48))
    tau_108 = 0.5005 * (1.0 - math.cos(math.pi / 108))
    out["gap_bridging"] = {
        "delta_min": delta_min,
        "sweep": gap_sweep,
        "transv_exact_V": len(vs_tr_ex),
        "transv_48_V": len(vs_tr_48),
        "transv_108_V": len(vs_tr_108),
        "transv_48_tau": tau_48,
        "transv_108_tau": tau_108,
    }

    cyl3 = out["cylinder_3d"]
    nacc = cyl3["nurbs_accuracy"]
    metrics = {
        "dir_p2_b1_rate": out["annulus_2d"]["dirichlet"]["p2"]["b1_flat"]["last_l2_rate"],
        "dir_p3_b1_rate": out["annulus_2d"]["dirichlet"]["p3"]["b1_flat"]["last_l2_rate"],
        "dir_p4_b1_rate": out["annulus_2d"]["dirichlet"]["p4"]["b1_flat"]["last_l2_rate"],
        "mix_p2_b1_rate": out["annulus_2d"]["mixed"]["p2"]["b1_flat"]["last_l2_rate"],
        "mix_p3_b1_rate": out["annulus_2d"]["mixed"]["p3"]["b1_flat"]["last_l2_rate"],
        "mix_p4_b1_rate": out["annulus_2d"]["mixed"]["p4"]["b1_flat"]["last_l2_rate"],
        "p1_slip_flat_l2_err": slip_d["p1"]["b1_flat"]["last_l2"],
        "p1_slip_nurbs_l2_err": slip_d["p1"]["b2_nurbs_n"]["last_l2"],
        "p1_slip_flat_rate": slip_d["p1"]["b1_flat"]["last_l2_rate"],
        "p1_slip_nurbs_rate": slip_d["p1"]["b2_nurbs_n"]["last_l2_rate"],
        "p2_slip_flat_l2_err": slip_d["p2"]["b1_flat"]["last_l2"],
        "p2_slip_nurbs_l2_err": slip_d["p2"]["b2_nurbs_n"]["last_l2"],
        "p2_slip_flat_rate": slip_d["p2"]["b1_flat"]["last_l2_rate"],
        "p2_slip_nurbs_rate": slip_d["p2"]["b2_nurbs_n"]["last_l2_rate"],
        "p3_slip_flat_rate": slip_d["p3"]["b1_flat"]["last_l2_rate"],
        "p3_slip_nurbs_rate": slip_d["p3"]["b2_nurbs_n"]["last_l2_rate"],
        "p4_slip_flat_l2_err": slip_d["p4"]["b1_flat"]["last_l2"],
        "p4_slip_nurbs_l2_err": slip_d["p4"]["b2_nurbs_n"]["last_l2"],
        "p4_slip_exact_l2_err": slip_d["p4"]["c_exact"]["last_l2"],
        "p4_slip_flat_rate": slip_d["p4"]["b1_flat"]["last_l2_rate"],
        "p4_slip_nurbs_rate": slip_d["p4"]["b2_nurbs_n"]["last_l2_rate"],
        "p4_slip_degrad_ratio": slip_d["p4"]["b1_flat"]["last_l2"] / slip_d["p4"]["b2_nurbs_n"]["last_l2"],
        "nurbs_rad_err": nacc["max_radius_err"],
        "nurbs_pullback_err": nacc["max_pullback_pos_err"],
        "cyl3d_p3_oh2_l2": cyl3["p3"]["planar_oh2"]["rows"][-1]["rel_l2"],
        "cyl3d_p3_nurbs_l2": cyl3["p3"]["curved_nurbs"]["rows"][-1]["rel_l2"],
        "cyl3d_p3_oh2_rate": cyl3["p3"]["planar_oh2"]["rates_l2"][-1],
        "cyl3d_p3_nurbs_rate": cyl3["p3"]["curved_nurbs"]["rates_l2"][-1],
        "cyl3d_p3_ratio": cyl3["p3"]["planar_oh2"]["rows"][-1]["rel_l2"] / cyl3["p3"]["curved_nurbs"]["rows"][-1]["rel_l2"],
        "lantern_p4_tau_geom": lantern_rows[-1]["tau_geom"],
        "lantern_p4_tau_n": lantern_rows[-1]["tau_n"],
        "lantern_p4_area_ratio": lantern_rows[-1]["area_ratio"],
        "lantern_p4_ntri_cell": lantern_rows[-1]["n_tri_per_cell_reg"],
        "gap_iso_pass_ratio": max(r["tau_over_delta"] for r in gap_sweep if r["iso_exact"]),
        "gap_bridge_fail_ratio": min(r["tau_over_delta"] for r in gap_sweep if not r["iso_exact"]),
        "gap_bridge_chan_b0": next(r["channel_b0"] for r in gap_sweep if not r["iso_exact"]),
        "transv_exact_V": len(vs_tr_ex),
        "transv_48_V": len(vs_tr_48),
        "transv_108_V": len(vs_tr_108),
        "transv_48_tau": tau_48,
    }
    return out, metrics


def run_bm2() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """BM2: Arbitrary-Genus Dirty B-Rep Healing (GEO-04/GEO-06) & Cell-Local Clipping."""
    print("\n=== BM2: Arbitrary-Genus Dirty B-Rep Healing & CellPiecePolyhedron Clipping ===")
    out: Dict[str, Any] = {}

    # Sphere at (100,0,0)
    v_c, f_c = m_heal.make_icosphere(0.65, 2, (100.0, 0.0, 0.0))
    vol_c = m_heal.signed_volume(v_c - np.array([[100.0, 0.0, 0.0]]), f_c)
    v_d, f_d, _ = m_heal.inject_dirty_faults(v_c, f_c, eps_weld=1e-6, eps_stitch=1e-3, seed=7, inject_slit_cap=True)
    v_n, f_n = m_heal.heal_naive_literal_t2(v_d, f_d, eps_weld=1e-6, eps_stitch=1e-3)
    v_h, f_h, _ = m_heal.heal_certified_t2(v_d, f_d, eps_weld=1e-6, eps_stitch=1e-3)
    div_sph_naive = m_heal.gauss_divergence_residual(v_n, f_n, np.array([100.0, 0.0, 0.0]))
    div_sph_cert = m_heal.gauss_divergence_residual(v_h, f_h, np.array([100.0, 0.0, 0.0]))
    vol_err_sph_naive = abs(m_heal.signed_volume(v_n - np.array([[100.0, 0.0, 0.0]]), f_n) - vol_c) / vol_c
    vol_err_sph_cert = abs(m_heal.signed_volume(v_h - np.array([[100.0, 0.0, 0.0]]), f_h) - vol_c) / vol_c

    # Hollow concentric shell
    vo, fo = m_heal.make_icosphere(0.72, 2)
    vi, fi = m_heal.make_icosphere(0.68, 2)
    vs = np.vstack([vo, vi])
    fs = np.vstack([fo, fi + len(vo)])
    vol_sh_ex = m_heal.signed_volume(vo, fo) - m_heal.signed_volume(vi, fi)
    vsd, fsd, _ = m_heal.inject_dirty_faults(vs, fs, eps_weld=1e-6, eps_stitch=1e-3, seed=11, inject_slit_cap=False)
    vsn, fsn = m_heal.heal_naive_literal_t2(vsd, fsd, eps_weld=1e-6, eps_stitch=1e-3)
    vsh, fsh, _ = m_heal.heal_certified_t2(vsd, fsd, eps_weld=1e-6, eps_stitch=1e-3)
    div_sh_naive = m_heal.gauss_divergence_residual(vsn, fsn)
    vol_err_sh_naive = abs(m_heal.signed_volume(vsn, fsn) - vol_sh_ex) / vol_sh_ex
    vol_err_sh_cert = abs(m_heal.signed_volume(vsh, fsh) - vol_sh_ex) / vol_sh_ex
    div_sh_cert = m_heal.gauss_divergence_residual(vsh, fsh)

    # Stepped shaft + septum (certified with plane snap AND unsnapped comparison)
    v_st, f_st = m_heal.make_shouldered_shaft()
    vstd, fstd, _ = m_heal.inject_dirty_faults(v_st, f_st, eps_weld=1e-6, eps_stitch=1e-3, seed=19, inject_slit_cap=False, inject_internal_septum=True)
    vsth, fsth, log_st = m_heal.heal_certified_t2(vstd, fstd, snap_planes=True)
    vst_nosnap, fst_nosnap, _ = m_heal.heal_certified_t2(vstd, fstd, snap_planes=False)
    div_st_cert = m_heal.gauss_divergence_residual(vsth, fsth)

    # Septated genus-1 3D torus (naive vs certified)
    v_tor, f_tor, vol_tor_ex, n_sept_tor = m_heal.make_septated_torus()
    v_torn, f_torn = m_heal.heal_naive_literal_t2(v_tor, f_tor)
    tor_naive_stats = m_heal.mesh_topology_stats(f_torn)
    div_tor_naive = m_heal.gauss_divergence_residual(v_torn, f_torn)
    vol_err_tor_naive = abs(m_heal.signed_volume(v_torn, f_torn) - vol_tor_ex) / vol_tor_ex
    v_torh, f_torh, log_tor = m_heal.heal_certified_t2(v_tor, f_tor)
    e_set = set()
    v_used = set()
    for a, b, c in f_torh:
        a, b, c = int(a), int(b), int(c)
        v_used.update((a, b, c))
        e_set.update(((min(a, b), max(a, b)), (min(b, c), max(b, c)), (min(c, a), max(c, a))))
    chi_tor = len(v_used) - len(e_set) + len(f_torh)
    genus_tor = (2 - chi_tor) // 2
    div_tor_cert = m_heal.gauss_divergence_residual(v_torh, f_torh)
    vol_err_tor_cert = abs(m_heal.signed_volume(v_torh, f_torh) - vol_tor_ex) / vol_tor_ex

    # Per-cell clipping
    g_off = np.array([0.013, -0.017, 0.011])
    cell_cases = [
        ("hollow_shell", vsh, fsh, g_off),
        ("shaft_coplanar_z0", vsth, fsth, np.array([0.013, -0.017, 0.0])),
        ("shaft_coplanar_z0_unsnapped", vst_nosnap, fst_nosnap, np.array([0.013, -0.017, 0.0])),
        ("sphere_far_origin", v_h - np.array([100.0, 0.0, 0.0]) + np.array([1000.0, 2000.0, -500.0]), f_h, np.array([1000.0, 2000.0, -500.0]) + g_off),
    ]
    cell_res = {}
    for cname, vm, fm, orig in cell_cases:
        h = 0.5
        max_loc, max_glob, v_sum, n_act = 0.0, 0.0, 0.0, 0
        for ix in range(4):
            for iy in range(4):
                for iz in range(4):
                    bmin = orig - 1.0 + np.array([ix, iy, iz]) * h
                    bmax = bmin + h
                    polys, dl, dg, vc = m_heal.clip_mesh_to_box_watertight(vm, fm, bmin, bmax)
                    if vc > 1e-14 or len(polys) > 0:
                        n_act += 1
                        max_loc = max(max_loc, dl)
                        max_glob = max(max_glob, dg)
                        v_sum += vc
        v_ref = m_heal.signed_volume(vm - orig[None, :], fm)
        cell_res[cname] = {
            "active_cells": n_act,
            "max_div_loc_over_h2": max_loc / (h * h),
            "max_div_glob_over_h2": max_glob / (h * h),
            "rel_vol_err": abs(v_sum - v_ref) / v_ref,
        }

    out["surface_healing"] = {
        "sphere_naive_div": div_sph_naive, "sphere_naive_vol_err": vol_err_sph_naive,
        "sphere_cert_div": div_sph_cert, "sphere_cert_vol_err": vol_err_sph_cert,
        "shell_naive_div": div_sh_naive, "shell_naive_vol_err": vol_err_sh_naive,
        "shell_cert_vol_err": vol_err_sh_cert, "shell_cert_div": div_sh_cert,
        "shaft_septum_removed": log_st["septum_faces_removed"], "shaft_cert_div": div_st_cert,
        "torus_septum_injected": n_sept_tor, "torus_septum_removed": log_tor["septum_faces_removed"],
        "torus_naive_nonmanif": tor_naive_stats["deg3p"],
        "torus_naive_div": div_tor_naive, "torus_naive_vol_err": vol_err_tor_naive,
        "torus_genus": genus_tor, "torus_cert_div": div_tor_cert, "torus_cert_vol_err": vol_err_tor_cert,
    }
    out["cell_clipping"] = cell_res

    far_drop = cell_res["sphere_far_origin"]["max_div_glob_over_h2"] / max(cell_res["sphere_far_origin"]["max_div_loc_over_h2"], 1e-30)
    metrics = {
        "heal_sph_naive_vol_pct": 100.0 * vol_err_sph_naive,
        "heal_sph_cert_div": div_sph_cert,
        "heal_sph_cert_vol_err": vol_err_sph_cert,
        "heal_shell_naive_vol_pct": 100.0 * vol_err_sh_naive,
        "heal_shell_cert_div": div_sh_cert,
        "heal_shell_cert_vol_err": vol_err_sh_cert,
        "heal_torus_naive_nonmanif": tor_naive_stats["deg3p"],
        "heal_torus_naive_div": div_tor_naive,
        "heal_torus_sept_removed": log_tor["septum_faces_removed"],
        "heal_torus_genus": genus_tor,
        "heal_torus_cert_div": div_tor_cert,
        "heal_torus_cert_vol_err": vol_err_tor_cert,
        "clip_coplanar_naive_div_h2": cell_res["shaft_coplanar_z0_unsnapped"]["max_div_loc_over_h2"],
        "clip_coplanar_div_h2": cell_res["shaft_coplanar_z0"]["max_div_loc_over_h2"],
        "clip_coplanar_vol_err": cell_res["shaft_coplanar_z0"]["rel_vol_err"],
        "clip_far_loc_div_h2": cell_res["sphere_far_origin"]["max_div_loc_over_h2"],
        "clip_far_glob_div_h2": cell_res["sphere_far_origin"]["max_div_glob_over_h2"],
        "clip_far_vol_err": cell_res["sphere_far_origin"]["rel_vol_err"],
        "clip_far_drop_ratio": far_drop,
        "clip_shell_vol_err": cell_res["hollow_shell"]["rel_vol_err"],
    }
    return out, metrics


def run_bm3() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """BM3: Local Medial-Throat Detection (14 cases), sqrt(k)*(p+1)*h_K Recovery, & tau_geom Shrinkage."""
    print("\n=== BM3: Local L_throat Detection (14 3D Cases), Off-Grid/3D/Dumbbell h2=5/12 & tau_geom ===")
    out: Dict[str, Any] = {}

    det_cases = [
        ("thin_torus", m_lh.make_3d_torus_mesh(2.0, 0.6, nu=20, nv=14)),
        ("ultrathin_torus", m_lh.make_3d_torus_mesh(3.0, 0.3, nu=24, nv=14)),
        ("cyl_overhang_notch005", m_lh.make_3d_box_hole_overhang_notch(4.0, 2.0, 0.5, notch_w=0.05)),
        ("helmholtz_barrel", m_lh.make_3d_helmholtz_barrel(4.0, 4.0, r_neck=0.15, r_chamb=1.0)),
        ("dumbbell_cavity", m_lh.make_3d_dumbbell_cavity_mesh((10.0, 7.0, 7.0), r_lobe=1.60, r_neck=0.20)),
        ("enclosed_torus_b111", m_lh.make_3d_hollow_torus_box(8.0, R_maj=1.70, r_min=1.50)),
        ("u_bracket_genus0", m_lh.make_3d_u_bracket_mesh(4.0, 2.0, slot_w=0.04, slot_d=2.5)),
        ("hollow_sphere_void", m_lh.make_3d_hollow_box_mesh(4.0, r_void=0.6)),
        ("lipped_blind_pocket", m_lh.make_3d_lipped_blind_pocket()),
        ("blind_bottle_pocket", m_lh.make_3d_blind_bottle_pocket()),
        ("tilted_plate_15deg", m_lh.make_3d_tilted_plate_mesh()),
        ("double_baffled_tunnel", m_lh.make_3d_double_baffled_tunnel()),
        ("l_shaped_tunnel", m_lh.make_3d_l_shaped_tunnel()),
        ("wedge_24deg_tunnel", m_lh.make_3d_wedge_24deg_tunnel()),
    ]
    det_res = {}
    for name, mesh in det_cases:
        det_res[name] = m_lh.detect_l_hole_3d_v3(mesh)
    out["detector_3d"] = det_res

    def _circ_betti_2d(D: float, p: int, cx_off: float, cy_off: float, n_grid: int = 8) -> Tuple[int, int]:
        cx, cy = 4.0 + cx_off, 4.0 + cy_off
        r = 0.5 * D
        gl, _ = rb_exp1.build_exact_circle_graph_2d(n_grid, n_grid, cx, cy, r)
        pos = rb_exp1.GraphPoset2D(levels=[gl], pi=[], children_of=[])
        cx2 = build_dthb_complex_2d(pos, p, [list(range(len(gl.vertices)))])
        D0, D1 = np.asarray(cx2.D0), np.asarray(cx2.D1)
        r0 = int(np.linalg.matrix_rank(D0, tol=1e-9))
        r1 = int(np.linalg.matrix_rank(D1, tol=1e-9))
        return D0.shape[1] - r0, (D1.shape[1] - r1) - r0

    b_p2_d300 = _circ_betti_2d(3.00, 2, 0.5, 0.5)
    b_p2_d305 = _circ_betti_2d(3.05, 2, 0.5, 0.5)

    def _poly_hole_betti(D: float, n_seg: int, p: int) -> Tuple[int, int, float]:
        r = 0.5 * D
        phase = math.pi / n_seg
        th = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False) + phase
        verts = [(4.5 + r * math.cos(t), 4.5 + r * math.sin(t)) for t in th]

        def _in_poly(x: float, y: float) -> bool:
            if x <= 0.0 or x >= 9.0 or y <= 0.0 or y >= 9.0:
                return False
            inside_h = False
            n = len(verts)
            for i in range(n):
                x1, y1 = verts[i]
                x2, y2 = verts[(i + 1) % n]
                if (y1 > y) != (y2 > y):
                    x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                    if x < x_int:
                        inside_h = not inside_h
            return not inside_h

        dom = Domain2D.from_boxes((0.0, 9.0, 0.0, 9.0), [(0.0, 9.0, 0.0, 9.0)])
        dom.custom_contains = _in_poly
        pos = build_bottom_up_poset_2d(dom, 9, 9, max_level=0, quad_order=4)
        cx2 = build_dthb_complex_2d(pos, p, [list(range(len(pos.levels[0].vertices)))])
        D0, D1 = np.asarray(cx2.D0), np.asarray(cx2.D1)
        r0 = int(np.linalg.matrix_rank(D0, tol=1e-9))
        r1 = int(np.linalg.matrix_rank(D1, tol=1e-9))
        tau = r * (1.0 - math.cos(math.pi / n_seg))
        return D0.shape[1] - r0, (D1.shape[1] - r1) - r0, tau

    b_exact_304 = _circ_betti_2d(3.04, 2, 0.5, 0.5, n_grid=9)
    b_poly12_304 = _poly_hole_betti(3.04, 12, 2)

    def _sphere_b2(D: float, p: int) -> Tuple[int, int, int]:
        r2 = (0.5 * D) ** 2
        gl = rb_exp1.build_3d_implicit_graph(
            7, 7, 7, lambda X, Y, Z: ((X - 3.5)**2 + (Y - 3.5)**2 + (Z - 3.5)**2) > r2, sub=50
        )
        res3 = rb_exp1.betti_3d_single_level(gl, p)
        return res3["b0"], res3["b1"], res3["b2"]

    b3_d400 = _sphere_b2(4.00, 2)
    b3_d420 = _sphere_b2(4.20, 2)
    b3_d430 = _sphere_b2(4.30, 2)

    def _dumb5(X, Y, Z):
        l1 = ((X - 2.3)**2 + (Y - 2.5)**2 + (Z - 2.5)**2) <= 2.18**2
        l2 = ((X - 6.7)**2 + (Y - 2.5)**2 + (Z - 2.5)**2) <= 2.18**2
        nk = (X >= 2.3) & (X <= 6.7) & (((Y - 2.5)**2 + (Z - 2.5)**2) <= 0.92**2)
        in_dom = (X > 0.0) & (X < 9.0) & (Y > 0.0) & (Y < 5.0) & (Z > 0.0) & (Z < 5.0)
        return in_dom & (~(l1 | l2 | nk))

    gl_d0 = rb_exp1.build_3d_implicit_graph(9, 5, 5, _dumb5, sub=10, bbox=(0.0, 9.0, 0.0, 5.0, 0.0, 5.0))
    res_dumb_coarse = rb_exp1.betti_3d_single_level(gl_d0, 2)
    gl_d1 = rb_exp1.build_3d_implicit_graph(16, 9, 9, _dumb5, sub=6, bbox=(0.0, 9.0, 0.0, 5.0, 0.0, 5.0))
    res_dumb_ref = rb_exp1.betti_3d_single_level(gl_d1, 2)

    # Adaptive h_2 = 5/12 dumbbell verification (11x6x6 coarse -> 22x12x12 neck with Mokris closure)
    gl_d2 = rb_exp1.build_3d_implicit_graph(22, 12, 12, _dumb5, sub=4, bbox=(0.0, 9.0, 0.0, 5.0, 0.0, 5.0))
    gl_d2.level = 1
    grouped_d: Dict[Tuple[int, int, int], List[int]] = {}
    for v in gl_d2.vertices:
        grouped_d.setdefault((v.cell_ijk[0] // 2, v.cell_ijk[1] // 2, v.cell_ijk[2] // 2), []).append(v.vid)
    verts_d0, c2v_d0, pi_d0, ch_d0 = [], {}, [-1] * len(gl_d2.vertices), []
    hx_d0, hy_d0, hz_d0 = 9.0 / 11.0, 5.0 / 6.0, 5.0 / 6.0
    for k in range(6):
        for j in range(6):
            for i in range(11):
                cands = grouped_d.get((i, j, k), [])
                if not cands:
                    continue
                cset = set(cands)
                seen_d = set()
                vids_h = []
                for s_v in cands:
                    if s_v in seen_d:
                        continue
                    comp = []
                    q = deque([s_v])
                    seen_d.add(s_v)
                    while q:
                        cur = q.popleft()
                        comp.append(cur)
                        for nb in gl_d2.adj[cur]:
                            if nb in cset and nb not in seen_d:
                                seen_d.add(nb)
                                q.append(nb)
                    pv = len(verts_d0)
                    bx = (i * hx_d0, (i + 1) * hx_d0, j * hy_d0, (j + 1) * hy_d0, k * hz_d0, (k + 1) * hz_d0)
                    verts_d0.append(CellVertex3D(pv, 0, (i, j, k), bx, bx, sum(gl_d2.vertices[c].volume for c in comp), np.zeros((1, 3)), np.ones(1)))
                    vids_h.append(pv)
                    ch_d0.append(sorted(comp))
                    for c in comp:
                        pi_d0[c] = pv
                c2v_d0[(i, j, k)] = vids_h
    adj_d0: Dict[int, set] = {v.vid: set() for v in verts_d0}
    for u, nbs in gl_d2.adj.items():
        pu = pi_d0[u]
        for nb in nbs:
            pv = pi_d0[nb]
            if pu != pv:
                adj_d0[pu].add(pv)
                adj_d0[pv].add(pu)
    gl_d0_c = LevelGraph3D(0, 11, 6, 6, hx_d0, hy_d0, hz_d0, (0.0, 9.0, 0.0, 5.0, 0.0, 5.0), verts_d0, c2v_d0, {u: sorted(s) for u, s in adj_d0.items()})
    pos_d2 = GraphPoset3D([gl_d0_c, gl_d2], [pi_d0], [ch_d0])
    U1_d2 = [v.vid for v in gl_d2.vertices if 2.4 <= 0.5 * (v.box[0] + v.box[1]) <= 6.6 and 1.1 <= 0.5 * (v.box[2] + v.box[3]) <= 3.9 and 1.1 <= 0.5 * (v.box[4] + v.box[5]) <= 3.9]
    U_d2_cl, _ = m_mok.close_vertex_masks_on_graph_3d_v2(pos_d2, [list(range(len(verts_d0))), U1_d2], 2)
    b_dumb_h2 = m_mok._betti_3d(pos_d2, U_d2_cl, 2)

    # Sub-cell puncture L=0 -> L=3 recovery + Hodge residual
    r_sub = 0.18
    dom_sub = Domain2D.from_boxes((0.0, 1.0, 0.0, 1.0), [(0.0, 1.0, 0.0, 1.0)])
    dom_sub.custom_contains = lambda x, y: (x - 0.5) ** 2 + (y - 0.5) ** 2 > r_sub ** 2
    pos_sub0 = build_bottom_up_poset_2d(dom_sub, 2, 2, max_level=0)
    cx_sub0 = build_dthb_complex_2d(pos_sub0, 2, [list(range(len(pos_sub0.levels[0].vertices)))])
    D0_s0, D1_s0 = np.asarray(cx_sub0.D0), np.asarray(cx_sub0.D1)
    b1_sub0 = (D1_s0.shape[1] - int(np.linalg.matrix_rank(D1_s0, tol=1e-9))) - int(np.linalg.matrix_rank(D0_s0, tol=1e-9))

    pos_sub3 = build_bottom_up_poset_2d(dom_sub, 2, 2, max_level=3)
    U_sub = [list(range(len(pos_sub3.levels[0].vertices)))]
    for lvl in range(1, 4):
        gl_lv = pos_sub3.levels[lvl]
        u_lv = [v.vid for v in gl_lv.vertices if 0.2 <= 0.5 * (v.box[0] + v.box[1]) <= 0.8 and 0.2 <= 0.5 * (v.box[2] + v.box[3]) <= 0.8]
        U_sub.append(u_lv)
    U_sub_cl, _ = m_mok.close_vertex_masks_on_graph_2d_v2(pos_sub3, U_sub, 2)
    cx_sub3 = build_dthb_complex_2d(pos_sub3, 2, U_sub_cl)
    D0_s3, D1_s3 = np.asarray(cx_sub3.D0), np.asarray(cx_sub3.D1)
    r0_s3 = int(np.linalg.matrix_rank(D0_s3, tol=1e-9))
    r1_s3 = int(np.linalg.matrix_rank(D1_s3, tol=1e-9))
    b1_sub3 = (D1_s3.shape[1] - r1_s3) - r0_s3
    res_sub3 = float(np.max(np.abs(D1_s3 @ D0_s3)))

    out["scale_thresholds"] = {
        "p2_circ_d300": b_p2_d300, "p2_circ_d305": b_p2_d305,
        "p2_exact_304": b_exact_304, "p2_poly12_304": b_poly12_304,
        "p2_sphere_d400": b3_d400, "p2_sphere_d420": b3_d420, "p2_sphere_d430": b3_d430,
        "dumbbell_3d_coarse": (res_dumb_coarse["b0"], res_dumb_coarse["b1"], res_dumb_coarse["b2"]),
        "dumbbell_3d_refined": (res_dumb_ref["b0"], res_dumb_ref["b1"], res_dumb_ref["b2"]),
        "dumbbell_3d_h2": (b_dumb_h2[0], b_dumb_h2[1], b_dumb_h2[2], b_dumb_h2[3]),
        "subcell_L0_b1": b1_sub0, "subcell_L3_b1": b1_sub3, "subcell_L3_res": res_sub3,
    }

    metrics = {
        "det_thin_torus_min": det_res["thin_torus"]["L_tunnel_min"],
        "det_ultrathin_torus_min": det_res["ultrathin_torus"]["L_tunnel_min"],
        "det_overhang_tunnel_min": det_res["cyl_overhang_notch005"]["L_tunnel_min"],
        "det_overhang_rej": det_res["cyl_overhang_notch005"]["rejected_notch_rays"],
        "det_helmholtz_min": det_res["helmholtz_barrel"]["L_tunnel_min"],
        "det_helmholtz_med": det_res["helmholtz_barrel"]["L_tunnel_median"],
        "det_helmholtz_rej_blind": det_res["helmholtz_barrel"]["rejected_blind_rays"],
        "det_dumbbell_min": det_res["dumbbell_cavity"]["L_void_min"],
        "det_enc_torus_tunnel": det_res["enclosed_torus_b111"]["L_tunnel_min"],
        "det_enc_torus_void": det_res["enclosed_torus_b111"]["L_void_min"],
        "det_ubracket_rej": det_res["u_bracket_genus0"]["rejected_notch_rays"],
        "det_tilted_plate_min": det_res["tilted_plate_15deg"]["L_tunnel_min"],
        "det_double_baffled_min": det_res["double_baffled_tunnel"]["L_tunnel_min"],
        "det_l_shaped_min": det_res["l_shaped_tunnel"]["L_tunnel_min"],
        "det_wedge_min": det_res["wedge_24deg_tunnel"]["L_tunnel_min"],
        "det_lipped_rej": det_res["lipped_blind_pocket"]["rejected_notch_rays"],
        "det_bottle_void_cnt": det_res["blind_bottle_pocket"]["detected_void_count"],
        "p2_circ_300_b1": b_p2_d300[1],
        "p2_circ_305_b1": b_p2_d305[1],
        "p2_poly12_tau": b_poly12_304[2],
        "p2_poly12_b1": b_poly12_304[1],
        "p2_sphere_400_b2": b3_d400[2],
        "p2_sphere_420_b2": b3_d420[2],
        "p2_sphere_430_b2": b3_d430[2],
        "dumbbell_coarse_b2": res_dumb_coarse["b2"],
        "dumbbell_refined_b2": res_dumb_ref["b2"],
        "dumbbell_h2_b2": b_dumb_h2[2],
        "subcell_L0_b1": b1_sub0,
        "subcell_L3_b1": b1_sub3,
        "subcell_L3_res": res_sub3,
    }
    return out, metrics


def run_bm4() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """BM4: 2D & 3D Graph-Local Mokris Support-Overlap & Relative-Cohomology Closure."""
    print("\n=== BM4: 2D & 3D Graph-Local Mokris Closure v2 (incl. Single-Cell, L=2 p=5 & Partial Ring) ===")

    def vid_map_2d(gl):
        m: Dict[Tuple[int, int], List[int]] = {}
        for v in gl.vertices:
            m.setdefault(v.cell_ij, []).append(v.vid)
        return m

    def make_U1_2d(poset, cells_0):
        cm = vid_map_2d(poset.levels[0])
        u1 = [ch for c in sorted(cells_0) for vp in cm.get(c, []) for ch in poset.children_of[0][vp]]
        return [list(range(len(poset.levels[0].vertices))), u1]

    pos6 = build_graph_poset_2d(Domain2D.from_boxes((0, 1, 0, 1), [(0, 1, 0, 1)]), 6, 6, max_level=1)
    ring6 = {(i, j) for i in range(1, 5) for j in range(1, 5) if not (2 <= i <= 3 and 2 <= j <= 3)}
    pos8 = build_graph_poset_2d(Domain2D.from_boxes((0, 1, 0, 1), [(0, 1, 0, 1)]), 8, 8, max_level=1)
    diag_bar = {(i, j) for i in range(1, 7) for j in range(1, 7) if 0 <= i - j <= 2}
    stair_w3 = {(i, j) for i in range(8) for j in range(8) if 0 <= i - j <= 2}
    stair_w1 = {(i, j) for i in range(8) for j in range(8) if i == j}
    pinch_ring = {(i, j) for i in range(1, 7) for j in range(1, 7) if not (3 <= i <= 4 and 3 <= j <= 4)} - {(1, 1), (2, 2)}
    vstrip = {(3, j) for j in range(8)}
    single_2d = {(2, 2)}

    dom_slit = Domain2D.from_boxes((0.0, 1.0, 0.0, 1.0), [(0.0, 1.0, 0.0, 1.0)], slits=[((0.0, 0.5), (1.0, 0.5))])
    pos_slit = build_graph_poset_2d(dom_slit, 6, 6, max_level=1)
    cm_slit = vid_map_2d(pos_slit.levels[0])
    u1_slit = [ch for j in range(3, 6) for vp in cm_slit[(2, j)] for ch in pos_slit.children_of[0][vp]]
    U_slit_raw = [list(range(len(pos_slit.levels[0].vertices))), u1_slit]

    def _betti_2d_full(pos, U_sets, p):
        cx = build_dthb_complex_2d(pos, p, U_sets)
        D0, D1 = m_mok._to_dense(cx.D0), m_mok._to_dense(cx.D1)
        res = float(np.max(np.abs(D1 @ D0))) if D1.shape[0] and D0.shape[1] else 0.0
        r0 = int(np.linalg.matrix_rank(D0, tol=1e-9))
        r1 = int(np.linalg.matrix_rank(D1, tol=1e-9))
        return D0.shape[1] - r0, (D1.shape[1] - r1) - r0, D1.shape[0] - r1, res

    cases_2d = [
        ("annular_island_6x6", pos6, make_U1_2d(pos6, ring6), 2, (1, 0, 0)),
        ("m1_diag_bar_8x8", pos8, make_U1_2d(pos8, diag_bar), 2, (1, 0, 0)),
        ("diag_stair_w3_8x8", pos8, make_U1_2d(pos8, stair_w3), 2, (1, 0, 0)),
        ("diag_stair_w1_8x8", pos8, make_U1_2d(pos8, stair_w1), 2, (1, 0, 0)),
        ("corner_pinch_8x8", pos8, make_U1_2d(pos8, pinch_ring), 2, (1, 0, 0)),
        ("vert_strip_w1_8x8", pos8, make_U1_2d(pos8, vstrip), 2, (1, 0, 0)),
        ("slit_top_strip_6x6", pos_slit, U_slit_raw, 2, (2, 0, 0)),
        ("single_cell_2d_6x6", pos6, make_U1_2d(pos6, single_2d), 2, (1, 0, 0)),
    ]
    res_2d = {}
    for name, pos, U_raw, p, ex_b in cases_2d:
        b_raw = _betti_2d_full(pos, U_raw, p)
        U_cl, st = m_mok.close_vertex_masks_on_graph_2d_v2(pos, U_raw, p)
        b_cl = _betti_2d_full(pos, U_cl, p)
        res_2d[name] = {
            "raw_b": [b_raw[0], b_raw[1], b_raw[2]], "closed_b": [b_cl[0], b_cl[1], b_cl[2]],
            "exact_b": list(ex_b), "promoted": st["promoted_coarse"], "res": b_cl[3],
        }

    # L=2, p=5 ring & L=2 partial-child 2:1-graded ring (p=2)
    pos8_l2 = build_graph_poset_2d(Domain2D.from_boxes((0, 1, 0, 1), [(0, 1, 0, 1)]), 8, 8, max_level=2)
    U0_l2 = list(range(len(pos8_l2.levels[0].vertices)))
    U1_p5 = [v.vid for v in pos8_l2.levels[1].vertices if (2 <= v.cell_ij[0] <= 13 and 2 <= v.cell_ij[1] <= 13 and not (6 <= v.cell_ij[0] <= 9 and 6 <= v.cell_ij[1] <= 9))]
    U2_p5 = [v.vid for v in pos8_l2.levels[2].vertices if pos8_l2.pi[1][v.vid] in set(U1_p5)]
    b_raw_p5 = _betti_2d_full(pos8_l2, [U0_l2, U1_p5, U2_p5], 5)
    U_cl_p5, st_p5 = m_mok.close_vertex_masks_on_graph_2d_v2(pos8_l2, [U0_l2, U1_p5, U2_p5], 5)
    b_cl_p5 = _betti_2d_full(pos8_l2, U_cl_p5, 5)
    res_2d["l2_p5_ring_8x8"] = {
        "raw_b": [b_raw_p5[0], b_raw_p5[1], b_raw_p5[2]], "closed_b": [b_cl_p5[0], b_cl_p5[1], b_cl_p5[2]],
        "exact_b": [1, 0, 0], "promoted": st_p5["promoted_coarse"], "res": b_cl_p5[3],
    }

    U2_part = [v.vid for v in pos8_l2.levels[2].vertices if (11 <= v.cell_ij[0] <= 20 and 11 <= v.cell_ij[1] <= 20 and not (13 <= v.cell_ij[0] <= 18 and 13 <= v.cell_ij[1] <= 18))]
    u1_part_set = {pos8_l2.pi[1][v2] for v2 in U2_part}
    for v1 in list(u1_part_set):
        for nb, _ in pos8_l2.levels[1].adj[v1]:
            u1_part_set.add(nb)
    U1_part = sorted(u1_part_set)
    b_raw_part = _betti_2d_full(pos8_l2, [U0_l2, U1_part, U2_part], 2)
    U_cl_part, st_part = m_mok.close_vertex_masks_on_graph_2d_v2(pos8_l2, [U0_l2, U1_part, U2_part], 2)
    b_cl_part = _betti_2d_full(pos8_l2, U_cl_part, 2)
    res_2d["l2_partial_ring_8x8"] = {
        "raw_b": [b_raw_part[0], b_raw_part[1], b_raw_part[2]], "closed_b": [b_cl_part[0], b_cl_part[1], b_cl_part[2]],
        "exact_b": [1, 0, 0], "promoted": st_part["promoted_coarse"], "res": b_cl_part[3],
    }

    gl0_slit = pos_slit.levels[0]
    bot_vids = {v.vid for v in gl0_slit.vertices if v.cell_ij[1] < 3}
    U_slit_cl, _ = m_mok.close_vertex_masks_on_graph_2d_v2(pos_slit, U_slit_raw, 2)
    slit_leaked = len({pos_slit.pi[0][vf] for vf in U_slit_cl[1]} & bot_vids)

    # 3D cases (including single-cell 3D top-form)
    pos3d = build_box_poset_3d((0, 1, 0, 1, 0, 1), [(0, 1, 0, 1, 0, 1)], 6, 6, 6, max_level=1)
    cm3: Dict[Tuple[int, int, int], List[int]] = {}
    for v in pos3d.levels[0].vertices:
        cm3.setdefault(v.cell_ijk, []).append(v.vid)

    def make_U1_3d(cells_0):
        u1 = [ch for c in sorted(cells_0) for vp in cm3.get(c, []) for ch in pos3d.children_of[0][vp]]
        return [list(range(len(pos3d.levels[0].vertices))), u1]

    def _betti_3d_full(pos, U_sets, p):
        cx = m_mok.build_dthb_complex_3d(pos, p, U_sets)
        D0, D1, D2 = m_mok._to_dense(cx.D0), m_mok._to_dense(cx.D1), m_mok._to_dense(cx.D2)
        res01 = float(np.max(np.abs(D1 @ D0))) if D1.shape[0] and D0.shape[1] else 0.0
        res12 = float(np.max(np.abs(D2 @ D1))) if D2.shape[0] and D1.shape[1] else 0.0
        r0 = int(np.linalg.matrix_rank(D0, tol=1e-9))
        r1 = int(np.linalg.matrix_rank(D1, tol=1e-9))
        r2 = int(np.linalg.matrix_rank(D2, tol=1e-9))
        return D0.shape[1] - r0, (D1.shape[1] - r1) - r0, (D2.shape[1] - r2) - r1, D2.shape[0] - r2, max(res01, res12)

    pillar = {(2, 2, k) for k in range(6)}
    torus_ring = {(i, j, 2) for i in range(1, 5) for j in range(1, 5) if not (2 <= i <= 3 and 2 <= j <= 3)}
    single_3d = {(2, 2, 2)}
    res_3d = {}
    for name, cells in [("pillar_1x1x6", pillar), ("interior_torus_ring", torus_ring), ("single_cell_3d", single_3d)]:
        U_raw = make_U1_3d(cells)
        b_raw = _betti_3d_full(pos3d, U_raw, 2)
        U_cl, st = m_mok.close_vertex_masks_on_graph_3d_v2(pos3d, U_raw, 2)
        b_cl = _betti_3d_full(pos3d, U_cl, 2)
        res_3d[name] = {
            "raw_b": [b_raw[0], b_raw[1], b_raw[2], b_raw[3]],
            "closed_b": [b_cl[0], b_cl[1], b_cl[2], b_cl[3]],
            "promoted": st["promoted_coarse"],
            "res": b_cl[4],
        }

    out = {"cases_2d": res_2d, "slit_leaked_verts": slit_leaked, "cases_3d": res_3d}
    metrics = {
        "mok_island_raw_b1": res_2d["annular_island_6x6"]["raw_b"][1],
        "mok_island_closed_b1": res_2d["annular_island_6x6"]["closed_b"][1],
        "mok_island_promoted": res_2d["annular_island_6x6"]["promoted"],
        "mok_diag_bar_raw_b1": res_2d["m1_diag_bar_8x8"]["raw_b"][1],
        "mok_diag_bar_closed_b1": res_2d["m1_diag_bar_8x8"]["closed_b"][1],
        "mok_diag_bar_promoted": res_2d["m1_diag_bar_8x8"]["promoted"],
        "mok_stair_w3_raw_b1": res_2d["diag_stair_w3_8x8"]["raw_b"][1],
        "mok_stair_w3_closed_b1": res_2d["diag_stair_w3_8x8"]["closed_b"][1],
        "mok_stair_w3_promoted": res_2d["diag_stair_w3_8x8"]["promoted"],
        "mok_stair_w1_promoted": res_2d["diag_stair_w1_8x8"]["promoted"],
        "mok_vstrip_raw_b1": res_2d["vert_strip_w1_8x8"]["raw_b"][1],
        "mok_vstrip_closed_b1": res_2d["vert_strip_w1_8x8"]["closed_b"][1],
        "mok_vstrip_promoted": res_2d["vert_strip_w1_8x8"]["promoted"],
        "mok_slit_leaked": slit_leaked,
        "mok_single2d_raw_b2": res_2d["single_cell_2d_6x6"]["raw_b"][2],
        "mok_single2d_closed_b2": res_2d["single_cell_2d_6x6"]["closed_b"][2],
        "mok_single3d_raw_b3": res_3d["single_cell_3d"]["raw_b"][3],
        "mok_single3d_closed_b3": res_3d["single_cell_3d"]["closed_b"][3],
        "mok_l2_p5_promoted": res_2d["l2_p5_ring_8x8"]["promoted"],
        "mok_3d_pillar_raw_b2": res_3d["pillar_1x1x6"]["raw_b"][2],
        "mok_3d_pillar_closed_b2": res_3d["pillar_1x1x6"]["closed_b"][2],
        "mok_3d_pillar_promoted": res_3d["pillar_1x1x6"]["promoted"],
        "mok_3d_ring_raw_b2": res_3d["interior_torus_ring"]["raw_b"][2],
        "mok_3d_ring_closed_b2": res_3d["interior_torus_ring"]["closed_b"][2],
        "mok_3d_ring_promoted": res_3d["interior_torus_ring"]["promoted"],
    }
    return out, metrics


def run_bm5() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """BM5: Selective ROI Fastener Array, Two-Tier Buffer Law & Coupled 3D Pipeline."""
    print("\n=== BM5: Post-Closure Selective ROI, Fastener Array & Coupled 3D End-to-End Pipeline ===")
    # 5A: Fastener array leaf scaling
    arr_res_dict = rb_exp4.run_test_4c()
    arr_res = arr_res_dict["rows"]
    # 5B: Two-tier algebraic & grading-halo buffer check
    followup_data = rb_exp4b.run_followup(write_json=False)
    alg_res = followup_data["algebraic_decoupling_p2_p3"]
    halo_res = followup_data["grading_halo_contamination"]

    # 5C: Unified Curved Port + 16 Fasteners End-to-End 2D Plate (Selective ROI + Mokris v2)
    cx_roi, cy_roi, r_roi = 0.30, 0.50, 0.125
    inert_centers = [(0.74 + 0.06 * i, 0.15 + 0.22 * j) for i in range(4) for j in range(4)]
    r_in = 0.01

    def _in_plate(x: float, y: float) -> bool:
        if x <= 0.0 or x >= 1.0 or y <= 0.0 or y >= 1.0:
            return False
        if (x - cx_roi) ** 2 + (y - cy_roi) ** 2 <= r_roi ** 2:
            return False
        for xi, yi in inert_centers:
            if (x - xi) ** 2 + (y - yi) ** 2 <= r_in ** 2:
                return False
        return True

    dom_plate = Domain2D.from_boxes((0.0, 1.0, 0.0, 1.0), [(0.0, 1.0, 0.0, 1.0)])
    dom_plate.custom_contains = _in_plate
    pos_p = build_bottom_up_poset_2d(dom_plate, 4, 4, max_level=2)
    U_p = [list(range(len(pos_p.levels[0].vertices)))]
    for lvl in (1, 2):
        gl_lv = pos_p.levels[lvl]
        u_lv = [
            v.vid for v in gl_lv.vertices
            if 0.12 <= 0.5 * (v.box[0] + v.box[1]) <= 0.48 and 0.32 <= 0.5 * (v.box[2] + v.box[3]) <= 0.68
        ]
        U_p.append(u_lv)
    U_p_cl, st_p = m_mok.close_vertex_masks_on_graph_2d_v2(pos_p, U_p, 2)
    cx_p = build_dthb_complex_2d(pos_p, 2, U_p_cl)
    D0_p, D1_p = m_mok._to_dense(cx_p.D0), m_mok._to_dense(cx_p.D1)
    r0_p = int(np.linalg.matrix_rank(D0_p, tol=1e-9))
    r1_p = int(np.linalg.matrix_rank(D1_p, tol=1e-9))
    b0_p = D0_p.shape[1] - r0_p
    b1_p = (D1_p.shape[1] - r1_p) - r0_p
    res_p = float(np.max(np.abs(D1_p @ D0_p)))

    # 5D: Post-Closure Mokris Halo Collision & [F3] Infimum Quantifier Verification
    def _vtx_hole_b1(D_in: float) -> int:
        dom_q = Domain2D.from_boxes((0.0, 8.0, 0.0, 8.0), [(0.0, 8.0, 0.0, 8.0)])
        dom_q.custom_contains = lambda x, y: (x - 4.0) ** 2 + (y - 4.0) ** 2 > (0.5 * D_in) ** 2
        pos_q = build_bottom_up_poset_2d(dom_q, 8, 8, max_level=0)
        cx_q = build_dthb_complex_2d(pos_q, 2, [list(range(len(pos_q.levels[0].vertices)))])
        D0_q, D1_q = np.asarray(cx_q.D0), np.asarray(cx_q.D1)
        return (D1_q.shape[1] - int(np.linalg.matrix_rank(D1_q, tol=1e-9))) - int(np.linalg.matrix_rank(D0_q, tol=1e-9))

    f3_d180_b1 = _vtx_hole_b1(1.80)
    f3_d250_b1 = _vtx_hole_b1(2.50)

    # 5E: Inert hole inside Mokris closure halo
    def _mokris_halo_test(x_in: float) -> int:
        dom_mh = Domain2D.from_boxes((0.0, 10.0, 0.0, 6.0), [(0.0, 10.0, 0.0, 6.0)])
        dom_mh.custom_contains = lambda x, y: ((x - 2.0)**2 + (y - 3.0)**2 > 0.55**2) and ((x - x_in)**2 + (y - 3.0)**2 > 0.80**2)
        pos_mh = build_bottom_up_poset_2d(dom_mh, 10, 6, max_level=1)
        cm_mh = {v.cell_ij: v.vid for v in pos_mh.levels[0].vertices}
        raw_cells = {(i, j) for i in range(1, 5) for j in range(1, 5)} - {(4, 3)}
        u1_mh = [ch for c in raw_cells if c in cm_mh for ch in pos_mh.children_of[0][cm_mh[c]]]
        u_mh_cl, _ = m_mok.close_vertex_masks_on_graph_2d_v2(pos_mh, [list(range(len(pos_mh.levels[0].vertices))), u1_mh], 2)
        cx_mh = build_dthb_complex_2d(pos_mh, 2, u_mh_cl)
        D0_m, D1_m = np.asarray(cx_mh.D0), np.asarray(cx_mh.D1)
        return (D1_m.shape[1] - int(np.linalg.matrix_rank(D1_m, tol=1e-9))) - int(np.linalg.matrix_rank(D0_m, tol=1e-9))

    mokris_halo_inside_b1 = _mokris_halo_test(4.5)
    mokris_halo_outside_b1 = _mokris_halo_test(7.5)

    # 5F: Genuine Coupled 3D End-to-End Pipeline (heal -> L_throat -> extract_cell_pieces_and_adjacency -> GraphPoset3D -> Mokris -> PDE)
    coupled_3d = m_bm5.run_coupled_bm5_pipeline()

    row_256 = next(r for r in arr_res if r["N_inert"] == 256)
    out = {
        "fastener_scaling": arr_res,
        "algebraic_decoupling": alg_res,
        "grading_halo": halo_res,
        "quantifier_f3_check": {"vtx_d180_b1": f3_d180_b1, "vtx_d250_b1": f3_d250_b1},
        "mokris_halo_collision": {"inside_closed_halo_b1": mokris_halo_inside_b1, "outside_closed_halo_b1": mokris_halo_outside_b1},
        "unified_plate": {
            "b0": b0_p, "b1": b1_p, "res": res_p,
            "n0": D0_p.shape[1], "n1": D1_p.shape[1],
            "mokris_promoted": st_p["promoted_coarse"],
        },
        "coupled_3d_pipeline": coupled_3d,
    }
    metrics = {
        "roi_16_leaves_sel": next(r["selective_ROI_leaves"] for r in arr_res if r["N_inert"] == 16),
        "roi_16_leaves_glob": next(r["adaptive_global_leaves"] for r in arr_res if r["N_inert"] == 16),
        "roi_256_leaves_sel": row_256["selective_ROI_leaves"],
        "roi_256_leaves_glob": row_256["adaptive_global_leaves"],
        "roi_256_leaves_unif": row_256["uniform_global_leaves"],
        "roi_256_ratio_adapt": row_256["reduction_vs_adaptive_global"],
        "roi_256_ratio_unif": row_256["reduction_vs_uniform_global"],
        "roi_unified_b1": b1_p,
        "roi_unified_res": res_p,
        "roi_unified_n1": D1_p.shape[1],
        "f3_vtx_d180_b1": f3_d180_b1,
        "f3_vtx_d250_b1": f3_d250_b1,
        "mokris_halo_inside_b1": mokris_halo_inside_b1,
        "mokris_halo_outside_b1": mokris_halo_outside_b1,
        "c3d_heal_div": coupled_3d["healed_div_res"],
        "c3d_lthroat": coupled_3d["l_throat_min"],
        "c3d_pieces_L1": coupled_3d["poset_L1_stats"]["n_pieces_L"],
        "c3d_edges_L1": coupled_3d["poset_L1_stats"]["n_edges_L"],
        "c3d_piece_div": coupled_3d["poset_L1_stats"]["max_piece_div_res"],
        "c3d_b1_L0": coupled_3d["cohomology_L0"]["b"][1],
        "c3d_b1_L1": coupled_3d["cohomology_L1_closed"]["b"][1],
        "c3d_cochain_res": coupled_3d["cohomology_L1_closed"]["res"],
        "c3d_pde_L0_l2": coupled_3d["pde_L0"]["rel_l2"],
        "c3d_pde_L1_l2": coupled_3d["pde_L1_roi"]["rel_l2"],
        "c3d_pde_L2_l2": coupled_3d["pde_L2"]["rel_l2"],
        "c3d_pde_L2_h1": coupled_3d["pde_L2"]["rel_h1"],
        "c3d_pde_L2_res": coupled_3d["pde_L2"]["solver_rel_res"],
        "c3d_cond_ghost": coupled_3d["pde_L1_roi"]["cond_ghost"],
        "c3d_cond_noghost": coupled_3d["pde_L1_roi"]["cond_noghost"],
        "c3d_cond_ratio": coupled_3d["pde_L1_roi"]["cond_noghost"] / coupled_3d["pde_L1_roi"]["cond_ghost"],
    }
    return out, metrics


def main() -> None:
    t0 = time.perf_counter()
    git_sha = _git_commit(REPO_DIR)

    bm1_out, bm1_met = run_bm1()
    bm2_out, bm2_met = run_bm2()
    bm3_out, bm3_met = run_bm3()
    bm4_out, bm4_met = run_bm4()
    bm5_out, bm5_met = run_bm5()

    all_out = {"bm1": bm1_out, "bm2": bm2_out, "bm3": bm3_out, "bm4": bm4_out, "bm5": bm5_out}
    gen_dir = PAPER_DIR / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    res_json_path = gen_dir / "p13_results.json"
    res_json_path.write_text(json.dumps(all_out, indent=2, default=str) + "\n", encoding="utf-8")

    run_keys: Dict[str, str] = {}
    for case_id in ("bm1_curved_nurbs", "bm2_brep_healing", "bm3_lthroat_scale", "bm4_mokris_2d3d", "bm5_selective_roi"):
        params = {"omp_threads": 4, "script": "scripts/run_p13_benchmarks.py", "case": case_id}
        run_keys[case_id] = _make_run_key(case_id, params, git_sha)

    macro_specs = [
        # BM1
        ("valDirPTwoRate", bm1_met["dir_p2_b1_rate"], "bm1_curved_nurbs", "dir_p2_b1_rate", "f2"),
        ("valDirPThreeRate", bm1_met["dir_p3_b1_rate"], "bm1_curved_nurbs", "dir_p3_b1_rate", "f2"),
        ("valDirPFourRate", bm1_met["dir_p4_b1_rate"], "bm1_curved_nurbs", "dir_p4_b1_rate", "f2"),
        ("valSlipPOneFlatRate", bm1_met["p1_slip_flat_rate"], "bm1_curved_nurbs", "p1_slip_flat_rate", "f2"),
        ("valSlipPOneNurbsRate", bm1_met["p1_slip_nurbs_rate"], "bm1_curved_nurbs", "p1_slip_nurbs_rate", "f2"),
        ("valSlipPTwoFlatErr", bm1_met["p2_slip_flat_l2_err"], "bm1_curved_nurbs", "p2_slip_flat_l2_err", "sci"),
        ("valSlipPTwoNurbsErr", bm1_met["p2_slip_nurbs_l2_err"], "bm1_curved_nurbs", "p2_slip_nurbs_l2_err", "sci"),
        ("valSlipPTwoFlatRate", bm1_met["p2_slip_flat_rate"], "bm1_curved_nurbs", "p2_slip_flat_rate", "f2"),
        ("valSlipPTwoNurbsRate", bm1_met["p2_slip_nurbs_rate"], "bm1_curved_nurbs", "p2_slip_nurbs_rate", "f2"),
        ("valSlipPThreeFlatRate", bm1_met["p3_slip_flat_rate"], "bm1_curved_nurbs", "p3_slip_flat_rate", "f2"),
        ("valSlipPThreeNurbsRate", bm1_met["p3_slip_nurbs_rate"], "bm1_curved_nurbs", "p3_slip_nurbs_rate", "f2"),
        ("valSlipPFourFlatErr", bm1_met["p4_slip_flat_l2_err"], "bm1_curved_nurbs", "p4_slip_flat_l2_err", "sci"),
        ("valSlipPFourNurbsErr", bm1_met["p4_slip_nurbs_l2_err"], "bm1_curved_nurbs", "p4_slip_nurbs_l2_err", "sci"),
        ("valSlipPFourExactErr", bm1_met["p4_slip_exact_l2_err"], "bm1_curved_nurbs", "p4_slip_exact_l2_err", "sci"),
        ("valSlipPFourFlatRate", bm1_met["p4_slip_flat_rate"], "bm1_curved_nurbs", "p4_slip_flat_rate", "f2"),
        ("valSlipPFourNurbsRate", bm1_met["p4_slip_nurbs_rate"], "bm1_curved_nurbs", "p4_slip_nurbs_rate", "f2"),
        ("valSlipPFourDegrad", bm1_met["p4_slip_degrad_ratio"], "bm1_curved_nurbs", "p4_slip_degrad_ratio", "int_comma"),
        ("valNurbsRadErr", bm1_met["nurbs_rad_err"], "bm1_curved_nurbs", "nurbs_rad_err", "sci"),
        ("valNurbsPullbackErr", bm1_met["nurbs_pullback_err"], "bm1_curved_nurbs", "nurbs_pullback_err", "sci"),
        ("valCylThreeDOhTwoErr", bm1_met["cyl3d_p3_oh2_l2"], "bm1_curved_nurbs", "cyl3d_p3_oh2_l2", "sci"),
        ("valCylThreeDNurbsErr", bm1_met["cyl3d_p3_nurbs_l2"], "bm1_curved_nurbs", "cyl3d_p3_nurbs_l2", "sci"),
        ("valCylThreeDOhTwoRate", bm1_met["cyl3d_p3_oh2_rate"], "bm1_curved_nurbs", "cyl3d_p3_oh2_rate", "f2"),
        ("valCylThreeDNurbsRate", bm1_met["cyl3d_p3_nurbs_rate"], "bm1_curved_nurbs", "cyl3d_p3_nurbs_rate", "f2"),
        ("valCylThreeDRatio", bm1_met["cyl3d_p3_ratio"], "bm1_curved_nurbs", "cyl3d_p3_ratio", "f1"),
        ("valLanternTauGeom", bm1_met["lantern_p4_tau_geom"], "bm1_curved_nurbs", "lantern_p4_tau_geom", "sci"),
        ("valLanternTauN", bm1_met["lantern_p4_tau_n"], "bm1_curved_nurbs", "lantern_p4_tau_n", "f4"),
        ("valLanternAreaRatio", bm1_met["lantern_p4_area_ratio"], "bm1_curved_nurbs", "lantern_p4_area_ratio", "f4"),
        ("valLanternNtriCell", bm1_met["lantern_p4_ntri_cell"], "bm1_curved_nurbs", "lantern_p4_ntri_cell", "int_comma"),
        ("valGapIsoPassRatio", bm1_met["gap_iso_pass_ratio"], "bm1_curved_nurbs", "gap_iso_pass_ratio", "f3"),
        ("valGapBridgeFailRatio", bm1_met["gap_bridge_fail_ratio"], "bm1_curved_nurbs", "gap_bridge_fail_ratio", "f3"),
        ("valGapBridgeChanBzero", bm1_met["gap_bridge_chan_b0"], "bm1_curved_nurbs", "gap_bridge_chan_b0", "int"),
        ("valTransvExactV", bm1_met["transv_exact_V"], "bm1_curved_nurbs", "transv_exact_V", "int"),
        ("valTransvPolyV", bm1_met["transv_48_V"], "bm1_curved_nurbs", "transv_48_V", "int"),
        ("valTransvPolyFineV", bm1_met["transv_108_V"], "bm1_curved_nurbs", "transv_108_V", "int"),
        ("valTransvPolyTau", bm1_met["transv_48_tau"], "bm1_curved_nurbs", "transv_48_tau", "sci"),
        # BM2
        ("valHealSphNaiveVolPct", bm2_met["heal_sph_naive_vol_pct"], "bm2_brep_healing", "heal_sph_naive_vol_pct", "f1"),
        ("valHealSphCertDiv", bm2_met["heal_sph_cert_div"], "bm2_brep_healing", "heal_sph_cert_div", "sci"),
        ("valHealSphCertVolErr", bm2_met["heal_sph_cert_vol_err"], "bm2_brep_healing", "heal_sph_cert_vol_err", "sci"),
        ("valHealShellNaiveVolPct", bm2_met["heal_shell_naive_vol_pct"], "bm2_brep_healing", "heal_shell_naive_vol_pct", "int_comma"),
        ("valHealShellCertDiv", bm2_met["heal_shell_cert_div"], "bm2_brep_healing", "heal_shell_cert_div", "sci"),
        ("valHealShellCertVolErr", bm2_met["heal_shell_cert_vol_err"], "bm2_brep_healing", "heal_shell_cert_vol_err", "sci"),
        ("valHealTorusNaiveNonManif", bm2_met["heal_torus_naive_nonmanif"], "bm2_brep_healing", "heal_torus_naive_nonmanif", "int"),
        ("valHealTorusNaiveDiv", bm2_met["heal_torus_naive_div"], "bm2_brep_healing", "heal_torus_naive_div", "f2"),
        ("valHealTorusSeptRem", bm2_met["heal_torus_sept_removed"], "bm2_brep_healing", "heal_torus_sept_removed", "int"),
        ("valHealTorusGenus", bm2_met["heal_torus_genus"], "bm2_brep_healing", "heal_torus_genus", "int"),
        ("valHealTorusCertDiv", bm2_met["heal_torus_cert_div"], "bm2_brep_healing", "heal_torus_cert_div", "sci"),
        ("valHealTorusCertVolErr", bm2_met["heal_torus_cert_vol_err"], "bm2_brep_healing", "heal_torus_cert_vol_err", "sci"),
        ("valClipCoplanarNaiveDiv", bm2_met["clip_coplanar_naive_div_h2"], "bm2_brep_healing", "clip_coplanar_naive_div_h2", "sci"),
        ("valClipCoplanarDiv", bm2_met["clip_coplanar_div_h2"], "bm2_brep_healing", "clip_coplanar_div_h2", "sci"),
        ("valClipCoplanarVolErr", bm2_met["clip_coplanar_vol_err"], "bm2_brep_healing", "clip_coplanar_vol_err", "sci"),
        ("valClipFarLocDiv", bm2_met["clip_far_loc_div_h2"], "bm2_brep_healing", "clip_far_loc_div_h2", "sci"),
        ("valClipFarGlobDiv", bm2_met["clip_far_glob_div_h2"], "bm2_brep_healing", "clip_far_glob_div_h2", "sci"),
        ("valClipFarVolErr", bm2_met["clip_far_vol_err"], "bm2_brep_healing", "clip_far_vol_err", "sci"),
        ("valClipFarDropRatio", bm2_met["clip_far_drop_ratio"], "bm2_brep_healing", "clip_far_drop_ratio", "sci"),
        # BM3
        ("valDetThinTorus", bm3_met["det_thin_torus_min"], "bm3_lthroat_scale", "det_thin_torus_min", "f3"),
        ("valDetUltrathinTorus", bm3_met["det_ultrathin_torus_min"], "bm3_lthroat_scale", "det_ultrathin_torus_min", "f3"),
        ("valDetOverhangTunnel", bm3_met["det_overhang_tunnel_min"], "bm3_lthroat_scale", "det_overhang_tunnel_min", "f3"),
        ("valDetOverhangRej", bm3_met["det_overhang_rej"], "bm3_lthroat_scale", "det_overhang_rej", "int"),
        ("valDetHelmholtzMin", bm3_met["det_helmholtz_min"], "bm3_lthroat_scale", "det_helmholtz_min", "f3"),
        ("valDetHelmholtzMed", bm3_met["det_helmholtz_med"], "bm3_lthroat_scale", "det_helmholtz_med", "f3"),
        ("valDetHelmholtzRejBlind", bm3_met["det_helmholtz_rej_blind"], "bm3_lthroat_scale", "det_helmholtz_rej_blind", "int"),
        ("valDetDumbbellMin", bm3_met["det_dumbbell_min"], "bm3_lthroat_scale", "det_dumbbell_min", "f3"),
        ("valDetEncTorusTunnel", bm3_met["det_enc_torus_tunnel"], "bm3_lthroat_scale", "det_enc_torus_tunnel", "f3"),
        ("valDetEncTorusVoid", bm3_met["det_enc_torus_void"], "bm3_lthroat_scale", "det_enc_torus_void", "f3"),
        ("valDetUBracketRej", bm3_met["det_ubracket_rej"], "bm3_lthroat_scale", "det_ubracket_rej", "int"),
        ("valDetTiltedPlateMin", bm3_met["det_tilted_plate_min"], "bm3_lthroat_scale", "det_tilted_plate_min", "f3"),
        ("valDetDoubleBaffledMin", bm3_met["det_double_baffled_min"], "bm3_lthroat_scale", "det_double_baffled_min", "f3"),
        ("valDetLShapedMin", bm3_met["det_l_shaped_min"], "bm3_lthroat_scale", "det_l_shaped_min", "f3"),
        ("valDetWedgeMin", bm3_met["det_wedge_min"], "bm3_lthroat_scale", "det_wedge_min", "f3"),
        ("valDetLippedRej", bm3_met["det_lipped_rej"], "bm3_lthroat_scale", "det_lipped_rej", "int"),
        ("valDetBottleVoidCnt", bm3_met["det_bottle_void_cnt"], "bm3_lthroat_scale", "det_bottle_void_cnt", "int"),
        ("valCircThreeZeroZeroB", bm3_met["p2_circ_300_b1"], "bm3_lthroat_scale", "p2_circ_300_b1", "int"),
        ("valCircThreeZeroFiveB", bm3_met["p2_circ_305_b1"], "bm3_lthroat_scale", "p2_circ_305_b1", "int"),
        ("valPolyTwelveTau", bm3_met["p2_poly12_tau"], "bm3_lthroat_scale", "p2_poly12_tau", "f4"),
        ("valPolyTwelveB", bm3_met["p2_poly12_b1"], "bm3_lthroat_scale", "p2_poly12_b1", "int"),
        ("valSphereFourZeroZeroB", bm3_met["p2_sphere_400_b2"], "bm3_lthroat_scale", "p2_sphere_400_b2", "int"),
        ("valSphereFourTwoZeroB", bm3_met["p2_sphere_420_b2"], "bm3_lthroat_scale", "p2_sphere_420_b2", "int"),
        ("valSphereFourThreeZeroB", bm3_met["p2_sphere_430_b2"], "bm3_lthroat_scale", "p2_sphere_430_b2", "int"),
        ("valDumbbellCoarseB", bm3_met["dumbbell_coarse_b2"], "bm3_lthroat_scale", "dumbbell_coarse_b2", "int"),
        ("valDumbbellRefinedB", bm3_met["dumbbell_refined_b2"], "bm3_lthroat_scale", "dumbbell_refined_b2", "int"),
        ("valDumbbellHTwoB", bm3_met["dumbbell_h2_b2"], "bm3_lthroat_scale", "dumbbell_h2_b2", "int"),
        ("valSubcellLZeroB", bm3_met["subcell_L0_b1"], "bm3_lthroat_scale", "subcell_L0_b1", "int"),
        ("valSubcellLThreeB", bm3_met["subcell_L3_b1"], "bm3_lthroat_scale", "subcell_L3_b1", "int"),
        ("valSubcellLThreeRes", bm3_met["subcell_L3_res"], "bm3_lthroat_scale", "subcell_L3_res", "sci"),
        # BM4
        ("valMokIslandRaw", bm4_met["mok_island_raw_b1"], "bm4_mokris_2d3d", "mok_island_raw_b1", "int"),
        ("valMokIslandClosed", bm4_met["mok_island_closed_b1"], "bm4_mokris_2d3d", "mok_island_closed_b1", "int"),
        ("valMokIslandProm", bm4_met["mok_island_promoted"], "bm4_mokris_2d3d", "mok_island_promoted", "int"),
        ("valMokDiagBarRaw", bm4_met["mok_diag_bar_raw_b1"], "bm4_mokris_2d3d", "mok_diag_bar_raw_b1", "int"),
        ("valMokDiagBarClosed", bm4_met["mok_diag_bar_closed_b1"], "bm4_mokris_2d3d", "mok_diag_bar_closed_b1", "int"),
        ("valMokDiagBarProm", bm4_met["mok_diag_bar_promoted"], "bm4_mokris_2d3d", "mok_diag_bar_promoted", "int"),
        ("valMokStairRaw", bm4_met["mok_stair_w3_raw_b1"], "bm4_mokris_2d3d", "mok_stair_w3_raw_b1", "int"),
        ("valMokStairClosed", bm4_met["mok_stair_w3_closed_b1"], "bm4_mokris_2d3d", "mok_stair_w3_closed_b1", "int"),
        ("valMokStairProm", bm4_met["mok_stair_w3_promoted"], "bm4_mokris_2d3d", "mok_stair_w3_promoted", "int"),
        ("valMokStairWOneProm", bm4_met["mok_stair_w1_promoted"], "bm4_mokris_2d3d", "mok_stair_w1_promoted", "int"),
        ("valMokVStripRaw", bm4_met["mok_vstrip_raw_b1"], "bm4_mokris_2d3d", "mok_vstrip_raw_b1", "int"),
        ("valMokVStripClosed", bm4_met["mok_vstrip_closed_b1"], "bm4_mokris_2d3d", "mok_vstrip_closed_b1", "int"),
        ("valMokVStripProm", bm4_met["mok_vstrip_promoted"], "bm4_mokris_2d3d", "mok_vstrip_promoted", "int"),
        ("valMokSlitLeaked", bm4_met["mok_slit_leaked"], "bm4_mokris_2d3d", "mok_slit_leaked", "int"),
        ("valMokSingleTwoDRaw", bm4_met["mok_single2d_raw_b2"], "bm4_mokris_2d3d", "mok_single2d_raw_b2", "int"),
        ("valMokSingleTwoDClosed", bm4_met["mok_single2d_closed_b2"], "bm4_mokris_2d3d", "mok_single2d_closed_b2", "int"),
        ("valMokSingleThreeDRaw", bm4_met["mok_single3d_raw_b3"], "bm4_mokris_2d3d", "mok_single3d_raw_b3", "int"),
        ("valMokSingleThreeDClosed", bm4_met["mok_single3d_closed_b3"], "bm4_mokris_2d3d", "mok_single3d_closed_b3", "int"),
        ("valMokLTwoPFiveProm", bm4_met["mok_l2_p5_promoted"], "bm4_mokris_2d3d", "mok_l2_p5_promoted", "int"),
        ("valMokPillarRaw", bm4_met["mok_3d_pillar_raw_b2"], "bm4_mokris_2d3d", "mok_3d_pillar_raw_b2", "int"),
        ("valMokPillarClosed", bm4_met["mok_3d_pillar_closed_b2"], "bm4_mokris_2d3d", "mok_3d_pillar_closed_b2", "int"),
        ("valMokPillarProm", bm4_met["mok_3d_pillar_promoted"], "bm4_mokris_2d3d", "mok_3d_pillar_promoted", "int"),
        ("valMokRingRaw", bm4_met["mok_3d_ring_raw_b2"], "bm4_mokris_2d3d", "mok_3d_ring_raw_b2", "int"),
        ("valMokRingClosed", bm4_met["mok_3d_ring_closed_b2"], "bm4_mokris_2d3d", "mok_3d_ring_closed_b2", "int"),
        ("valMokRingProm", bm4_met["mok_3d_ring_promoted"], "bm4_mokris_2d3d", "mok_3d_ring_promoted", "int"),
        # BM5
        ("valRoiLeavesSel", bm5_met["roi_256_leaves_sel"], "bm5_selective_roi", "roi_256_leaves_sel", "int"),
        ("valRoiLeavesGlob", bm5_met["roi_256_leaves_glob"], "bm5_selective_roi", "roi_256_leaves_glob", "int_comma"),
        ("valRoiLeavesUnif", bm5_met["roi_256_leaves_unif"], "bm5_selective_roi", "roi_256_leaves_unif", "int_comma"),
        ("valRoiRatioAdapt", bm5_met["roi_256_ratio_adapt"], "bm5_selective_roi", "roi_256_ratio_adapt", "f1"),
        ("valRoiRatioUnif", bm5_met["roi_256_ratio_unif"], "bm5_selective_roi", "roi_256_ratio_unif", "f1"),
        ("valRoiUnifiedB", bm5_met["roi_unified_b1"], "bm5_selective_roi", "roi_unified_b1", "int"),
        ("valRoiUnifiedRes", bm5_met["roi_unified_res"], "bm5_selective_roi", "roi_unified_res", "sci"),
        ("valRoiUnifiedDOFs", bm5_met["roi_unified_n1"], "bm5_selective_roi", "roi_unified_n1", "int_comma"),
        ("valCoupledHealDiv", bm5_met["c3d_heal_div"], "bm5_selective_roi", "c3d_heal_div", "sci"),
        ("valCoupledLThroat", bm5_met["c3d_lthroat"], "bm5_selective_roi", "c3d_lthroat", "f3"),
        ("valCoupledPieces", bm5_met["c3d_pieces_L1"], "bm5_selective_roi", "c3d_pieces_L1", "int"),
        ("valCoupledEdges", bm5_met["c3d_edges_L1"], "bm5_selective_roi", "c3d_edges_L1", "int_comma"),
        ("valCoupledPieceDiv", bm5_met["c3d_piece_div"], "bm5_selective_roi", "c3d_piece_div", "sci"),
        ("valCoupledBOneZero", bm5_met["c3d_b1_L0"], "bm5_selective_roi", "c3d_b1_L0", "int"),
        ("valCoupledBOneOne", bm5_met["c3d_b1_L1"], "bm5_selective_roi", "c3d_b1_L1", "int"),
        ("valCoupledCochainRes", bm5_met["c3d_cochain_res"], "bm5_selective_roi", "c3d_cochain_res", "sci"),
        ("valCoupledPdeLZero", bm5_met["c3d_pde_L0_l2"], "bm5_selective_roi", "c3d_pde_L0_l2", "sci"),
        ("valCoupledPdeLOne", bm5_met["c3d_pde_L1_l2"], "bm5_selective_roi", "c3d_pde_L1_l2", "sci"),
        ("valCoupledPdeLTwo", bm5_met["c3d_pde_L2_l2"], "bm5_selective_roi", "c3d_pde_L2_l2", "sci"),
        ("valCoupledPdeLTwoHOne", bm5_met["c3d_pde_L2_h1"], "bm5_selective_roi", "c3d_pde_L2_h1", "sci"),
        ("valCoupledPdeRes", bm5_met["c3d_pde_L2_res"], "bm5_selective_roi", "c3d_pde_L2_res", "sci"),
        ("valCoupledCondGhost", bm5_met["c3d_cond_ghost"], "bm5_selective_roi", "c3d_cond_ghost", "sci"),
        ("valCoupledCondNoGhost", bm5_met["c3d_cond_noghost"], "bm5_selective_roi", "c3d_cond_noghost", "sci"),
        ("valCoupledCondRatio", bm5_met["c3d_cond_ratio"], "bm5_selective_roi", "c3d_cond_ratio", "f1"),
    ]

    if os.environ.get("P13_WRITE_LEDGER") == "1" and LEDGER_DIR.exists():
        from sci_ledger.index import rebuild_db
        from sci_ledger.store import record_run, utc_now_iso

        study_doc = {
            "study_id": "dthb-paper13-curved-nurbs-scale",
            "title": "Certified Curved 3D NURBS B-Rep Trimming and Automatic Scale-Separated D-THB Complexes",
            "project": "dthb_paper13",
            "status": "active",
            "preregistration": "paper13_curved_nurbs_scale/paper.spec.md (Refined post-Round 1)",
            "summary": "Unified S2 benchmark suite verifying curved NURBS vs STL Nitsche convergence, arbitrary-genus GEO-04/GEO-06 healing, local L_throat detection, 2D/3D Mokris closure, and coupled 3D end-to-end ROI pipeline.",
        }
        (LEDGER_DIR / "studies" / "dthb-paper13-curved-nurbs-scale.json").write_text(
            json.dumps(study_doc, indent=2) + "\n", encoding="utf-8"
        )
        met_by_cid = {
            "bm1_curved_nurbs": bm1_met,
            "bm2_brep_healing": bm2_met,
            "bm3_lthroat_scale": bm3_met,
            "bm4_mokris_2d3d": bm4_met,
            "bm5_selective_roi": bm5_met,
        }
        for cid, met in met_by_cid.items():
            manifest = {
                "run_key": run_keys[cid],
                "project": "dthb_paper13",
                "study_id": "dthb-paper13-curved-nurbs-scale",
                "case_id": cid,
                "git_commit": git_sha,
                "is_dirty": True,
                "params": {"omp_threads": 4, "script": "scripts/run_p13_benchmarks.py", "case": cid},
                "metrics": met,
                "validity": "valid",
                "created_at": utc_now_iso(),
            }
            record_run(LEDGER_DIR, None, manifest, artifact_files={f"{cid}.json": json.dumps(all_out[cid[:3]], indent=2, default=str).encode("utf-8")})
        claims_doc = {
            "paper_id": "dthb-paper13-curved-nurbs-scale",
            "claims": [{"claim_id": f"C{i+1}", "title": cid, "allow_dirty": True, "run_keys": [rk]} for i, (cid, rk) in enumerate(run_keys.items())],
            "numbers": [{"macro": m, "run_key": run_keys[cid], "metric": mn, "allow_dirty": True} for m, _, cid, mn, _ in macro_specs],
        }
        (LEDGER_DIR / "claims" / "dthb-paper13-curved-nurbs-scale.json").write_text(
            json.dumps(claims_doc, indent=2) + "\n", encoding="utf-8"
        )
        rebuild_db(LEDGER_DIR)

    lines = ["% Auto-generated from verified runs in generated/p13_results.json. Do not edit by hand."]
    for macro, val, cid, mname, fmt in macro_specs:
        if fmt == "sci":
            s = _fmt_sci_tex(float(val), sig=2)
        elif fmt == "int":
            s = f"{int(round(val))}"
        elif fmt == "int_comma":
            s = f"{int(round(val)):,}".replace(",", "{,}")
        elif fmt == "f1":
            s = f"{float(val):.1f}"
        elif fmt == "f2":
            s = f"{float(val):.2f}"
        elif fmt == "f3":
            s = f"{float(val):.3f}"
        elif fmt == "f4":
            s = f"{float(val):.4f}"
        else:
            s = str(val)
        lines.append(f"\\newcommand{{\\{macro}}}{{{s}}} % run={run_keys[cid][:16]}:{mname}")
    (gen_dir / "macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\nALL 5 BENCHMARKS COMPLETED in {time.perf_counter() - t0:.2f} s; macros written to generated/macros.tex.")


if __name__ == "__main__":
    main()
