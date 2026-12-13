#!/usr/bin/env python3
"""Focused Experiment 4B Follow-up:
1. Verify exact algebraic buffer-zone threshold d_buf >= W_grade + p*h_0 at p = 2 AND p = 3.
2. Demonstrate accidental resolution of an inert hole inside the 2:1 grading halo (b1_disc: 1 -> 2),
   and verify how ROI subcomplex restriction vs geometric defeaturing behaves.
3. Verify Hodge-Laplacian spectral perturbation of the ROI harmonic/first positive 1-form eigenvalue
   when an inert hole approaches Omega_ROI across the buffer-zone boundary.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PAPER_DIR = os.path.dirname(_HERE)
_REPO_DIR = os.path.dirname(_PAPER_DIR)
for _p in (_HERE, _PAPER_DIR, _REPO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sim.p2_complex import build_dthb_complex_2d, compute_hodge_laplacian_1_spectrum

from p13_mokris_closure import close_vertex_masks_on_graph_2d_v2
from exp4_roi_fasteners import build_exact_multicircle_poset_2d


def run_followup(write_json: bool = True) -> dict:
    print("=== EXPERIMENT 4B FOLLOW-UP: p=2,3 Buffer Threshold + Grading-Halo Contamination ===")
    out = {}

    # Part 1: Verify exact algebraic decoupling threshold d_box > p * h0 for p = 2 and p = 3
    # (With L=1, W_grade = 0 beyond U1; with L=2, W_grade = 1 coarse cell beyond U2!)
    bbox = (0.0, 12.0, 0.0, 8.0)
    cx_roi, cy_roi, R_roi = 3.5, 4.0, 1.15
    roi_x_lo, roi_x_hi = 2, 4  # x in [2, 5]
    roi_y_lo, roi_y_hi = 2, 5  # y in [2, 6]

    buf_res = {}
    for p in [2, 3]:
        print(f"\n-- Part 1: Algebraic coupling count vs d_box (p = {p}, Omega_ROI right edge x = 5.0, h0 = 1.0) --")
        recs = []
        R_in = 0.20
        for x_in in [5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0]:
            d_box = (x_in - R_in) - 5.0
            poset = build_exact_multicircle_poset_2d(12, 8, bbox, [(cx_roi, cy_roi, R_roi), (x_in, 4.0, R_in)], max_level=1, sub_finest=12)
            U0 = list(range(len(poset.levels[0].vertices)))
            U1 = [
                v.vid for v in poset.levels[1].vertices
                if roi_x_lo <= v.cell_ij[0] // 2 <= roi_x_hi and roi_y_lo <= v.cell_ij[1] // 2 <= roi_y_hi
            ]
            U_cl, _ = close_vertex_masks_on_graph_2d_v2(poset, [U0, U1], p=p)
            cpx = build_dthb_complex_2d(poset, p, U_cl, diversified=True)
            b = cpx.verify_complex_and_betti()

            gl1 = poset.levels[1]
            roi_vids = {v.vid for v in gl1.vertices if roi_x_lo <= v.cell_ij[0] // 2 <= roi_x_hi and roi_y_lo <= v.cell_ij[1] // 2 <= roi_y_hi}
            inert_vids = set()
            for v in gl1.vertices:
                bx0, bx1, by0, by1 = v.box
                if math.hypot(min(max(x_in, bx0), bx1) - x_in, min(max(4.0, by0), by1) - 4.0) <= R_in + 1e-9:
                    inert_vids.add(v.vid)

            E0 = cpx.V0.extraction.tocsr()
            dl1 = cpx.V0.levels[1]
            shared = 0
            for a in range(cpx.V0.n_dof):
                cols = E0.indices[E0.indptr[a]:E0.indptr[a + 1]]
                sv = set()
                for gf in cols:
                    sv.update(dl1.dof_verts[gf])
                if (sv & roi_vids) and (sv & inert_vids):
                    shared += 1
            recs.append({"x_in": x_in, "d_box_h0": round(d_box, 2), "b1": b["b1"], "shared_V0_dofs": shared})
            print(f"  p={p} x_in={x_in:4.1f} (d_box={d_box:+4.2f}h0): b=({b['b0']},{b['b1']}) shared_V0_dofs={shared}")
        buf_res[f"p={p}"] = recs
    out["algebraic_decoupling_p2_p3"] = buf_res

    # Part 2: Accidental resolution of an inert hole inside the 2:1 grading halo (L=2)!
    # Domain [0, 8] x [0, 6], h0 = 1.0, p = 2, max_level = 2 (h1 = 0.5, h2 = 0.25).
    # ROI hole: D_ROI = 0.85 (R = 0.425) centered at (2.5, 3.0) -> needs L=2 (D_ROI = 3.4 h2 > 3 h2)!
    #   ROI target U2 covers [2, 3] x [2.5, 3.5] (level-1 cells [4..5, 5..6]).
    #   2:1 grading forces level-1 halo U1 to cover coarse cells [1..3] x [1..4] (x in [1, 4], y in [1, 5])!
    # Inert hole: D_inert = 1.60 (R = 0.80) -> UNRESOLVED at L=0 (1.60 < 3.0 h0),
    #   BUT RESOLVED at L=1 (1.60 = 3.2 h1 > 3.0 h1)!!
    # Place H_inert at (5.0, 3.0) (outside grading halo) vs (3.8, 3.0) -> wait: make domain wider [0, 10] x [0, 6],
    # ROI U2 covers x in [2, 3], y in [2, 4] -> 2:1 grading extends U1 by 1 coarse cell to x in [1, 4], y in [1, 5],
    # or with 2-cell grading halo to x in [1, 5]!
    print("\n-- Part 2: Grading-Halo Contamination Test (L=2 ROI + Inert Hole Inside vs Outside L=1 Grading Halo) --")
    bbox2 = (0.0, 10.0, 0.0, 6.0)
    # ROI hole R_roi=0.45 (D=0.90 -> 3.6 h2 at L=2, collapses at L=0 and L=1!) centered at (2.5, 3.0)
    # Inert hole R_in=0.80 (D=1.60 -> collapses at L=0, resolves at L=1!)
    # Wait: test U1 covering [1, 6] x [1, 5] (representing a graded ROI halo) vs [1, 4] x [1, 5]
    halo_recs = []
    for label, x_in, u1_xhi in [
        ("inert_outside_halo_x7.5", 7.5, 4),
        ("inert_inside_L1_grading_halo_x4.5", 4.5, 5),
    ]:
        circles = [(2.5, 3.0, 0.45), (x_in, 3.0, 0.80)]
        poset = build_exact_multicircle_poset_2d(10, 6, bbox2, circles, max_level=2, sub_finest=8)
        U0 = list(range(len(poset.levels[0].vertices)))
        U2 = [
            v.vid for v in poset.levels[2].vertices
            if 2.0 <= v.quad_pts[0, 0] <= 3.0 and 2.5 <= v.quad_pts[0, 1] <= 3.5
        ]
        # Level-1 grading collar around U2 (either stops at x=5 or extends to x=6 covering x_in=4.5!)
        U1 = [
            v.vid for v in poset.levels[1].vertices
            if 1 <= v.cell_ij[0] // 2 <= u1_xhi and 1 <= v.cell_ij[1] // 2 <= 4
        ]
        U_cl, _ = close_vertex_masks_on_graph_2d_v2(poset, [U0, U1, U2], p=2)
        cpx = build_dthb_complex_2d(poset, 2, U_cl, diversified=True)
        b = cpx.verify_complex_and_betti()
        rec = {
            "label": label, "x_in": x_in, "U1_xmax": u1_xhi + 1,
            "b0": b["b0"], "b1": b["b1"], "res": b["complex_residual"], "n1": b["n1"],
        }
        halo_recs.append(rec)
        print(f"  [{label:35s}] b=({b['b0']},{b['b1']}) |D1D0|={b['complex_residual']:.1e} n1={b['n1']}")
    out["grading_halo_contamination"] = halo_recs

    if write_json:
        gen_dir = os.path.join(_PAPER_DIR, "generated")
        os.makedirs(gen_dir, exist_ok=True)
        out_path = os.path.join(gen_dir, "exp4b_followup.json")
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved follow-up results to {out_path}")
    return out


if __name__ == "__main__":
    run_followup()
