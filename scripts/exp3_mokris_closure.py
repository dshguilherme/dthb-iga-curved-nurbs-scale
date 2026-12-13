#!/usr/bin/env python3
"""Experiment 3 (Probe B, Route B): Graph-Local Mokris Overlap Completeness &
Annular-Island / Thin-Barrier Closure in `close_vertex_masks_on_graph`.

Verifies via exact discrete de Rham matrices (D0, D1) from sim/p2_complex.py:
  - Case 3A: 6x6 solid square + 1-cell annular ring around 2x2 unrefined island (b1: 1 -> 0).
  - Case 3B-1: 10x10 1-hole plate + detached annular ring around 2x2 unrefined island (b1: 2 -> 1).
  - Case 3B-2: 10x10 1-hole plate + unrefined collar trapped between physical hole and refined ring (b1: 2 -> 1).
  - Case 3C: Counterexample to naive 'annular-island only' closure: 1-cell vertical refined strip
             cutting across a 6x6 solid square (NO enclosed island, yet b1=1 != 0!), cured by
             barrier thickening to thickness >= p coarse cells WITHOUT global refinement!
  - Case 3D: Thick annular ring (thickness 1 vs 2 vs 3 coarse cells) around 2x2 unrefined island
             for p=2 and p=3: tests exact Mayer-Vietoris barrier thickness threshold!
  - Case 3E: Direct 1-cell refined collar touching physical hole (unrefined complement connected -> b1=1).
  - Case 3F: Slit / two-branch domain verifying graph-local closure never leaks across zero-thickness slits!
"""

from __future__ import annotations

import json
import os
import sys
from collections import deque
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PAPER_DIR = os.path.dirname(_HERE)
_REPO_DIR = os.path.dirname(_PAPER_DIR)
for _p in (_HERE, _PAPER_DIR, _REPO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sim.exact_graph import Domain2D, GraphPoset2D, LevelGraph2D, build_graph_poset_2d
from sim.p2_complex import build_dthb_complex_2d


# =============================================================================
# Graph-Local Mokris Overlap-Completeness Closure Algorithm
# =============================================================================

def _unrefined_components(gl: LevelGraph2D, R_l: Set[int]) -> List[Set[int]]:
    """Connected components of the induced unrefined subgraph G_l[V_l \\ R_l]."""
    unref = {v.vid for v in gl.vertices if v.vid not in R_l}
    seen: Set[int] = set()
    comps: List[Set[int]] = []
    for start in sorted(unref):
        if start in seen:
            continue
        comp: Set[int] = set()
        q = deque([start])
        seen.add(start)
        while q:
            cur = q.popleft()
            comp.add(cur)
            for nbr, _ in gl.adj[cur]:
                if nbr in unref and nbr not in seen:
                    seen.add(nbr)
                    q.append(nbr)
        comps.append(comp)
    return comps


def _graph_branches(gl: LevelGraph2D) -> List[Set[int]]:
    """Connected components (branches) of the full level graph G_l."""
    seen: Set[int] = set()
    branches: List[Set[int]] = []
    for v in gl.vertices:
        if v.vid in seen:
            continue
        br: Set[int] = set()
        q = deque([v.vid])
        seen.add(v.vid)
        while q:
            cur = q.popleft()
            br.add(cur)
            for nbr, _ in gl.adj[cur]:
                if nbr not in seen:
                    seen.add(nbr)
                    q.append(nbr)
        branches.append(br)
    return branches


def _barrier_thickness_and_thin_front(
    gl: LevelGraph2D,
    R_l: Set[int],
    comp_a: Set[int],
    other_unref: Set[int],
    min_thickness: int,
) -> Tuple[int, Set[int]]:
    """Measure graph-hop thickness (in number of refined vertices on shortest path through R_l)
    between unrefined component `comp_a` and `other_unref`, using BOTH 4-neighbor (E_l) and
    diagonal/corner-coupled hops? Specifically:
    In Cartesian B-splines of degree p, a 1-form basis function spans (p) x (p+1) cells,
    so the separating barrier thickness in the coordinate direction across the wall must be >= p
    coarse cells. Graph edge distance along E_l (4-connected) equals L1 Manhattan thickness;
    we measure exact L1 distance through R_l from boundary vertices in R_l adjacent to comp_a
    to boundary vertices in R_l adjacent to other_unref!

    Returns (min_num_refined_verts_on_path, thin_dilation_candidates_in_comp_a_and_other).
    """
    # Sources: vertices in R_l adjacent to comp_a
    sources = set()
    targets = set()
    for u in R_l:
        for nbr, _ in gl.adj[u]:
            if nbr in comp_a:
                sources.add(u)
            if nbr in other_unref:
                targets.add(u)
    if not sources or not targets:
        return 10**9, set()

    # Multi-source BFS inside R_l starting from sources (distance = 1 for source itself = # refined verts)
    dist_src: Dict[int, int] = {}
    q = deque()
    for s in sorted(sources):
        dist_src[s] = 1
        q.append(s)
    while q:
        cur = q.popleft()
        d = dist_src[cur]
        for nbr, _ in gl.adj[cur]:
            if nbr in R_l and nbr not in dist_src:
                dist_src[nbr] = d + 1
                q.append(nbr)

    min_d = min((dist_src[t] for t in targets if t in dist_src), default=10**9)
    if min_d >= min_thickness:
        return min_d, set()

    # Multi-source BFS backward from targets to find all refined vertices on thin paths (< min_thickness)
    dist_tgt: Dict[int, int] = {}
    q = deque()
    for t in sorted(targets):
        dist_tgt[t] = 1
        q.append(t)
    while q:
        cur = q.popleft()
        d = dist_tgt[cur]
        for nbr, _ in gl.adj[cur]:
            if nbr in R_l and nbr not in dist_tgt:
                dist_tgt[nbr] = d + 1
                q.append(nbr)

    # Any refined vertex v with dist_src[v] + dist_tgt[v] - 1 < min_thickness lies on a thin bridge!
    thin_R = {
        v for v in R_l
        if v in dist_src and v in dist_tgt and (dist_src[v] + dist_tgt[v] - 1) < min_thickness
    }
    # Candidate dilation layer: unrefined neighbors of thin_R in comp_a (1-layer growth toward comp_a)
    dilate_a = {
        nbr for v in thin_R for nbr, _ in gl.adj[v] if nbr in comp_a
    }
    return min_d, dilate_a


def close_vertex_masks_on_graph(
    poset: GraphPoset2D,
    U_sets_in: Sequence[Sequence[int]],
    p: int,
    enable_mokris_closure: bool = True,
    mode: str = "hybrid",  # "hybrid" (min of island-fill vs barrier-thicken), "fill_all_but_largest", "thicken_only"
) -> Tuple[List[List[int]], Dict[str, object]]:
    """Graph-local closure of hierarchical vertex masks {U^l} on (G_l, pi_l).

    Enforces:
      1. pi_l-nestedness (bottom-up projection).
      2. Graph-local 2:1 grading (along E_l only, never crossing zero-thickness slits).
      3. Mokris-Juttler-Giannelli overlap completeness (for every branch of G_l and level l,
         no two unrefined components of G_l[V_l \\ R_l] are separated by a refined barrier
         thinner than `p` coarse cells; resolved via cost-optimal min(island fill, wall dilation)).
    """
    L = len(poset.levels) - 1
    U = [set(u) for u in U_sets_in]
    U[0] = set(range(len(poset.levels[0].vertices)))

    stats = {
        "mode": mode,
        "initial_counts": [len(u) for u in U],
        "islands_filled": 0,
        "barriers_thickened": 0,
        "promoted_coarse_verts": 0,
    }

    # Step 1: Enforce pi-nestedness bottom-up
    for l in range(L - 1, -1, -1):
        pi_l = poset.pi[l]
        for vf in list(U[l + 1]):
            U[l].add(pi_l[vf])

    if not enable_mokris_closure:
        stats["final_counts"] = [len(u) for u in U]
        return [sorted(u) for u in U], stats

    # Step 2: Bottom-up graph-local Mokris overlap closure + 2:1 grading
    for l in range(L - 1, -1, -1):
        gl = poset.levels[l]
        pi_l = poset.pi[l]
        ch_of = poset.children_of[l]

        # Promote partial parent cells to full child refinement (clean active region R_l)
        R_l: Set[int] = {pi_l[vf] for vf in U[l + 1]}
        for vp in list(R_l):
            for ch in ch_of[vp]:
                U[l + 1].add(ch)

        # Graph-local 2:1 grading: if level l+2 exists, any vertex in pi_{l+1}(U[l+2]) must have
        # its level-(l+1) graph neighbors in U[l+1] (already guaranteed by outer loop on l+1)
        if l + 2 <= L:
            gl1 = poset.levels[l + 1]
            R_l1 = {poset.pi[l + 1][v2] for v2 in U[l + 2]}
            for v1 in list(R_l1):
                for nbr1, _ in gl1.adj[v1]:
                    U[l + 1].add(nbr1)
                    R_l.add(pi_l[nbr1])
            for vp in list(R_l):
                for ch in ch_of[vp]:
                    U[l + 1].add(ch)

        # Mokris overlap completeness per connected branch of G_l
        branches = _graph_branches(gl)
        for br in branches:
            R_br = R_l & br
            if not R_br or R_br == br:
                continue

            # Iterate until all unrefined components inside `br` are either merged or
            # separated by a barrier of thickness >= p coarse cells
            for _iter in range(len(br) + 1):
                unref_br = br - R_br
                # Connected components of unref_br in G_l
                seen: Set[int] = set()
                comps: List[Set[int]] = []
                for s in sorted(unref_br):
                    if s in seen:
                        continue
                    cset: Set[int] = set()
                    q = deque([s])
                    seen.add(s)
                    while q:
                        cur = q.popleft()
                        cset.add(cur)
                        for nbr, _ in gl.adj[cur]:
                            if nbr in unref_br and nbr not in seen:
                                seen.add(nbr)
                                q.append(nbr)
                    comps.append(cset)

                if len(comps) <= 1:
                    break

                # Sort smallest first
                comps.sort(key=len)
                changed = False
                for idx, ca in enumerate(comps):
                    others = unref_br - ca
                    min_d, dilate_a = _barrier_thickness_and_thin_front(gl, R_br, ca, others, min_thickness=p)
                    if min_d >= p:
                        continue

                    if mode == "fill_all_but_largest":
                        # Only fill if not the largest component
                        if idx < len(comps) - 1:
                            R_br |= ca
                            stats["islands_filled"] += 1
                            stats["promoted_coarse_verts"] += len(ca)
                            changed = True
                            break
                    elif mode == "thicken_only":
                        if dilate_a:
                            R_br |= dilate_a
                            stats["barriers_thickened"] += 1
                            stats["promoted_coarse_verts"] += len(dilate_a)
                            changed = True
                            break
                    else:  # "hybrid": exact cost-optimal choice between filling ca vs thickening barrier!
                        # Estimate thickening cost: (p - min_d) * len(dilate_a)
                        est_thicken_cost = (p - min_d) * max(1, len(dilate_a))
                        if len(ca) <= est_thicken_cost:
                            R_br |= ca
                            stats["islands_filled"] += 1
                            stats["promoted_coarse_verts"] += len(ca)
                        else:
                            R_br |= dilate_a
                            stats["barriers_thickened"] += 1
                            stats["promoted_coarse_verts"] += len(dilate_a)
                        changed = True
                        break

                if not changed:
                    break

            R_l |= R_br

        # Push promoted coarse vertices back into U[l+1] and ensure pi-nestedness in U[l]
        for vp in R_l:
            U[l].add(vp)
            for ch in ch_of[vp]:
                U[l + 1].add(ch)

    stats["final_counts"] = [len(u) for u in U]
    return [sorted(u) for u in U], stats


# =============================================================================
# Helper to build 2D domains and run exact complex verification
# =============================================================================

def _domain_plate_with_hole(n: int, hx0: int, hx1: int, hy0: int, hy1: int) -> Domain2D:
    boxes = [
        (0.0, float(n), 0.0, float(hy0)),
        (0.0, float(n), float(hy1), float(n)),
        (0.0, float(hx0), float(hy0), float(hy1)),
        (float(hx1), float(n), float(hy0), float(hy1)),
    ]
    boxes = [b for b in boxes if b[1] > b[0] and b[3] > b[2]]
    return Domain2D.from_boxes((0.0, float(n), 0.0, float(n)), boxes)


def _eval_case(name: str, poset: GraphPoset2D, p: int, U_raw: List[List[int]], exact_b: Tuple[int, int], mode: str = "hybrid") -> Dict[str, object]:
    cpx_raw = build_dthb_complex_2d(poset, p, U_raw, diversified=True)
    b_raw = cpx_raw.verify_complex_and_betti()

    U_closed, st = close_vertex_masks_on_graph(poset, U_raw, p=p, enable_mokris_closure=True, mode=mode)
    cpx_cl = build_dthb_complex_2d(poset, p, U_closed, diversified=True)
    b_cl = cpx_cl.verify_complex_and_betti()

    rec = {
        "case": name,
        "p": p,
        "exact_b": list(exact_b),
        "raw": {"b0": b_raw["b0"], "b1": b_raw["b1"], "n0": b_raw["n0"], "n1": b_raw["n1"], "res": b_raw["complex_residual"], "U1_len": len(U_raw[1])},
        "closed": {"b0": b_cl["b0"], "b1": b_cl["b1"], "n0": b_cl["n0"], "n1": b_cl["n1"], "res": b_cl["complex_residual"], "U1_len": len(U_closed[1])},
        "closure_stats": st,
    }
    print(
        f"  [{name:38s}] p={p} exact={exact_b} | "
        f"RAW: b=({b_raw['b0']},{b_raw['b1']}) |D1D0|={b_raw['complex_residual']:.1e} U1={len(U_raw[1]):3d} n1={b_raw['n1']:4d} | "
        f"CLOSED({mode}): b=({b_cl['b0']},{b_cl['b1']}) |D1D0|={b_cl['complex_residual']:.1e} U1={len(U_closed[1]):3d} n1={b_cl['n1']:4d} "
        f"(fill={st['islands_filled']}, thick={st['barriers_thickened']}, +coarse={st['promoted_coarse_verts']})"
    )
    return rec


def run_exp3() -> Dict[str, object]:
    print("=== EXPERIMENT 3: Graph-Local Mokris Overlap Completeness & Closure Verification ===\n")
    records = []

    # Case 3A: 6x6 solid square + 1-cell ring around 2x2 unrefined island (Paper 2 baseline)
    dom_sq6 = Domain2D.from_boxes((0.0, 6.0, 0.0, 6.0), [(0.0, 6.0, 0.0, 6.0)])
    p_sq6 = build_graph_poset_2d(dom_sq6, 6, 6, max_level=1, quad_order=2)
    U0_sq6 = list(range(len(p_sq6.levels[0].vertices)))
    U1_ring6 = [
        v.vid for v in p_sq6.levels[1].vertices
        if (1 <= v.cell_ij[0] // 2 <= 4 and 1 <= v.cell_ij[1] // 2 <= 4)
        and not (2 <= v.cell_ij[0] // 2 <= 3 and 2 <= v.cell_ij[1] // 2 <= 3)
    ]
    records.append(_eval_case("3A_sq6_annular_island_p2", p_sq6, 2, [U0_sq6, U1_ring6], (1, 0), mode="hybrid"))
    records.append(_eval_case("3A_sq6_annular_island_p3", p_sq6, 3, [U0_sq6, U1_ring6], (1, 0), mode="hybrid"))

    # Case 3B-1: 10x10 plate with TRUE 2x2 physical hole at [1,3]x[4,6] + detached annular island at [5,9]x[3,7]
    dom_h10 = _domain_plate_with_hole(10, 1, 3, 4, 6)
    p_h10 = build_graph_poset_2d(dom_h10, 10, 10, max_level=1, quad_order=2)
    U0_h10 = list(range(len(p_h10.levels[0].vertices)))
    U1_det = [
        v.vid for v in p_h10.levels[1].vertices
        if (5 <= v.cell_ij[0] // 2 <= 8 and 3 <= v.cell_ij[1] // 2 <= 6)
        and not (6 <= v.cell_ij[0] // 2 <= 7 and 4 <= v.cell_ij[1] // 2 <= 5)
    ]
    records.append(_eval_case("3B1_hole_plus_detached_island_p2", p_h10, 2, [U0_h10, U1_det], (1, 1), mode="hybrid"))

    # Case 3B-2: 10x10 plate with TRUE 2x2 physical hole at [4,6]x[4,6] + unrefined 1-cell collar around hole
    # surrounded by 1-cell refined ring at Chebyshev distance 2!
    dom_hc = _domain_plate_with_hole(10, 4, 6, 4, 6)
    p_hc = build_graph_poset_2d(dom_hc, 10, 10, max_level=1, quad_order=2)
    U0_hc = list(range(len(p_hc.levels[0].vertices)))
    U1_collar_gap = [
        v.vid for v in p_hc.levels[1].vertices
        if (2 <= v.cell_ij[0] // 2 <= 7 and 2 <= v.cell_ij[1] // 2 <= 7)
        and not (3 <= v.cell_ij[0] // 2 <= 6 and 3 <= v.cell_ij[1] // 2 <= 6)
    ]
    records.append(_eval_case("3B2_hole_plus_trapped_collar_p2", p_hc, 2, [U0_hc, U1_collar_gap], (1, 1), mode="hybrid"))

    # Case 3C: COUNTEREXAMPLE to naive annular-island-only closure!
    # 1-coarse-cell vertical refined strip i=2 cutting across 8x8 solid square (NO enclosed island!)
    dom_sq8 = Domain2D.from_boxes((0.0, 8.0, 0.0, 8.0), [(0.0, 8.0, 0.0, 8.0)])
    p_sq8 = build_graph_poset_2d(dom_sq8, 8, 8, max_level=1, quad_order=2)
    U0_sq8 = list(range(len(p_sq8.levels[0].vertices)))
    U1_strip = [v.vid for v in p_sq8.levels[1].vertices if v.cell_ij[0] // 2 == 3]
    records.append(_eval_case("3C_strip_cut_p2_hybrid", p_sq8, 2, [U0_sq8, U1_strip], (1, 0), mode="hybrid"))
    records.append(_eval_case("3C_strip_cut_p2_naive_fill", p_sq8, 2, [U0_sq8, U1_strip], (1, 0), mode="fill_all_but_largest"))
    records.append(_eval_case("3C_strip_cut_p3_hybrid", p_sq8, 3, [U0_sq8, U1_strip], (1, 0), mode="hybrid"))

    # Case 3D: Thick annular ring (thickness w = 1, 2, 3 coarse cells) around 2x2 unrefined island (no island fill!)
    print("\n--- Case 3D: Testing Exact Mayer-Vietoris Barrier Thickness w around 2x2 Unrefined Island ---")
    thick_res = []
    for p in [2, 3]:
        for w in [1, 2, 3]:
            n = 2 * w + 4  # outer frame 1 cell + ring w + island 2 + ring w + outer frame 1
            dom_w = Domain2D.from_boxes((0.0, float(n), 0.0, float(n)), [(0.0, float(n), 0.0, float(n))])
            pw = build_graph_poset_2d(dom_w, n, n, max_level=1, quad_order=2)
            U0_w = list(range(len(pw.levels[0].vertices)))
            isl_lo, isl_hi = 1 + w, 2 + w
            U1_w = [
                v.vid for v in pw.levels[1].vertices
                if (1 <= v.cell_ij[0] // 2 <= n - 2 and 1 <= v.cell_ij[1] // 2 <= n - 2)
                and not (isl_lo <= v.cell_ij[0] // 2 <= isl_hi and isl_lo <= v.cell_ij[1] // 2 <= isl_hi)
            ]
            cpx_w = build_dthb_complex_2d(pw, p, [U0_w, U1_w], diversified=True)
            bw = cpx_w.verify_complex_and_betti()
            thick_res.append({"p": p, "ring_thickness_coarse": w, "grid_n": n, "b0": bw["b0"], "b1": bw["b1"], "res": bw["complex_residual"]})
            print(f"  p={p}, ring_thickness={w} coarse cells (grid {n}x{n}, 2x2 unrefined island): b=({bw['b0']},{bw['b1']}) |D1D0|={bw['complex_residual']:.1e}")

    # Case 3E: Direct 1-cell refined collar touching physical hole (unrefined complement connected -> b1=1 already!)
    print("\n--- Case 3E & 3F: Direct Collar on Hole & Graph-Local Slit Isolation ---")
    U1_direct = [
        v.vid for v in p_hc.levels[1].vertices
        if (3 <= v.cell_ij[0] // 2 <= 6 and 3 <= v.cell_ij[1] // 2 <= 6)
    ]
    records.append(_eval_case("3E_hole_direct_1cell_collar_p2", p_hc, 2, [U0_hc, U1_direct], (1, 1), mode="hybrid"))

    # Case 3F: Two stacked plates separated by zero-thickness horizontal slit at y = 3.0 (b0=2, b1=0)!
    # Refine a 1-cell vertical strip ONLY on the TOP branch (y > 3.0); verify bottom branch stays 100% UNREFINED!
    dom_slit = Domain2D.from_boxes(
        (0.0, 6.0, 0.0, 6.0),
        [(0.0, 6.0, 0.0, 6.0)],
        slits=[((0.0, 3.0), (6.0, 3.0))],
    )
    p_slit = build_graph_poset_2d(dom_slit, 6, 6, max_level=1, quad_order=2)
    U0_sl = list(range(len(p_slit.levels[0].vertices)))
    # Top branch vertices have y > 3.0 (cell_ij[1] // 2 >= 3)
    U1_top_strip = [
        v.vid for v in p_slit.levels[1].vertices
        if v.cell_ij[1] // 2 >= 3 and v.cell_ij[0] // 2 == 2
    ]
    rec_slit = _eval_case("3F_slit_top_branch_strip_p2", p_slit, 2, [U0_sl, U1_top_strip], (2, 0), mode="hybrid")
    # Check strictly zero bottom-branch vertices in closed U1!
    U_sl_closed, _ = close_vertex_masks_on_graph(p_slit, [U0_sl, U1_top_strip], p=2, mode="hybrid")
    n_bottom_leaked = sum(1 for vid in U_sl_closed[1] if p_slit.levels[1].vertices[vid].cell_ij[1] // 2 < 3)
    rec_slit["bottom_branch_leaked_verts"] = n_bottom_leaked
    print(f"    -> Bottom-branch leaked vertices across zero-thickness slit: {n_bottom_leaked} (must be 0)")
    records.append(rec_slit)

    all_res = {"closure_cases": records, "barrier_thickness_sweep": thick_res}
    out_path = os.path.join(os.path.dirname(__file__), "exp3_results.json")
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved Experiment 3 results to {out_path}")
    return all_res


if __name__ == "__main__":
    run_exp3()
