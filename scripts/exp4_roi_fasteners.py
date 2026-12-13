#!/usr/bin/env python3
"""Experiment 4 (Probe B, Route B): Stress-Test of Theorem 4 (Selective ROI Enforcement,
Minimum Refined Collar Width, Inert-Hole Proximity / Buffer-Zone Coupling, and
Fastener-Hole Array Complexity Scaling).

Tests:
  4A. Minimum refined collar width around an under-resolved coarse hole H_ROI (w_collar = 1, 2, 3)
      at p = 2 and p = 3: verifies whether a 1-coarse-cell collar suffices or if coarse wrap-around persists!
  4B. Inert small fastener hole H_inert approaching Omega_ROI:
      - Exact global Betti number b1_disc(Omega) vs restricted ROI complex b1_disc(V|_{Omega_ROI}).
      - Tests sub-cell inert hole, accidentally-resolved inert hole inside grading halo, and
        exact algebraic decoupling distance (buffer-zone condition).
  4C. Fastener-hole array DOF scaling (N_inert in {4, 16, 64, 256}, L_ROI=0.25, L_inert=0.02):
      - Uniform global vs Adaptive global (2:1 graded) vs Selective ROI (Theorem 4).
      - Exposes the dimensional bug in Theorem 4's O(N_inert * (p/L_inert)^d) claim and
        verifies the exact dimensionless complexity laws!
"""

from __future__ import annotations

import json
import math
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

from sim.exact_graph import (
    CellVertex2D,
    Domain2D,
    FaceEdge2D,
    GraphPoset2D,
    LevelGraph2D,
    build_graph_poset_2d,
)
from sim.p2_complex import build_dthb_complex_2d

sys.path.insert(0, os.path.dirname(__file__))
from exp3_mokris_closure import close_vertex_masks_on_graph


# =============================================================================
# Multi-Circle Exact Analytical Poset Builder (2D, arbitrary L >= 0)
# =============================================================================

def _intervals_outside_circles_1d(
    a: float, b: float, fixed_val: float, axis: int, circles: Sequence[Tuple[float, float, float]]
) -> List[Tuple[float, float]]:
    """Return exact open intervals inside (a, b) outside ALL circles (cx, cy, R)."""
    ivs = [(a, b)]
    for cx, cy, R in circles:
        c_along, c_fixed = (cx, cy) if axis == 0 else (cy, cx)
        dy2 = (fixed_val - c_fixed) ** 2
        rem = R * R - dy2
        if rem <= 0.0:
            continue
        half = math.sqrt(rem)
        cut_lo, cut_hi = c_along - half, c_along + half
        nxt = []
        for lo, hi in ivs:
            if cut_hi <= lo + 1e-14 or cut_lo >= hi - 1e-14:
                nxt.append((lo, hi))
            else:
                if cut_lo > lo + 1e-14:
                    nxt.append((lo, cut_lo))
                if cut_hi < hi - 1e-14:
                    nxt.append((cut_hi, hi))
        ivs = nxt
        if not ivs:
            break
    return [(u, v) for u, v in ivs if v - u > 1e-14]


def build_exact_multicircle_level_2d(
    nx: int,
    ny: int,
    bbox: Tuple[float, float, float, float],
    circles: Sequence[Tuple[float, float, float]],
    level: int = 0,
) -> LevelGraph2D:
    """Exact LevelGraph2D for bbox \\ union(closed_disks) assuming circles are pairwise disjoint."""
    x0, x1, y0, y1 = bbox
    hx, hy = (x1 - x0) / nx, (y1 - y0) / ny

    def outside_all(px: float, py: float) -> bool:
        return all((px - cx) ** 2 + (py - cy) ** 2 > R * R + 1e-15 for cx, cy, R in circles)

    def cell_inside_some_circle(corners: List[Tuple[float, float]]) -> bool:
        for cx, cy, R in circles:
            if all((px - cx) ** 2 + (py - cy) ** 2 <= R * R + 1e-14 for px, py in corners):
                return True
        return False

    verts: List[CellVertex2D] = []
    c2v: Dict[Tuple[int, int], List[int]] = {}
    side_ivs: Dict[Tuple[int, int, str], List[Tuple[float, float, int]]] = {}

    for j in range(ny):
        cy0, cy1 = y0 + j * hy, y0 + (j + 1) * hy
        for i in range(nx):
            cx0, cx1 = x0 + i * hx, x0 + (i + 1) * hx
            corners = [(cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1)]
            if cell_inside_some_circle(corners):
                continue

            ivs_B = _intervals_outside_circles_1d(cx0, cx1, cy0, 0, circles)
            ivs_R = _intervals_outside_circles_1d(cy0, cy1, cx1, 1, circles)
            ivs_T = _intervals_outside_circles_1d(cx0, cx1, cy1, 0, circles)
            ivs_L = _intervals_outside_circles_1d(cy0, cy1, cx0, 1, circles)

            nodes: List[Tuple[str, float, float]] = []
            for lo, hi in ivs_B:
                nodes.append(("B", lo, hi))
            for lo, hi in ivs_R:
                nodes.append(("R", lo, hi))
            for lo, hi in ivs_T:
                nodes.append(("T", lo, hi))
            for lo, hi in ivs_L:
                nodes.append(("L", lo, hi))
            if not nodes:
                continue

            m = len(nodes)
            parent = list(range(m))

            def find(a: int) -> int:
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            def union(a: int, b: int) -> None:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)

            def touches_corner(node: Tuple[str, float, float], cidx: int) -> bool:
                side, lo, hi = node
                if cidx == 0:
                    return (side == "B" and abs(lo - cx0) < 1e-12) or (side == "L" and abs(lo - cy0) < 1e-12)
                if cidx == 1:
                    return (side == "B" and abs(hi - cx1) < 1e-12) or (side == "R" and abs(lo - cy0) < 1e-12)
                if cidx == 2:
                    return (side == "T" and abs(hi - cx1) < 1e-12) or (side == "R" and abs(hi - cy1) < 1e-12)
                if cidx == 3:
                    return (side == "T" and abs(lo - cx0) < 1e-12) or (side == "L" and abs(hi - cy1) < 1e-12)
                return False

            for cidx, (px, py) in enumerate(corners):
                if outside_all(px, py):
                    inc = [k for k in range(m) if touches_corner(nodes[k], cidx)]
                    for k in inc[1:]:
                        union(inc[0], k)

            groups: Dict[int, List[int]] = {}
            for k in range(m):
                groups.setdefault(find(k), []).append(k)

            vids = []
            for grp in groups.values():
                vid = len(verts)
                vids.append(vid)
                # Pick a representative point on one of the intervals slightly nudged inward
                s0, lo0, hi0 = nodes[grp[0]]
                mid0 = 0.5 * (lo0 + hi0)
                eps = 1e-4 * min(hx, hy)
                if s0 == "B":
                    rx, ry = mid0, cy0 + eps
                elif s0 == "T":
                    rx, ry = mid0, cy1 - eps
                elif s0 == "L":
                    rx, ry = cx0 + eps, mid0
                else:
                    rx, ry = cx1 - eps, mid0
                verts.append(
                    CellVertex2D(
                        vid=vid, level=level, cell_ij=(i, j), box=(cx0, cx1, cy0, cy1),
                        polys=[], area=hx * hy / len(groups),
                        quad_pts=np.array([[rx, ry]]), quad_wts=np.array([hx * hy / len(groups)]),
                        is_uncut=False,
                    )
                )
                for k in grp:
                    s, lo, hi = nodes[k]
                    side_ivs.setdefault((i, j, s), []).append((lo, hi, vid))
            c2v[(i, j)] = vids

    edges: List[FaceEdge2D] = []
    adj: Dict[int, List[Tuple[int, FaceEdge2D]]] = {v.vid: [] for v in verts}

    def connect(l1, l2, axis, coord):
        pairs: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        for a0, a1, v1 in l1:
            for b0, b1, v2 in l2:
                lo, hi = max(a0, b0), min(a1, b1)
                if hi - lo > 1e-13:
                    pairs.setdefault((v1, v2), []).append((lo, hi))
        for (v1, v2), ivs in pairs.items():
            length = sum(hi - lo for lo, hi in ivs)
            if length > 1e-13:
                e = FaceEdge2D(u=v1, v=v2, axis=axis, coord=coord, intervals=ivs, length=length)
                edges.append(e)
                adj[v1].append((v2, e))
                adj[v2].append((v1, e))

    for j in range(ny):
        for i in range(nx):
            if i + 1 < nx and (i, j) in c2v and (i + 1, j) in c2v:
                connect(side_ivs.get((i, j, "R"), []), side_ivs.get((i + 1, j, "L"), []), 0, x0 + (i + 1) * hx)
            if j + 1 < ny and (i, j) in c2v and (i, j + 1) in c2v:
                connect(side_ivs.get((i, j, "T"), []), side_ivs.get((i, j + 1, "B"), []), 1, y0 + (j + 1) * hy)

    return LevelGraph2D(level, nx, ny, hx, hy, bbox, verts, c2v, edges, adj)


def build_exact_multicircle_poset_2d(
    nx0: int, ny0: int, bbox: Tuple[float, float, float, float],
    circles: Sequence[Tuple[float, float, float]], max_level: int,
    sub_finest: int = 16,
) -> GraphPoset2D:
    """Nested-subpixel multi-circle GraphPoset2D guaranteeing exact weak graph homomorphism pi_l
    even when multiple circles cut the same cell and form thin inter-hole ligaments!
    """
    x0, x1, y0, y1 = bbox
    scale_L = 1 << max_level
    nx_pix = nx0 * scale_L * sub_finest
    ny_pix = ny0 * scale_L * sub_finest
    dx_p = (x1 - x0) / nx_pix
    dy_p = (y1 - y0) / ny_pix
    xs = x0 + (np.arange(nx_pix) + 0.5) * dx_p
    ys = y0 + (np.arange(ny_pix) + 0.5) * dy_p
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    X.setflags(write=False)
    Y.setflags(write=False)
    pix_mask = np.ones((nx_pix, ny_pix), dtype=bool)
    for cx, cy, R in circles:
        dx_c = np.subtract(X, cx)
        dy_c = np.subtract(Y, cy)
        pix_mask &= (dx_c * dx_c + dy_c * dy_c) > (R * R)

    levels: List[LevelGraph2D] = []
    level_pix_vids: List[np.ndarray] = []

    for l in range(max_level + 1):
        sc = 1 << l
        nx, ny = nx0 * sc, ny0 * sc
        hx, hy = (x1 - x0) / nx, (y1 - y0) / ny
        sp = sub_finest * (1 << (max_level - l))  # pixels per level-l cell
        verts: List[CellVertex2D] = []
        c2v: Dict[Tuple[int, int], List[int]] = {}
        vid_img = np.full((nx_pix, ny_pix), -1, dtype=np.int32)

        for j in range(ny):
            py0, py1 = j * sp, (j + 1) * sp
            for i in range(nx):
                px0, px1 = i * sp, (i + 1) * sp
                subm = pix_mask[px0:px1, py0:py1]
                if not np.any(subm):
                    continue
                if np.all(subm):
                    vid = len(verts)
                    vid_img[px0:px1, py0:py1] = vid
                    verts.append(
                        CellVertex2D(
                            vid=vid, level=l, cell_ij=(i, j),
                            box=(x0 + i * hx, x0 + (i + 1) * hx, y0 + j * hy, y0 + (j + 1) * hy),
                            polys=[], area=hx * hy,
                            quad_pts=np.array([[x0 + (i + 0.5) * hx, y0 + (j + 0.5) * hy]]),
                            quad_wts=np.array([hx * hy]), is_uncut=True,
                        )
                    )
                    c2v[(i, j)] = [vid]
                    continue

                lab = np.full((sp, sp), -1, dtype=np.int32)
                vids = []
                for a in range(sp):
                    for b in range(sp):
                        if not subm[a, b] or lab[a, b] >= 0:
                            continue
                        vid = len(verts)
                        q = deque([(a, b)])
                        lab[a, b] = vid
                        cnt = 0
                        sx_sum = sy_sum = 0.0
                        while q:
                            ca, cb = q.popleft()
                            cnt += 1
                            sx_sum += xs[px0 + ca]
                            sy_sum += ys[py0 + cb]
                            for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                                na, nb = ca + da, cb + db
                                if 0 <= na < sp and 0 <= nb < sp and subm[na, nb] and lab[na, nb] < 0:
                                    lab[na, nb] = vid
                                    q.append((na, nb))
                        verts.append(
                            CellVertex2D(
                                vid=vid, level=l, cell_ij=(i, j),
                                box=(x0 + i * hx, x0 + (i + 1) * hx, y0 + j * hy, y0 + (j + 1) * hy),
                                polys=[], area=cnt * dx_p * dy_p,
                                quad_pts=np.array([[sx_sum / cnt, sy_sum / cnt]]),
                                quad_wts=np.array([cnt * dx_p * dy_p]), is_uncut=False,
                            )
                        )
                        vids.append(vid)
                vid_img[px0:px1, py0:py1] = lab
                c2v[(i, j)] = vids

        edges: List[FaceEdge2D] = []
        adj: Dict[int, List[Tuple[int, FaceEdge2D]]] = {v.vid: [] for v in verts}
        for j in range(ny):
            py0, py1 = j * sp, (j + 1) * sp
            for i in range(nx):
                px0, px1 = i * sp, (i + 1) * sp
                if i + 1 < nx and (i, j) in c2v and (i + 1, j) in c2v:
                    f1 = vid_img[px1 - 1, py0:py1]
                    f2 = vid_img[px1, py0:py1]
                    valid = (f1 >= 0) & (f2 >= 0)
                    if np.any(valid):
                        pairs: Dict[Tuple[int, int], int] = {}
                        for u, v in zip(f1[valid].tolist(), f2[valid].tolist()):
                            pairs[(u, v)] = pairs.get((u, v), 0) + 1
                        for (u, v), cnt in pairs.items():
                            e = FaceEdge2D(u=u, v=v, axis=0, coord=x0 + (i + 1) * hx, intervals=[], length=cnt * dy_p)
                            edges.append(e)
                            adj[u].append((v, e))
                            adj[v].append((u, e))
                if j + 1 < ny and (i, j) in c2v and (i, j + 1) in c2v:
                    f1 = vid_img[px0:px1, py1 - 1]
                    f2 = vid_img[px0:px1, py1]
                    valid = (f1 >= 0) & (f2 >= 0)
                    if np.any(valid):
                        pairs = {}
                        for u, v in zip(f1[valid].tolist(), f2[valid].tolist()):
                            pairs[(u, v)] = pairs.get((u, v), 0) + 1
                        for (u, v), cnt in pairs.items():
                            e = FaceEdge2D(u=u, v=v, axis=1, coord=y0 + (j + 1) * hy, intervals=[], length=cnt * dx_p)
                            edges.append(e)
                            adj[u].append((v, e))
                            adj[v].append((u, e))

        levels.append(LevelGraph2D(l, nx, ny, hx, hy, bbox, verts, c2v, edges, adj))
        level_pix_vids.append(vid_img)

    # Exact pixel-subset parent projection pi_l
    pi: List[List[int]] = []
    children_of: List[List[List[int]]] = []
    for l in range(max_level):
        gl, gl1 = levels[l], levels[l + 1]
        img_c, img_f = level_pix_vids[l], level_pix_vids[l + 1]
        p_map = [-1] * len(gl1.vertices)
        c_map: List[List[int]] = [[] for _ in gl.vertices]
        sp_f = sub_finest * (1 << (max_level - (l + 1)))
        for cv in gl1.vertices:
            ci, cj = cv.cell_ij
            px0, px1 = ci * sp_f, (ci + 1) * sp_f
            py0, py1 = cj * sp_f, (cj + 1) * sp_f
            loc_f = img_f[px0:px1, py0:py1]
            loc_c = img_c[px0:px1, py0:py1]
            pvs = set(loc_c[loc_f == cv.vid].tolist())
            assert len(pvs) == 1, f"Child {cv.vid} maps to multiple parents {pvs}"
            pv = next(iter(pvs))
            p_map[cv.vid] = pv
            c_map[pv].append(cv.vid)

        coarse_edge_set = {(e.u, e.v) for e in gl.edges} | {(e.v, e.u) for e in gl.edges}
        for e in gl1.edges:
            pu, pv = p_map[e.u], p_map[e.v]
            assert pu == pv or (pu, pv) in coarse_edge_set
        pi.append(p_map)
        children_of.append(c_map)

    return GraphPoset2D(levels=levels, pi=pi, children_of=children_of)


# =============================================================================
# TEST 4A: Minimum Refined Collar Width Around Under-Resolved Coarse Hole
# =============================================================================

def run_test_4a() -> Dict[str, object]:
    print("=== TEST 4A: Minimum Refined Collar Width Around Under-Resolved Coarse Hole ===")
    out = {}
    # 10x10 plate [0,10]^2, 1x1 central hole [4,5]^2 (h0=1.0 -> at p=2 and p=3, L=0 collapses b1=0!)
    # Refine Chebyshev collar of width w_collar coarse cells around [4,5]^2 to L=1 (h1=0.5, hole=2x2 fine cells -> p*h1=1 for p=2)
    # and to L=2 (h2=0.25, hole=4x4 fine cells -> p*h2<=1 for p=2,3)
    boxes = [(0.0, 10.0, 0.0, 4.0), (0.0, 10.0, 5.0, 10.0), (0.0, 4.0, 4.0, 5.0), (5.0, 10.0, 4.0, 5.0)]
    dom = Domain2D.from_boxes((0.0, 10.0, 0.0, 10.0), boxes)
    poset1 = build_graph_poset_2d(dom, 10, 10, max_level=1, quad_order=2)
    U0 = list(range(len(poset1.levels[0].vertices)))

    rec_p2 = []
    # L=0 uniform baseline
    cpx0 = build_dthb_complex_2d(poset1, 2, [U0, []], diversified=True)
    b0 = cpx0.verify_complex_and_betti()
    print(f"  p=2, L=0 uniform (no refinement): b=({b0['b0']},{b0['b1']}) [wrap-around collapse]")
    rec_p2.append({"w_collar_coarse": 0, "b0": b0["b0"], "b1": b0["b1"], "n1": b0["n1"]})

    for w in [1, 2, 3]:
        U1 = [
            v.vid for v in poset1.levels[1].vertices
            if max(abs(v.cell_ij[0] // 2 - 4), abs(v.cell_ij[1] // 2 - 4)) <= w
        ]
        cpx = build_dthb_complex_2d(poset1, 2, [U0, U1], diversified=True)
        b = cpx.verify_complex_and_betti()
        print(f"  p=2, L=1 collar w={w} coarse cell(s) around [4,5]^2 (U1={len(U1):3d}): b=({b['b0']},{b['b1']}) |D1D0|={b['complex_residual']:.1e} n1={b['n1']}")
        rec_p2.append({"w_collar_coarse": w, "U1_len": len(U1), "b0": b["b0"], "b1": b["b1"], "n1": b["n1"]})
    out["p2_1x1_hole_L1"] = rec_p2

    # Also test p=3 on a 10x10 plate with a 2x2 hole [4,6]^2 (h0=1 -> 2<3 collapses at L=0; at L=1, hole=4x4 fine >= 3!)
    boxes2 = [(0.0, 10.0, 0.0, 4.0), (0.0, 10.0, 6.0, 10.0), (0.0, 4.0, 4.0, 6.0), (6.0, 10.0, 4.0, 6.0)]
    dom2 = Domain2D.from_boxes((0.0, 10.0, 0.0, 10.0), boxes2)
    poset2 = build_graph_poset_2d(dom2, 10, 10, max_level=1, quad_order=2)
    U0_2 = list(range(len(poset2.levels[0].vertices)))
    rec_p3 = []
    cpx3_0 = build_dthb_complex_2d(poset2, 3, [U0_2, []], diversified=True)
    b3_0 = cpx3_0.verify_complex_and_betti()
    print(f"  p=3, L=0 uniform on 2x2 hole: b=({b3_0['b0']},{b3_0['b1']}) [wrap-around collapse]")
    rec_p3.append({"w_collar_coarse": 0, "b0": b3_0["b0"], "b1": b3_0["b1"], "n1": b3_0["n1"]})
    for w in [1, 2, 3]:
        U1 = [
            v.vid for v in poset2.levels[1].vertices
            if (4 - w <= v.cell_ij[0] // 2 <= 5 + w and 4 - w <= v.cell_ij[1] // 2 <= 5 + w)
        ]
        cpx = build_dthb_complex_2d(poset2, 3, [U0_2, U1], diversified=True)
        b = cpx.verify_complex_and_betti()
        print(f"  p=3, L=1 collar w={w} coarse cell(s) around [4,6]^2 (U1={len(U1):3d}): b=({b['b0']},{b['b1']}) |D1D0|={b['complex_residual']:.1e} n1={b['n1']}")
        rec_p3.append({"w_collar_coarse": w, "U1_len": len(U1), "b0": b["b0"], "b1": b["b1"], "n1": b["n1"]})
    out["p3_2x2_hole_L1"] = rec_p3
    return out


# =============================================================================
# TEST 4B: Inert Hole Proximity & Exact Buffer-Zone Coupling Stress Test
# =============================================================================

def run_test_4b() -> Dict[str, object]:
    print("\n=== TEST 4B: Inert Fastener Hole Approaching Omega_ROI (Coupling & Buffer-Zone Test) ===")
    # Domain [0, 12] x [0, 8], h0 = 1.0, p = 2, max_level = 1 (h1 = 0.5).
    # Active ROI hole: circle centered at (3.5, 4.0) with R_ROI = 0.85 -> D_ROI = 1.70!
    #   At L=0 (h0=1): D_ROI = 1.70 < 3.0 h0 -> collapses to b1=0!
    #   At L=1 (h1=0.5): D_ROI = 3.40 h1 > 3.0 h1 = (p+1)h1 -> resolves to b1=1!
    # ROI refined box Omega_ROI: coarse cells covering [2, 5] x [2, 6] (x in [2,5], y in [2,6]).
    # Now place an INERT fastener hole of radius R_inert centered at (x_in, 4.0) as x_in sweeps from 4.6 to 10.5!
    # We test TWO inert hole sizes:
    #   (i) Truly tiny inert hole: D_inert = 0.40 (R_inert = 0.20 < h1 -> sub-cell even at L=1!)
    #   (ii) Intermediate inert hole: D_inert = 1.60 (R_inert = 0.80 -> sub-scale at L=0 where b1=0,
    #        BUT accidentally resolved at L=1 where D_inert = 3.2 h1 > 3 h1!)
    bbox = (0.0, 12.0, 0.0, 8.0)
    cx_roi, cy_roi, R_roi = 3.5, 4.0, 0.85
    roi_x_lo, roi_x_hi = 2, 4  # coarse cell indices i in {2, 3, 4} -> x in [2, 5]
    roi_y_lo, roi_y_hi = 2, 5  # coarse cell indices j in {2, 3, 4, 5} -> y in [2, 6]

    # Reference pure-ROI complex (ZERO inert holes) to check exact algebraic decoupling of ROI DOFs!
    poset_ref = build_exact_multicircle_poset_2d(12, 8, bbox, [(cx_roi, cy_roi, R_roi)], max_level=1)
    U0_ref = list(range(len(poset_ref.levels[0].vertices)))
    U1_ref = [
        v.vid for v in poset_ref.levels[1].vertices
        if roi_x_lo <= v.cell_ij[0] // 2 <= roi_x_hi and roi_y_lo <= v.cell_ij[1] // 2 <= roi_y_hi
    ]
    U_ref_cl, _ = close_vertex_masks_on_graph(poset_ref, [U0_ref, U1_ref], p=2)
    cpx_ref = build_dthb_complex_2d(poset_ref, 2, U_ref_cl, diversified=True)
    b_ref = cpx_ref.verify_complex_and_betti()
    print(f"  [Reference: ROI hole ONLY, D_ROI=1.70, Omega_ROI=[2,5]x[2,6]] b=({b_ref['b0']},{b_ref['b1']}) n0={b_ref['n0']} n1={b_ref['n1']}")

    # Helper: count active DOFs whose fine-level support intersects BOTH Omega_ROI and cells touching H_inert!
    def check_coupling(cpx, poset, x_in, y_in, R_in):
        gl1 = poset.levels[1]
        roi_vids_L1 = {
            v.vid for v in gl1.vertices
            if roi_x_lo <= v.cell_ij[0] // 2 <= roi_x_hi and roi_y_lo <= v.cell_ij[1] // 2 <= roi_y_hi
        }
        # Find level-1 vertices whose cell intersects circle (x_in, y_in, R_in)
        inert_vids_L1 = set()
        for v in gl1.vertices:
            bx0, bx1, by0, by1 = v.box
            nx_p = min(max(x_in, bx0), bx1)
            ny_p = min(max(y_in, by0), by1)
            if math.hypot(nx_p - x_in, ny_p - y_in) <= R_in + 1e-9:
                inert_vids_L1.add(v.vid)
        # Check every active 0-form DOF in V0: does its support touch BOTH roi_vids_L1 and inert_vids_L1?
        E0 = cpx.V0.extraction.tocsr()
        dl1 = cpx.V0.levels[1]
        shared_dofs = 0
        for a in range(cpx.V0.n_dof):
            cols = E0.indices[E0.indptr[a]:E0.indptr[a + 1]]
            supp_vids = set()
            for gf in cols:
                supp_vids.update(dl1.dof_verts[gf])
            if (supp_vids & roi_vids_L1) and (supp_vids & inert_vids_L1):
                shared_dofs += 1
        return shared_dofs, len(roi_vids_L1 & inert_vids_L1)

    results = {}
    for case_tag, R_in in [("tiny_inert_D0.40", 0.20), ("medium_inert_D1.60", 0.80)]:
        print(f"\n  -- Sweep {case_tag} (D_inert = {2*R_in:.2f}, Omega_ROI right edge at x = 5.0) --")
        recs = []
        # Sweep x_in so edge-to-edge distance from Omega_ROI (x=5.0) goes from negative (inside ROI) to +4.0 h0!
        for x_in in [4.7, 5.2, 5.6, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5]:
            if x_in - R_in <= cx_roi + R_roi + 0.05:
                continue  # skip overlapping holes
            dist_to_roi_box = (x_in - R_in) - 5.0  # signed distance from inert hole to Omega_ROI boundary x=5.0
            dist_to_roi_hole = (x_in - R_in) - (cx_roi + R_roi)
            circles = [(cx_roi, cy_roi, R_roi), (x_in, 4.0, R_in)]
            poset = build_exact_multicircle_poset_2d(12, 8, bbox, circles, max_level=1)
            U0 = list(range(len(poset.levels[0].vertices)))
            U1 = [
                v.vid for v in poset.levels[1].vertices
                if roi_x_lo <= v.cell_ij[0] // 2 <= roi_x_hi and roi_y_lo <= v.cell_ij[1] // 2 <= roi_y_hi
            ]
            U_cl, _ = close_vertex_masks_on_graph(poset, [U0, U1], p=2)
            cpx = build_dthb_complex_2d(poset, 2, U_cl, diversified=True)
            b = cpx.verify_complex_and_betti()
            shared_dofs, overlap_vids = check_coupling(cpx, poset, x_in, 4.0, R_in)
            rec = {
                "x_in": x_in,
                "dist_to_roi_box_h0": round(dist_to_roi_box, 3),
                "dist_to_roi_hole_h0": round(dist_to_roi_hole, 3),
                "b0": b["b0"], "b1": b["b1"],
                "shared_V0_dofs_ROI_inert": shared_dofs,
                "inert_vids_in_ROI": overlap_vids,
            }
            recs.append(rec)
            print(
                f"    x_in={x_in:4.1f} (d_box={dist_to_roi_box:+5.2f}h0, d_hole={dist_to_roi_hole:4.2f}h0): "
                f"b=({b['b0']},{b['b1']}) | shared_ROI_inert_DOFs={shared_dofs:2d} | inert_vids_in_ROI={overlap_vids}"
            )
        results[case_tag] = recs
    return results


# =============================================================================
# TEST 4C: Fastener-Hole Array Complexity Scaling (Exact Graded Quadtree/Octree)
# =============================================================================

def _graded_refinement_cells_2d(
    nx0: int, ny0: int,
    targets: Sequence[Tuple[float, float, float, int]],  # (cx, cy, radius_mark, target_level)
    collar_cells: int = 1,
) -> Tuple[int, List[int]]:
    """Compute exact 2:1 graded active leaf cell count on [0,1]^2 for adaptive refinement around holes."""
    max_L = max((t[3] for t in targets), default=0)
    # R[l] = set of coarse (i, j) cells at level l that are refined into level l+1
    R: List[Set[Tuple[int, int]]] = [set() for _ in range(max_L)]

    for cx, cy, r_mark, tL in targets:
        if tL <= 0:
            continue
        # Mark cells at level tL-1 whose children intersect circle(cx, cy, r_mark)
        n_l = nx0 * (1 << (tL - 1))
        h_l = 1.0 / n_l
        i0 = max(0, int(math.floor((cx - r_mark) / h_l)) - collar_cells)
        i1 = min(n_l - 1, int(math.floor((cx + r_mark) / h_l)) + collar_cells)
        j0 = max(0, int(math.floor((cy - r_mark) / h_l)) - collar_cells)
        j1 = min(n_l - 1, int(math.floor((cy + r_mark) / h_l)) + collar_cells)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                R[tL - 1].add((i, j))

    # Bottom-up 2:1 grading & nesting: for l = max_L-1 down to 1, parents of 1-ring of R[l] must be in R[l-1]
    for l in range(max_L - 1, 0, -1):
        n_l = nx0 * (1 << l)
        n_p = nx0 * (1 << (l - 1))
        for i, j in R[l]:
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < n_l and 0 <= nj < n_l:
                        R[l - 1].add((ni // 2, nj // 2))

    # Count active leaf cells across all levels
    # At level 0: nx0*ny0 - len(R[0]); at level l: 4*len(R[l-1]) - len(R[l]); at level max_L: 4*len(R[max_L-1])
    leaves_per_level = []
    if max_L == 0:
        leaves_per_level.append(nx0 * ny0)
    else:
        leaves_per_level.append(nx0 * ny0 - len(R[0]))
        for l in range(1, max_L):
            leaves_per_level.append(4 * len(R[l - 1]) - len(R[l]))
        leaves_per_level.append(4 * len(R[max_L - 1]))
    return sum(leaves_per_level), leaves_per_level


def run_test_4c() -> Dict[str, object]:
    print("\n=== TEST 4C: Fastener-Hole Array Complexity Scaling (Uniform vs Adaptive Global vs Selective ROI) ===")
    # 2D plate [0, 1]^2, base grid 4x4 (h0 = 0.25), p = 2 (require h < L_hole / (p+1) = L_hole / 3)
    # 1 active ROI hole: L_ROI = 0.25 (r = 0.125) -> needs h < 0.25/3 = 0.0833 -> L_ROI^* = 2 (h2 = 0.0625, 4*h2 = 0.25 > 3*h2!)
    # N_inert in {4, 16, 64, 256} fastener holes: L_inert = 0.02 (r = 0.01) -> needs h < 0.02/3 = 0.00667 -> L_inert^* = 6 (h6 = 0.00390625!)
    nx0, ny0 = 4, 4
    p = 2
    L_roi = 0.25
    L_inert = 0.02
    h0 = 1.0 / nx0
    lvl_roi = int(math.ceil(math.log2((p + 1.0001) * h0 / L_roi)))
    lvl_inert = int(math.ceil(math.log2((p + 1.0001) * h0 / L_inert)))
    print(f"  Setup: [0,1]^2, h0={h0}, p={p}, L_ROI={L_roi} -> lvl_ROI={lvl_roi} (h={h0/2**lvl_roi:.5f}), L_inert={L_inert} -> lvl_inert={lvl_inert} (h={h0/2**lvl_inert:.6f})")

    rows = []
    roi_target = [(0.25, 0.50, 0.5 * L_roi, lvl_roi)]
    n_roi_leaves, lvls_roi = _graded_refinement_cells_2d(nx0, ny0, roi_target, collar_cells=1)
    n_unif_global = (nx0 * (1 << lvl_inert)) ** 2

    for N_in in [4, 16, 64, 256]:
        # Place N_in fasteners on a regular grid inside [0.55, 0.95] x [0.05, 0.95] (strictly outside ROI!)
        side = int(round(math.sqrt(N_in)))
        xs = np.linspace(0.58, 0.96, side)
        ys = np.linspace(0.06, 0.94, side)
        inert_targets = [(float(x), float(y), 0.5 * L_inert, lvl_inert) for x in xs for y in ys]
        n_adapt_glob, lvls_ag = _graded_refinement_cells_2d(nx0, ny0, roi_target + inert_targets, collar_cells=1)
        # In 2D de Rham complex, total DOFs (V0 + V1x + V1y + V2) scale ~ 4 * active_cells
        speedup_vs_adapt = n_adapt_glob / n_roi_leaves
        speedup_vs_unif = n_unif_global / n_roi_leaves
        rec = {
            "N_inert": N_in,
            "selective_ROI_leaves": n_roi_leaves,
            "adaptive_global_leaves": n_adapt_glob,
            "uniform_global_leaves": n_unif_global,
            "reduction_vs_adaptive_global": round(speedup_vs_adapt, 2),
            "reduction_vs_uniform_global": round(speedup_vs_unif, 2),
            "leaves_per_inert_hole": round((n_adapt_glob - n_roi_leaves) / N_in, 1),
        }
        rows.append(rec)
        print(
            f"  N_inert={N_in:3d}: ROI={n_roi_leaves:4d} leaves | Adapt-Global={n_adapt_glob:6d} leaves "
            f"({speedup_vs_adapt:6.1f}x more, {rec['leaves_per_inert_hole']:5.1f}/hole) | "
            f"Unif-Global={n_unif_global:6d} leaves ({speedup_vs_unif:6.1f}x more)"
        )

    return {
        "lvl_roi": lvl_roi,
        "lvl_inert": lvl_inert,
        "rows": rows,
    }


if __name__ == "__main__":
    res = {
        "test_4a_min_collar": run_test_4a(),
        "test_4b_buffer_zone": run_test_4b(),
        "test_4c_fastener_scaling": run_test_4c(),
    }
    out_path = os.path.join(os.path.dirname(__file__), "exp4_results.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved Experiment 4 results to {out_path}")
