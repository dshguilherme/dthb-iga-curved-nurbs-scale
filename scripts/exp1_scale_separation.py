#!/usr/bin/env python3
"""Experiment 1 (Probe B, Route B): Exact Stress-Test of Topological & Spline-Support
Scale Separation on 2D Off-Grid Circular/Elliptical/Rectangular Holes and 3D
Cylindrical Tunnels, Solid Tori, and Spherical Cavities.

Tests:
1A. Exact analytical 2D circular hole graph G_l across radius R and center shifts
    (cell-center, vertex, edge-midpoint, dense off-grid shifts) for p = 1, 2, 3, 4.
1B. Exact 2D rectangular W x H holes for p = 1, 2, 3, 4 (min vs max dimension).
1C. Exact 3D cylindrical tunnel (b1), 3D solid torus (b1), and 3D spherical cavity (b2)
    using sim/p3_complex_3d.py for p = 1, 2, 3.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import deque
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PAPER_DIR = os.path.dirname(_HERE)
_REPO_DIR = os.path.dirname(_PAPER_DIR)
for _p in (_HERE, _PAPER_DIR, _REPO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sim.exact_graph import (
    CellVertex2D,
    CellVertex3D,
    FaceEdge2D,
    GraphPoset2D,
    GraphPoset3D,
    LevelGraph2D,
    LevelGraph3D,
)
from sim.p2_complex import build_dthb_complex_2d
from sim.p3_complex_3d import build_dthb_complex_3d


# =============================================================================
# 1. Exact Analytical 2D Circle-Excluded Cell-Component Graph Builder
# =============================================================================

def _intervals_outside_circle_1d(a: float, b: float, fixed_val: float, c_along: float, c_fixed: float, R: float) -> List[Tuple[float, float]]:
    """Return exact open intervals inside (a, b) where (t - c_along)^2 + (fixed_val - c_fixed)^2 > R^2."""
    dy2 = (fixed_val - c_fixed) ** 2
    rem = R * R - dy2
    if rem <= 0.0:
        return [(a, b)]
    half = math.sqrt(rem)
    lo_in = c_along - half
    hi_in = c_along + half
    out: List[Tuple[float, float]] = []
    if lo_in > a + 1e-14:
        out.append((a, min(b, lo_in)))
    if hi_in < b - 1e-14:
        out.append((max(a, hi_in), b))
    return [(u, v) for u, v in out if v - u > 1e-14]


def build_exact_circle_graph_2d(
    nx: int,
    ny: int,
    cx: float,
    cy: float,
    R: float,
    bbox: Tuple[float, float, float, float] = None,
) -> Tuple[LevelGraph2D, Dict[str, object]]:
    """Construct the exact LevelGraph2D for B \\ closed_disk((cx, cy), R).

    Uses the exact Convex-Exclusion Component Bijection:
    For any convex disk D and open rectangle K, connected components of int(K) \\ D
    biject with connected components of partial(K) \\ D (when partial(K) is not subset of D).
    Face contacts across shared grid faces are computed analytically via exact quadratic roots.
    """
    if bbox is None:
        bbox = (0.0, float(nx), 0.0, float(ny))
    x0, x1, y0, y1 = bbox
    hx = (x1 - x0) / nx
    hy = (y1 - y0) / ny

    vertices: List[CellVertex2D] = []
    cell_to_verts: Dict[Tuple[int, int], List[int]] = {}
    # For each cell (i, j) and side s in {'L','R','B','T'}, store list of (lo, hi, vid)
    cell_side_intervals: Dict[Tuple[int, int, str], List[Tuple[float, float, int]]] = {}

    n_empty_cells = 0
    n_split_cells = 0
    empty_cells: List[Tuple[int, int]] = []

    def outside_pt(px: float, py: float) -> bool:
        return (px - cx) ** 2 + (py - cy) ** 2 > R * R + 1e-15

    for j in range(ny):
        cy0, cy1 = y0 + j * hy, y0 + (j + 1) * hy
        for i in range(nx):
            cx0, cx1 = x0 + i * hx, x0 + (i + 1) * hx
            # Check if all 4 corners are inside closed disk -> entire cell inside disk (convexity)
            corners = [(cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1)]
            if all((px - cx) ** 2 + (py - cy) ** 2 <= R * R + 1e-14 for px, py in corners):
                n_empty_cells += 1
                empty_cells.append((i, j))
                continue

            # Exact open intervals on the 4 edges of cell K
            ivs_B = _intervals_outside_circle_1d(cx0, cx1, cy0, cx, cy, R)  # bottom y=cy0
            ivs_R = _intervals_outside_circle_1d(cy0, cy1, cx1, cy, cx, R)  # right x=cx1
            ivs_T = _intervals_outside_circle_1d(cx0, cx1, cy1, cx, cy, R)  # top y=cy1
            ivs_L = _intervals_outside_circle_1d(cy0, cy1, cx0, cy, cx, R)  # left x=cx0

            # Represent each boundary interval as a node and connect intervals that share an outside corner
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
                n_empty_cells += 1
                empty_cells.append((i, j))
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

            def touches_corner(node: Tuple[str, float, float], corner_idx: int) -> bool:
                side, lo, hi = node
                if corner_idx == 0:  # (cx0, cy0)
                    return (side == "B" and abs(lo - cx0) < 1e-12) or (side == "L" and abs(lo - cy0) < 1e-12)
                if corner_idx == 1:  # (cx1, cy0)
                    return (side == "B" and abs(hi - cx1) < 1e-12) or (side == "R" and abs(lo - cy0) < 1e-12)
                if corner_idx == 2:  # (cx1, cy1)
                    return (side == "T" and abs(hi - cx1) < 1e-12) or (side == "R" and abs(hi - cy1) < 1e-12)
                if corner_idx == 3:  # (cx0, cy1)
                    return (side == "T" and abs(lo - cx0) < 1e-12) or (side == "L" and abs(hi - cy1) < 1e-12)
                return False

            for cidx, (px, py) in enumerate(corners):
                if outside_pt(px, py):
                    inc = [k for k in range(m) if touches_corner(nodes[k], cidx)]
                    for k in inc[1:]:
                        union(inc[0], k)

            # Group nodes into connected components
            comp_map: Dict[int, List[int]] = {}
            for k in range(m):
                comp_map.setdefault(find(k), []).append(k)

            vids = []
            if len(comp_map) > 1:
                n_split_cells += 1

            for grp in comp_map.values():
                vid = len(vertices)
                vids.append(vid)
                # Representative point (not needed for topological D0/D1, dummy quad)
                vertices.append(
                    CellVertex2D(
                        vid=vid,
                        level=0,
                        cell_ij=(i, j),
                        box=(cx0, cx1, cy0, cy1),
                        polys=[],
                        area=hx * hy / len(comp_map),
                        quad_pts=np.array([[0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)]]),
                        quad_wts=np.array([hx * hy / len(comp_map)]),
                        is_uncut=False,
                    )
                )
                for k in grp:
                    side, lo, hi = nodes[k]
                    cell_side_intervals.setdefault((i, j, side), []).append((lo, hi, vid))

            cell_to_verts[(i, j)] = vids

    edges: List[FaceEdge2D] = []
    adj: Dict[int, List[Tuple[int, FaceEdge2D]]] = {v.vid: [] for v in vertices}
    n_blocked_faces = 0

    def connect_faces(
        list1: List[Tuple[float, float, int]],
        list2: List[Tuple[float, float, int]],
        axis: int,
        coord: float,
    ) -> int:
        added = 0
        pairs: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        for a0, a1, v1 in list1:
            for b0, b1, v2 in list2:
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
                added += 1
        return added

    for j in range(ny):
        for i in range(nx):
            if i + 1 < nx and (i, j) in cell_to_verts and (i + 1, j) in cell_to_verts:
                l1 = cell_side_intervals.get((i, j, "R"), [])
                l2 = cell_side_intervals.get((i + 1, j, "L"), [])
                if connect_faces(l1, l2, axis=0, coord=x0 + (i + 1) * hx) == 0:
                    n_blocked_faces += 1
            if j + 1 < ny and (i, j) in cell_to_verts and (i, j + 1) in cell_to_verts:
                l1 = cell_side_intervals.get((i, j, "T"), [])
                l2 = cell_side_intervals.get((i, j + 1, "B"), [])
                if connect_faces(l1, l2, axis=1, coord=y0 + (j + 1) * hy) == 0:
                    n_blocked_faces += 1

    gl = LevelGraph2D(
        level=0, nx=nx, ny=ny, hx=hx, hy=hy, bbox=bbox,
        vertices=vertices, cell_to_verts=cell_to_verts, edges=edges, adj=adj,
    )

    # Measure hole span in |G_l|: span of empty cells + blocked faces
    if empty_cells:
        xs = [c[0] for c in empty_cells]
        ys = [c[1] for c in empty_cells]
        empty_span_x = (max(xs) - min(xs) + 1) * hx
        empty_span_y = (max(ys) - min(ys) + 1) * hy
    else:
        empty_span_x = 0.0
        empty_span_y = 0.0

    # Also compute exact CW-complex Betti numbers of |G_l| via p=1? Wait: let's compute
    # exact cubical Euler characteristic of |G_l| (vertices, edges, 2-cells under ~_{E_l})!
    b0_G, b1_G = compute_cubical_betti_2d(gl)

    meta = {
        "n_verts": len(vertices),
        "n_edges": len(edges),
        "n_empty_cells": n_empty_cells,
        "n_split_cells": n_split_cells,
        "n_blocked_faces": n_blocked_faces,
        "empty_span_x": empty_span_x,
        "empty_span_y": empty_span_y,
        "b0_G": b0_G,
        "b1_G": b1_G,
    }
    return gl, meta


def compute_cubical_betti_2d(gl: LevelGraph2D) -> Tuple[int, int]:
    """Compute exact (b0, b1) of the 2D unfolded cubical complex |G_l| = (sqcup K(v)) / ~_{E_l}.

    Each vertex v in V_l contributes 1 square (2-cell), 4 edges (1-cells), 4 corners (0-cells).
    Each graph edge e=(u,v) in E_l identifies their shared face (1-cell) AND its 2 endpoint 0-cells.
    Since |G_l| is a 2D CW complex with no 3-cells and every connected component has boundary
    (or is planar/embedded without closed 2-spheres), b2(|G_l|) = 0, so chi = V0 - E1 + F2 = b0 - b1.
    """
    n_sq = len(gl.vertices)
    if n_sq == 0:
        return 0, 0

    # Connected components of G_l give b0(|G_l|)
    seen = set()
    b0 = 0
    for v in gl.vertices:
        if v.vid in seen:
            continue
        b0 += 1
        q = deque([v.vid])
        seen.add(v.vid)
        while q:
            cur = q.popleft()
            for nbr, _ in gl.adj[cur]:
                if nbr not in seen:
                    seen.add(nbr)
                    q.append(nbr)

    # Union-find over 1-cells: 4*n_sq (0=B, 1=R, 2=T, 3=L)
    p_edge = list(range(4 * n_sq))
    # Union-find over 0-cells: 4*n_sq (0=BL, 1=BR, 2=TR, 3=TL)
    p_vert = list(range(4 * n_sq))

    def find(arr: List[int], a: int) -> int:
        while arr[a] != a:
            arr[a] = arr[arr[a]]
            a = arr[a]
        return a

    def union(arr: List[int], a: int, b: int) -> None:
        ra, rb = find(arr, a), find(arr, b)
        if ra != rb:
            arr[max(ra, rb)] = min(ra, rb)

    for e in gl.edges:
        u, v = e.u, e.v
        iu, ju = gl.vertices[u].cell_ij
        iv, jv = gl.vertices[v].cell_ij
        if e.axis == 0:  # vertical face: one is left, one is right
            left, right = (u, v) if iu < iv else (v, u)
            # Identify R-edge of left (4*left+1) with L-edge of right (4*right+3)
            union(p_edge, 4 * left + 1, 4 * right + 3)
            # Identify corners: BR(left)=1 with BL(right)=0, TR(left)=2 with TL(right)=3
            union(p_vert, 4 * left + 1, 4 * right + 0)
            union(p_vert, 4 * left + 2, 4 * right + 3)
        else:  # horizontal face: one is bottom, one is top
            bot, top = (u, v) if ju < jv else (v, u)
            # Identify T-edge of bot (4*bot+2) with B-edge of top (4*top+0)
            union(p_edge, 4 * bot + 2, 4 * top + 0)
            # Identify corners: TL(bot)=3 with BL(top)=0, TR(bot)=2 with BR(top)=1
            union(p_vert, 4 * bot + 3, 4 * top + 0)
            union(p_vert, 4 * bot + 2, 4 * top + 1)

    n0 = len({find(p_vert, k) for k in range(4 * n_sq)})
    n1 = len({find(p_edge, k) for k in range(4 * n_sq)})
    n2 = n_sq
    chi = n0 - n1 + n2
    b1 = b0 - chi
    return b0, b1


def betti_2d_single_level(gl: LevelGraph2D, p: int) -> Tuple[int, int, float]:
    poset = GraphPoset2D(levels=[gl], pi=[], children_of=[])
    U0 = [list(range(len(gl.vertices)))]
    cpx = build_dthb_complex_2d(poset, p, U0, diversified=True)
    res = cpx.verify_complex_and_betti()
    return int(res["b0"]), int(res["b1"]), float(res["complex_residual"])


# =============================================================================
# 2. Exact 2D Rectangular Hole Graph Builder (Test 1B)
# =============================================================================

def build_rect_hole_graph_2d(nx: int, ny: int, hole_cells: set) -> LevelGraph2D:
    bbox = (0.0, float(nx), 0.0, float(ny))
    verts: List[CellVertex2D] = []
    c2v: Dict[Tuple[int, int], List[int]] = {}
    for j in range(ny):
        for i in range(nx):
            if (i, j) in hole_cells:
                continue
            vid = len(verts)
            verts.append(
                CellVertex2D(
                    vid=vid, level=0, cell_ij=(i, j),
                    box=(float(i), float(i + 1), float(j), float(j + 1)),
                    polys=[], area=1.0,
                    quad_pts=np.array([[i + 0.5, j + 0.5]]), quad_wts=np.array([1.0]),
                    is_uncut=True,
                )
            )
            c2v[(i, j)] = [vid]
    edges: List[FaceEdge2D] = []
    adj: Dict[int, List[Tuple[int, FaceEdge2D]]] = {v.vid: [] for v in verts}
    for (i, j), v1s in c2v.items():
        u = v1s[0]
        if (i + 1, j) in c2v:
            v = c2v[(i + 1, j)][0]
            e = FaceEdge2D(u=u, v=v, axis=0, coord=float(i + 1), intervals=[(float(j), float(j + 1))], length=1.0)
            edges.append(e)
            adj[u].append((v, e))
            adj[v].append((u, e))
        if (i, j + 1) in c2v:
            v = c2v[(i, j + 1)][0]
            e = FaceEdge2D(u=u, v=v, axis=1, coord=float(j + 1), intervals=[(float(i), float(i + 1))], length=1.0)
            edges.append(e)
            adj[u].append((v, e))
            adj[v].append((u, e))
    return LevelGraph2D(0, nx, ny, 1.0, 1.0, bbox, verts, c2v, edges, adj)


# =============================================================================
# 3. 3D Curved Graph Builders (Cylinder, Torus, Sphere)
# =============================================================================

def build_3d_extruded_circle_graph(
    nx: int, ny: int, nz: int, cx: float, cy: float, R: float
) -> Tuple[LevelGraph3D, Dict[str, object]]:
    """Exact 3D graph for a box [0,nx]x[0,ny]x[0,nz] minus vertical cylinder (x-cx)^2+(y-cy)^2 <= R^2."""
    gl2, meta2 = build_exact_circle_graph_2d(nx, ny, cx, cy, R)
    verts3: List[CellVertex3D] = []
    c2v3: Dict[Tuple[int, int, int], List[int]] = {}
    vid_map: Dict[Tuple[int, int], int] = {}  # (vid2, k) -> vid3

    for k in range(nz):
        for v2 in gl2.vertices:
            i, j = v2.cell_ij
            vid3 = len(verts3)
            vid_map[(v2.vid, k)] = vid3
            bx0, bx1, by0, by1 = v2.box
            verts3.append(
                CellVertex3D(
                    vid=vid3, level=0, cell_ijk=(i, j, k),
                    box=(bx0, bx1, by0, by1, float(k), float(k + 1)),
                    sub_box=(bx0, bx1, by0, by1, float(k), float(k + 1)),
                    volume=v2.area,
                    quad_pts=np.array([[0.5 * (bx0 + bx1), 0.5 * (by0 + by1), k + 0.5]]),
                    quad_wts=np.array([v2.area]),
                )
            )
            c2v3.setdefault((i, j, k), []).append(vid3)

    adj3: Dict[int, List[int]] = {v.vid: [] for v in verts3}
    for k in range(nz):
        for e2 in gl2.edges:
            u3 = vid_map[(e2.u, k)]
            v3 = vid_map[(e2.v, k)]
            adj3[u3].append(v3)
            adj3[v3].append(u3)
        if k + 1 < nz:
            for v2 in gl2.vertices:
                u3 = vid_map[(v2.vid, k)]
                v3 = vid_map[(v2.vid, k + 1)]
                adj3[u3].append(v3)
                adj3[v3].append(u3)

    gl3 = LevelGraph3D(
        level=0, nx=nx, ny=ny, nz=nz, hx=1.0, hy=1.0, hz=1.0,
        bbox=(0.0, float(nx), 0.0, float(ny), 0.0, float(nz)),
        vertices=verts3, cell_to_verts=c2v3, adj=adj3,
    )
    return gl3, meta2


def build_3d_implicit_graph(
    nx: int, ny: int, nz: int,
    contains_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    sub: int = 8,
    bbox: Tuple[float, float, float, float, float, float] = None,
) -> LevelGraph3D:
    """High-resolution sub-voxel 3D Cell-Component Graph for curved implicit domains (torus/sphere)."""
    if bbox is None:
        bbox = (0.0, float(nx), 0.0, float(ny), 0.0, float(nz))
    x0, x1, y0, y1, z0, z1 = bbox
    hx, hy, hz = (x1 - x0) / nx, (y1 - y0) / ny, (z1 - z0) / nz
    dx, dy, dz = hx / sub, hy / sub, hz / sub

    # Evaluate on entire sub-voxel grid vectorized
    xs = x0 + (np.arange(nx * sub) + 0.5) * dx
    ys = y0 + (np.arange(ny * sub) + 0.5) * dy
    zs = z0 + (np.arange(nz * sub) + 0.5) * dz
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    X.setflags(write=False)
    Y.setflags(write=False)
    Z.setflags(write=False)
    mask = contains_fn(X, Y, Z)  # shape (nx*sub, ny*sub, nz*sub)

    verts: List[CellVertex3D] = []
    c2v: Dict[Tuple[int, int, int], List[int]] = {}
    cell_labels: Dict[Tuple[int, int, int], np.ndarray] = {}

    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                subm = mask[i * sub:(i + 1) * sub, j * sub:(j + 1) * sub, k * sub:(k + 1) * sub]
                if not np.any(subm):
                    continue
                if np.all(subm):
                    vid = len(verts)
                    lab = np.full((sub, sub, sub), vid, dtype=np.int32)
                    verts.append(
                        CellVertex3D(
                            vid=vid, level=0, cell_ijk=(i, j, k),
                            box=(x0 + i * hx, x0 + (i + 1) * hx, y0 + j * hy, y0 + (j + 1) * hy, z0 + k * hz, z0 + (k + 1) * hz),
                            sub_box=(x0 + i * hx, x0 + (i + 1) * hx, y0 + j * hy, y0 + (j + 1) * hy, z0 + k * hz, z0 + (k + 1) * hz),
                            volume=hx * hy * hz,
                            quad_pts=np.zeros((1, 3)), quad_wts=np.ones(1),
                        )
                    )
                    c2v[(i, j, k)] = [vid]
                    cell_labels[(i, j, k)] = lab
                    continue

                lab = np.full((sub, sub, sub), -1, dtype=np.int32)
                vids = []
                for a in range(sub):
                    for b in range(sub):
                        for c in range(sub):
                            if not subm[a, b, c] or lab[a, b, c] >= 0:
                                continue
                            vid = len(verts)
                            q = deque([(a, b, c)])
                            lab[a, b, c] = vid
                            cnt = 0
                            while q:
                                ca, cb, cc = q.popleft()
                                cnt += 1
                                for da, db, dc in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                                    na, nb, nc = ca + da, cb + db, cc + dc
                                    if 0 <= na < sub and 0 <= nb < sub and 0 <= nc < sub and subm[na, nb, nc] and lab[na, nb, nc] < 0:
                                        lab[na, nb, nc] = vid
                                        q.append((na, nb, nc))
                            verts.append(
                                CellVertex3D(
                                    vid=vid, level=0, cell_ijk=(i, j, k),
                                    box=(x0 + i * hx, x0 + (i + 1) * hx, y0 + j * hy, y0 + (j + 1) * hy, z0 + k * hz, z0 + (k + 1) * hz),
                                    sub_box=(x0 + i * hx, x0 + (i + 1) * hx, y0 + j * hy, y0 + (j + 1) * hy, z0 + k * hz, z0 + (k + 1) * hz),
                                    volume=cnt * dx * dy * dz,
                                    quad_pts=np.zeros((1, 3)), quad_wts=np.ones(1),
                                )
                            )
                            vids.append(vid)
                c2v[(i, j, k)] = vids
                cell_labels[(i, j, k)] = lab

    adj_set: Dict[int, set] = {v.vid: set() for v in verts}
    for (i, j, k), l1 in cell_labels.items():
        if (i + 1, j, k) in cell_labels:
            l2 = cell_labels[(i + 1, j, k)]
            f1, f2 = l1[sub - 1, :, :], l2[0, :, :]
            valid = (f1 >= 0) & (f2 >= 0)
            if np.any(valid):
                for u, v in set(zip(f1[valid].tolist(), f2[valid].tolist())):
                    adj_set[u].add(v)
                    adj_set[v].add(u)
        if (i, j + 1, k) in cell_labels:
            l2 = cell_labels[(i, j + 1, k)]
            f1, f2 = l1[:, sub - 1, :], l2[:, 0, :]
            valid = (f1 >= 0) & (f2 >= 0)
            if np.any(valid):
                for u, v in set(zip(f1[valid].tolist(), f2[valid].tolist())):
                    adj_set[u].add(v)
                    adj_set[v].add(u)
        if (i, j, k + 1) in cell_labels:
            l2 = cell_labels[(i, j, k + 1)]
            f1, f2 = l1[:, :, sub - 1], l2[:, :, 0]
            valid = (f1 >= 0) & (f2 >= 0)
            if np.any(valid):
                for u, v in set(zip(f1[valid].tolist(), f2[valid].tolist())):
                    adj_set[u].add(v)
                    adj_set[v].add(u)

    adj = {vid: sorted(nbrs) for vid, nbrs in adj_set.items()}
    return LevelGraph3D(0, nx, ny, nz, hx, hy, hz, bbox, verts, c2v, adj)


def betti_3d_single_level(gl3: LevelGraph3D, p: int) -> Dict[str, object]:
    poset = GraphPoset3D(levels=[gl3], pi=[], children_of=[])
    U0 = [list(range(len(gl3.vertices)))]
    cpx = build_dthb_complex_3d(poset, p, U0, diversified=True)
    return cpx.verify_complex_and_betti()


# =============================================================================
# 4. Run All Experiments
# =============================================================================

def run_test_1a() -> Dict[str, object]:
    print("\n=== TEST 1A: 2D Off-Grid Circular Hole Scale-Separation Thresholds ===")
    placements = [
        ("cell_center", 0.5, 0.5),
        ("grid_vertex", 0.0, 0.0),
        ("edge_midpoint", 0.0, 0.5),
        ("irrational_offgrid", 0.314159, 0.271828),
        ("near_corner_015", 0.15, 0.15),
    ]
    results: Dict[str, object] = {}

    for p in [1, 2, 3, 4]:
        n = 2 * p + 7  # ample margin around hole (h = 1.0)
        cx0 = n // 2
        cy0 = n // 2
        p_res = {}
        print(f"\n--- Degree p = {p} (grid {n}x{n}, h = 1.0) ---")
        for name, dx, dy in placements:
            cx, cy = cx0 + dx, cy0 + dy
            # Fine bisection for TWO thresholds:
            # 1) D_topo: smallest diameter 2R where b1(|G_l|) == 1
            # 2) D_disc: smallest diameter 2R where b1_disc(p) == 1 (and stays 1)
            # First scan coarse grid of D = 2R from 0.2 to p + 3.0 step 0.1
            Ds = np.round(np.arange(0.2, p + 3.21, 0.1), 4)
            trace = []
            last_fail_D = 0.0
            first_pass_D = None
            last_topo_fail_D = 0.0
            for D in Ds:
                R = 0.5 * float(D)
                gl, meta = build_exact_circle_graph_2d(n, n, cx, cy, R)
                b0, b1, res = betti_2d_single_level(gl, p)
                assert res < 1e-12, f"Complex residual {res} too large!"
                trace.append((float(D), meta["b1_G"], b1, meta["n_empty_cells"], meta["n_split_cells"], meta["n_blocked_faces"], meta["empty_span_x"]))
                if meta["b1_G"] != 1:
                    last_topo_fail_D = float(D)
                if b1 != 1:
                    last_fail_D = float(D)
                    first_pass_D = None
                elif first_pass_D is None:
                    first_pass_D = float(D)

            # Refine exact boundary via bisection around [last_fail_D, last_fail_D + 0.1]
            lo, hi = last_fail_D, last_fail_D + 0.1
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                gl_m, _ = build_exact_circle_graph_2d(n, n, cx, cy, 0.5 * mid)
                _, b1_m, _ = betti_2d_single_level(gl_m, p)
                if b1_m == 1:
                    hi = mid
                else:
                    lo = mid
            D_crit_disc = hi

            # Refine exact topological threshold D_crit_topo
            lo_t, hi_t = last_topo_fail_D, last_topo_fail_D + 0.1
            for _ in range(20):
                mid = 0.5 * (lo_t + hi_t)
                _, meta_m = build_exact_circle_graph_2d(n, n, cx, cy, 0.5 * mid)
                if meta_m["b1_G"] == 1:
                    hi_t = mid
                else:
                    lo_t = mid
            D_crit_topo = hi_t

            # Check explicit point just below D_crit_disc
            gl_bad, meta_bad = build_exact_circle_graph_2d(n, n, cx, cy, 0.5 * (D_crit_disc - 1e-3))
            b0_bad, b1_bad, _ = betti_2d_single_level(gl_bad, p)
            gl_ok, meta_ok = build_exact_circle_graph_2d(n, n, cx, cy, 0.5 * (D_crit_disc + 1e-3))
            b0_ok, b1_ok, _ = betti_2d_single_level(gl_ok, p)

            # Also check exact D = p*h (claimed sufficient by naive Theorem 3!)
            gl_ph, meta_ph = build_exact_circle_graph_2d(n, n, cx, cy, 0.5 * float(p))
            _, b1_ph, _ = betti_2d_single_level(gl_ph, p)

            # Also check exact D = (p+1)*h and (p+2)*h
            gl_p1, _ = build_exact_circle_graph_2d(n, n, cx, cy, 0.5 * float(p + 1))
            _, b1_p1, _ = betti_2d_single_level(gl_p1, p)
            gl_p2, _ = build_exact_circle_graph_2d(n, n, cx, cy, 0.5 * float(p + 2))
            _, b1_p2, _ = betti_2d_single_level(gl_p2, p)

            print(
                f"  {name:18s}: D_topo={D_crit_topo:.5f}h, D_disc={D_crit_disc:.5f}h | "
                f"at D=p*h: b1={b1_ph} (b1_G={meta_ph['b1_G']}, empty={meta_ph['n_empty_cells']}), "
                f"D=(p+1)h: b1={b1_p1}, D=(p+2)h: b1={b1_p2} | "
                f"just below D_disc: empty={meta_bad['n_empty_cells']}, split={meta_bad['n_split_cells']}, blocked={meta_bad['n_blocked_faces']}"
            )
            p_res[name] = {
                "center_offset": [dx, dy],
                "D_crit_topo": round(D_crit_topo, 6),
                "D_crit_disc": round(D_crit_disc, 6),
                "b1_at_ph": b1_ph,
                "b1_G_at_ph": meta_ph["b1_G"],
                "b1_at_p1h": b1_p1,
                "b1_at_p2h": b1_p2,
                "meta_just_below_crit": meta_bad,
                "meta_just_above_crit": meta_ok,
            }

        # Dense 6x6 shift sweep in [0, 0.5]^2 (by symmetry covers all shifts) to find global supremum
        # Use direct bisection around [max(0.5, p-0.1), p+1.2] (verified monotonic in coarse scan above)
        worst_D = 0.0
        worst_shift = None
        for sx in np.linspace(0.0, 0.5, 6):
            for sy in np.linspace(0.0, sx, 6):  # symmetry sx >= sy
                cx, cy = cx0 + float(sx), cy0 + float(sy)
                a_b, b_b = float(p) - 0.05, float(p) + 1.05
                # Verify bracket
                gl_lo, _ = build_exact_circle_graph_2d(n, n, cx, cy, 0.5 * a_b)
                _, b1_lo, _ = betti_2d_single_level(gl_lo, p)
                if b1_lo == 1:
                    a_b = 0.5
                gl_hi, _ = build_exact_circle_graph_2d(n, n, cx, cy, 0.5 * b_b)
                _, b1_hi, _ = betti_2d_single_level(gl_hi, p)
                if b1_hi != 1:
                    b_b = float(p) + 2.5
                for _ in range(14):
                    m_b = 0.5 * (a_b + b_b)
                    gl_s, _ = build_exact_circle_graph_2d(n, n, cx, cy, 0.5 * m_b)
                    _, b1_s, _ = betti_2d_single_level(gl_s, p)
                    if b1_s == 1:
                        b_b = m_b
                    else:
                        a_b = m_b
                if b_b > worst_D:
                    worst_D = b_b
                    worst_shift = (round(float(sx), 4), round(float(sy), 4))

        print(f"  ==> Global worst-case shift for p={p}: D_crit_worst = {worst_D:.5f}h at shift {worst_shift}")
        p_res["worst_case_shift"] = {"D_crit_worst": round(worst_D, 6), "shift": worst_shift}
        results[f"p={p}"] = p_res

    return results


def run_test_1b() -> Dict[str, object]:
    print("\n=== TEST 1B: 2D Anisotropic Rectangular W x H Holes (min vs max width) ===")
    shapes = [(1, 1), (2, 1), (3, 1), (4, 1), (2, 2), (3, 2), (4, 2), (3, 3), (4, 3), (4, 4)]
    out = {}
    for p in [1, 2, 3, 4]:
        n = max(10, 2 * p + 6)
        row = {}
        line = []
        for W, H in shapes:
            i0 = (n - W) // 2
            j0 = (n - H) // 2
            hole = {(i0 + di, j0 + dj) for di in range(W) for dj in range(H)}
            gl = build_rect_hole_graph_2d(n, n, hole)
            _, b1, res = betti_2d_single_level(gl, p)
            assert res < 1e-12
            row[f"{W}x{H}"] = b1
            line.append(f"{W}x{H}:{b1}")
        print(f"  p={p}: " + ", ".join(line))
        out[f"p={p}"] = row
    return out


def run_test_1c() -> Dict[str, object]:
    print("\n=== TEST 1C: 3D Cylindrical Tunnel (b1), 3D Torus (b1), and 3D Spherical Cavity (b2) ===")
    out: Dict[str, object] = {}

    # 1C-i: 3D Cylindrical Tunnel through [0,n]x[0,n]x[0,2]
    cyl_res = {}
    print("\n-- 1C-i: 3D Vertical Cylindrical Tunnel (exact b0=1, b1=1, b2=0) --")
    for p in [1, 2]:
        n = 6 if p == 1 else 7
        nz = 2 if p == 1 else 3
        p_rec = []
        for name, dx, dy in [("cell_center", 0.5, 0.5), ("grid_vertex", 0.0, 0.0)]:
            cx, cy = n // 2 + dx, n // 2 + dy
            for D in ([1.0, 1.4, 1.5, 2.0, 2.5, 2.9, 3.0, 3.1] if p == 2 else [0.8, 1.0, 1.2, 1.4, 1.5, 2.0]):
                gl3, meta2 = build_3d_extruded_circle_graph(n, n, nz, cx, cy, 0.5 * D)
                b = betti_3d_single_level(gl3, p)
                assert b["complex_residual_10"] < 1e-11 and b["complex_residual_21"] < 1e-11
                rec = {
                    "placement": name, "D_over_h": D,
                    "b0": b["b0"], "b1": b["b1"], "b2": b["b2"],
                    "b1_G2": meta2["b1_G"], "empty_2d": meta2["n_empty_cells"],
                    "n0": b["n0"], "n1": b["n1"], "n2": b["n2"], "n3": b["n3"],
                }
                p_rec.append(rec)
                print(f"  p={p} {name:12s} D={D:.1f}h -> b=({b['b0']},{b['b1']},{b['b2']}) [empty2d={meta2['n_empty_cells']}, b1_G={meta2['b1_G']}]")
        cyl_res[f"p={p}"] = p_rec
    out["cylinder_3d"] = cyl_res

    # 1C-ii: 3D Solid Torus (exact b0=1, b1=1, b2=0), varying eye diameter L_eye = 2*(R_maj - r_min)
    print("\n-- 1C-ii: 3D Solid Torus (exact b0=1, b1=1, b2=0), varying eye diameter L_eye --")
    torus_res = []
    # Use small grid 6x6x3 (h=1.0) so SVD is fast, vary R_maj and r_min
    for p in [1, 2]:
        for R_maj, r_min, shift_xy, label in [
            (1.6, 0.7, (3.0, 3.0, 1.5), "eye=1.8h_vertex"),
            (1.8, 0.7, (3.5, 3.5, 1.5), "eye=2.2h_center"),
            (2.1, 0.65, (3.5, 3.5, 1.5), "eye=2.9h_center"),
            (2.2, 0.65, (3.5, 3.5, 1.5), "eye=3.1h_center"),
            (2.1, 0.65, (3.0, 3.0, 1.5), "eye=2.9h_vertex"),
        ]:
            nx_t, ny_t, nz_t = 7, 7, 3
            cx, cy, cz = shift_xy
            L_eye = 2.0 * (R_maj - r_min)

            def in_torus(X, Y, Z, _cx=cx, _cy=cy, _cz=cz, _R=R_maj, _r=r_min):
                rho = np.sqrt((X - _cx) ** 2 + (Y - _cy) ** 2)
                return ((rho - _R) ** 2 + (Z - _cz) ** 2) < (_r ** 2)

            gl3 = build_3d_implicit_graph(nx_t, ny_t, nz_t, in_torus, sub=8)
            b = betti_3d_single_level(gl3, p)
            assert b["complex_residual_10"] < 1e-11 and b["complex_residual_21"] < 1e-11
            rec = {
                "p": p, "label": label, "R_maj": R_maj, "r_min": r_min,
                "L_eye_over_h": round(L_eye, 3),
                "b0": b["b0"], "b1": b["b1"], "b2": b["b2"],
                "n_verts": len(gl3.vertices),
            }
            torus_res.append(rec)
            print(f"  p={p} {label:16s} L_eye={L_eye:.2f}h -> b=({b['b0']},{b['b1']},{b['b2']}) [|V|={len(gl3.vertices)}]")
    out["torus_3d"] = torus_res

    # 1C-iii: 3D Spherical Cavity B \ Ball(c, R) (exact b0=1, b1=0, b2=1!)
    print("\n-- 1C-iii: 3D Spherical Cavity B \\ Ball(c,R) (exact b0=1, b1=0, b2=1) --")
    sphere_res = []
    for p in [1, 2]:
        n = 5 if p == 1 else 6
        for name, shift in [("cell_center", 0.5), ("grid_vertex", 0.0)]:
            cx = cy = cz = n // 2 + shift
            Ds = [1.4, 1.8, 2.0, 2.6, 3.0, 3.4, 3.6] if p == 2 else [1.2, 1.6, 1.8, 2.0, 2.4, 3.0, 3.5]
            for D in Ds:
                R = 0.5 * D

                def out_sphere(X, Y, Z, _cx=cx, _cy=cy, _cz=cz, _R=R):
                    return ((X - _cx) ** 2 + (Y - _cy) ** 2 + (Z - _cz) ** 2) > (_R ** 2)

                gl3 = build_3d_implicit_graph(n, n, n, out_sphere, sub=8)
                n_empty = n ** 3 - len(gl3.cell_to_verts)
                b = betti_3d_single_level(gl3, p)
                assert b["complex_residual_10"] < 1e-11 and b["complex_residual_21"] < 1e-11
                rec = {
                    "p": p, "placement": name, "D_over_h": D,
                    "n_empty_cells": n_empty,
                    "b0": b["b0"], "b1": b["b1"], "b2": b["b2"],
                }
                sphere_res.append(rec)
                print(f"  p={p} {name:12s} D={D:.1f}h (empty={n_empty:2d}) -> b=({b['b0']},{b['b1']},{b['b2']})")
    out["sphere_cavity_3d"] = sphere_res
    return out


if __name__ == "__main__":
    all_res = {
        "test_1a_circle_2d": run_test_1a(),
        "test_1b_rect_2d": run_test_1b(),
        "test_1c_3d_tunnels_cavities": run_test_1c(),
    }
    out_path = os.path.join(os.path.dirname(__file__), "exp1_results.json")
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved Experiment 1 results to {out_path}")
