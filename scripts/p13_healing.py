#!/usr/bin/env python3
"""Experiment 3: Adversarial Stress-Test of Theorem 2 (Dirty B-Rep GEO-04/GEO-06
Healing and Watertight CellPiecePolyhedron Assembly).

Demonstrates:
  1. Five concrete failure modes of the literal Theorem 2 pipeline:
     (F1) Floor-hash vertex welding misses pairs straddling k * eps_weld planes.
     (F2) Blind opposite-pair cancellation punches holes when an exterior face
          has an accidentally flipped duplicate, vs leaving internal baffles if kept.
     (F3) Pipeline ordering bug (Step 2 BFS+signed-volume BEFORE Step 3 gap-bridging):
          on a micro-slit-disconnected cap, signed volume is origin-dependent and flips
          sign under translation, producing a non-orientable shell with O(1) Gauss
          divergence error!
     (F4) Naive positive signed-volume enforcement flips inner cavity shells on
          hollow/concentric geometries (violating containment-parity nesting).
     (F5) Missing dangling non-manifold fin pruning leaves degree-3 edges and O(h^2)
          divergence residual; non-conforming coplanar overlaps (diagonal flip) evade
          canonical vertex-triple hashing completely!
     (F6) Global vs cell-local shifted coordinates in Gauss divergence residual when
          mesh is located at large coordinates L_coord >> h_K.
  2. Repaired deterministic 6-step healing + exact 3D Sutherland-Hodgman box-clipping
     + 2D grid-face capping pipeline into watertight CellPiecePolyhedron shells
     achieving machine-precision Gauss divergence parity ||sum int n dS||_inf ~ 1e-15 * h^2
     and exact volume conservation on:
       - Curved 3D sphere (centered & translated to (1000, 2000, -500))
       - Nested hollow 3D concentric spherical shell (delta_min/h = 0.08)
       - Curved 3D stepped / shouldered shaft with internal septum & non-conforming overlap
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# 3D Curved Mesh Generators (Watertight Oriented Reference Meshes)
# ---------------------------------------------------------------------------

def make_icosphere(radius: float, subdivisions: int = 2, center: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a watertight, outward-oriented icosphere."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ]
    verts = np.array(verts, dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int64)

    for _ in range(subdivisions):
        mid_cache: Dict[Tuple[int, int], int] = {}
        v_list = verts.tolist()
        new_faces = []

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key in mid_cache:
                return mid_cache[key]
            m = 0.5 * (np.array(v_list[a]) + np.array(v_list[b]))
            m /= np.linalg.norm(m)
            idx = len(v_list)
            v_list.append(m.tolist())
            mid_cache[key] = idx
            return idx

        for a, b, c in faces:
            ab = midpoint(int(a), int(b))
            bc = midpoint(int(b), int(c))
            ca = midpoint(int(c), int(a))
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        verts = np.array(v_list, dtype=np.float64)
        faces = np.array(new_faces, dtype=np.int64)

    verts = verts * radius + np.array(center, dtype=np.float64)[None, :]
    # Ensure outward orientation (positive signed volume around center)
    if signed_volume(verts - np.array(center)[None, :], faces) < 0:
        faces = faces[:, [0, 2, 1]]
    return verts, faces


def make_shouldered_shaft(
    R_big: float = 0.55,
    R_small: float = 0.35,
    z_bot: float = -0.55,
    z_mid: float = 0.0,
    z_top: float = 0.55,
    n_circ: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight outward-oriented 3D stepped/shouldered shaft."""
    th = np.linspace(0.0, 2.0 * math.pi, n_circ, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    verts = []
    # Ring 0: bottom outer (z_bot, R_big)
    for k in range(n_circ):
        verts.append([R_big * c[k], R_big * s[k], z_bot])
    # Ring 1: shoulder outer (z_mid, R_big)
    for k in range(n_circ):
        verts.append([R_big * c[k], R_big * s[k], z_mid])
    # Ring 2: shoulder inner (z_mid, R_small)
    for k in range(n_circ):
        verts.append([R_small * c[k], R_small * s[k], z_mid])
    # Ring 3: top outer (z_top, R_small)
    for k in range(n_circ):
        verts.append([R_small * c[k], R_small * s[k], z_top])
    idx_bot_c = len(verts)
    verts.append([0.0, 0.0, z_bot])
    idx_top_c = len(verts)
    verts.append([0.0, 0.0, z_top])

    faces = []
    for k in range(n_circ):
        kn = (k + 1) % n_circ
        r0, r0n = k, kn
        r1, r1n = n_circ + k, n_circ + kn
        r2, r2n = 2 * n_circ + k, 2 * n_circ + kn
        r3, r3n = 3 * n_circ + k, 3 * n_circ + kn
        # Bottom cap (normal -z)
        faces.append([idx_bot_c, r0n, r0])
        # Lower cylinder wall (normal +r)
        faces.append([r0, r0n, r1n])
        faces.append([r0, r1n, r1])
        # Annular shoulder (normal +z)
        faces.append([r1, r1n, r2n])
        faces.append([r1, r2n, r2])
        # Upper cylinder wall (normal +r)
        faces.append([r2, r2n, r3n])
        faces.append([r2, r3n, r3])
        # Top cap (normal +z)
        faces.append([idx_top_c, r3, r3n])

    verts_arr = np.array(verts, dtype=np.float64)
    faces_arr = np.array(faces, dtype=np.int64)
    assert signed_volume(verts_arr, faces_arr) > 0.0
    return verts_arr, faces_arr


# ---------------------------------------------------------------------------
# Fundamental Mesh Diagnostics (Gauss Divergence, Signed Volume, Winding Number)
# ---------------------------------------------------------------------------

def signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    if len(faces) == 0:
        return 0.0
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def gauss_divergence_residual(verts: np.ndarray, faces: np.ndarray, shift: np.ndarray | None = None) -> float:
    """Compute || sum_f int_f n_f dS ||_inf = || sum_T 0.5 * (v1-v0) x (v2-v0) ||_inf."""
    if len(faces) == 0:
        return 0.0
    v = verts if shift is None else (verts - shift[None, :])
    v0 = v[faces[:, 0]]
    v1 = v[faces[:, 1]]
    v2 = v[faces[:, 2]]
    area_vecs = 0.5 * np.cross(v1 - v0, v2 - v0)
    return float(np.max(np.abs(np.sum(area_vecs, axis=0))))


def mesh_topology_stats(faces: np.ndarray) -> Dict[str, int]:
    """Count boundary (deg=1), manifold (deg=2), non-manifold (deg>=3) undirected edges,
    and oriented half-edge mismatches.
    """
    undir: Dict[Tuple[int, int], int] = defaultdict(int)
    dir_edges: Dict[Tuple[int, int], int] = defaultdict(int)
    for a, b, c in faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            undir[(min(u, v), max(u, v))] += 1
            dir_edges[(u, v)] += 1
    deg1 = sum(1 for k, cnt in undir.items() if cnt == 1)
    deg2 = sum(1 for k, cnt in undir.items() if cnt == 2)
    deg3p = sum(1 for k, cnt in undir.items() if cnt >= 3)
    orient_mismatch = 0
    for (u, v), cnt in undir.items():
        if cnt == 2:
            if not (dir_edges[(u, v)] == 1 and dir_edges[(v, u)] == 1):
                orient_mismatch += 1
    return {"deg1": deg1, "deg2": deg2, "deg3p": deg3p, "orient_mismatch": orient_mismatch}


def generalized_winding_number(point: np.ndarray, verts: np.ndarray, faces: np.ndarray) -> float:
    """Exact Van Oosterom & Strackee solid-angle winding number W(point) for closed mesh."""
    a = verts[faces[:, 0]] - point[None, :]
    b = verts[faces[:, 1]] - point[None, :]
    c = verts[faces[:, 2]] - point[None, :]
    la = np.linalg.norm(a, axis=1)
    lb = np.linalg.norm(b, axis=1)
    lc = np.linalg.norm(c, axis=1)
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = (
        la * lb * lc
        + np.einsum("ij,ij->i", a, b) * lc
        + np.einsum("ij,ij->i", b, c) * la
        + np.einsum("ij,ij->i", c, a) * lb
    )
    omega = 2.0 * np.arctan2(num, den)
    return float(np.sum(omega) / (4.0 * math.pi))


# ---------------------------------------------------------------------------
# Dirty CAD Fault Injection (GEO-04 & GEO-06)
# ---------------------------------------------------------------------------

def inject_dirty_faults(
    verts: np.ndarray,
    faces: np.ndarray,
    eps_weld: float = 1e-6,
    eps_stitch: float = 1e-3,
    seed: int = 42,
    inject_slit_cap: bool = True,
    inject_internal_septum: bool = False,
    flip_fraction: float = 0.30,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Inject realistic GEO-04 & GEO-06 faults into a clean mesh."""
    rng = np.random.default_rng(seed)
    v_list = verts.tolist()
    f_list = faces.tolist()
    counts = defaultdict(int)

    # 1. Micro-slit disconnecting an upper cap (z > z_cut) by width 0.4 * eps_stitch
    if inject_slit_cap:
        z_cut = 0.30 * (float(np.max(verts[:, 2])) - float(np.min(verts[:, 2]))) + float(np.min(verts[:, 2])) + 0.20
        cap_idx = []
        body_idx = []
        for fi, (a, b, c) in enumerate(f_list):
            zc = (v_list[a][2] + v_list[b][2] + v_list[c][2]) / 3.0
            if zc > z_cut:
                cap_idx.append(fi)
            else:
                body_idx.append(fi)
        if cap_idx and body_idx:
            # Duplicate vertices belonging to cap and shift them upward by 0.4 * eps_stitch
            # creating an open micro-sliver ribbon separating cap from body!
            cap_vmap: Dict[int, int] = {}
            gap_w = 0.4 * eps_stitch
            for fi in cap_idx:
                tri = f_list[fi]
                new_tri = []
                for vi in tri:
                    if vi not in cap_vmap:
                        p = list(v_list[vi])
                        p[2] += gap_w
                        cap_vmap[vi] = len(v_list)
                        v_list.append(p)
                    new_tri.append(cap_vmap[vi])
                f_list[fi] = new_tri
            counts["slit_cap_faces"] = len(cap_idx)

    # 2. Same-orientation duplicate faces with sub-eps_weld vertex jitter straddling hash planes
    n_same_dup = max(5, len(f_list) // 10)
    dup_targets = rng.choice(len(f_list), size=min(n_same_dup, len(f_list)), replace=False)
    for fi in dup_targets:
        a, b, c = f_list[int(fi)]
        new_tri = []
        for vi in (a, b, c):
            # Jitter by 0.15 * eps_weld; snap original & duplicate to straddle a k*eps_weld plane!
            p = np.array(v_list[vi], dtype=np.float64)
            # Push slightly across an eps_weld grid boundary if near one, else tiny jitter
            p_jit = p + rng.uniform(-0.15 * eps_weld, 0.15 * eps_weld, size=3)
            idx_new = len(v_list)
            v_list.append(p_jit.tolist())
            new_tri.append(idx_new)
        f_list.append(new_tri)
        counts["same_orient_dups"] += 1

    # Explicit hash-plane-straddling vertex pair test on 3 triangles
    for fi in range(min(3, len(f_list))):
        a, b, c = f_list[fi]
        # Snap vertex a slightly below a k*eps_weld plane, create duplicate slightly above!
        pa = np.array(v_list[a], dtype=np.float64)
        plane = np.round(pa / eps_weld) * eps_weld
        v_list[a] = (plane - 0.1 * eps_weld).tolist()
        idx_a2 = len(v_list)
        v_list.append((plane + 0.1 * eps_weld).tolist())
        f_list.append([idx_a2, b, c])
        counts["hash_straddle_dups"] += 1

    # 3. Accidentally flipped exterior duplicates (GEO-06 tricky case!)
    n_opp_ext = min(6, len(f_list) // 15)
    opp_targets = rng.choice(len(faces), size=n_opp_ext, replace=False)
    for fi in opp_targets:
        a, b, c = f_list[int(fi)]
        f_list.append([a, c, b])
        counts["opp_exterior_dups"] += 1

    # 4. Internal shared-interface septum (paired opposite-orientation internal wall on original clean ring)
    if inject_internal_septum:
        va_orig = np.array(verts)
        ring_mask = (np.abs(va_orig[:, 2]) < 1e-6) & (np.hypot(va_orig[:, 0], va_orig[:, 1]) < 0.40)
        ring_ids = np.nonzero(ring_mask)[0]
        if len(ring_ids) >= 3:
            angles = np.arctan2(va_orig[ring_ids, 1], va_orig[ring_ids, 0])
            order = ring_ids[np.argsort(angles)]
            c_idx = len(v_list)
            v_list.append([0.0, 0.0, 0.0])
            for k in range(len(order)):
                u = int(order[k])
                w = int(order[(k + 1) % len(order)])
                # Two coincident opposite-orientation faces forming internal baffle
                f_list.append([c_idx, u, w])
                f_list.append([c_idx, w, u])
                counts["internal_septum_pairs"] += 1

    # 5. Dangling non-manifold fin triangles (degree-3 edge + degree-1 edges)
    n_fins = 6
    for fi in range(min(n_fins, len(faces))):
        a, b, c = f_list[fi]
        pa, pb, pc = np.array(v_list[a]), np.array(v_list[b]), np.array(v_list[c])
        nrm = np.cross(pb - pa, pc - pa)
        nrm_l = np.linalg.norm(nrm)
        if nrm_l > 1e-12:
            fin_tip = 0.5 * (pa + pb) + 0.08 * (nrm / nrm_l)
            tip_idx = len(v_list)
            v_list.append(fin_tip.tolist())
            f_list.append([a, b, tip_idx])
            counts["dangling_fins"] += 1

    # 6. Random orientation flips (GEO-04)
    n_flip = int(flip_fraction * len(f_list))
    flip_ids = rng.choice(len(f_list), size=n_flip, replace=False)
    for fi in flip_ids:
        a, b, c = f_list[int(fi)]
        f_list[int(fi)] = [a, c, b]
        counts["random_flips"] += 1

    return np.array(v_list, dtype=np.float64), np.array(f_list, dtype=np.int64), dict(counts)


# ---------------------------------------------------------------------------
# Pipeline A: Literal (Naive) Theorem 2 Implementation — Demonstrating Failures
# ---------------------------------------------------------------------------

def heal_naive_literal_t2(
    verts: np.ndarray,
    faces: np.ndarray,
    eps_weld: float = 1e-6,
    eps_stitch: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Literal Theorem 2 steps:
      1. Naive floor-grid hash welding + blind cancellation of opposite-orientation duplicates
      2. Dual-edge BFS + positive signed-volume on EVERY component (BEFORE gap-bridging!)
      3. Gap bridging AFTER orientation (and NO fin pruning!)
    """
    # Step 1a: Naive floor-grid hashing (breaks on k*eps_weld plane straddlers!)
    keys = np.floor(verts / eps_weld).astype(np.int64)
    unique_map: Dict[Tuple[int, int, int], int] = {}
    v_new = []
    remap = np.zeros(len(verts), dtype=np.int64)
    for i, k in enumerate(map(tuple, keys)):
        if k not in unique_map:
            unique_map[k] = len(v_new)
            v_new.append(verts[i])
        remap[i] = unique_map[k]
    v_arr = np.array(v_new, dtype=np.float64)

    # Step 1b: Blind deduplication (deletes BOTH opposite-orientation duplicates!)
    f_groups: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = defaultdict(list)
    for a, b, c in remap[faces]:
        a, b, c = int(a), int(b), int(c)
        if a == b or b == c or c == a:
            continue
        f_groups[tuple(sorted((a, b, c)))].append((a, b, c))

    f_kept = []
    for key, tris in f_groups.items():
        # Check parity of orientations relative to canonical (k0, k1, k2)
        k0, k1, k2 = key
        pos = []
        neg = []
        for t in tris:
            if t in ((k0, k1, k2), (k1, k2, k0), (k2, k0, k1)):
                pos.append(t)
            else:
                neg.append(t)
        if pos and neg:
            # Blind opposite-orientation cancellation! Punches holes on flipped exterior dups!
            continue
        f_kept.append(pos[0] if pos else neg[0])
    f_arr = np.array(f_kept, dtype=np.int64)

    # Step 2 (WRONG ORDER: BEFORE gap bridging!): Dual-edge BFS + positive signed volume
    f_arr = _orient_components_bfs_positive_vol(v_arr, f_arr)

    # Step 3: Attempt to stitch boundary loops <= eps_stitch AFTER orientation
    v_arr, f_arr = _stitch_slit_loops_zipper(v_arr, f_arr, eps_stitch=eps_stitch, reorient_after=False)
    return v_arr, f_arr


def _orient_components_bfs_positive_vol(
    verts: np.ndarray, faces: np.ndarray, centered: bool = False
) -> np.ndarray:
    """Dual-edge BFS orientation + enforce positive signed volume per connected component."""
    if len(faces) == 0:
        return faces
    f_out = faces.copy()
    edge_to_tris: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(f_out):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_to_tris[(min(u, v), max(u, v))].append(fi)

    visited = np.zeros(len(f_out), dtype=bool)
    for start in range(len(f_out)):
        if visited[start]:
            continue
        comp = [start]
        visited[start] = True
        q = deque([start])
        while q:
            fi = q.popleft()
            a, b, c = int(f_out[fi, 0]), int(f_out[fi, 1]), int(f_out[fi, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                ekey = (min(u, v), max(u, v))
                nbrs = edge_to_tris[ekey]
                if len(nbrs) != 2:
                    continue
                nb = nbrs[0] if nbrs[1] == fi else nbrs[1]
                if visited[nb]:
                    continue
                # Neighbor should traverse edge in opposite direction (v, u)
                na, nbv, nc = int(f_out[nb, 0]), int(f_out[nb, 1]), int(f_out[nb, 2])
                nb_edges = ((na, nbv), (nbv, nc), (nc, na))
                if (u, v) in nb_edges:
                    f_out[nb] = [na, nc, nbv]
                visited[nb] = True
                comp.append(nb)
                q.append(nb)
        if centered:
            c_pts = verts[np.unique(f_out[comp])]
            c_center = np.mean(c_pts, axis=0)
            vol_cmp = signed_volume(verts - c_center[None, :], f_out[comp])
        else:
            vol_cmp = signed_volume(verts, f_out[comp])
        if vol_cmp < 0.0:
            f_out[comp] = f_out[comp][:, [0, 2, 1]]
    return f_out


def _stitch_slit_loops_zipper(
    verts: np.ndarray, faces: np.ndarray, eps_stitch: float, reorient_after: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Close micro-slit gaps of width <= eps_stitch by pairing opposing boundary vertices
    within eps_stitch and welding/bridging them cleanly.
    """
    if len(faces) == 0:
        return verts, faces
    # Find boundary (degree-1) undirected edges
    undir: Dict[Tuple[int, int], int] = defaultdict(int)
    for a, b, c in faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            undir[(min(u, v), max(u, v))] += 1
    b_edges = [e for e, cnt in undir.items() if cnt == 1]
    if not b_edges:
        return verts, faces

    b_verts = sorted({u for e in b_edges for u in e})
    if len(b_verts) < 2:
        return verts, faces

    # Pair opposing boundary vertices within eps_stitch using KD-tree (union-find welding across micro-slit)
    # Only merge boundary vertices that do NOT already share a triangle, are separated by >= 3 hops
    # along the boundary graph (or lie on distinct boundary loops), and have parallel boundary tangents
    # (|t_u . t_v| > 0.5, invariant to unoriented GEO-04 flips before Step 4!).
    tri_adj: Dict[int, Set[int]] = defaultdict(set)
    b_dir_edges: Dict[int, List[np.ndarray]] = defaultdict(list)
    b_graph: Dict[int, Set[int]] = defaultdict(set)
    b_edge_set = set(b_edges)
    for u_e, v_e in b_edges:
        b_graph[u_e].add(v_e)
        b_graph[v_e].add(u_e)
    for a, b, c in faces:
        a, b, c = int(a), int(b), int(c)
        tri_adj[a].update((b, c))
        tri_adj[b].update((a, c))
        tri_adj[c].update((a, b))
        for u, v in ((a, b), (b, c), (c, a)):
            if (min(u, v), max(u, v)) in b_edge_set:
                vec = verts[v] - verts[u]
                nrm = float(np.linalg.norm(vec))
                if nrm > 1e-15:
                    t_hat = vec / nrm
                    b_dir_edges[u].append(t_hat)
                    b_dir_edges[v].append(t_hat)

    bv_arr = np.array(b_verts, dtype=np.int64)
    tree = cKDTree(verts[bv_arr])
    pairs = tree.query_pairs(r=eps_stitch)

    def _within_2_boundary_hops(u0: int, v0: int) -> bool:
        for n1 in b_graph[u0]:
            if n1 == v0:
                return True
            if v0 in b_graph[n1]:
                return True
        return False

    # Sort pairs by distance for deterministic greedy union
    pair_list = []
    for i, j in pairs:
        u, v = int(bv_arr[i]), int(bv_arr[j])
        if v not in tri_adj[u]:
            # Parallel tangent check (orientation-agnostic because Step 3 precedes Step 4!)
            para_ok = True
            if b_dir_edges[u] and b_dir_edges[v]:
                max_abs_dot = max(abs(float(np.dot(tu, tv))) for tu in b_dir_edges[u] for tv in b_dir_edges[v])
                para_ok = max_abs_dot > 0.5
            if para_ok:
                d = float(np.linalg.norm(verts[u] - verts[v]))
                pair_list.append((d, min(u, v), max(u, v)))
    pair_list.sort()

    parent = list(range(len(verts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merged = set()
    for d, u, v in pair_list:
        ru, rv = find(u), find(v)
        if ru != rv and u not in merged and v not in merged:
            # Merge to midpoint (moves each side by <= 0.5*eps_stitch <= 0.05*tau_geom)
            lo, hi = min(ru, rv), max(ru, rv)
            parent[hi] = lo
            merged.add(u)
            merged.add(v)

    # Fallback (R2-MAJ-4): if an unmatched deg==1 slit vertex sits within eps_stitch of a
    # body+septum seam edge (whose degree>=2 masked it from b_verts), stitch u to the nearest
    # non-triangle-adjacent parallel-edge vertex v so Step 4 sees and removes the septum cleanly.
    unmatched_b = [int(u) for u in bv_arr if int(u) not in merged]
    if unmatched_b:
        all_tree = cKDTree(verts)
        all_dir_edges: Dict[int, List[np.ndarray]] = defaultdict(list)
        for a, b, c in faces:
            for x0, x1 in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                vec = verts[x1] - verts[x0]
                nrm = float(np.linalg.norm(vec))
                if nrm > 1e-15:
                    th = vec / nrm
                    all_dir_edges[x0].append(th)
                    all_dir_edges[x1].append(th)
        fb_pairs = []
        for u in unmatched_b:
            for v in all_tree.query_ball_point(verts[u], r=eps_stitch):
                v = int(v)
                if v == u or v in tri_adj[u]:
                    continue
                if b_dir_edges[u] and all_dir_edges[v]:
                    if max(abs(float(np.dot(tu, tv))) for tu in b_dir_edges[u] for tv in all_dir_edges[v]) <= 0.5:
                        continue
                fb_pairs.append((float(np.linalg.norm(verts[u] - verts[v])), u, v))
        fb_pairs.sort()
        for _, u, v in fb_pairs:
            ru, rv = find(u), find(v)
            if ru != rv and u not in merged and v not in merged:
                parent[max(ru, rv)] = min(ru, rv)
                merged.add(u)
                merged.add(v)

    # Compact vertices & average merged positions
    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(verts)):
        groups[find(i)].append(i)
    new_verts = []
    remap = np.zeros(len(verts), dtype=np.int64)
    for root in sorted(groups.keys()):
        idx = len(new_verts)
        new_verts.append(np.mean(verts[groups[root]], axis=0))
        for old in groups[root]:
            remap[old] = idx
    v_new = np.array(new_verts, dtype=np.float64)
    f_new = []
    for a, b, c in remap[faces]:
        a, b, c = int(a), int(b), int(c)
        if a != b and b != c and c != a:
            f_new.append((a, b, c))
    f_arr = np.array(f_new, dtype=np.int64)
    return v_new, f_arr


# ---------------------------------------------------------------------------
# Pipeline B: Repaired Deterministic Certified Theorem 2 Pipeline
# ---------------------------------------------------------------------------

def heal_certified_t2(
    verts: np.ndarray,
    faces: np.ndarray,
    eps_weld: float = 1e-6,
    eps_stitch: float = 1e-3,
    snap_planes: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Deterministic 5-step surface healing before per-cell clipping:
      Step 1: KD-tree eps_weld ball union-find vertex welding + degenerate culling
      Step 2: Manifold-aware face deduplication (keep 1 on same-orient dup; on opposite
              pairs, cancel both iff perimeter is internal septum, keep 1 if exterior face!)
      Step 3: Iterative dangling non-manifold fin pruning
      Step 4: Micro-slit boundary stitching (BEFORE orientation!)
      Step 5: Dual-edge BFS orientation + Containment-Parity Nesting Depth (exact solid angle)
    """
    log: Dict[str, int] = {}

    # Step 1: Deterministic KD-tree eps_weld union-find welding (no hash-plane misses!)
    tree = cKDTree(verts)
    pairs = tree.query_pairs(r=eps_weld)
    parent = list(range(len(verts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in sorted(pairs):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(verts)):
        groups[find(i)].append(i)
    v_welded = []
    remap = np.zeros(len(verts), dtype=np.int64)
    for root in sorted(groups.keys()):
        idx = len(v_welded)
        pts_c = verts[groups[root]]
        pos = np.mean(pts_c, axis=0)
        # Plane-preserving snap (MOD-3a): if multiple vertices in a cluster share an exact
        # coordinate (or lie within eps_weld of a clean plane), keep the exact mode/clean value
        if snap_planes and len(pts_c) >= 2:
            for ax in range(3):
                vals_ax = pts_c[:, ax]
                if np.max(vals_ax) - np.min(vals_ax) <= 2.5 * eps_weld:
                    # Check if any value appears >= 2 times or is exact 0.0 within 2*eps_weld
                    uniq, cnts = np.unique(np.round(vals_ax, 13), return_counts=True)
                    best_i = int(np.argmax(cnts))
                    if cnts[best_i] >= 2:
                        pos[ax] = float(uniq[best_i])
                    elif abs(pos[ax]) <= 2.5 * eps_weld:
                        pos[ax] = 0.0
        v_welded.append(pos)
        for old in groups[root]:
            remap[old] = idx
    v_arr = np.array(v_welded, dtype=np.float64)
    log["welded_verts"] = len(verts) - len(v_arr)

    # Remap & cull degenerate faces
    f_groups: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = defaultdict(list)
    n_degen = 0
    for a, b, c in remap[faces]:
        a, b, c = int(a), int(b), int(c)
        if a == b or b == c or c == a:
            n_degen += 1
            continue
        area = 0.5 * float(np.linalg.norm(np.cross(v_arr[b] - v_arr[a], v_arr[c] - v_arr[a])))
        if area < 1e-14:
            n_degen += 1
            continue
        f_groups[tuple(sorted((a, b, c)))].append((a, b, c))
    log["culled_degenerate"] = n_degen

    # Step 2a: Collapse ALL coincident duplicate faces (both same- and opposite-orientation)
    # to a single representative first! Because random GEO-04 flips turn half of an internal
    # septum's opposite pairs into same-orientation pairs, classifying septa by orientation
    # alone fails; instead, we prune dangling fins first and then identify internal septa
    # purely topologically as interior sheets bounded strictly by degree>=3 seam loops!
    unique_reps: List[Tuple[int, int, int]] = []
    n_dups_collapsed = 0
    for key, tris in sorted(f_groups.items()):
        unique_reps.append(tris[0])
        n_dups_collapsed += len(tris) - 1

    # Step 2b: Initial duplicate collapse + iterative dangling fin pruning
    active_f = list(unique_reps)

    def _peel_fins(tris: List[Tuple[int, int, int]]) -> Tuple[List[Tuple[int, int, int]], int]:
        """Peel both single-triangle fins and arbitrary multi-triangle deg==2-connected fin patches
        that contain >=1 free boundary (deg==1) edge and meet the body solely along deg>=3 seams
        whose residual degree after removing the fin patch stays >= 2 ([F2] fix).
        """
        cur_f = list(tris)
        peeled = 0
        while True:
            ecnt: Dict[Tuple[int, int], List[int]] = defaultdict(list)
            for fi, (a, b, c) in enumerate(cur_f):
                for u, v in ((a, b), (b, c), (c, a)):
                    ecnt[(min(u, v), max(u, v))].append(fi)
            vis = [False] * len(cur_f)
            remove_set: Set[int] = set()
            for start in range(len(cur_f)):
                if vis[start]:
                    continue
                comp = [start]
                vis[start] = True
                q = deque([start])
                while q:
                    ci = q.popleft()
                    a, b, c = cur_f[ci]
                    for u, v in ((a, b), (b, c), (c, a)):
                        nbrs = ecnt[(min(u, v), max(u, v))]
                        if len(nbrs) == 2:
                            nb = nbrs[0] if nbrs[1] == ci else nbrs[1]
                            if not vis[nb]:
                                vis[nb] = True
                                comp.append(nb)
                                q.append(nb)
                comp_set = set(comp)
                has_free = False
                seams = set()
                for fi in comp:
                    a, b, c = cur_f[fi]
                    for u, v in ((a, b), (b, c), (c, a)):
                        ek = (min(u, v), max(u, v))
                        d = len(ecnt[ek])
                        if d == 1:
                            has_free = True
                        elif d >= 3:
                            seams.add(ek)
                if has_free and seams and all(
                    len([x for x in ecnt[ek] if x not in comp_set]) >= 2 for ek in seams
                ):
                    remove_set.update(comp_set)
            if not remove_set:
                break
            peeled += len(remove_set)
            cur_f = [cur_f[i] for i in range(len(cur_f)) if i not in remove_set]
        return cur_f, peeled

    def _dedup_reps(v_cur: np.ndarray, tris: List[Tuple[int, int, int]]) -> Tuple[List[Tuple[int, int, int]], int]:
        fg: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = defaultdict(list)
        for a, b, c in tris:
            if a == b or b == c or c == a:
                continue
            area = 0.5 * float(np.linalg.norm(np.cross(v_cur[b] - v_cur[a], v_cur[c] - v_cur[a])))
            if area < 1e-14:
                continue
            fg[tuple(sorted((a, b, c)))].append((a, b, c))
        reps = []
        dups = 0
        for _, grp in sorted(fg.items()):
            reps.append(grp[0])
            dups += len(grp) - 1
        return reps, dups

    # Step 2b (FATAL-5 fix): Zipper-stitch micro-slits FIRST (before multi-triangle fin pruning!)
    # so slit-bordered solid sub-bodies are closed onto deg>=3 seams before peeling open fins;
    # then peel single- and multi-triangle dangling fin patches and clean any exposed slits.
    f_arr = np.array(active_f, dtype=np.int64)
    v_arr, f_arr = _stitch_slit_loops_zipper(v_arr, f_arr, eps_stitch=eps_stitch, reorient_after=False)
    active_f = [(int(a), int(b), int(c)) for a, b, c in f_arr]
    active_f, n_dups_post = _dedup_reps(v_arr, active_f)
    n_dups_collapsed += n_dups_post
    active_f, n_fins_pruned = _peel_fins(active_f)
    # Re-stitch once if peeling revealed any residual open slit edge
    ecnt_chk: Dict[Tuple[int, int], int] = defaultdict(int)
    for a, b, c in active_f:
        for u, v in ((a, b), (b, c), (c, a)):
            ecnt_chk[(min(u, v), max(u, v))] += 1
    if any(cnt == 1 for cnt in ecnt_chk.values()):
        v_arr, f_arr = _stitch_slit_loops_zipper(
            v_arr, np.array(active_f, dtype=np.int64), eps_stitch=eps_stitch, reorient_after=False
        )
        active_f = [(int(a), int(b), int(c)) for a, b, c in f_arr]
        active_f, n_dups_post2 = _dedup_reps(v_arr, active_f)
        n_dups_collapsed += n_dups_post2
        active_f, n_fins_post2 = _peel_fins(active_f)
        n_fins_pruned += n_fins_post2
    log["fins_pruned"] = n_fins_pruned

    # Step 4 (FATAL-3 & FATAL-4 fixes): Iterative arbitrary-genus internal septum removal
    # (a) Require non-empty sheet boundary (spares closed nested cavities touching along seams, FATAL-4);
    # (b) Evaluate solid-angle winding ONLY against seam-connected remaining components rem_seam_comp
    #     in locally shifted coordinates (spares inner cavity walls on hollow shells, FATAL-3).
    n_septum_removed = 0
    while True:
        ecnt_s: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for fi, (a, b, c) in enumerate(active_f):
            for u, v in ((a, b), (b, c), (c, a)):
                ecnt_s[(min(u, v), max(u, v))].append(fi)
        if not any(len(v) >= 3 for v in ecnt_s.values()):
            break
        vis_s = [False] * len(active_f)
        sheets: List[List[int]] = []
        for s_i in range(len(active_f)):
            if vis_s[s_i]:
                continue
            sheet = [s_i]
            vis_s[s_i] = True
            q = deque([s_i])
            while q:
                ci = q.popleft()
                a, b, c = active_f[ci]
                for u, v in ((a, b), (b, c), (c, a)):
                    nbrs = ecnt_s[(min(u, v), max(u, v))]
                    if len(nbrs) == 2:
                        nb = nbrs[0] if nbrs[1] == ci else nbrs[1]
                        if not vis_s[nb]:
                            vis_s[nb] = True
                            sheet.append(nb)
                            q.append(nb)
            sheets.append(sheet)

        cands: List[Tuple[Tuple[int, int, int], List[int], Set[int], Set[Tuple[int, int]], List[Tuple[int, int, int]]]] = []
        for sh in sorted(sheets, key=len):
            sh_set = set(sh)
            sh_ecnt: Dict[Tuple[int, int], int] = defaultdict(int)
            seam_edges = set()
            has_open = False
            for fi in sh:
                a, b, c = active_f[fi]
                for u, v in ((a, b), (b, c), (c, a)):
                    ek = (min(u, v), max(u, v))
                    sh_ecnt[ek] += 1
                    d = len(ecnt_s[ek])
                    if d == 1:
                        has_open = True
                    elif d >= 3:
                        seam_edges.add(ek)
            # An internal septum must be an OPEN sheet bounded by non-manifold seam edges
            sheet_boundary_edges = {ek for ek, c in sh_ecnt.items() if c == 1}
            if has_open or not seam_edges or not sheet_boundary_edges:
                continue
            if all(len([x for x in ecnt_s[ek] if x not in sh_set]) >= 2 for ek in seam_edges):
                rem_list = [active_f[i] for i in range(len(active_f)) if i not in sh_set]
                if not rem_list:
                    continue
                rem_ecnt: Dict[Tuple[int, int], int] = defaultdict(int)
                for ra, rb, rc in rem_list:
                    for ru, rv in ((ra, rb), (rb, rc), (rc, ra)):
                        rem_ecnt[(min(ru, rv), max(ru, rv))] += 1
                n_rem_seams = sum(1 for c_rem in rem_ecnt.values() if c_rem >= 3)
                cands.append(((n_rem_seams, -len(seam_edges), len(sh)), sh, sh_set, seam_edges, rem_list))

        removed_any = False
        for _, sh, sh_set, seam_edges, rem_list in sorted(cands, key=lambda item: item[0]):
            seam_verts = {u for ek in seam_edges for u in ek}
            v_to_rem: Dict[int, List[int]] = defaultdict(list)
            for rfi, (ra, rb, rc) in enumerate(rem_list):
                for rv in (ra, rb, rc):
                    v_to_rem[rv].append(rfi)
            rem_vis = [False] * len(rem_list)
            rem_q = deque()
            for sv in seam_verts:
                for rfi in v_to_rem[sv]:
                    if not rem_vis[rfi]:
                        rem_vis[rfi] = True
                        rem_q.append(rfi)
            while rem_q:
                cur_r = rem_q.popleft()
                for rv in rem_list[cur_r]:
                    for nfi in v_to_rem[rv]:
                        if not rem_vis[nfi]:
                            rem_vis[nfi] = True
                            rem_q.append(nfi)
            rem_seam_faces = np.array(
                [rem_list[i] for i in range(len(rem_list)) if rem_vis[i]], dtype=np.int64
            )
            if len(rem_seam_faces) == 0:
                continue
            rem_oriented = _orient_components_bfs_positive_vol(v_arr, rem_seam_faces, centered=True)
            fi_best = min(sh, key=lambda fi: len(set(active_f[fi]) & seam_verts))
            p_test = np.mean(v_arr[list(active_f[fi_best])], axis=0)
            w_val = generalized_winding_number(
                np.zeros(3, dtype=np.float64), v_arr - p_test[None, :], rem_oriented
            )
            if abs(w_val) > 0.5:
                active_f = rem_list
                n_septum_removed += len(sh)
                removed_any = True
                break
        if not removed_any:
            break

    # Post-Step-4 slit re-stitch if septum removal exposed any deg-1 edges (Alg 1 Step 4)
    if active_f:
        ecnt_post: Dict[Tuple[int, int], int] = defaultdict(int)
        for a, b, c in active_f:
            for u, v in ((a, b), (b, c), (c, a)):
                ecnt_post[(min(u, v), max(u, v))] += 1
        if any(cnt == 1 for cnt in ecnt_post.values()):
            v_arr, f_arr = _stitch_slit_loops_zipper(
                v_arr, np.array(active_f, dtype=np.int64), eps_stitch=eps_stitch, reorient_after=False
            )
            active_f = [(int(a), int(b), int(c)) for a, b, c in f_arr]
            active_f, n_dups_post3 = _dedup_reps(v_arr, active_f)
            n_dups_collapsed += n_dups_post3
            active_f, n_fins_post3 = _peel_fins(active_f)
            n_fins_pruned += n_fins_post3

    log["fins_pruned"] = n_fins_pruned
    log["dups_collapsed"] = n_dups_collapsed
    log["septum_faces_removed"] = n_septum_removed
    f_arr = np.array(active_f, dtype=np.int64)

    # Step 5: Dual-edge BFS orientation (centroid-shifted signed volume, MAJOR-2) + Nesting Depth
    edge_to_tris: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(f_arr):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_to_tris[(min(u, v), max(u, v))].append(fi)

    visited = np.zeros(len(f_arr), dtype=bool)
    components: List[List[int]] = []
    for start in range(len(f_arr)):
        if visited[start]:
            continue
        comp = [start]
        visited[start] = True
        q = deque([start])
        while q:
            fi = q.popleft()
            a, b, c = int(f_arr[fi, 0]), int(f_arr[fi, 1]), int(f_arr[fi, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                nbrs = edge_to_tris[(min(u, v), max(u, v))]
                if len(nbrs) != 2:
                    continue
                nb = nbrs[0] if nbrs[1] == fi else nbrs[1]
                if visited[nb]:
                    continue
                na, nbv, nc = int(f_arr[nb, 0]), int(f_arr[nb, 1]), int(f_arr[nb, 2])
                if (u, v) in ((na, nbv), (nbv, nc), (nc, na)):
                    f_arr[nb] = [na, nc, nbv]
                visited[nb] = True
                comp.append(nb)
                q.append(nb)
        # Normalize every closed component to POSITIVE signed volume using centroid shift (MAJOR-2)
        c_verts = np.unique(f_arr[comp].ravel())
        v_shift = v_arr - np.mean(v_arr[c_verts], axis=0, keepdims=True)
        if signed_volume(v_shift, f_arr[comp]) < 0.0:
            f_arr[comp] = f_arr[comp][:, [0, 2, 1]]
        components.append(comp)

    # Compute nesting depth d(C_k) using exact solid-angle generalized winding number
    # Flip component iff nesting depth is ODD (interior cavity!)
    n_cavities_flipped = 0
    comp_faces = [f_arr[c] for c in components]
    for k, comp in enumerate(components):
        f0 = comp_faces[k][0]
        p_sample = np.mean(v_arr[f0], axis=0)
        v_rel = v_arr - p_sample[None, :]
        p_zero = np.zeros(3, dtype=np.float64)
        depth = 0
        for j, other_f in enumerate(comp_faces):
            if j == k:
                continue
            w = generalized_winding_number(p_zero, v_rel, other_f)
            if abs(w) > 0.5:
                depth += 1
        if depth % 2 == 1:
            f_arr[comp] = f_arr[comp][:, [0, 2, 1]]
            n_cavities_flipped += 1
    log["n_components"] = len(components)
    log["cavities_flipped"] = n_cavities_flipped

    return v_arr, f_arr, log


# ---------------------------------------------------------------------------
# Step 6: Exact Per-Cell 3D Box Clipping + 2D Grid-Face Capping (CellPiecePolyhedron)
# ---------------------------------------------------------------------------

def _clip_polygon_halfspace(poly: List[np.ndarray], axis: int, bound: float, keep_ge: bool) -> List[np.ndarray]:
    """Exact Sutherland-Hodgman clipping of a 3D convex polygon against x[axis] >= bound (or <= bound)."""
    if not poly:
        return []
    out: List[np.ndarray] = []
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        d1 = (p1[axis] - bound) if keep_ge else (bound - p1[axis])
        d2 = (p2[axis] - bound) if keep_ge else (bound - p2[axis])
        in1 = d1 >= 0.0
        in2 = d2 >= 0.0
        if in1 and in2:
            out.append(p2)
        elif in1 and not in2:
            t = d1 / (d1 - d2)
            p_int = p1 + t * (p2 - p1)
            p_int[axis] = bound
            out.append(p_int)
        elif not in1 and in2:
            t = d1 / (d1 - d2)
            p_int = p1 + t * (p2 - p1)
            p_int[axis] = bound
            out.append(p_int)
            out.append(p2)
    return out


def clip_mesh_to_box_watertight(
    verts: np.ndarray,
    faces: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> Tuple[List[np.ndarray], float, float, float]:
    """Clip a closed oriented 3D surface mesh to Cartesian box K = [bmin, bmax] and
    cap the 6 grid faces F with exact 2D footprint polygons P(K, F) = Omega cap F,
    returning:
      - list of oriented boundary polygons (each shape (m, 3))
      - Gauss divergence residual in CELL-LOCAL shifted coordinates
      - Gauss divergence residual in GLOBAL coordinates
      - exact volume of K cap Omega via Divergence Theorem (1/3) sum int x_loc . n dS
    """
    center = 0.5 * (bmin + bmax)
    # 1. Clip all triangles of M against the 6 box planes -> physical boundary patches inside K
    cell_polys: List[np.ndarray] = []
    # Also collect oriented boundary edges on each of the 6 faces for 2D capping!
    # Face spec: (axis, bound, keep_ge_inside_box, outward_normal, u_axis, v_axis)
    # Choose (u_axis, v_axis) so (e_u x e_v) = outward_normal of box face!
    face_specs = [
        (0, bmin[0], True,  np.array([-1.0, 0.0, 0.0]), 2, 1),  # x = x0: e_z x e_y = (-1,0,0)
        (0, bmax[0], False, np.array([+1.0, 0.0, 0.0]), 1, 2),  # x = x1: e_y x e_z = (+1,0,0)
        (1, bmin[1], True,  np.array([0.0, -1.0, 0.0]), 0, 2),  # y = y0: e_x x e_z = (0,-1,0)
        (1, bmax[1], False, np.array([0.0, +1.0, 0.0]), 2, 0),  # y = y1: e_z x e_x = (0,+1,0)
        (2, bmin[2], True,  np.array([0.0, 0.0, -1.0]), 1, 0),  # z = z0: e_y x e_x = (0,0,-1)
        (2, bmax[2], False, np.array([0.0, 0.0, +1.0]), 0, 1),  # z = z1: e_x x e_y = (0,0,+1)
    ]

    # Collect oriented 2D boundary segments on each grid face directly from clipped physical polygons!
    # By Stokes' theorem on the closed surface M cap K:
    # The oriented boundary d(M cap K) lying on face F equals -d(P(K, F)) (opposite orientation),
    # EXCEPT where P(K, F) touches the 4 perimeter edges of the face square F!
    face_cut_segs: List[List[Tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(6)]
    tol_f = 1e-11 * float(np.max(bmax - bmin))

    # Bounding-box quick cull of triangles
    tri_v = verts[faces]  # (nt, 3, 3)
    tmin = np.min(tri_v, axis=1)
    tmax = np.max(tri_v, axis=1)
    cand = np.nonzero(np.all(tmax >= bmin[None, :] - tol_f, axis=1) & np.all(tmin <= bmax[None, :] + tol_f, axis=1))[0]

    for fi in cand:
        poly = [tri_v[fi, 0].copy(), tri_v[fi, 1].copy(), tri_v[fi, 2].copy()]
        for axis, bound, keep_ge, _, _, _ in face_specs:
            poly = _clip_polygon_halfspace(poly, axis, bound, keep_ge)
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue
        arr = np.array(poly, dtype=np.float64)
        # Check non-zero area
        nvec = np.zeros(3)
        for k in range(1, len(arr) - 1):
            nvec += 0.5 * np.cross(arr[k] - arr[0], arr[k + 1] - arr[0])
        if np.linalg.norm(nvec) < 1e-16:
            continue
        # Exclude triangles strictly coplanar with any box face F from interior cell_polys:
        # their area on F is accounted for exactly once (on the solid side only!) by the 2D face cap!
        is_coplanar_with_box_face = False
        for axis, bound, _, _, _, _ in face_specs:
            if np.all(np.abs(arr[:, axis] - bound) <= tol_f):
                is_coplanar_with_box_face = True
                break
        if is_coplanar_with_box_face:
            continue
        cell_polys.append(arr)

        # Record any polygon edge lying on a box face F:
        # Since poly is oriented with outward normal of M, its boundary edge (p -> q) on F
        # must be REVERSED (q -> p) to form the CCW boundary of the cap P(K, F) on F!
        m = len(arr)
        for k in range(m):
            p = arr[k]
            q = arr[(k + 1) % m]
            if np.linalg.norm(q - p) < 1e-13:
                continue
            for f_id, (axis, bound, _, _, _, _) in enumerate(face_specs):
                if abs(p[axis] - bound) <= tol_f and abs(q[axis] - bound) <= tol_f:
                    # Reversed edge (q -> p) is oriented along dP(K, F)
                    face_cut_segs[f_id].append((q.copy(), p.copy()))

    # 2. Exact 2D face cap area & flux on each of the 6 grid faces F!
    # KEY GEOMETRIC IDENTITY (Green's Theorem in 2D on planar face F!):
    # For a planar polygon P(K, F) lying on face F (constant outward normal n_F),
    # we do NOT even need triangulation to get EXACT area A_F = int_{P(K,F)} dS!
    # The oriented boundary dP(K, F) consists of:
    #   (i) the cut segments face_cut_segs[f_id] (already oriented CCW around P(K, F)!), PLUS
    #   (ii) the sub-intervals of the 4 square perimeter edges of F that lie INSIDE Omega!
    # Using exact 1D event splitting along the 4 perimeter edges of F (testing midpoints via
    # exact 3D winding number W(mid) > 0.5), we get the EXACT closed oriented loop dP(K, F),
    # hence EXACT cap area A_F = (1/2) sum_{(a,b) in dP} (a_u b_v - a_v b_u) to machine precision!
    cap_area_vecs_loc = np.zeros(3, dtype=np.float64)
    cap_vol_contrib = 0.0
    face_areas = np.zeros(6, dtype=np.float64)

    for f_id, (axis, bound, _, n_out, u_ax, v_ax) in enumerate(face_specs):
        u0, u1 = float(bmin[u_ax]), float(bmax[u_ax])
        v0, v1 = float(bmin[v_ax]), float(bmax[v_ax])
        # Build 4 CCW perimeter edges of square F in (u, v) plane:
        # Bottom: (u0,v0)->(u1,v0), Right: (u1,v0)->(u1,v1), Top: (u1,v1)->(u0,v1), Left: (u0,v1)->(u0,v0)
        sq_corners_2d = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        all_segs_2d: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []

        # Collect cut endpoints lying on each of the 4 square edges to split them cleanly
        edge_splits: List[List[float]] = [[0.0, 1.0] for _ in range(4)]
        for p3, q3 in face_cut_segs[f_id]:
            pu, pv = float(p3[u_ax]), float(p3[v_ax])
            qu, qv = float(q3[u_ax]), float(q3[v_ax])
            all_segs_2d.append(((pu, pv), (qu, qv)))
            for pt_u, pt_v in ((pu, pv), (qu, qv)):
                if abs(pt_v - v0) <= tol_f:
                    edge_splits[0].append(np.clip((pt_u - u0) / (u1 - u0), 0.0, 1.0))
                if abs(pt_u - u1) <= tol_f:
                    edge_splits[1].append(np.clip((pt_v - v0) / (v1 - v0), 0.0, 1.0))
                if abs(pt_v - v1) <= tol_f:
                    edge_splits[2].append(np.clip((u1 - pt_u) / (u1 - u0), 0.0, 1.0))
                if abs(pt_u - u0) <= tol_f:
                    edge_splits[3].append(np.clip((v1 - pt_v) / (v1 - v0), 0.0, 1.0))

        # Test each sub-segment along the 4 perimeter edges with exact 3D winding number
        for e_id in range(4):
            a2 = sq_corners_2d[e_id]
            b2 = sq_corners_2d[(e_id + 1) % 4]
            ts = sorted(edge_splits[e_id])
            ut = [ts[0]]
            for t in ts[1:]:
                if t - ut[-1] > 1e-11:
                    ut.append(t)
            for k in range(len(ut) - 1):
                tm = 0.5 * (ut[k] + ut[k + 1])
                mu = a2[0] + tm * (b2[0] - a2[0])
                mv = a2[1] + tm * (b2[1] - a2[1])
                # Push infinitesimally inward (1e-11 * h, smaller than any mesh jitter) into face & box
                h_face = max(u1 - u0, v1 - v0)
                inward_u = mu + 1e-11 * (0.5 * (u0 + u1) - mu)
                inward_v = mv + 1e-11 * (0.5 * (v0 + v1) - mv)
                p_test = np.zeros(3, dtype=np.float64)
                p_test[axis] = bound - 1e-11 * n_out[axis] * h_face
                p_test[u_ax] = inward_u
                p_test[v_ax] = inward_v
                if generalized_winding_number(p_test, verts, faces) > 0.5:
                    s0 = (a2[0] + ut[k] * (b2[0] - a2[0]), a2[1] + ut[k] * (b2[1] - a2[1]))
                    s1 = (a2[0] + ut[k + 1] * (b2[0] - a2[0]), a2[1] + ut[k + 1] * (b2[1] - a2[1]))
                    all_segs_2d.append((s0, s1))

        # Green's theorem in shifted 2D coordinates (u - u_c, v - v_c) for machine precision
        uc = 0.5 * (u0 + u1)
        vc = 0.5 * (v0 + v1)
        area_2d = 0.0
        for (au, av), (bu, bv) in all_segs_2d:
            area_2d += 0.5 * ((au - uc) * (bv - vc) - (bu - uc) * (av - vc))

        # Handle case where face has an interior cut loop (no perimeter crossings) and whole square is inside/outside
        if not face_cut_segs[f_id] and abs(area_2d) < 1e-14:
            p_mid = center.copy()
            p_mid[axis] = bound - 1e-8 * n_out[axis] * (bmax[axis] - bmin[axis])
            if generalized_winding_number(p_mid, verts, faces) > 0.5:
                area_2d = (u1 - u0) * (v1 - v0)

        face_areas[f_id] = max(0.0, area_2d)
        cap_area_vecs_loc += face_areas[f_id] * n_out
        # On planar face x[axis] = bound, (x - center) . n_out = 0.5 * (bmax[axis] - bmin[axis]) is constant!
        dist_plane = (bound - center[axis]) * n_out[axis]
        cap_vol_contrib += (1.0 / 3.0) * dist_plane * face_areas[f_id]

    # Sum physical boundary patches in both cell-local and global coordinates
    phys_area_loc = np.zeros(3, dtype=np.float64)
    phys_area_glob = np.zeros(3, dtype=np.float64)
    phys_vol_loc = 0.0
    for poly in cell_polys:
        p_loc = poly - center[None, :]
        for k in range(1, len(poly) - 1):
            a_loc = 0.5 * np.cross(p_loc[k] - p_loc[0], p_loc[k + 1] - p_loc[0])
            phys_area_loc += a_loc
            phys_vol_loc += (1.0 / 3.0) * float(np.dot(p_loc[0], a_loc))
            # Naive global formula: 0.5 * (v0 x v1 + v1 x v2 + v2 x v0) suffers L_coord^2 cancellation!
            v0, v1, v2 = poly[0], poly[k], poly[k + 1]
            phys_area_glob += 0.5 * (np.cross(v0, v1) + np.cross(v1, v2) + np.cross(v2, v0))

    div_res_loc = float(np.max(np.abs(phys_area_loc + cap_area_vecs_loc)))
    div_res_glob = float(np.max(np.abs(phys_area_glob + cap_area_vecs_loc)))
    vol_cell = phys_vol_loc + cap_vol_contrib
    return cell_polys, div_res_loc, div_res_glob, vol_cell


def _poly2d_signed_area(poly: Sequence[Tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def _point_in_poly2d(pt: Tuple[float, float], poly: Sequence[Tuple[float, float]]) -> bool:
    px, py = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > py) != (y2 > py):
            x_int = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_int:
                inside = not inside
    return inside


def _chain_2d_loops(
    segs: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
    scale: float,
) -> List[List[Tuple[float, float]]]:
    """Stitch directed 2D boundary segments into exact closed polygon loops."""
    if not segs:
        return []
    qscale = 1e10 / max(scale, 1e-12)

    def _qk(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (int(round(pt[0] * qscale)), int(round(pt[1] * qscale)))

    out_adj: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    clean_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for a, b in segs:
        if math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-12 * max(scale, 1e-12):
            continue
        idx = len(clean_segs)
        clean_segs.append((a, b))
        out_adj[_qk(a)].append(idx)

    used = [False] * len(clean_segs)
    loops: List[List[Tuple[float, float]]] = []
    for s_idx in range(len(clean_segs)):
        if used[s_idx]:
            continue
        used[s_idx] = True
        a0, b0 = clean_segs[s_idx]
        start_k = _qk(a0)
        pts = [a0]
        cur_pt = b0
        cur_k = _qk(b0)
        guard = 0
        while cur_k != start_k and guard <= len(clean_segs):
            guard += 1
            pts.append(cur_pt)
            cands = [ni for ni in out_adj.get(cur_k, ()) if not used[ni]]
            if not cands:
                break
            ni = cands[0]
            used[ni] = True
            cur_pt = clean_segs[ni][1]
            cur_k = _qk(cur_pt)
        if len(pts) >= 3 and cur_k == start_k:
            loops.append(pts)
    return loops


def _ear_clip_2d(poly: Sequence[Tuple[float, float]]) -> List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
    """Simple exact ear-clipping triangulation of a 2D simple CCW polygon."""
    pts = list(poly)
    if _poly2d_signed_area(pts) < 0.0:
        pts.reverse()
    tris: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = []
    if len(pts) < 3:
        return tris

    def _cross(a, b, c) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _in_tri(p, a, b, c) -> bool:
        c1 = _cross(a, b, p)
        c2 = _cross(b, c, p)
        c3 = _cross(c, a, p)
        return c1 >= -1e-13 and c2 >= -1e-13 and c3 >= -1e-13

    guard = 0
    while len(pts) > 3 and guard < len(pts) * len(pts) + 10:
        guard += 1
        found = False
        m = len(pts)
        for i in range(m):
            a, b, c = pts[(i - 1) % m], pts[i], pts[(i + 1) % m]
            if _cross(a, b, c) <= 1e-15:
                continue
            if any(_in_tri(pts[j], a, b, c) for j in range(m) if j not in ((i - 1) % m, i, (i + 1) % m)):
                continue
            tris.append((a, b, c))
            pts.pop(i)
            found = True
            break
        if not found:
            break
    if len(pts) == 3 and abs(_cross(pts[0], pts[1], pts[2])) > 1e-15:
        tris.append((pts[0], pts[1], pts[2]))
    return tris


def _convex_clip_area_2d(
    subj: Sequence[Tuple[float, float]],
    clip_tri: Sequence[Tuple[float, float]],
) -> float:
    """Exact Sutherland-Hodgman intersection area of two 2D convex polygons (CCW)."""
    pts = list(subj)
    if _poly2d_signed_area(pts) < 0.0:
        pts.reverse()
    ct = list(clip_tri)
    if _poly2d_signed_area(ct) < 0.0:
        ct.reverse()
    for k in range(len(ct)):
        a, b = ct[k], ct[(k + 1) % len(ct)]
        ex, ey = b[0] - a[0], b[1] - a[1]
        nxt: List[Tuple[float, float]] = []
        if not pts:
            return 0.0
        for i in range(len(pts)):
            p1, p2 = pts[i], pts[(i + 1) % len(pts)]
            d1 = ex * (p1[1] - a[1]) - ey * (p1[0] - a[0])
            d2 = ex * (p2[1] - a[1]) - ey * (p2[0] - a[0])
            in1, in2 = d1 >= 0.0, d2 >= 0.0
            if in1 and in2:
                nxt.append(p2)
            elif in1 and not in2:
                t = d1 / (d1 - d2)
                nxt.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
            elif not in1 and in2:
                t = d1 / (d1 - d2)
                nxt.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
                nxt.append(p2)
        pts = nxt
    return max(0.0, _poly2d_signed_area(pts))


def _poly_with_holes_intersect_area_2d(
    poly_a: Tuple[List[Tuple[float, float]], List[List[Tuple[float, float]]]],
    poly_b: Tuple[List[Tuple[float, float]], List[List[Tuple[float, float]]]],
) -> float:
    """Exact area of (outer_a \\ union holes_a) intersect (outer_b \\ union holes_b)."""
    outer_a, holes_a = poly_a
    outer_b, holes_b = poly_b
    tris_oa = _ear_clip_2d(outer_a)
    tris_ob = _ear_clip_2d(outer_b)

    def _tris_overlap(ta_list, tb_list) -> float:
        s = 0.0
        for ta in ta_list:
            for tb in tb_list:
                s += _convex_clip_area_2d(ta, tb)
        return s

    total = _tris_overlap(tris_oa, tris_ob)
    for ha in holes_a:
        total -= _tris_overlap(_ear_clip_2d(ha), tris_ob)
    for hb in holes_b:
        total -= _tris_overlap(tris_oa, _ear_clip_2d(hb))
    for ha in holes_a:
        tha = _ear_clip_2d(ha)
        for hb in holes_b:
            total += _tris_overlap(tha, _ear_clip_2d(hb))
    return max(0.0, total)


def _tet_gauss_01(n: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    xi, wi = np.polynomial.legendre.leggauss(n)
    gp = 0.5 * (xi + 1.0)
    gw = 0.5 * wi
    U, V, W = np.meshgrid(gp, gp, gp, indexing="ij")
    Wu, Wv, Ww = np.meshgrid(gw, gw, gw, indexing="ij")
    u = U.ravel()
    v = V.ravel()
    w = W.ravel()
    s1 = u
    s2 = (1.0 - u) * v
    s3 = (1.0 - u) * (1.0 - v) * w
    weights = ((1.0 - u) ** 2) * (1.0 - v) * Wu.ravel() * Wv.ravel() * Ww.ravel()
    return np.column_stack([s1, s2, s3]), weights


def extract_cell_pieces_and_adjacency(
    verts: np.ndarray,
    faces: np.ndarray,
    boxes: Sequence[Tuple[float, float, float, float, float, float]],
    tau_area: float = 1e-10,
    return_quad: bool = False,
    quad_1d_n: int = 3,
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int, float]]]:
    """Decompose clipped boundaries and closed 2D cap faces inside each cell box into connected
    closed CellPieces v in V_L^h with exact per-piece volume, shifted Gauss divergence residual,
    and exact 2D polygon-intersection face-footprint adjacency on E_leaf^h (R2-FATAL-2 fix).
    When return_quad=True, also attaches sub_box, signed-tet (quad_pts, quad_wts), and bdry_tris.
    """
    pieces: List[Dict[str, Any]] = []
    box_pieces: Dict[int, List[int]] = defaultdict(list)

    tri_v_all = verts[faces]
    tmin_all = np.min(tri_v_all, axis=1)
    tmax_all = np.max(tri_v_all, axis=1)
    tet_s, tet_w = _tet_gauss_01(quad_1d_n)
    gp_b, gw_b = np.polynomial.legendre.leggauss(quad_1d_n)
    gp_b = 0.5 * (gp_b + 1.0)
    gw_b = 0.5 * gw_b
    Ub, Vb = np.meshgrid(gp_b, gp_b, indexing="ij")
    Wub, Wvb = np.meshgrid(gw_b, gw_b, indexing="ij")
    ub, vb = Ub.ravel(), Vb.ravel()
    duf_w = (1.0 - ub) * Wub.ravel() * Wvb.ravel()
    if return_quad:
        g1p_box = gp_b
        g1w_box = gw_b

    for b_idx, box in enumerate(boxes):
        x0, x1, y0, y1, z0, z1 = [float(c) for c in box]
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        center = 0.5 * (bmin + bmax)
        h_box = float(np.max(bmax - bmin))
        tol_f = 1e-10 * max(h_box, 1e-12)
        qscale_3d = 1e7 / max(h_box, 1e-12)

        def _qk3(pt: np.ndarray) -> Tuple[int, int, int]:
            return (
                int(round(float(pt[0]) * qscale_3d)),
                int(round(float(pt[1]) * qscale_3d)),
                int(round(float(pt[2]) * qscale_3d)),
            )

        # Same face specs as clip_mesh_to_box_watertight: (axis, bound, keep_ge, n_out, u_ax, v_ax)
        face_specs = [
            (0, x0, True,  np.array([-1.0, 0.0, 0.0]), 2, 1),
            (0, x1, False, np.array([+1.0, 0.0, 0.0]), 1, 2),
            (1, y0, True,  np.array([0.0, -1.0, 0.0]), 0, 2),
            (1, y1, False, np.array([0.0, +1.0, 0.0]), 2, 0),
            (2, z0, True,  np.array([0.0, 0.0, -1.0]), 1, 0),
            (2, z1, False, np.array([0.0, 0.0, +1.0]), 0, 1),
        ]
        # Map (axis, side_i) -> f_id and canonical (axis, side_i) in-plane axes sorted(other)
        # Note: store cap polygons both in face_spec (u_ax, v_ax) AND canonical (min_other, max_other) for cross-box matching!
        phys_polys: List[np.ndarray] = []
        face_cut_segs: List[List[Tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(6)]

        cand = np.nonzero(
            np.all(tmax_all >= bmin[None, :] - tol_f, axis=1) & np.all(tmin_all <= bmax[None, :] + tol_f, axis=1)
        )[0]
        if len(cand) == 0:
            # Fast path for uncut interior/exterior boxes
            verts_rel = verts - center[None, :]
            if generalized_winding_number(np.zeros(3, dtype=np.float64), verts_rel, faces) > 0.5:
                dx_b, dy_b, dz_b = x1 - x0, y1 - y0, z1 - z0
                face_caps_full: Dict[Tuple[int, int], List[Tuple[List[Tuple[float, float]], List[List[Tuple[float, float]]]]]] = {}
                for f_id, (ax, bd, _, n_out, u_ax, v_ax) in enumerate(face_specs):
                    other_sorted = [a for a in (0, 1, 2) if a != ax]
                    cu_ax, cv_ax = other_sorted[0], other_sorted[1]
                    ca0, ca1 = float(bmin[cu_ax]), float(bmax[cu_ax])
                    cb0, cb1 = float(bmin[cv_ax]), float(bmax[cv_ax])
                    face_caps_full[(ax, f_id % 2)] = [([(ca0, cb0), (ca1, cb0), (ca1, cb1), (ca0, cb1)], [])]
                rec_full: Dict[str, Any] = {
                    "piece_id": len(pieces),
                    "box_idx": b_idx,
                    "box": box,
                    "face_caps": face_caps_full,
                    "n_polys": 0,
                    "vol": dx_b * dy_b * dz_b,
                    "div_res": 0.0,
                }
                if return_quad:
                    px = x0 + g1p_box * dx_b
                    py = y0 + g1p_box * dy_b
                    pz = z0 + g1p_box * dz_b
                    GX, GY, GZ = np.meshgrid(px, py, pz, indexing="ij")
                    WX, WY, WZ = np.meshgrid(g1w_box * dx_b, g1w_box * dy_b, g1w_box * dz_b, indexing="ij")
                    rec_full["sub_box"] = box
                    rec_full["quad_pts"] = np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel()])
                    rec_full["quad_wts"] = (WX * WY * WZ).ravel()
                    rec_full["bdry_pts"] = np.empty((0, 3), dtype=np.float64)
                    rec_full["bdry_nrm"] = np.empty((0, 3), dtype=np.float64)
                    rec_full["bdry_wts"] = np.empty(0, dtype=np.float64)
                box_pieces[b_idx].append(rec_full["piece_id"])
                pieces.append(rec_full)
            continue
        for fi in cand:
            poly = [tri_v_all[fi, 0].copy(), tri_v_all[fi, 1].copy(), tri_v_all[fi, 2].copy()]
            for axis, bound, keep_ge, _, _, _ in face_specs:
                poly = _clip_polygon_halfspace(poly, axis, bound, keep_ge)
                if len(poly) < 3:
                    break
            if len(poly) < 3:
                continue
            arr = np.array(poly, dtype=np.float64)
            nvec = np.zeros(3)
            for k in range(1, len(arr) - 1):
                nvec += 0.5 * np.cross(arr[k] - arr[0], arr[k + 1] - arr[0])
            if np.linalg.norm(nvec) < 1e-22 * max(h_box * h_box, 1e-12):
                continue
            if any(np.all(np.abs(arr[:, ax] - bd) <= tol_f) for ax, bd, _, _, _, _ in face_specs):
                continue
            phys_polys.append(arr)
            m = len(arr)
            for k in range(m):
                p_pt, q_pt = arr[k], arr[(k + 1) % m]
                if np.linalg.norm(q_pt - p_pt) < 1e-12 * max(h_box, 1e-12):
                    continue
                for f_id, (ax, bd, _, _, _, _) in enumerate(face_specs):
                    if abs(p_pt[ax] - bd) <= tol_f and abs(q_pt[ax] - bd) <= tol_f:
                        face_cut_segs[f_id].append((q_pt.copy(), p_pt.copy()))

        # Build exact closed 2D cap polygons on each of the 6 box faces (handling multiple disjoint caps & holes)
        verts_rel = verts - center[None, :]
        # Each cap record: (ax, side_i, f_id, bound, n_out, area_signed, outer_canon_2d, holes_canon_2d, pts_3d)
        cap_records: List[Dict[str, Any]] = []
        for f_id, (ax, bd, _, n_out, u_ax, v_ax) in enumerate(face_specs):
            side_i = f_id % 2
            u0, u1 = float(bmin[u_ax]), float(bmax[u_ax])
            v0, v1 = float(bmin[v_ax]), float(bmax[v_ax])
            sq_corners_2d = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            all_segs_2d: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
            edge_splits: List[List[float]] = [[0.0, 1.0] for _ in range(4)]

            for p3, q3 in face_cut_segs[f_id]:
                pu, pv = float(p3[u_ax]), float(p3[v_ax])
                qu, qv = float(q3[u_ax]), float(q3[v_ax])
                all_segs_2d.append(((pu, pv), (qu, qv)))
                for pt_u, pt_v in ((pu, pv), (qu, qv)):
                    if abs(pt_v - v0) <= tol_f:
                        edge_splits[0].append(float(np.clip((pt_u - u0) / (u1 - u0), 0.0, 1.0)))
                    if abs(pt_u - u1) <= tol_f:
                        edge_splits[1].append(float(np.clip((pt_v - v0) / (v1 - v0), 0.0, 1.0)))
                    if abs(pt_v - v1) <= tol_f:
                        edge_splits[2].append(float(np.clip((u1 - pt_u) / (u1 - u0), 0.0, 1.0)))
                    if abs(pt_u - u0) <= tol_f:
                        edge_splits[3].append(float(np.clip((v1 - pt_v) / (v1 - v0), 0.0, 1.0)))

            for e_id in range(4):
                a2 = sq_corners_2d[e_id]
                b2 = sq_corners_2d[(e_id + 1) % 4]
                ts = sorted(edge_splits[e_id])
                ut = [ts[0]]
                for t in ts[1:]:
                    if t - ut[-1] > 1e-10:
                        ut.append(t)
                for k in range(len(ut) - 1):
                    tm = 0.5 * (ut[k] + ut[k + 1])
                    mu = a2[0] + tm * (b2[0] - a2[0])
                    mv = a2[1] + tm * (b2[1] - a2[1])
                    inward_u = mu + 1e-5 * (0.5 * (u0 + u1) - mu)
                    inward_v = mv + 1e-5 * (0.5 * (v0 + v1) - mv)
                    p_test = np.zeros(3, dtype=np.float64)
                    p_test[ax] = bd - 1e-5 * n_out[ax] * h_box
                    p_test[u_ax] = inward_u
                    p_test[v_ax] = inward_v
                    if generalized_winding_number(p_test - center, verts_rel, faces) > 0.5:
                        s0 = (a2[0] + ut[k] * (b2[0] - a2[0]), a2[1] + ut[k] * (b2[1] - a2[1]))
                        s1 = (a2[0] + ut[k + 1] * (b2[0] - a2[0]), a2[1] + ut[k + 1] * (b2[1] - a2[1]))
                        all_segs_2d.append((s0, s1))

            loops = _chain_2d_loops(all_segs_2d, h_box)
            if not loops and not face_cut_segs[f_id]:
                p_mid = center.copy()
                p_mid[ax] = bd - 1e-8 * n_out[ax] * (bmax[ax] - bmin[ax])
                if generalized_winding_number(p_mid - center, verts_rel, faces) > 0.5:
                    loops = [list(sq_corners_2d)]

            # Separate CCW outer loops (>0) and CW hole loops (<0)
            outers: List[Tuple[float, List[Tuple[float, float]]]] = []
            holes: List[Tuple[float, List[Tuple[float, float]]]] = []
            for lp in loops:
                a_lp = _poly2d_signed_area(lp)
                if a_lp > 1e-13 * h_box * h_box:
                    outers.append((a_lp, lp))
                elif a_lp < -1e-13 * h_box * h_box:
                    holes.append((a_lp, lp))

            # Canonical sorted axes (c_u, c_v) for face (ax) so adjacent boxes use matching 2D frames
            other_sorted = [a for a in (0, 1, 2) if a != ax]
            cu_ax, cv_ax = other_sorted[0], other_sorted[1]

            def _to_3d(lp2d: Sequence[Tuple[float, float]]) -> np.ndarray:
                arr3 = np.zeros((len(lp2d), 3), dtype=np.float64)
                arr3[:, ax] = bd
                arr3[:, u_ax] = [p[0] for p in lp2d]
                arr3[:, v_ax] = [p[1] for p in lp2d]
                return arr3

            def _to_canon(lp2d: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
                if u_ax == cu_ax:
                    return list(lp2d)
                return [(p[1], p[0]) for p in lp2d]

            outer_holes: Dict[int, List[Tuple[float, List[Tuple[float, float]]]]] = {i: [] for i in range(len(outers))}
            for a_h, lp_h in holes:
                # Assign hole to smallest enclosing outer loop
                pt_h = lp_h[0]
                enclosing = [oi for oi, (_, lp_o) in enumerate(outers) if _point_in_poly2d(pt_h, lp_o)]
                if enclosing:
                    best_oi = min(enclosing, key=lambda oi: outers[oi][0])
                    outer_holes[best_oi].append((a_h, lp_h))

            for oi, (a_out, lp_out) in enumerate(outers):
                h_list = outer_holes[oi]
                net_area = a_out + sum(ah for ah, _ in h_list)
                pts_3d = [_to_3d(lp_out)] + [_to_3d(hlp) for _, hlp in h_list]
                cap_records.append(
                    {
                        "ax": ax,
                        "side": side_i,
                        "bound": bd,
                        "n_out": n_out,
                        "area": net_area,
                        "canon_poly": (_to_canon(lp_out), [_to_canon(hlp) for _, hlp in h_list]),
                        "pts_3d": pts_3d,
                    }
                )

        if not phys_polys and not cap_records:
            continue

        # Connect phys_polys (0..n_phys-1) and cap_records (n_phys..n_phys+n_caps-1) via shared quantized 3D vertices
        n_phys = len(phys_polys)
        n_total = n_phys + len(cap_records)
        v_to_nodes: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        for pi, arr in enumerate(phys_polys):
            for pt in arr:
                v_to_nodes[_qk3(pt)].append(pi)
        for ci, cap in enumerate(cap_records):
            nid = n_phys + ci
            for arr in cap["pts_3d"]:
                for pt in arr:
                    v_to_nodes[_qk3(pt)].append(nid)

        vis = [False] * n_total
        for s_nid in range(n_total):
            if vis[s_nid]:
                continue
            comp_nodes = [s_nid]
            vis[s_nid] = True
            q = deque([s_nid])
            while q:
                cur = q.popleft()
                arr_list = [phys_polys[cur]] if cur < n_phys else cap_records[cur - n_phys]["pts_3d"]
                for arr in arr_list:
                    for pt in arr:
                        for nb in v_to_nodes[_qk3(pt)]:
                            if not vis[nb]:
                                vis[nb] = True
                                comp_nodes.append(nb)
                                q.append(nb)

            comp_phys = [phys_polys[nid] for nid in comp_nodes if nid < n_phys]
            comp_caps = [cap_records[nid - n_phys] for nid in comp_nodes if nid >= n_phys]
            area_sum = np.zeros(3, dtype=np.float64)
            vol_piece = 0.0
            for arr in comp_phys:
                p_loc = arr - center[None, :]
                for k in range(1, len(p_loc) - 1):
                    a_loc = 0.5 * np.cross(p_loc[k] - p_loc[0], p_loc[k + 1] - p_loc[0])
                    area_sum += a_loc
                    vol_piece += (1.0 / 3.0) * float(np.dot(p_loc[0], a_loc))
            face_caps_c: Dict[Tuple[int, int], List[Tuple[List[Tuple[float, float]], List[List[Tuple[float, float]]]]]] = defaultdict(list)
            for cap in comp_caps:
                area_sum += cap["area"] * cap["n_out"]
                dist_pl = (cap["bound"] - center[cap["ax"]]) * cap["n_out"][cap["ax"]]
                vol_piece += (1.0 / 3.0) * dist_pl * cap["area"]
                face_caps_c[(cap["ax"], cap["side"])].append(cap["canon_poly"])

            pid = len(pieces)
            rec_piece: Dict[str, Any] = {
                "piece_id": pid,
                "box_idx": b_idx,
                "box": box,
                "face_caps": dict(face_caps_c),
                "n_polys": len(comp_phys),
                "vol": vol_piece,
                "div_res": float(np.max(np.abs(area_sum))),
            }
            if return_quad:
                q_pts_l, q_wts_l = [], []
                b_pts_l, b_nrm_l, b_wts_l = [], [], []
                all_pts_piece = []
                for arr in comp_phys:
                    all_pts_piece.append(arr)
                    for k in range(1, len(arr) - 1):
                        a0, a1, a2 = arr[0], arr[k], arr[k + 1]
                        e1 = a0 - center
                        e2 = a1 - center
                        e3 = a2 - center
                        det6 = float(np.dot(e1, np.cross(e2, e3)))
                        if abs(det6) > 1e-16:
                            q_pts_l.append(
                                center[None, :] + tet_s[:, 0:1] * e1 + tet_s[:, 1:2] * e2 + tet_s[:, 2:3] * e3
                            )
                            q_wts_l.append(det6 * tet_w)
                        n_vec = np.cross(a1 - a0, a2 - a0)
                        n_len = float(np.linalg.norm(n_vec))
                        if n_len > 1e-16:
                            b_pts_l.append(
                                a0[None, :] + ub[:, None] * (a1 - a0)[None, :] + ((1.0 - ub) * vb)[:, None] * (a2 - a0)[None, :]
                            )
                            b_nrm_l.append(np.broadcast_to((n_vec / n_len)[None, :], (len(ub), 3)).copy())
                            b_wts_l.append(n_len * duf_w)
                for cap in comp_caps:
                    for lp_arr in cap["pts_3d"]:
                        all_pts_piece.append(lp_arr)
                        for k in range(1, len(lp_arr) - 1):
                            a0, a1, a2 = lp_arr[0], lp_arr[k], lp_arr[k + 1]
                            e1 = a0 - center
                            e2 = a1 - center
                            e3 = a2 - center
                            det6 = float(np.dot(e1, np.cross(e2, e3)))
                            if abs(det6) > 1e-16:
                                q_pts_l.append(
                                    center[None, :] + tet_s[:, 0:1] * e1 + tet_s[:, 1:2] * e2 + tet_s[:, 2:3] * e3
                                )
                                q_wts_l.append(det6 * tet_w)
                if all_pts_piece:
                    ap = np.vstack(all_pts_piece)
                    sb_min = np.min(ap, axis=0)
                    sb_max = np.max(ap, axis=0)
                    rec_piece["sub_box"] = (
                        float(sb_min[0]), float(sb_max[0]),
                        float(sb_min[1]), float(sb_max[1]),
                        float(sb_min[2]), float(sb_max[2]),
                    )
                else:
                    rec_piece["sub_box"] = box
                rec_piece["quad_pts"] = np.vstack(q_pts_l) if q_pts_l else np.empty((0, 3), dtype=np.float64)
                rec_piece["quad_wts"] = np.concatenate(q_wts_l) if q_wts_l else np.empty(0, dtype=np.float64)
                rec_piece["bdry_pts"] = np.vstack(b_pts_l) if b_pts_l else np.empty((0, 3), dtype=np.float64)
                rec_piece["bdry_nrm"] = np.vstack(b_nrm_l) if b_nrm_l else np.empty((0, 3), dtype=np.float64)
                rec_piece["bdry_wts"] = np.concatenate(b_wts_l) if b_wts_l else np.empty(0, dtype=np.float64)
            pieces.append(rec_piece)
            box_pieces[b_idx].append(pid)

    # Spatial-hashed pairwise 2D cap polygon intersection across shared grid faces (O(N_boxes))
    edges: List[Tuple[int, int, float]] = []
    hi_plane_map: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx_b, b_i in enumerate(boxes):
        for ax in range(3):
            hi_plane_map[(ax, int(round(b_i[2 * ax + 1] * 1e9)))].append(idx_b)

    for j, b_j in enumerate(boxes):
        for ax in range(3):
            other = [a for a in range(3) if a != ax]
            for i in hi_plane_map.get((ax, int(round(b_j[2 * ax] * 1e9))), ()):
                if i == j:
                    continue
                b_i = boxes[i]
                ov = 1.0
                for oa in other:
                    ov *= max(0.0, min(b_i[2 * oa + 1], b_j[2 * oa + 1]) - max(b_i[2 * oa], b_j[2 * oa]))
                if ov <= tau_area:
                    continue
                for pid_a in box_pieces[i]:
                    polys_a = pieces[pid_a]["face_caps"].get((ax, 1))
                    if not polys_a:
                        continue
                    for pid_b in box_pieces[j]:
                        polys_b = pieces[pid_b]["face_caps"].get((ax, 0))
                        if not polys_b:
                            continue
                        area_exact = 0.0
                        for pa in polys_a:
                            for pb in polys_b:
                                area_exact += _poly_with_holes_intersect_area_2d(pa, pb)
                        if area_exact > tau_area:
                            edges.append((min(pid_a, pid_b), max(pid_a, pid_b), area_exact))
    return pieces, edges


# ---------------------------------------------------------------------------
# Explicit Demonstration of All Tests
# ---------------------------------------------------------------------------

def make_septated_torus(
    R_maj: float = 2.0,
    r_min: float = 0.7,
    n_u: int = 24,
    n_v: int = 12,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Watertight genus-1 torus WITH an internal meridional septum disk (12 triangles, len(sheets)==2)."""
    verts = []
    for i in range(n_u):
        u = 2.0 * math.pi * i / n_u
        cu, su = math.cos(u), math.sin(u)
        for j in range(n_v):
            v = 2.0 * math.pi * j / n_v
            rad = R_maj + r_min * math.cos(v)
            verts.append([rad * cu, rad * su, r_min * math.sin(v)])
    faces_clean = []
    for i in range(n_u):
        inext = (i + 1) % n_u
        for j in range(n_v):
            jnext = (j + 1) % n_v
            a = i * n_v + j
            b = inext * n_v + j
            c = inext * n_v + jnext
            d = i * n_v + jnext
            faces_clean.append([a, b, c])
            faces_clean.append([a, c, d])
    v_arr_clean = np.array(verts, dtype=np.float64)
    f_arr_clean = np.array(faces_clean, dtype=np.int64)
    vol_exact = signed_volume(v_arr_clean, f_arr_clean)

    # Add meridional septum disk at i=0 (u=0): center at (R_maj, 0, 0)
    c_idx = len(verts)
    verts.append([R_maj, 0.0, 0.0])
    sept_faces = []
    for j in range(n_v):
        jnext = (j + 1) % n_v
        sept_faces.append([c_idx, j, jnext])
    v_all = np.array(verts, dtype=np.float64)
    f_all = np.vstack([f_arr_clean, np.array(sept_faces, dtype=np.int64)])
    return v_all, f_all, vol_exact, len(sept_faces)


def run_all() -> None:
    print("==========================================================================")
    print("EXPERIMENT 3: DIRTY B-REP HEALING (GEO-04 / GEO-06) & CELL-PIECE CLIPPING")
    print("==========================================================================")

    # -----------------------------------------------------------------------
    # TEST 1: Sphere with ALL faults (GEO-04 + GEO-06) + Translation Origin Trap
    # -----------------------------------------------------------------------
    print("\n--- TEST 1: Curved 3D Sphere + GEO-04/GEO-06 Faults + Slit-Cap Origin Trap ---")
    v_clean, f_clean = make_icosphere(radius=0.65, subdivisions=2, center=(100.0, 0.0, 0.0))
    vol_exact = signed_volume(v_clean - np.array([100.0, 0.0, 0.0])[None, :], f_clean)
    v_dirty, f_dirty, fcounts = inject_dirty_faults(
        v_clean, f_clean, eps_weld=1e-6, eps_stitch=1e-3, seed=7, inject_slit_cap=True
    )
    print(f"Clean sphere: |V|={len(v_clean)}, |F|={len(f_clean)}, V_clean={vol_exact:.8f}, div_res={gauss_divergence_residual(v_clean, f_clean, np.array([100.0,0,0])):.2e}")
    print(f"Injected faults: {fcounts}")
    print(f"Dirty mesh  : |V|={len(v_dirty)}, |F|={len(f_dirty)}, stats={mesh_topology_stats(f_dirty)}, div_res={gauss_divergence_residual(v_dirty, f_dirty, np.array([100.0,0,0])):.3e}")

    v_naive, f_naive = heal_naive_literal_t2(v_dirty, f_dirty, eps_weld=1e-6, eps_stitch=1e-3)
    print(
        f"[NAIVE literal T2]: |V|={len(v_naive)}, |F|={len(f_naive)}, stats={mesh_topology_stats(f_naive)}, "
        f"div_res={gauss_divergence_residual(v_naive, f_naive, np.array([100.0,0,0])):.3e}, "
        f"vol_err={abs(signed_volume(v_naive - np.array([100.0,0,0])[None,:], f_naive) - vol_exact)/vol_exact:.3e}"
    )

    v_cert, f_cert, clog = heal_certified_t2(v_dirty, f_dirty, eps_weld=1e-6, eps_stitch=1e-3)
    v_cert_vol = signed_volume(v_cert - np.array([100.0, 0.0, 0.0])[None, :], f_cert)
    print(
        f"[CERTIFIED T2]    : |V|={len(v_cert)}, |F|={len(f_cert)}, stats={mesh_topology_stats(f_cert)}, "
        f"div_res={gauss_divergence_residual(v_cert, f_cert, np.array([100.0,0,0])):.3e}, "
        f"vol_err={abs(v_cert_vol - vol_exact)/vol_exact:.3e}, log={clog}"
    )

    # -----------------------------------------------------------------------
    # TEST 2: Nested Hollow Concentric Spherical Shells (delta_min = 0.04, Cavity Parity!)
    # -----------------------------------------------------------------------
    print("\n--- TEST 2: Hollow Concentric 3D Spherical Shell (R_in=0.68, R_out=0.72, delta_min=0.04) ---")
    v_o, f_o = make_icosphere(radius=0.72, subdivisions=2)
    v_i, f_i = make_icosphere(radius=0.68, subdivisions=2)
    # Intentionally give inner shell WRONG positive orientation + dirty faults on both!
    v_shell = np.vstack([v_o, v_i])
    f_shell = np.vstack([f_o, f_i + len(v_o)])  # inner shell has positive (WRONG!) orientation!
    vol_shell_exact = signed_volume(v_o, f_o) - signed_volume(v_i, f_i)
    v_sh_dirty, f_sh_dirty, _ = inject_dirty_faults(
        v_shell, f_shell, eps_weld=1e-6, eps_stitch=1e-3, seed=11, inject_slit_cap=False
    )
    v_sh_naive, f_sh_naive = heal_naive_literal_t2(v_sh_dirty, f_sh_dirty, eps_weld=1e-6, eps_stitch=1e-3)
    v_sh_cert, f_sh_cert, sh_log = heal_certified_t2(v_sh_dirty, f_sh_dirty, eps_weld=1e-6, eps_stitch=1e-3)
    vol_sh_naive = signed_volume(v_sh_naive, f_sh_naive)
    vol_sh_cert = signed_volume(v_sh_cert, f_sh_cert)
    print(f"Exact hollow shell volume: {vol_shell_exact:.8f} (V_out={signed_volume(v_o,f_o):.6f} - V_in={signed_volume(v_i,f_i):.6f})")
    print(f"[NAIVE literal T2]: vol={vol_sh_naive:.8f} (rel_err={abs(vol_sh_naive-vol_shell_exact)/vol_shell_exact:.3e} — INNER CAVITY FLIPPED TO SOLID!), stats={mesh_topology_stats(f_sh_naive)}")
    print(f"[CERTIFIED T2]    : vol={vol_sh_cert:.8f} (rel_err={abs(vol_sh_cert-vol_shell_exact)/vol_shell_exact:.3e}), div_res={gauss_divergence_residual(v_sh_cert, f_sh_cert):.3e}, stats={mesh_topology_stats(f_sh_cert)}, log={sh_log}")

    # -----------------------------------------------------------------------
    # TEST 3: Curved 3D Shouldered Shaft with Internal Septum + Non-Conforming Coplanar Overlap
    # -----------------------------------------------------------------------
    print("\n--- TEST 3: Curved 3D Shouldered Shaft (Internal Septum + Exterior Flipped Dup + Fins) ---")
    v_s, f_s = make_shouldered_shaft()
    vol_shaft_exact = signed_volume(v_s, f_s)
    v_s_dirty, f_s_dirty, scounts = inject_dirty_faults(
        v_s, f_s, eps_weld=1e-6, eps_stitch=1e-3, seed=19, inject_slit_cap=False, inject_internal_septum=True
    )
    v_s_naive, f_s_naive = heal_naive_literal_t2(v_s_dirty, f_s_dirty)
    v_s_cert, f_s_cert, slog = heal_certified_t2(v_s_dirty, f_s_dirty)
    print(f"Injected faults: {scounts}")
    print(f"[NAIVE literal T2]: stats={mesh_topology_stats(f_s_naive)}, div_res={gauss_divergence_residual(v_s_naive, f_s_naive):.3e}")
    print(
        f"[CERTIFIED T2]    : stats={mesh_topology_stats(f_s_cert)}, "
        f"div_res={gauss_divergence_residual(v_s_cert, f_s_cert):.3e}, "
        f"vol_err={abs(signed_volume(v_s_cert, f_s_cert) - vol_shaft_exact)/vol_shaft_exact:.3e}, log={slog}"
    )

    # Non-conforming coplanar overlap counterexample (strictly interior overlapping coplanar patch)
    print("\n--- TEST 3B: Non-Conforming Coplanar Overlap Counterexample (Interior Coplanar Patch) ---")
    # Unit cube [0,1]^3 with an extra overlapping coplanar triangle strictly inside the top face z=1
    # sharing ZERO edges/vertices with the cube triangulation (common in non-conforming STEP exports!).
    cube_v = np.array([
        [0,0,0],[1,0,0],[1,1,0],[0,1,0],
        [0,0,1],[1,0,1],[1,1,1],[0,1,1],
        [0.2,0.2,1.0],[0.8,0.2,1.0],[0.5,0.8,1.0],  # non-conforming coplanar triangle on z=1!
    ], dtype=np.float64)
    cube_f = np.array([
        [0,2,1],[0,3,2],  # bottom
        [0,1,5],[0,5,4],  # front
        [1,2,6],[1,6,5],  # right
        [2,3,7],[2,7,6],  # back
        [3,0,4],[3,4,7],  # left
        [4,5,6],[4,6,7],  # top
        [8,9,10],         # NON-CONFORMING coplanar overlapping face on z=1!
    ], dtype=np.int64)
    _, f_nc_out, nc_log = heal_certified_t2(cube_v, cube_f)
    print(
        f"Unit cube + non-conforming interior coplanar face on z=1: "
        f"|F_in|={len(cube_f)} -> |F_out|={len(f_nc_out)} (vertex-triple dedup caught 0 non-conforming overlaps!), "
        f"stats={mesh_topology_stats(f_nc_out)}, div_res={gauss_divergence_residual(cube_v, f_nc_out):.3e} (FAILS WITHOUT 2D COPLANAR OVERLAY!)"
    )

    # -----------------------------------------------------------------------
    # TEST 3C: Genus-1 3D Torus + Meridional Internal Septum (MAJ-3: len(sheets)==2!)
    # -----------------------------------------------------------------------
    print("\n--- TEST 3C: Genus-1 3D Torus + Meridional Septum (MAJ-3, len(sheets)==2) ---")
    v_tor, f_tor, vol_tor_exact, n_sept_tor = make_septated_torus()
    v_tor_h, f_tor_h, tor_log = heal_certified_t2(v_tor, f_tor)
    # Compute Euler characteristic and genus on healed torus
    e_set = set()
    v_used = set()
    for a, b, c in f_tor_h:
        a, b, c = int(a), int(b), int(c)
        v_used.update((a, b, c))
        e_set.update(((min(a, b), max(a, b)), (min(b, c), max(b, c)), (min(c, a), max(c, a))))
    chi_tor = len(v_used) - len(e_set) + len(f_tor_h)
    genus_tor = (2 - chi_tor) // 2
    print(
        f"Septated torus: injected_sept={n_sept_tor}, removed_sept={tor_log['septum_faces_removed']}, "
        f"stats={mesh_topology_stats(f_tor_h)}, chi={chi_tor}, genus={genus_tor}, "
        f"div_res={gauss_divergence_residual(v_tor_h, f_tor_h):.3e}, "
        f"vol_err={abs(signed_volume(v_tor_h, f_tor_h) - vol_tor_exact)/vol_tor_exact:.3e}"
    )

    # -----------------------------------------------------------------------
    # TEST 4: Per-Cell Clipping into Watertight CellPiecePolyhedron + Shifted vs Global Gauss Parity
    # -----------------------------------------------------------------------
    print("\n--- TEST 4: Per-Cell 3D Clipping (CellPiecePolyhedron) & Local vs Global Gauss Parity ---")
    # Generic grid offset to avoid accidental vertex-on-plane degeneracy + explicit coplanar shaft test!
    g_off = np.array([0.013, -0.017, 0.011])
    for label, v_mesh, f_mesh, origin, n_el, box_half in [
        ("Healed Hollow Concentric Shell (delta/h=0.08)", v_sh_cert, f_sh_cert, g_off, 4, 1.0),
        ("Healed Stepped Shaft (generic grid)", v_s_cert, f_s_cert, g_off, 4, 1.0),
        ("Healed Stepped Shaft (COPLANAR z=0 plane!)", v_s_cert, f_s_cert, np.array([0.013, -0.017, 0.0]), 4, 1.0),
        ("Healed Sphere at L_coord=(1000,2000,-500)", v_cert - np.array([100.0, 0.0, 0.0]) + np.array([1000.0, 2000.0, -500.0]), f_cert, np.array([1000.0, 2000.0, -500.0]) + g_off, 4, 1.0),
    ]:
        h = 2.0 * box_half / n_el
        max_div_loc = 0.0
        max_div_glob = 0.0
        vol_sum = 0.0
        n_active = 0
        for ix in range(n_el):
            for iy in range(n_el):
                for iz in range(n_el):
                    bmin = origin - box_half + np.array([ix, iy, iz]) * h
                    bmax = bmin + h
                    polys, d_loc, d_glob, vc = clip_mesh_to_box_watertight(v_mesh, f_mesh, bmin, bmax)
                    if vc > 1e-14 or len(polys) > 0:
                        n_active += 1
                        max_div_loc = max(max_div_loc, d_loc)
                        max_div_glob = max(max_div_glob, d_glob)
                        vol_sum += vc
        v_ref = signed_volume(v_mesh - origin[None, :], f_mesh)
        print(
            f"  {label:<45s} | active_cells={n_active:2d}, h={h:.2f} | "
            f"max_div_loc/h^2={max_div_loc/(h*h):.2e} | max_div_glob/h^2={max_div_glob/(h*h):.2e} | "
            f"rel_vol_err={abs(vol_sum - v_ref)/v_ref:.2e}"
        )


if __name__ == "__main__":
    run_all()
