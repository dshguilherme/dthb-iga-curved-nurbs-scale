#!/usr/bin/env python3
"""Experiment 2 (Probe B, Route B): Automatic L_hole Detector on 2D and 3D B-Reps.

Extends wall-thickness inward-ray detection (feature_size.rs) to automatic topological
hole/tunnel/void diameter detection L_hole with:
  1. 2D B-rep loop-orientation classification (outer loops vs inner hole loops; rejects
     exterior notches and slit C-ring gaps).
  2. 3D triangulated B-rep shell genus & signed-volume topology + outward-ray casting +
     azimuthal cross-section enclosure classification:
     - Separates true through-tunnels (b1) and closed interior voids (b2) from
       exterior U-notches/slits (b1=0) and blind pockets (b1=0).
     - Robust against sharp/acute polygonal corners (no false L_hole -> 0 collapse).
"""

from __future__ import annotations

import json
import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# PART A: 2D Trimmed B-Rep Loop & Outward-Chord L_hole Detector
# =============================================================================

@dataclass
class Loop2D:
    name: str
    pts: np.ndarray  # (N, 2) closed polyline (CCW = outer solid, CW = inner hole)


def signed_area_2d(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ray_segment_intersect_2d(
    origin: np.ndarray,
    direction: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
) -> Optional[Tuple[float, np.ndarray]]:
    """Intersect ray origin + t*direction (t > 0) with segment [p0, p1]. Returns (t, outward_normal) or None."""
    v = p1 - p0
    # Solve origin + t*d = p0 + u*v
    det = direction[0] * (-v[1]) - direction[1] * (-v[0])
    if abs(det) < 1e-14:
        return None
    rhs = p0 - origin
    t = (rhs[0] * (-v[1]) - rhs[1] * (-v[0])) / det
    u = (direction[0] * rhs[1] - direction[1] * rhs[0]) / det
    if t > 1e-10 and -1e-10 <= u <= 1.0 + 1e-10:
        # For CCW outer boundary, solid is on LEFT of (p1-p0), so outward normal into void is RIGHT = (vy, -vx)/|v|.
        # For CW inner hole boundary, solid is ALSO on LEFT of (p1-p0), so outward normal into hole void is ALSO (vy, -vx)/|v|!
        elen = math.hypot(v[0], v[1])
        if elen < 1e-14:
            return None
        n_out = np.array([v[1] / elen, -v[0] / elen])
        return float(t), n_out
    return None


def detect_l_hole_2d(
    loops: Sequence[Loop2D],
    head_on_cos: float = 0.5,
) -> Dict[str, object]:
    """Automatic 2D B-rep L_hole detector using loop orientation + outward normal chords.

    Convention: solid interior lies to the LEFT of directed boundary edges (CCW outer boundary,
    CW inner holes). Therefore outward normal (pointing INTO void) is (dy, -dx)/L for all loops.
    Outer loops (signed_area > 0) are excluded from hole detection so exterior notches and
    slit C-ring gaps (delta_gap << h) never trigger false L_hole refinement.
    """
    detected_holes = []
    rejected_outer_loops = []

    for lp in loops:
        area = signed_area_2d(lp.pts)
        if area > 0.0:
            # Outer boundary loop: check what naive outward rays would have hit (to quantify false-positive trap!)
            n_pts = len(lp.pts)
            naive_hits = []
            for i in range(n_pts):
                p0, p1 = lp.pts[i], lp.pts[(i + 1) % n_pts]
                mid = 0.5 * (p0 + p1)
                e = p1 - p0
                elen = math.hypot(e[0], e[1])
                if elen < 1e-14:
                    continue
                n_out = np.array([e[1] / elen, -e[0] / elen])
                best_t = float("inf")
                for j in range(n_pts):
                    if j == i:
                        continue
                    hit = ray_segment_intersect_2d(mid, n_out, lp.pts[j], lp.pts[(j + 1) % n_pts])
                    if hit is not None:
                        t, nh = hit
                        if np.dot(n_out, -nh) >= head_on_cos and t < best_t:
                            best_t = t
                if best_t < float("inf"):
                    naive_hits.append(best_t)
            rejected_outer_loops.append({
                "name": lp.name,
                "signed_area": round(area, 6),
                "naive_outward_min_hit": round(min(naive_hits), 6) if naive_hits else None,
                "status": "REJECTED_OUTER_LOOP (b1=0 concavity/gap safe)",
            })
            continue

        # Inner hole loop (signed_area < 0): measure outward chords + axis spans + inscribed medial radius
        n_pts = len(lp.pts)
        chords = []
        raw_min_chord = float("inf")
        for i in range(n_pts):
            p0, p1 = lp.pts[i], lp.pts[(i + 1) % n_pts]
            mid = 0.5 * (p0 + p1)
            e = p1 - p0
            elen = math.hypot(e[0], e[1])
            if elen < 1e-14:
                continue
            n_out = np.array([e[1] / elen, -e[0] / elen])
            best_t = float("inf")
            best_t_headon = float("inf")
            for j in range(n_pts):
                if j == i:
                    continue
                hit = ray_segment_intersect_2d(mid, n_out, lp.pts[j], lp.pts[(j + 1) % n_pts])
                if hit is not None:
                    t, nh = hit
                    if t < best_t:
                        best_t = t
                    if np.dot(n_out, -nh) >= head_on_cos and t < best_t_headon:
                        best_t_headon = t
            if best_t < raw_min_chord:
                raw_min_chord = best_t
            if best_t_headon < float("inf"):
                chords.append(best_t_headon)

        # Bounding-box spans (exact coordinate extents of the hole)
        dx = float(np.max(lp.pts[:, 0]) - np.min(lp.pts[:, 0]))
        dy = float(np.max(lp.pts[:, 1]) - np.min(lp.pts[:, 1]))
        # Equivalent diameter & robust chord statistics
        eq_diam = 2.0 * math.sqrt(abs(area) / math.pi)
        chord_arr = np.asarray(chords, dtype=float)
        # Inscribed circle diameter via grid search inside hole bbox (exact medial maximum)
        # For convex/star holes, also compare against median/max head-on chord
        p_lo = np.min(lp.pts, axis=0)
        p_hi = np.max(lp.pts, axis=0)
        gx = np.linspace(p_lo[0], p_hi[0], 41)
        gy = np.linspace(p_lo[1], p_hi[1], 41)
        GX, GY = np.meshgrid(gx, gy, indexing="ij")
        pts_grid = np.column_stack([GX.ravel(), GY.ravel()])
        # Point-in-polygon (CW loop: reverse to CCW for standard winding)
        in_hole = _points_in_poly_2d(pts_grid, lp.pts[::-1])
        if np.any(in_hole):
            inside_pts = pts_grid[in_hole]
            dists = _dist_points_to_poly_2d(inside_pts, lp.pts)
            max_inscribed_diam = 2.0 * float(np.max(dists))
        else:
            max_inscribed_diam = float(np.median(chord_arr)) if len(chord_arr) else min(dx, dy)

        detected_holes.append({
            "name": lp.name,
            "signed_area": round(area, 6),
            "bbox_dx": round(dx, 6),
            "bbox_dy": round(dy, 6),
            "bbox_min": round(min(dx, dy), 6),
            "bbox_max": round(max(dx, dy), 6),
            "raw_min_ray_chord": round(raw_min_chord, 6) if raw_min_chord < float("inf") else None,
            "headon_min_chord": round(float(np.min(chord_arr)), 6) if len(chord_arr) else None,
            "headon_median_chord": round(float(np.median(chord_arr)), 6) if len(chord_arr) else None,
            "max_inscribed_diam": round(max_inscribed_diam, 6),
            "eq_diam": round(eq_diam, 6),
        })

    return {"detected_holes": detected_holes, "rejected_outer_loops": rejected_outer_loops}


def _points_in_poly_2d(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test."""
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-30) + x1)
        inside ^= cond
    return inside


def _dist_points_to_poly_2d(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Minimum Euclidean distance from each point in pts (M,2) to closed polyline."""
    d2_min = np.full(len(pts), np.inf, dtype=float)
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 < 1e-24:
            continue
        t = np.clip(np.sum((pts - a) * ab, axis=1) / ab2, 0.0, 1.0)
        proj = a + t[:, None] * ab
        d2 = np.sum((pts - proj) ** 2, axis=1)
        d2_min = np.minimum(d2_min, d2)
    return np.sqrt(d2_min)


# =============================================================================
# PART B: 3D Triangulated B-Rep Shell Topology + Outward-Ray + Azimuthal Enclosure
# =============================================================================

@dataclass
class TriMesh3D:
    verts: np.ndarray  # (V, 3)
    tris: np.ndarray   # (F, 3) int


def mesh_shell_topology(mesh: TriMesh3D) -> List[Dict[str, object]]:
    """Decompose closed 3D triangulated B-rep into connected shells and compute signed volume & genus."""
    V = mesh.verts
    F = mesh.tris
    n_f = len(F)
    # Build face-adjacency via shared undirected edges
    edge_to_tris: Dict[Tuple[int, int], List[int]] = {}
    for fi in range(n_f):
        a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_to_tris.setdefault(key, []).append(fi)

    seen = np.zeros(n_f, dtype=bool)
    shells = []
    for start in range(n_f):
        if seen[start]:
            continue
        q = deque([start])
        seen[start] = True
        f_list = []
        while q:
            cur = q.popleft()
            f_list.append(cur)
            a, b, c = int(F[cur, 0]), int(F[cur, 1]), int(F[cur, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                for nb in edge_to_tris[key]:
                    if not seen[nb]:
                        seen[nb] = True
                        q.append(nb)
        sub_F = F[f_list]
        verts_used = set(sub_F.ravel().tolist())
        edges_used = set()
        vol = 0.0
        for tri in sub_F:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v in ((a, b), (b, c), (c, a)):
                edges_used.add((u, v) if u < v else (v, u))
            v0, v1, v2 = V[a], V[b], V[c]
            vol += float(np.dot(v0, np.cross(v1, v2))) / 6.0
        chi = len(verts_used) - len(edges_used) + len(f_list)
        genus = (2 - chi) // 2
        shells.append({
            "tri_indices": f_list,
            "n_verts": len(verts_used),
            "n_edges": len(edges_used),
            "n_tris": len(f_list),
            "signed_volume": vol,
            "euler_chi": chi,
            "genus": genus,
        })
    return shells


def ray_mesh_first_hit(
    origin: np.ndarray,
    direction: np.ndarray,
    V: np.ndarray,
    F: np.ndarray,
    tri_normals: np.ndarray,
    min_t: float = 1e-7,
) -> Optional[Tuple[float, np.ndarray, int]]:
    """Vectorized Moller-Trumbore ray-mesh first hit."""
    v0 = V[F[:, 0]]
    e1 = V[F[:, 1]] - v0
    e2 = V[F[:, 2]] - v0
    h = np.cross(direction, e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-13
    if not np.any(valid):
        return None
    idx = np.flatnonzero(valid)
    inv_a = 1.0 / a[idx]
    s = origin - v0[idx]
    u = inv_a * np.einsum("ij,ij->i", s, h[idx])
    m1 = (u >= -1e-9) & (u <= 1.0 + 1e-9)
    if not np.any(m1):
        return None
    idx = idx[m1]
    inv_a = inv_a[m1]
    s = s[m1]
    u = u[m1]
    q = np.cross(s, e1[idx])
    v = inv_a * np.dot(q, direction)
    m2 = (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
    if not np.any(m2):
        return None
    idx = idx[m2]
    inv_a = inv_a[m2]
    q = q[m2]
    t = inv_a * np.einsum("ij,ij->i", e2[idx], q)
    m3 = t > min_t
    if not np.any(m3):
        return None
    idx = idx[m3]
    t = t[m3]
    best = int(np.argmin(t))
    fi = int(idx[best])
    return float(t[best]), tri_normals[fi], fi


def classify_void_midpoint_3d(
    mid: np.ndarray,
    chord_dir: np.ndarray,
    V: np.ndarray,
    F: np.ndarray,
    tri_normals: np.ndarray,
    n_planes: int = 8,
    n_azim: int = 12,
) -> Tuple[str, float, float]:
    """Classify a candidate void midpoint `mid` via azimuthal cross-section enclosure.

    Rotates a plane P(phi) containing chord_dir around chord_dir.
    - Returns ('VOID_3D', enclosed_frac_all, cross_diam) if enclosed in ALL planes (b2 interior cavity).
    - Returns ('THROUGH_TUNNEL', 1.0, cross_diam) if exists plane P(phi*) with 100% azimuthal
      enclosure AND BOTH sides (+axis, -axis) perpendicular to P(phi*) escape (or re-enter only far away)
      vs 'BLIND_POCKET' if one side hits close floor and only one side escapes.
    - Returns ('OPEN_NOTCH', max_frac, 0.0) if NO plane has 100% enclosure (open U-slot / exterior concavity).
    """
    u = chord_dir / np.linalg.norm(chord_dir)
    tmp = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, tmp)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)

    plane_hit_fracs = []
    enclosed_planes = []

    thetas = np.linspace(0.0, 2.0 * math.pi, n_azim, endpoint=False)
    for pi_idx in range(n_planes):
        phi = math.pi * pi_idx / n_planes
        w = math.cos(phi) * e1 + math.sin(phi) * e2
        axis_normal = -math.sin(phi) * e1 + math.cos(phi) * e2  # normal to plane P(phi)
        hits_in_plane = 0
        dists = []
        for th in thetas:
            dvec = math.cos(th) * u + math.sin(th) * w
            hit = ray_mesh_first_hit(mid, dvec, V, F, tri_normals, min_t=1e-6)
            if hit is not None:
                hits_in_plane += 1
                dists.append(hit[0])
        frac = hits_in_plane / n_azim
        plane_hit_fracs.append(frac)
        if hits_in_plane == n_azim:
            # Cross-section diameter estimate from opposing ray pairs in this enclosed plane
            half = n_azim // 2
            pair_diams = [dists[k] + dists[k + half] for k in range(half)]
            enclosed_planes.append((axis_normal, float(np.min(pair_diams)), float(np.median(pair_diams))))

    if not enclosed_planes:
        return "OPEN_NOTCH", float(max(plane_hit_fracs)), 0.0

    if len(enclosed_planes) == n_planes:
        # Enclosed in EVERY plane -> closed 3D interior void (or completely enclosed pocket)
        # Check minimum cross-section diameter
        min_d = min(ep[1] for ep in enclosed_planes)
        return "VOID_3D", 1.0, min_d

    # Exists at least one 100%-enclosed plane, and at least one non-enclosed plane -> tunnel or blind pocket!
    # Check escape along +/- axis_normal of the best enclosed plane (minimum cross-section diameter)
    best_ep = min(enclosed_planes, key=lambda ep: ep[2])
    axis_n, min_d, med_d = best_ep
    hit_pos = ray_mesh_first_hit(mid, axis_n, V, F, tri_normals, min_t=1e-6)
    hit_neg = ray_mesh_first_hit(mid, -axis_n, V, F, tri_normals, min_t=1e-6)
    if hit_pos is None and hit_neg is None:
        return "THROUGH_TUNNEL", 1.0, min_d
    if (hit_pos is None) != (hit_neg is None):
        return "BLIND_POCKET", 1.0, min_d
    # Both hit along axis_n (e.g., bent/curved/L-shaped tunnel or torus eye hitting other side?):
    # On a torus eye, +/- z BOTH escape to infinity (hit_pos is None and hit_neg is None)!
    return "THROUGH_TUNNEL", 1.0, min_d


def detect_l_hole_3d(mesh: TriMesh3D, head_on_cos: float = 0.5) -> Dict[str, object]:
    """Full 3D B-rep L_hole detector combining shell topology (genus & signed volume)
    with outward-ray casting and azimuthal cross-section enclosure filtering.
    """
    V, F = mesh.verts, mesh.tris
    shells = mesh_shell_topology(mesh)
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    raw_n = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(raw_n, axis=1, keepdims=True)
    tri_normals = raw_n / np.maximum(lens, 1e-15)
    centroids = (v0 + v1 + v2) / 3.0

    # Ensure total signed volume is positive (flip normals if overall mesh is inverted)
    total_vol = sum(s["signed_volume"] for s in shells)
    flip = -1.0 if total_vol < 0.0 else 1.0
    tri_normals = flip * tri_normals

    tunnel_diams = []
    void_diams = []
    rejected_notches = []
    rejected_blind = []
    naive_min_outward = float("inf")

    for sh in shells:
        sh_vol = flip * sh["signed_volume"]
        is_void_shell = sh_vol < -1e-12
        has_tunnel = sh["genus"] >= 1
        tri_ids = sh["tri_indices"]

        # Record naive outward hits even on genus-0 shells to show what naive ray-casting breaks on!
        for fi in tri_ids:
            p = centroids[fi]
            n_out = tri_normals[fi]
            hit = ray_mesh_first_hit(p, n_out, V, F, tri_normals, min_t=1e-6)
            if hit is None:
                continue
            t, nh, _ = hit
            if float(np.dot(n_out, -nh)) < head_on_cos:
                continue
            if t < naive_min_outward:
                naive_min_outward = t

            if not is_void_shell and not has_tunnel:
                # Topologically guaranteed no through-tunnel and no interior void on this shell!
                rejected_notches.append(t)
                continue

            mid = p + 0.5 * t * n_out
            cls, frac, cross_d = classify_void_midpoint_3d(mid, n_out, V, F, tri_normals)
            if is_void_shell or cls == "VOID_3D":
                void_diams.append(min(t, cross_d) if cross_d > 0 else t)
            elif cls == "THROUGH_TUNNEL":
                tunnel_diams.append(min(t, cross_d) if cross_d > 0 else t)
            elif cls == "BLIND_POCKET":
                rejected_blind.append(t)
            else:
                rejected_notches.append(t)

    return {
        "n_shells": len(shells),
        "shells_summary": [
            {"n_tris": s["n_tris"], "signed_vol": round(flip * s["signed_volume"], 5), "chi": s["euler_chi"], "genus": s["genus"]}
            for s in shells
        ],
        "naive_min_outward_chord": round(naive_min_outward, 5) if naive_min_outward < float("inf") else None,
        "detected_tunnel_count": len(tunnel_diams),
        "L_tunnel_median": round(float(np.median(tunnel_diams)), 5) if tunnel_diams else None,
        "L_tunnel_min": round(float(np.min(tunnel_diams)), 5) if tunnel_diams else None,
        "detected_void_count": len(void_diams),
        "L_void_median": round(float(np.median(void_diams)), 5) if void_diams else None,
        "L_void_min": round(float(np.min(void_diams)), 5) if void_diams else None,
        "rejected_notch_rays": len(rejected_notches),
        "rejected_blind_rays": len(rejected_blind),
    }


# =============================================================================
# PART C: Synthetic 3D B-Rep Generators (Watertight Oriented Meshes)
# =============================================================================

def make_3d_torus_mesh(R_maj: float, r_min: float, nu: int = 24, nv: int = 16) -> TriMesh3D:
    verts = []
    for i in range(nu):
        u = 2.0 * math.pi * i / nu
        cu, su = math.cos(u), math.sin(u)
        for j in range(nv):
            v = 2.0 * math.pi * j / nv
            cv, sv = math.cos(v), math.sin(v)
            verts.append([(R_maj + r_min * cv) * cu, (R_maj + r_min * cv) * su, r_min * sv])
    tris = []
    for i in range(nu):
        inxt = (i + 1) % nu
        for j in range(nv):
            jnxt = (j + 1) % nv
            a = i * nv + j
            b = inxt * nv + j
            c = inxt * nv + jnxt
            d = i * nv + jnxt
            tris.append([a, b, c])
            tris.append([a, c, d])
    return TriMesh3D(np.asarray(verts, dtype=float), np.asarray(tris, dtype=int))


def make_3d_box_with_cyl_tunnel_and_optional_notch(
    L: float = 4.0, H: float = 2.0, R_hole: float = 0.5, n_circ: int = 24,
    add_notch: bool = False, notch_w: float = 0.05, notch_depth: float = 0.8,
) -> TriMesh3D:
    """Watertight 3D extruded prism [0,L]x[0,L]x[0,H] with circular through-tunnel at (L/2, L/2)
    and optional narrow exterior U-notch on the x=L face (width notch_w, depth notch_depth).
    """
    # Build outer 2D CCW polygon
    if not add_notch:
        outer = [(0.0, 0.0), (L, 0.0), (L, L), (0.0, L)]
    else:
        ym = 0.5 * L
        outer = [
            (0.0, 0.0),
            (L, 0.0),
            (L, ym - 0.5 * notch_w),
            (L - notch_depth, ym - 0.5 * notch_w),
            (L - notch_depth, ym + 0.5 * notch_w),
            (L, ym + 0.5 * notch_w),
            (L, L),
            (0.0, L),
        ]
    # Build inner hole 2D CW polygon (centered at (0.35*L, 0.5*L) so it clears the notch cleanly)
    cx, cy = (0.35 * L if add_notch else 0.5 * L), 0.5 * L
    inner = [
        (cx + R_hole * math.cos(-2.0 * math.pi * k / n_circ),
         cy + R_hole * math.sin(-2.0 * math.pi * k / n_circ))
        for k in range(n_circ)
    ]

    # Triangulate top/bottom annulus cleanly via radial fan from inner ring to outer vertices?
    # Better: use an explicit radial ring of outer boundary samples matching n_circ!
    # Wait: even simpler, build a watertight mesh of a cylindrical pipe (annular prism) + attach U-notch box on side,
    # OR triangulate using exact fan on a radial outer boundary!
    # Let's build outer loop by mapping angle theta around (cx, cy) onto the outer polygon boundary (star-shaped!)
    def ray_to_outer(th: float) -> Tuple[float, float]:
        dx, dy = math.cos(th), math.sin(th)
        best_t = 1e18
        n_o = len(outer)
        for i in range(n_o):
            p0 = np.array(outer[i])
            p1 = np.array(outer[(i + 1) % n_o])
            v = p1 - p0
            det = dx * (-v[1]) - dy * (-v[0])
            if abs(det) < 1e-14:
                continue
            rhs = p0 - np.array([cx, cy])
            t = (rhs[0] * (-v[1]) - rhs[1] * (-v[0])) / det
            u = (dx * rhs[1] - dy * rhs[0]) / det
            if t > 1e-9 and -1e-9 <= u <= 1.0 + 1e-9 and t < best_t:
                best_t = t
        return (cx + best_t * dx, cy + best_t * dy)

    # Collect all angles from outer vertices + uniform n_circ angles so every corner of outer (including notch!) is exact!
    angles = [2.0 * math.pi * k / n_circ for k in range(n_circ)]
    for ox, oy in outer:
        th = math.atan2(oy - cy, ox - cx) % (2.0 * math.pi)
        angles.append(th)
    angles.sort()
    # Deduplicate close angles
    uniq_angles = []
    for a in angles:
        if not uniq_angles or abs(a - uniq_angles[-1]) > 1e-6:
            uniq_angles.append(a)
    if abs(uniq_angles[0] + 2.0 * math.pi - uniq_angles[-1]) < 1e-6:
        uniq_angles.pop()

    M = len(uniq_angles)
    # Vertices: 0..M-1 outer bottom, M..2M-1 outer top, 2M..3M-1 inner bottom, 3M..4M-1 inner top
    verts = []
    outer_pts = [ray_to_outer(a) for a in uniq_angles]
    inner_pts = [(cx + R_hole * math.cos(a), cy + R_hole * math.sin(a)) for a in uniq_angles]
    for x, y in outer_pts:
        verts.append([x, y, 0.0])
    for x, y in outer_pts:
        verts.append([x, y, H])
    for x, y in inner_pts:
        verts.append([x, y, 0.0])
    for x, y in inner_pts:
        verts.append([x, y, H])

    tris = []
    for i in range(M):
        inxt = (i + 1) % M
        ob0, ob1 = i, inxt
        ot0, ot1 = M + i, M + inxt
        ib0, ib1 = 2 * M + i, 2 * M + inxt
        it0, it1 = 3 * M + i, 3 * M + inxt
        # Outer wall (outward normal)
        tris.append([ob0, ob1, ot1])
        tris.append([ob0, ot1, ot0])
        # Inner tunnel wall (normal points INWARD toward tunnel center = outward from solid!)
        tris.append([ib0, it1, ib1])
        tris.append([ib0, it0, it1])
        # Top cap (normal +z)
        tris.append([it0, ot0, ot1])
        tris.append([it0, ot1, it1])
        # Bottom cap (normal -z)
        tris.append([ib0, ob1, ob0])
        tris.append([ib0, ib1, ob1])

    return TriMesh3D(np.asarray(verts, dtype=float), np.asarray(tris, dtype=int))


def make_3d_u_bracket_mesh(L: float = 4.0, H: float = 2.0, slot_w: float = 0.04, slot_d: float = 2.5) -> TriMesh3D:
    """Simply-connected 3D U-bracket (genus 0, b1 = 0) with deep narrow slot of width slot_w."""
    ym = 0.5 * L
    poly = [
        (0.0, 0.0), (L, 0.0),
        (L, ym - 0.5 * slot_w), (L - slot_d, ym - 0.5 * slot_w),
        (L - slot_d, ym + 0.5 * slot_w), (L, ym + 0.5 * slot_w),
        (L, L), (0.0, L),
    ]
    # Extrude star-shaped around center (0.5*(L - slot_d), ym)
    cx, cy = 0.5 * (L - slot_d), ym
    M = len(poly)
    verts = [[x, y, 0.0] for x, y in poly] + [[x, y, H] for x, y in poly] + [[cx, cy, 0.0], [cx, cy, H]]
    cb, ct = 2 * M, 2 * M + 1
    tris = []
    for i in range(M):
        inxt = (i + 1) % M
        tris.append([i, inxt, M + inxt])
        tris.append([i, M + inxt, M + i])
        tris.append([ct, M + i, M + inxt])
        tris.append([cb, inxt, i])
    return TriMesh3D(np.asarray(verts, dtype=float), np.asarray(tris, dtype=int))


def make_3d_hollow_box_mesh(L: float = 4.0, r_void: float = 0.6) -> TriMesh3D:
    """Box [0,L]^3 with enclosed spherical void of radius r_void at center (2 shells, b2 = 1)."""
    # Outer box (12 tris, CCW outward)
    bv = np.array([
        [0, 0, 0], [L, 0, 0], [L, L, 0], [0, L, 0],
        [0, 0, L], [L, 0, L], [L, L, L], [0, L, L],
    ], dtype=float)
    bf = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    # Inner sphere (UV sphere with inverted orientation so normals point INTO the void!)
    n_lat, n_lon = 10, 16
    c = np.array([0.5 * L, 0.5 * L, 0.5 * L])
    sv = [c + np.array([0.0, 0.0, r_void]), c + np.array([0.0, 0.0, -r_void])]
    for ilat in range(1, n_lat):
        phi = math.pi * ilat / n_lat
        sp, cp = math.sin(phi), math.cos(phi)
        for ilon in range(n_lon):
            th = 2.0 * math.pi * ilon / n_lon
            sv.append(c + r_void * np.array([sp * math.cos(th), sp * math.sin(th), cp]))
    sv = np.asarray(sv, dtype=float)
    sf = []
    # Top cap (inverted for negative signed volume)
    for ilon in range(n_lon):
        inxt = (ilon + 1) % n_lon
        sf.append([0, 2 + inxt, 2 + ilon])
    # Middle quads
    for ilat in range(n_lat - 2):
        r0 = 2 + ilat * n_lon
        r1 = 2 + (ilat + 1) * n_lon
        for ilon in range(n_lon):
            inxt = (ilon + 1) % n_lon
            sf.append([r0 + ilon, r0 + inxt, r1 + inxt])
            sf.append([r0 + ilon, r1 + inxt, r1 + ilon])
    # Bottom cap
    rlast = 2 + (n_lat - 2) * n_lon
    for ilon in range(n_lon):
        inxt = (ilon + 1) % n_lon
        sf.append([1, rlast + ilon, rlast + inxt])
    sf = np.asarray(sf, dtype=int) + len(bv)
    return TriMesh3D(np.vstack([bv, sv]), np.vstack([bf, sf]))


def run_exp2() -> Dict[str, object]:
    print("=== EXPERIMENT 2: Automatic L_hole Detection (2D & 3D Trimmed B-Reps) ===")

    # 2D Test Cases
    print("\n--- 2A: 2D Trimmed B-Reps ---")
    n_c = 64
    th = np.linspace(0.0, 2.0 * math.pi, n_c, endpoint=False)
    outer_sq = Loop2D("outer_square", np.array([[0, 0], [4, 0], [4, 4], [0, 4]], dtype=float))
    # Case 1: Circular hole R=0.5 (exact L_hole = 1.0)
    hole_circ = Loop2D("circle_R0.5", np.column_stack([2.0 + 0.5 * np.cos(-th), 2.0 + 0.5 * np.sin(-th)]))
    # Case 2: Elliptical hole a=0.8, b=0.3 (minor=0.6, major=1.6)
    hole_ell = Loop2D("ellipse_a0.8_b0.3", np.column_stack([2.0 + 0.8 * np.cos(-th), 2.0 + 0.3 * np.sin(-th)]))
    # Case 3: Equilateral triangle hole (acute 60-deg corners! side=1.0 -> inscribed diam = 1/sqrt(3) = 0.57735)
    tri_r = 1.0 / math.sqrt(3.0)
    tri_pts = np.array([[2.0 + tri_r * math.cos(-2 * math.pi * k / 3), 2.0 + tri_r * math.sin(-2 * math.pi * k / 3)] for k in range(3)])
    # Subdivide edges to get multiple samples near corners
    tri_sub = []
    for k in range(3):
        p0, p1 = tri_pts[k], tri_pts[(k + 1) % 3]
        for s in np.linspace(0.0, 1.0, 8, endpoint=False):
            tri_sub.append((1 - s) * p0 + s * p1)
    hole_tri = Loop2D("triangle_60deg_side1", np.asarray(tri_sub))
    # Case 4: Slit C-ring (simply connected outer loop with thin gap delta_gap = 0.002!)
    gap = 0.002
    c_ring_outer = Loop2D("slit_C_ring_gap0.002", np.array([
        [0, 0], [4, 0], [4, 2 - gap / 2], [3, 2 - gap / 2], [3, 1], [1, 1], [1, 3], [3, 3], [3, 2 + gap / 2], [4, 2 + gap / 2], [4, 4], [0, 4]
    ], dtype=float))

    res_2d = {}
    for label, lps in [
        ("plate_with_circle_and_ellipse_and_tri", [outer_sq, hole_circ, hole_ell, hole_tri]),
        ("slit_C_ring_gap_0.002", [c_ring_outer]),
    ]:
        r = detect_l_hole_2d(lps)
        res_2d[label] = r
        print(f"  [{label}]")
        for h in r["detected_holes"]:
            print(f"    HOLE {h['name']:22s}: raw_min={h['raw_min_ray_chord']}, headon_min={h['headon_min_chord']}, headon_med={h['headon_median_chord']}, inscribed_D={h['max_inscribed_diam']}, bbox=({h['bbox_dx']},{h['bbox_dy']})")
        for o in r["rejected_outer_loops"]:
            print(f"    OUTER {o['name']:21s}: naive_outward_min={o['naive_outward_min_hit']} -> {o['status']}")

    # 3D Test Cases
    print("\n--- 2B: 3D Triangulated B-Reps (Tunnels, Tori, Voids, Exterior U-Notches) ---")
    res_3d = {}
    cases_3d = [
        ("torus_R2.0_r0.6_eye2.8", make_3d_torus_mesh(2.0, 0.6, nu=20, nv=14), "exact eye diam = 2.80"),
        ("cyl_tunnel_D1.0_clean", make_3d_box_with_cyl_tunnel_and_optional_notch(4.0, 2.0, 0.5, n_circ=20, add_notch=False), "exact tunnel D = 1.00"),
        ("cyl_tunnel_D1.0_plus_notch0.05", make_3d_box_with_cyl_tunnel_and_optional_notch(4.0, 2.0, 0.5, n_circ=20, add_notch=True, notch_w=0.05, notch_depth=0.8), "exact tunnel D = 1.00, notch = 0.05 (MUST REJECT NOTCH)"),
        ("u_bracket_slot0.04_genus0", make_3d_u_bracket_mesh(4.0, 2.0, slot_w=0.04, slot_d=2.5), "exact b1=0, b2=0 (MUST REJECT SLOT)"),
        ("hollow_box_sphere_void_D1.2", make_3d_hollow_box_mesh(4.0, r_void=0.6), "exact void D = 1.20 (b2=1)"),
    ]
    for name, mesh, note in cases_3d:
        r = detect_l_hole_3d(mesh)
        res_3d[name] = {"note": note, **r}
        print(f"  [{name}] ({note})")
        print(f"    shells={r['shells_summary']}")
        print(f"    naive_min={r['naive_min_outward_chord']} | tunnel_med={r['L_tunnel_median']} (min={r['L_tunnel_min']}, n={r['detected_tunnel_count']}) | void_med={r['L_void_median']} (n={r['detected_void_count']}) | rejected_notches={r['rejected_notch_rays']}")

    all_res = {"2d": res_2d, "3d": res_3d}
    out_path = os.path.join(os.path.dirname(__file__), "exp2_results.json")
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved Experiment 2 results to {out_path}")
    return all_res


if __name__ == "__main__":
    run_exp2()
