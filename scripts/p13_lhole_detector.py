#!/usr/bin/env python3
"""Certified 3-Stage Local Medial-Throat L_throat Detector (Theorem 3, MAJ-2 & MAJ-3 repairs).

Upgrades Route B's v2 detector by fixing every MAJ-2 failure mode:
  1. Enclosed genus >= 1 void shells (V < 0, g >= 1, e.g. toroidal cavity b=(1,1,1))
     measure BOTH void tube thickness AND tunnel eye diameter (Alexander duality).
  2. Overhang-facing exterior U-notch rejection: replaces line 396's naive 1D ray-escape
     heuristic with a 2D planar slice-loop enclosure + coarse 3D void-BFS portal check.
  3. Per-handle / per-throat local inscribed medial diameter L_throat(x) = 2 * r_medial(x),
     reporting L_throat_min per topological feature (catching Helmholtz 0.30 necks and
     3D dumbbell 0.40 necks without global-median dilution or acute-corner collapse).
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import numpy as np

# Reuse clean 2D/3D mesh primitives and shell topology analyzer (vendored in scripts/)
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from exp2_lhole_detector import (
    TriMesh3D,
    make_3d_hollow_box_mesh,
    make_3d_torus_mesh,
    make_3d_u_bracket_mesh,
    mesh_shell_topology,
    ray_mesh_first_hit,
)
from exp2_lhole_detector_v2 import make_3d_box_hole_and_true_notch


# ---------------------------------------------------------------------------
# Additional Adversarial 3D Geometries from CARBON_EVAL.md (MAJ-2)
# ---------------------------------------------------------------------------

def make_3d_helmholtz_barrel(
    L: float = 4.0,
    H: float = 4.0,
    r_neck: float = 0.15,
    r_chamb: float = 1.0,
    n_circ: int = 24,
) -> TriMesh3D:
    """Block [0,L]^2 x [0,H] with axisymmetric stepped/tapered Helmholtz through-tunnel:
    narrow entry/exit necks (D = 2*r_neck = 0.30) and wide central chamber (D = 2*r_chamb = 2.00).
    Watertight genus-1 manifold shell.
    """
    cx, cy = 0.5 * L, 0.5 * L
    th = np.linspace(0.0, 2.0 * math.pi, n_circ, endpoint=False)
    # Build outer box shell [0,L]^2 x [0,H] with circular holes of radius r_neck at z=0 and z=H,
    # connected internally by axial tunnel profile r(z):
    if abs(r_chamb - r_neck) < 1e-12:
        z_prof = [0.0, H]
        r_prof = [r_neck, r_neck]
    else:
        z_prof = [0.0, 0.1 * H, 0.15 * H, 0.85 * H, 0.9 * H, H]
        r_prof = [r_neck, r_neck, r_chamb, r_chamb, r_neck, r_neck]

    verts: List[List[float]] = []
    # Top and bottom outer square boundary vertices (matched to n_circ rays from (cx, cy))
    def ray_sq(angle: float) -> Tuple[float, float]:
        dx, dy = math.cos(angle), math.sin(angle)
        ts = []
        if dx > 1e-12:
            ts.append((L - cx) / dx)
        elif dx < -1e-12:
            ts.append((0.0 - cx) / dx)
        if dy > 1e-12:
            ts.append((L - cy) / dy)
        elif dy < -1e-12:
            ts.append((0.0 - cy) / dy)
        t = min(ts)
        return cx + t * dx, cy + t * dy

    # Ensure square corners are included in angles
    angles = list(th)
    for ox, oy in ((0.0, 0.0), (L, 0.0), (L, L), (0.0, L)):
        angles.append(math.atan2(oy - cy, ox - cx) % (2.0 * math.pi))
    angles.sort()
    uniq = []
    for a in angles:
        if not uniq or abs(a - uniq[-1]) > 1e-7:
            uniq.append(a)
    if abs(uniq[0] + 2.0 * math.pi - uniq[-1]) < 1e-7:
        uniq.pop()
    M = len(uniq)

    sq_pts = [ray_sq(a) for a in uniq]
    # Outer rings at z=0 and z=H
    bot_out = [len(verts) + i for i in range(M)]
    verts.extend([[x, y, 0.0] for x, y in sq_pts])
    top_out = [len(verts) + i for i in range(M)]
    verts.extend([[x, y, H] for x, y in sq_pts])

    # Tunnel profile rings
    rings = []
    for zv, rv in zip(z_prof, r_prof):
        ring_idx = [len(verts) + i for i in range(M)]
        verts.extend([[cx + rv * math.cos(a), cy + rv * math.sin(a), zv] for a in uniq])
        rings.append(ring_idx)

    tris: List[List[int]] = []
    for i in range(M):
        inxt = (i + 1) % M
        # Outer side walls (outward normal)
        tris.append([bot_out[i], bot_out[inxt], top_out[inxt]])
        tris.append([bot_out[i], top_out[inxt], top_out[i]])
        # Top cap z=H (+z normal, inner=rings[-1], outer=top_out)
        tris.append([rings[-1][i], top_out[i], top_out[inxt]])
        tris.append([rings[-1][i], top_out[inxt], rings[-1][inxt]])
        # Bottom cap z=0 (-z normal, inner=rings[0], outer=bot_out)
        tris.append([rings[0][i], bot_out[inxt], bot_out[i]])
        tris.append([rings[0][i], rings[0][inxt], bot_out[inxt]])
        # Internal tunnel wall (normal points INWARD toward tunnel centerline!)
        for k in range(len(rings) - 1):
            r0, r1 = rings[k], rings[k + 1]
            tris.append([r0[i], r1[inxt], r0[inxt]])
            tris.append([r0[i], r1[i], r1[inxt]])

    return TriMesh3D(np.asarray(verts, dtype=float), np.asarray(tris, dtype=int))


def make_3d_dumbbell_cavity_mesh(
    box_size: Tuple[float, float, float] = (10.0, 7.0, 7.0),
    r_lobe: float = 1.60,
    r_neck: float = 0.20,
    sep_x: float = 3.80,
) -> TriMesh3D:
    """Outer box [0,10]x[0,7]^2 with an internal dumbbell cavity (b=(1,0,1)):
    two lobes of radius r_lobe (D=3.20) joined by a thin neck of radius r_neck (D=0.40).
    """
    Lx, Ly, Lz = box_size
    outer_v = np.array([
        [0, 0, 0], [Lx, 0, 0], [Lx, Ly, 0], [0, Ly, 0],
        [0, 0, Lz], [Lx, 0, Lz], [Lx, Ly, Lz], [0, Ly, Lz],
    ], dtype=float)
    outer_f = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ], dtype=int)

    # Surface of revolution along x around center (0.5*Lx, 0.5*Ly, 0.5*Lz)
    cx, cy, cz = 0.5 * Lx, 0.5 * Ly, 0.5 * Lz
    # Smooth dumbbell profile r(x_local) for x_local in [-3.5, 3.5]
    n_x = 32
    n_th = 24
    # Build piecewise revolution from left cap -> left lobe -> neck -> right lobe -> right cap
    x_half = 0.5 * sep_x
    pts_xr: List[Tuple[float, float]] = []
    # Left lobe: centered at -x_half, radius r_lobe, theta from pi down to asin(r_neck/r_lobe)
    th_join = math.asin(min(0.99, r_neck / r_lobe))
    for k in range(1, 10):
        ang = math.pi - (math.pi - th_join) * (k / 10.0)
        pts_xr.append((-x_half + r_lobe * math.cos(ang), r_lobe * math.sin(ang)))
    # Neck segment
    x_j = -x_half + r_lobe * math.cos(th_join)
    for k in range(6):
        t = k / 5.0
        pts_xr.append((x_j * (1.0 - t) + (-x_j) * t, r_neck))
    # Right lobe: from pi-th_join down to 0
    for k in range(1, 10):
        ang = th_join * (1.0 - k / 10.0)
        pts_xr.append((x_half + r_lobe * math.cos(ang), r_lobe * math.sin(ang)))

    # Build cavity surface (inward normal -> negative signed volume!)
    v_cav = [[cx - x_half - r_lobe, cy, cz]]
    for xl, rl in pts_xr:
        for j in range(n_th):
            ph = 2.0 * math.pi * j / n_th
            v_cav.append([cx + xl, cy + rl * math.cos(ph), cz + rl * math.sin(ph)])
    end_idx = len(v_cav)
    v_cav.append([cx + x_half + r_lobe, cy, cz])

    f_cav = []
    # Left cap (ring 0 is indices 1..n_th); outward from cavity = inward to solid!
    for j in range(n_th):
        jn = (j + 1) % n_th
        f_cav.append([0, 1 + jn, 1 + j])
    n_rings = len(pts_xr)
    for ri in range(n_rings - 1):
        b0 = 1 + ri * n_th
        b1 = 1 + (ri + 1) * n_th
        for j in range(n_th):
            jn = (j + 1) % n_th
            f_cav.append([b0 + j, b0 + jn, b1 + jn])
            f_cav.append([b0 + j, b1 + jn, b1 + j])
    last_b = 1 + (n_rings - 1) * n_th
    for j in range(n_th):
        jn = (j + 1) % n_th
        f_cav.append([last_b + j, last_b + jn, end_idx])

    # Ensure cavity has negative signed volume (inward normal to cavity)
    v_cav_arr = np.asarray(v_cav, dtype=float)
    f_cav_arr = np.asarray(f_cav, dtype=int)
    v0, v1, v2 = v_cav_arr[f_cav_arr[:, 0]], v_cav_arr[f_cav_arr[:, 1]], v_cav_arr[f_cav_arr[:, 2]]
    sv = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if sv > 0:
        f_cav_arr = f_cav_arr[:, [0, 2, 1]]

    all_v = np.vstack([outer_v, v_cav_arr])
    all_f = np.vstack([outer_f, f_cav_arr + len(outer_v)])
    return TriMesh3D(all_v, all_f)


def make_3d_box_hole_overhang_notch(
    L: float = 4.0,
    H: float = 2.0,
    R_hole: float = 0.5,
    notch_w: float = 0.05,
) -> TriMesh3D:
    """Watertight genus-1 block with D=1.00 through-tunnel AND an exterior 0.05 U-notch
    facing a protruding overhang flange (the CARBON_EVAL MAJ-2 overhang counterexample!).
    """
    # Base block [0,3]x[0,4]x[0,H] with D=1.00 hole at (1.5, 2.0), plus
    # upper-right & lower-right flanges extending to x=4.0 leaving y in [1.975, 2.025] open,
    # PLUS an overhang bridge flange at x in [4.3, 4.7], y in [1.0, 3.0], z in [0, H]
    # attached cleanly via top/bottom plates at y=[0,4], forming an exterior pocket facing the notch.
    # Actually simplest exact watertight manifold: start from make_3d_box_hole_and_true_notch
    # and add a small detached/attached baffle box or L-overhang at x=4.30!
    base = make_3d_box_hole_and_true_notch(L=4.0, H=H, R_hole=R_hole, notch_w=notch_w, notch_depth=0.9, n_circ=20)
    # Add an exterior C-overhang wall box [4.30, 4.60] x [1.0, 3.0] x [0, H] as a second shell or bridge:
    # Even on a separate solid block facing the notch, ray-tracing hits the overhang at x=4.30!
    ov_v = np.array([
        [4.30, 1.0, 0.0], [4.60, 1.0, 0.0], [4.60, 3.0, 0.0], [4.30, 3.0, 0.0],
        [4.30, 1.0, H],   [4.60, 1.0, H],   [4.60, 3.0, H],   [4.30, 3.0, H],
    ], dtype=float)
    ov_f = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    return TriMesh3D(np.vstack([base.verts, ov_v]), np.vstack([base.tris, ov_f + len(base.verts)]))


def make_3d_hollow_torus_box(
    box_L: float = 8.0,
    R_maj: float = 1.70,
    r_min: float = 1.50,
) -> TriMesh3D:
    """Outer box [0,8]^3 with an ENCLOSED genus-1 toroidal cavity (b=(1,1,1), V_inner<0, g=1)."""
    outer_v = np.array([
        [0, 0, 0], [box_L, 0, 0], [box_L, box_L, 0], [0, box_L, 0],
        [0, 0, box_L], [box_L, 0, box_L], [box_L, box_L, box_L], [0, box_L, box_L],
    ], dtype=float)
    outer_f = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    tor = make_3d_torus_mesh(R_maj, r_min, nu=24, nv=16)
    tor_verts = tor.verts + np.array([0.5 * box_L, 0.5 * box_L, 0.5 * box_L])
    # Flip torus orientation to form an enclosed toroidal cavity (V < 0)
    tor_f = tor.tris[:, [0, 2, 1]]
    return TriMesh3D(np.vstack([outer_v, tor_verts]), np.vstack([outer_f, tor_f + len(outer_v)]))


# ---------------------------------------------------------------------------
# Topological Portal & Planar Slice-Loop Enclosure Classifier (v3)
# ---------------------------------------------------------------------------

def _point_in_loop_2d(pt: Tuple[float, float], segs: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]]) -> bool:
    px, py = pt
    ang = 0.0
    for (x0, y0), (x1, y1) in segs:
        ax, ay = x0 - px, y0 - py
        bx, by = x1 - px, y1 - py
        ang += math.atan2(ax * by - ay * bx, ax * bx + ay * by)
    return abs(ang) > math.pi


def _point_to_seg_dist_sq_2d(px: float, py: float, p0: Tuple[float, float], p1: Tuple[float, float]) -> float:
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    if l2 < 1e-24:
        return (px - x0) ** 2 + (py - y0) ** 2
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
    qx, qy = x0 + t * dx, y0 + t * dy
    return (px - qx) ** 2 + (py - qy) ** 2


def _max_inscribed_disk_diam_2d(
    segs: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
    n_grid: int = 11,
) -> float:
    """Compute Chebyshev maximum inscribed disk diameter inside a 2D closed polygon loop (vectorized)."""
    if not segs:
        return 0.0
    s_arr = np.asarray(segs, dtype=np.float64)  # (M, 2, 2)
    p0 = s_arr[:, 0, :]  # (M, 2)
    p1 = s_arr[:, 1, :]  # (M, 2)
    xmin, ymin = np.minimum(p0.min(axis=0), p1.min(axis=0))
    xmax, ymax = np.maximum(p0.max(axis=0), p1.max(axis=0))
    dx, dy = float(xmax - xmin), float(ymax - ymin)
    if dx < 1e-12 or dy < 1e-12:
        return 0.0

    d_seg = p1 - p0  # (M, 2)
    l2 = np.sum(d_seg * d_seg, axis=1)  # (M,)
    l2_safe = np.where(l2 < 1e-24, 1.0, l2)

    def _eval_pts(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # pts: (K, 2) -> returns (inside_mask (K,), min_r2 (K,))
        a = p0[None, :, :] - pts[:, None, :]  # (K, M, 2)
        b = p1[None, :, :] - pts[:, None, :]  # (K, M, 2)
        cross = a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]
        dot = a[:, :, 0] * b[:, :, 0] + a[:, :, 1] * b[:, :, 1]
        ang = np.sum(np.arctan2(cross, dot), axis=1)
        inside = np.abs(ang) > math.pi
        diff = pts[:, None, :] - p0[None, :, :]
        t = np.clip(np.sum(diff * d_seg[None, :, :], axis=2) / l2_safe[None, :], 0.0, 1.0)
        proj = p0[None, :, :] + t[:, :, None] * d_seg[None, :, :]
        r2 = np.min(np.sum((pts[:, None, :] - proj) ** 2, axis=2), axis=1)
        return inside, r2

    gx = np.linspace(xmin + 0.5 * dx / n_grid, xmax - 0.5 * dx / n_grid, n_grid)
    gy = np.linspace(ymin + 0.5 * dy / n_grid, ymax - 0.5 * dy / n_grid, n_grid)
    GX, GY = np.meshgrid(gx, gy)
    pts = np.column_stack([GX.ravel(), GY.ravel()])
    pts = np.vstack([[[0.0, 0.0]], pts])
    ins, r2 = _eval_pts(pts)
    valid = np.flatnonzero(ins)
    if len(valid) == 0:
        return 0.0
    best_i = int(valid[int(np.argmax(r2[valid]))])
    best_pt = pts[best_i]
    best_r2 = float(r2[best_i])

    # 1-level local zoom refinement
    step_x, step_y = dx / n_grid, dy / n_grid
    offs = np.arange(-3, 4) * 0.35
    OX, OY = np.meshgrid(best_pt[0] + offs * step_x, best_pt[1] + offs * step_y)
    zpts = np.column_stack([OX.ravel(), OY.ravel()])
    ins_z, r2_z = _eval_pts(zpts)
    valid_z = np.flatnonzero(ins_z)
    if len(valid_z) > 0:
        bz = int(valid_z[int(np.argmax(r2_z[valid_z]))])
        if float(r2_z[bz]) > best_r2:
            best_r2 = float(r2_z[bz])

    return 2.0 * math.sqrt(max(0.0, best_r2))


def _void_connected_across_slice(
    V: np.ndarray,
    F: np.ndarray,
    tri_normals: np.ndarray,
    mid: np.ndarray,
    axis_n: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    loop_segs: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
    local_d: float,
) -> bool:
    """Scale-free bidirectional ray-bounce + exterior-escape 3D void-BFS portal check (FATAL-6 fix).

    Verifies whether mid - dn*axis_n and mid + dp*axis_n connect inside R^3 \\ (Omega \\cup D_slice),
    handling double-baffled straight tunnels, L-shaped/curved tunnels, and enclosed toroidal cavities
    while strictly rejecting blind pockets/keyways whose exit passes through D_slice.
    """
    bmin = np.min(V, axis=0)
    bmax = np.max(V, axis=0)
    mesh_diag = max(float(np.linalg.norm(bmax - bmin)), 1e-12)
    min_t_rel = 1e-7 * mesh_diag

    hp = ray_mesh_first_hit(mid, axis_n, V, F, tri_normals, min_t=min_t_rel)
    hn = ray_mesh_first_hit(mid, -axis_n, V, F, tri_normals, min_t=min_t_rel)
    if hp is None and hn is None:
        return True

    tp = hp[0] if hp is not None else 1e9 * mesh_diag
    tn = hn[0] if hn is not None else 1e9 * mesh_diag
    dp = min(0.25 * max(local_d, 1e-9 * mesh_diag), 0.45 * tp)
    dn = min(0.25 * max(local_d, 1e-9 * mesh_diag), 0.45 * tn)
    if dp < 1e-12 * mesh_diag or dn < 1e-12 * mesh_diag:
        return False

    p_neg = mid - dn * axis_n
    p_pos = mid + dp * axis_n

    diag = 1.25 * mesh_diag
    q_step = max(0.20 * local_d, 1e-9 * mesh_diag)

    def _ray_hits_slice_t(q: np.ndarray, dhat: np.ndarray) -> float | None:
        denom = float(np.dot(dhat, axis_n))
        if abs(denom) < 1e-10:
            return None
        t_pl = -float(np.dot(q - mid, axis_n)) / denom
        if t_pl <= 1e-9:
            return None
        pt = q + t_pl * dhat - mid
        if _point_in_loop_2d((float(np.dot(pt, e1)), float(np.dot(pt, e2))), loop_segs):
            return t_pl
        return None

    def _seg_clear(pa: np.ndarray, pb: np.ndarray) -> bool:
        za = float(np.dot(pa - mid, axis_n))
        zb = float(np.dot(pb - mid, axis_n))
        if (za <= 0.0 <= zb) or (zb <= 0.0 <= za):
            if abs(zb - za) > 1e-12:
                frac = -za / (zb - za)
                if -1e-9 <= frac <= 1.0 + 1e-9:
                    pt = pa + frac * (pb - pa) - mid
                    if _point_in_loop_2d((float(np.dot(pt, e1)), float(np.dot(pt, e2))), loop_segs):
                        return False
        diff = pb - pa
        dist = float(np.linalg.norm(diff))
        if dist < 1e-12:
            return True
        dhat = diff / dist
        hit_f = ray_mesh_first_hit(pa, dhat, V, F, tri_normals, min_t=1e-7)
        if hit_f is not None and hit_f[0] <= dist + 1e-7:
            return False
        hit_b = ray_mesh_first_hit(pb, -dhat, V, F, tri_normals, min_t=1e-7)
        if hit_b is not None and hit_b[0] <= dist + 1e-7:
            return False
        return True

    def _qkey(pt: np.ndarray) -> Tuple[int, int, int]:
        return (
            int(round(float(pt[0]) / q_step)),
            int(round(float(pt[1]) / q_step)),
            int(round(float(pt[2]) / q_step)),
        )

    # 14 well-distributed bounce directions (local frame + 8 space diagonals)
    dirs: List[np.ndarray] = [
        axis_n, -axis_n, e1, -e1, e2, -e2,
    ]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                dv = sx * e1 + sy * e2 + sz * axis_n
                dirs.append(dv / float(np.linalg.norm(dv)))

    frontiers: List[deque[np.ndarray]] = [deque([p_neg]), deque([p_pos])]
    visited_keys: List[set] = [{_qkey(p_neg)}, {_qkey(p_pos)}]
    pts_seen: List[List[np.ndarray]] = [[p_neg], [p_pos]]
    reached_inf = [False, False]
    max_expansions = 120
    expansions = [0, 0]

    while (frontiers[0] and expansions[0] < max_expansions) or (frontiers[1] and expansions[1] < max_expansions):
        for side in (0, 1):
            if not frontiers[side] or expansions[side] >= max_expansions:
                continue
            q = frontiers[side].popleft()
            expansions[side] += 1
            opp = 1 - side
            # Direct visibility check against opposite frontier points (handles enclosed toroidal voids)
            for opt in pts_seen[opp][-12:]:
                if _seg_clear(q, opt):
                    return True

            for dhat in dirs:
                t_slice = _ray_hits_slice_t(q, dhat)
                hit = ray_mesh_first_hit(q, dhat, V, F, tri_normals, min_t=min_t_rel)
                if hit is None:
                    if t_slice is None:
                        reached_inf[side] = True
                        if reached_inf[0] and reached_inf[1]:
                            return True
                    else:
                        # Escapes past D_slice? Cannot cross D_slice, step just short of slice or skip
                        if t_slice > 0.2 * local_d:
                            cand = q + min(0.45 * t_slice, 0.45 * diag) * dhat
                            ck = _qkey(cand)
                            if ck not in visited_keys[side] and _seg_clear(q, cand):
                                visited_keys[side].add(ck)
                                frontiers[side].append(cand)
                                pts_seen[side].append(cand)
                    continue

                t_hit = hit[0]
                if t_slice is not None and t_slice <= t_hit + 1e-7 * mesh_diag:
                    t_eff = t_slice
                else:
                    t_eff = t_hit
                if t_eff < 0.08 * max(local_d, 1e-9 * mesh_diag):
                    continue
                for frac in (0.50, 0.85):
                    step_t = min(frac * t_eff, 0.45 * diag)
                    cand = q + step_t * dhat
                    ck = _qkey(cand)
                    if ck not in visited_keys[side] and _seg_clear(q, cand):
                        visited_keys[side].add(ck)
                        frontiers[side].append(cand)
                        pts_seen[side].append(cand)

    return False


def _slice_plane_loop_contains_point(
    V: np.ndarray,
    F: np.ndarray,
    tri_normals: np.ndarray,
    plane_pt: np.ndarray,
    plane_n: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    target_winding_sign: int = -1,
) -> Tuple[bool, float, np.ndarray, List[Tuple[Tuple[float, float], Tuple[float, float]]]]:
    """Intersect mesh triangles with plane (x - plane_pt) . plane_n = 0 to obtain exact 2D
    oriented boundary segments of Omega cap P (using n_tri x plane_n).
    Return (is_enclosed_inside_a_hole_or_void_loop, min_ray_pair_or_inscr).
    Using exact 2D angle-sum winding number eliminates vertex/edge ray-crossing degeneracies!
    """
    d = (V - plane_pt[None, :]) @ plane_n
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    df = d[F]
    pos = df > 0.0
    neg = df < 0.0
    hit_mask = np.any(pos, axis=1) & np.any(neg, axis=1)
    if not np.any(hit_mask):
        return False, 0.0, e2, []

    # Ensure (e1, e2, plane_n) is right-handed: if (e1 x e2) . plane_n < 0, swap e2 sign
    if float(np.dot(np.cross(e1, e2), plane_n)) < 0.0:
        e2 = -e2

    segs_2d: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    hit_fids = np.nonzero(hit_mask)[0]
    F_h = F[hit_fids]
    df_h = df[hit_fids]
    # Vectorized edge-plane intersection across all 3 edges (0-1, 1-2, 2-0)
    pts_list = []
    for k in range(3):
        kn = (k + 1) % 3
        va = df_h[:, k]
        vb = df_h[:, kn]
        cross_e = (va > 0.0) != (vb > 0.0)
        t = np.where(cross_e, va / np.where(cross_e, va - vb, 1.0), 0.0)
        p3 = V[F_h[:, k]] + t[:, None] * (V[F_h[:, kn]] - V[F_h[:, k]]) - plane_pt[None, :]
        pts_list.append((cross_e, p3 @ e1, p3 @ e2))

    # Each hit triangle crosses exactly 2 edges (or 3 if degenerate -> skip)
    c0, x0_e, y0_e = pts_list[0]
    c1, x1_e, y1_e = pts_list[1]
    c2, x2_e, y2_e = pts_list[2]
    n_cross = c0.astype(int) + c1.astype(int) + c2.astype(int)
    valid2 = n_cross == 2
    if np.any(valid2):
        idx2 = np.nonzero(valid2)[0]
        t_exp = np.cross(plane_n[None, :], tri_normals[hit_fids[idx2]])
        tx = t_exp @ e1
        ty = t_exp @ e2
        for m_i, ii in enumerate(idx2):
            pair = []
            if c0[ii]:
                pair.append((float(x0_e[ii]), float(y0_e[ii])))
            if c1[ii]:
                pair.append((float(x1_e[ii]), float(y1_e[ii])))
            if c2[ii]:
                pair.append((float(x2_e[ii]), float(y2_e[ii])))
            p0, p1 = pair[0], pair[1]
            if (p1[0] - p0[0]) * float(tx[m_i]) + (p1[1] - p0[1]) * float(ty[m_i]) < 0.0:
                p0, p1 = p1, p0
            segs_2d.append((p0, p1))

    if not segs_2d:
        return False, 0.0, e2, []

    # Group into connected 2D loop components and compute exact winding number W_2D around (0,0)
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    def qkey(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (int(round(pt[0] * 1e6)), int(round(pt[1] * 1e6)))

    for p0, p1 in segs_2d:
        k0, k1 = qkey(p0), qkey(p1)
        if k0 == k1:
            continue
        adj.setdefault(k0, []).append(k1)
        adj.setdefault(k1, []).append(k0)

    visited_k = set()
    best_cw_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    best_inscr = 0.0
    has_cw_hole_loop = False
    for k_start in list(adj.keys()):
        if k_start in visited_k:
            continue
        comp_keys = set()
        q = deque([k_start])
        visited_k.add(k_start)
        while q:
            cur = q.popleft()
            comp_keys.add(cur)
            for nb in adj[cur]:
                if nb not in visited_k:
                    visited_k.add(nb)
                    q.append(nb)
        # Sum signed angles around origin (0,0) for segments in this loop component
        ang_sum = 0.0
        comp_segs = []
        for p0, p1 in segs_2d:
            if qkey(p0) not in comp_keys:
                continue
            comp_segs.append((p0, p1))
            cross = p0[0] * p1[1] - p0[1] * p1[0]
            dot = p0[0] * p1[0] + p0[1] * p1[1]
            ang_sum += math.atan2(cross, dot)
        w_loop = ang_sum / (2.0 * math.pi)
        # CW inner hole loop enclosing origin has W = -1; CCW solid-eye pillar loop has |W| > 0.5
        if target_winding_sign < 0:
            matched = w_loop < -0.5
        elif target_winding_sign > 0:
            matched = w_loop > 0.5
        else:
            matched = abs(w_loop) > 0.5
        if matched:
            has_cw_hole_loop = True
            inscr = _max_inscribed_disk_diam_2d(comp_segs)
            if not best_cw_segs or inscr < best_inscr:
                best_inscr = inscr
                best_cw_segs = comp_segs

    return has_cw_hole_loop, best_inscr, e2, best_cw_segs


def _ray_mesh_batch_has_hits(
    origin: np.ndarray,
    dirs: np.ndarray,
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    min_t: float = 1e-6,
) -> np.ndarray:
    """Vectorized Moller-Trumbore check returning (R,) boolean whether each ray hits any triangle."""
    # dirs: (R, 3), v0,e1,e2: (F, 3) -> h: (R, F, 3)
    h = np.cross(dirs[:, None, :], e2[None, :, :])
    a = np.einsum("fi,rfi->rf", e1, h)
    valid = np.abs(a) > 1e-13
    inv_a = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
    s = origin[None, :] - v0  # (F, 3)
    u = inv_a * np.einsum("fi,rfi->rf", s, h)
    m1 = valid & (u >= -1e-9) & (u <= 1.0 + 1e-9)
    q = np.cross(s, e1)  # (F, 3)
    v = inv_a * np.einsum("fi,ri->rf", q, dirs)
    m2 = m1 & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
    t = inv_a * np.einsum("fi,fi->f", e2, q)[None, :]
    hit_any = np.any(m2 & (t > min_t), axis=1)
    return hit_any


def make_3d_lipped_blind_pocket(
    L: float = 4.0, H: float = 2.0, pocket_w: float = 0.05, pocket_d: float = 0.9
) -> TriMesh3D:
    """Genus-0 block with 0.05 blind pocket facing an overhang lip [4.15,4.45]x[1.2,2.8]x[0,H]."""
    base = make_3d_u_bracket_mesh(L=L, H=H, slot_w=pocket_w, slot_d=pocket_d)
    ov_v = np.array([
        [L + 0.15, 1.2, 0.0], [L + 0.45, 1.2, 0.0], [L + 0.45, 2.8, 0.0], [L + 0.15, 2.8, 0.0],
        [L + 0.15, 1.2, H],   [L + 0.45, 1.2, H],   [L + 0.45, 2.8, H],   [L + 0.15, 2.8, H],
    ], dtype=float)
    ov_f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    return TriMesh3D(np.vstack([base.verts, ov_v]), np.vstack([base.tris, ov_f + len(base.verts)]))


def make_3d_blind_bottle_pocket(
    L: float = 4.0, r_mouth: float = 0.20, r_chamb: float = 0.80, n_circ: int = 20
) -> TriMesh3D:
    """Genus-0 block [0,L]^3 with narrow-mouth, wide-chamber blind bottle pocket at z=L (closed floor z=1.0)."""
    cx, cy = 0.5 * L, 0.5 * L
    th = np.linspace(0.0, 2.0 * math.pi, n_circ, endpoint=False)
    angles = list(th)
    for ox, oy in ((0.0, 0.0), (L, 0.0), (L, L), (0.0, L)):
        angles.append(math.atan2(oy - cy, ox - cx) % (2.0 * math.pi))
    angles.sort()
    uniq: List[float] = []
    for a in angles:
        if not uniq or abs(a - uniq[-1]) > 1e-7:
            uniq.append(a)
    if abs(uniq[0] + 2.0 * math.pi - uniq[-1]) < 1e-7:
        uniq.pop()
    M = len(uniq)

    def ray_sq(angle: float) -> Tuple[float, float]:
        dx, dy = math.cos(angle), math.sin(angle)
        ts = []
        if dx > 1e-12:
            ts.append((L - cx) / dx)
        elif dx < -1e-12:
            ts.append((0.0 - cx) / dx)
        if dy > 1e-12:
            ts.append((L - cy) / dy)
        elif dy < -1e-12:
            ts.append((0.0 - cy) / dy)
        t = min(ts)
        return cx + t * dx, cy + t * dy

    sq_pts = [ray_sq(a) for a in uniq]
    verts: List[List[float]] = []
    bot_out = [len(verts) + i for i in range(M)]
    verts.extend([[x, y, 0.0] for x, y in sq_pts])
    top_out = [len(verts) + i for i in range(M)]
    verts.extend([[x, y, L] for x, y in sq_pts])
    c_bot = len(verts)
    verts.append([cx, cy, 0.0])

    # Bottle cavity rings descending from z=L down to closed floor z=1.0
    z_prof = [L, 0.85 * L, 0.72 * L, 0.25 * L]
    r_prof = [r_mouth, r_mouth, r_chamb, r_chamb]
    rings = []
    for zv, rv in zip(z_prof, r_prof):
        ring_idx = [len(verts) + i for i in range(M)]
        verts.extend([[cx + rv * math.cos(a), cy + rv * math.sin(a), zv] for a in uniq])
        rings.append(ring_idx)
    c_floor = len(verts)
    verts.append([cx, cy, z_prof[-1]])

    tris: List[List[int]] = []
    for i in range(M):
        inxt = (i + 1) % M
        tris.append([bot_out[i], bot_out[inxt], top_out[inxt]])
        tris.append([bot_out[i], top_out[inxt], top_out[i]])
        tris.append([c_bot, bot_out[inxt], bot_out[i]])
        tris.append([rings[0][i], top_out[i], top_out[inxt]])
        tris.append([rings[0][i], top_out[inxt], rings[0][inxt]])
        for k in range(len(rings) - 1):
            r0, r1 = rings[k], rings[k + 1]
            tris.append([r0[i], r0[inxt], r1[inxt]])
            tris.append([r0[i], r1[inxt], r1[i]])
        tris.append([c_floor, rings[-1][i], rings[-1][inxt]])
    return TriMesh3D(np.asarray(verts, dtype=float), np.asarray(tris, dtype=int))


def make_3d_tilted_plate_mesh(
    L: float = 4.0, T: float = 0.10, r_hole: float = 0.50, tilt_deg: float = 15.0
) -> TriMesh3D:
    """Thin plate of thickness T with D=2*r_hole through-tunnel tilted by tilt_deg."""
    m = make_3d_helmholtz_barrel(L=L, H=T, r_neck=r_hole, r_chamb=r_hole, n_circ=24)
    c = np.mean(m.verts, axis=0)
    V = m.verts - c
    th = math.radians(tilt_deg)
    ax = np.array([1.0, 0.3, 0.0])
    ax /= np.linalg.norm(ax)
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
    Rot = np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)
    return TriMesh3D(V @ Rot.T + c, m.tris.copy())


def make_3d_double_baffled_tunnel(D: float = 0.40) -> TriMesh3D:
    """Genus-1 block [0,4]^2 x [0.6, 3.8] with D=0.40 through-tunnel and exterior baffle plates."""
    base = make_3d_helmholtz_barrel(L=4.0, H=3.2, r_neck=0.5 * D, r_chamb=0.5 * D, n_circ=24)
    V = base.verts.copy()
    V[:, 2] += 0.6
    F = base.tris.copy()
    for z0, z1 in ((-0.4, 0.0), (4.4, 4.8)):
        bv = np.array([
            [0.0, 0.0, z0], [4.0, 0.0, z0], [4.0, 4.0, z0], [0.0, 4.0, z0],
            [0.0, 0.0, z1], [4.0, 0.0, z1], [4.0, 4.0, z1], [0.0, 4.0, z1],
        ], dtype=float)
        bf = np.array([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ], dtype=int) + len(V)
        V = np.vstack([V, bv])
        F = np.vstack([F, bf])
    return TriMesh3D(V, F)


def make_3d_l_shaped_tunnel(d_tunnel: float = 0.25) -> TriMesh3D:
    """Watertight genus-1 [0,4]^3 block with a 90-degree bent L-shaped square through-tunnel of width d_tunnel."""
    xc = [0.0, 1.5 - 0.5 * d_tunnel, 1.5 + 0.5 * d_tunnel, 4.0]
    yc = [0.0, 2.0 - 0.5 * d_tunnel, 2.0 + 0.5 * d_tunnel, 4.0]
    zc = [0.0, 2.0 - 0.5 * d_tunnel, 2.0 + 0.5 * d_tunnel, 4.0]
    empty = {(1, 1, 0), (1, 1, 1), (2, 1, 1)}
    solid = np.ones((3, 3, 3), dtype=bool)
    for cell in empty:
        solid[cell] = False

    v_map: Dict[Tuple[int, int, int], int] = {}
    verts: List[List[float]] = []

    def gv(i: int, j: int, k: int) -> int:
        key = (i, j, k)
        if key not in v_map:
            v_map[key] = len(verts)
            verts.append([xc[i], yc[j], zc[k]])
        return v_map[key]

    tris: List[List[int]] = []

    def add_quad(a: int, b: int, c: int, d: int) -> None:
        tris.append([a, b, c])
        tris.append([a, c, d])

    for i in range(3):
        for j in range(3):
            for k in range(3):
                if not solid[i, j, k]:
                    continue
                if i == 0 or not solid[i - 1, j, k]:
                    add_quad(gv(i, j, k), gv(i, j, k + 1), gv(i, j + 1, k + 1), gv(i, j + 1, k))
                if i == 2 or not solid[i + 1, j, k]:
                    add_quad(gv(i + 1, j, k), gv(i + 1, j + 1, k), gv(i + 1, j + 1, k + 1), gv(i + 1, j, k + 1))
                if j == 0 or not solid[i, j - 1, k]:
                    add_quad(gv(i, j, k), gv(i + 1, j, k), gv(i + 1, j, k + 1), gv(i, j, k + 1))
                if j == 2 or not solid[i, j + 1, k]:
                    add_quad(gv(i, j + 1, k), gv(i, j + 1, k + 1), gv(i + 1, j + 1, k + 1), gv(i + 1, j + 1, k))
                if k == 0 or not solid[i, j, k - 1]:
                    add_quad(gv(i, j, k), gv(i, j + 1, k), gv(i + 1, j + 1, k), gv(i + 1, j, k))
                if k == 2 or not solid[i, j, k + 1]:
                    add_quad(gv(i, j, k + 1), gv(i + 1, j, k + 1), gv(i + 1, j + 1, k + 1), gv(i, j + 1, k + 1))
    return TriMesh3D(np.asarray(verts, dtype=float), np.asarray(tris, dtype=int))


def make_3d_wedge_24deg_tunnel(L: float = 4.0, H: float = 2.0, d_inscr: float = 0.505) -> TriMesh3D:
    """Watertight genus-1 block [0,L]^2 x [0,H] with 24-degree acute wedge tunnel of inscribed diameter d_inscr."""
    half_ang = math.radians(12.0)
    r_in = 0.5 * d_inscr
    h_w = r_in * (1.0 + math.sin(half_ang)) / math.sin(half_ang)
    base_half = h_w * math.tan(half_ang)
    cx, cy = 0.5 * L, 0.5 * L
    # Isosceles triangle corners (CCW around (cx,cy), inscribed circle centered at (cx, cy))
    y_apex = cy + (h_w - r_in)
    y_base = cy - r_in
    corners = [(cx, y_apex), (cx - base_half, y_base), (cx + base_half, y_base)]
    # Subdivide each edge into 8 segments so sample centroids sample near acute corners and mid-walls
    inner_pts: List[Tuple[float, float]] = []
    for idx in range(3):
        p0 = corners[idx]
        p1 = corners[(idx + 1) % 3]
        for s in np.linspace(0.0, 1.0, 8, endpoint=False):
            inner_pts.append((p0[0] + s * (p1[0] - p0[0]), p0[1] + s * (p1[1] - p0[1])))

    def ray_sq(px: float, py: float) -> Tuple[float, float]:
        dx, dy = px - cx, py - cy
        ts = []
        if dx > 1e-12:
            ts.append((L - cx) / dx)
        elif dx < -1e-12:
            ts.append((0.0 - cx) / dx)
        if dy > 1e-12:
            ts.append((L - cy) / dy)
        elif dy < -1e-12:
            ts.append((0.0 - cy) / dy)
        t = min(ts)
        return cx + t * dx, cy + t * dy

    # Include square corners in angular ordering around (cx, cy)
    pts_with_ang = [(math.atan2(y - cy, x - cx) % (2.0 * math.pi), (x, y), True) for x, y in inner_pts]
    for ox, oy in ((0.0, 0.0), (L, 0.0), (L, L), (0.0, L)):
        ang = math.atan2(oy - cy, ox - cx) % (2.0 * math.pi)
        # Intersect ray (cx,cy) + t*(cos(ang), sin(ang)) with inner triangle
        dx, dy = math.cos(ang), math.sin(ang)
        best_t = 1e9
        for k in range(3):
            a0, a1 = corners[k], corners[(k + 1) % 3]
            vx, vy = a1[0] - a0[0], a1[1] - a0[1]
            det = dx * (-vy) - dy * (-vx)
            if abs(det) < 1e-14:
                continue
            rx, ry = a0[0] - cx, a0[1] - cy
            t_r = (rx * (-vy) - ry * (-vx)) / det
            u_r = (dx * ry - dy * rx) / det
            if t_r > 1e-12 and -1e-12 <= u_r <= 1.0 + 1e-12 and t_r < best_t:
                best_t = t_r
        pts_with_ang.append((ang, (cx + best_t * dx, cy + best_t * dy), False))
    pts_with_ang.sort(key=lambda item: item[0])

    # Deduplicate close angles
    uniq_in: List[Tuple[float, float]] = []
    uniq_out: List[Tuple[float, float]] = []
    last_ang = -10.0
    for ang, ipt, _ in pts_with_ang:
        if abs(ang - last_ang) > 1e-7:
            uniq_in.append(ipt)
            uniq_out.append(ray_sq(ipt[0], ipt[1]))
            last_ang = ang

    M = len(uniq_in)
    verts = (
        [[x, y, 0.0] for x, y in uniq_out]
        + [[x, y, H] for x, y in uniq_out]
        + [[x, y, 0.0] for x, y in uniq_in]
        + [[x, y, H] for x, y in uniq_in]
    )
    tris: List[List[int]] = []
    for i in range(M):
        inxt = (i + 1) % M
        ob0, ob1 = i, inxt
        ot0, ot1 = M + i, M + inxt
        ib0, ib1 = 2 * M + i, 2 * M + inxt
        it0, it1 = 3 * M + i, 3 * M + inxt
        tris.append([ob0, ob1, ot1])
        tris.append([ob0, ot1, ot0])
        tris.append([ib0, it1, ib1])
        tris.append([ib0, it0, it1])
        tris.append([it0, ot0, ot1])
        tris.append([it0, ot1, it1])
        tris.append([ib0, ob1, ob0])
        tris.append([ib0, ib1, ob1])
    return TriMesh3D(np.asarray(verts, dtype=float), np.asarray(tris, dtype=int))


def detect_l_hole_3d_v3(
    mesh: TriMesh3D,
    head_on_cos: float = 0.5,
    fan_angles_deg: Tuple[float, ...] = (0.0, 10.0, -10.0, 20.0, -20.0),
) -> Dict[str, object]:
    """Certified 3-Stage Local Medial-Throat L_throat Detector (v3, MAJ-2 repaired).

    Returns per-handle / per-cavity local inscribed throat diameters (`L_tunnel_min`, `L_void_min`),
    handling enclosed genus >= 1 cavities (b=(1,1,1)), rejecting overhang-facing exterior notches,
    and preserving narrow necks inside wider chambers/lobes.
    """
    V, F = mesh.verts, mesh.tris
    shells = mesh_shell_topology(mesh)
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1_tri = v1 - v0
    e2_tri = v2 - v0
    raw_n = np.cross(e1_tri, e2_tri)
    lens = np.linalg.norm(raw_n, axis=1, keepdims=True)
    tri_normals = raw_n / np.maximum(lens, 1e-15)
    centroids = (v0 + v1 + v2) / 3.0

    total_vol = sum(s["signed_volume"] for s in shells)
    flip = -1.0 if total_vol < 0.0 else 1.0
    tri_normals = flip * tri_normals
    raw_n_oriented = flip * raw_n

    vert_normals = np.zeros_like(V)
    for fi in range(len(F)):
        for k in range(3):
            vert_normals[F[fi, k]] += raw_n_oriented[fi]
    v_lens = np.linalg.norm(vert_normals, axis=1, keepdims=True)
    vert_normals = vert_normals / np.maximum(v_lens, 1e-15)

    tunnel_diams: List[float] = []
    void_diams: List[float] = []
    rejected_notches: List[float] = []
    rejected_blind: List[float] = []
    throat_samples: List[Dict[str, object]] = []
    mesh_diag_top = max(float(np.linalg.norm(np.max(V, axis=0) - np.min(V, axis=0))), 1e-12)
    portal_cache: Dict[Tuple[int, int, int, int, int, int, int], bool] = {}
    eye_cache: Dict[Tuple[int, int, int], float] = {}
    void_ep_cache: Dict[Tuple[int, int, int], float] = {}

    def _cached_portal(mid_p: np.ndarray, ax_n: np.ndarray, e1_p: np.ndarray, e2_p: np.ndarray, segs_p, ld: float) -> bool:
        step = max(0.20 * ld, 1e-9 * mesh_diag_top)
        ld_bucket = int(round(math.log2(max(ld, 1e-12 * mesh_diag_top)) * 4))
        key = (
            int(round(float(mid_p[0]) / step)),
            int(round(float(mid_p[1]) / step)),
            int(round(float(mid_p[2]) / step)),
            int(round(abs(float(ax_n[0])) * 2)),
            int(round(abs(float(ax_n[1])) * 2)),
            int(round(abs(float(ax_n[2])) * 2)),
            ld_bucket,
        )
        if key not in portal_cache:
            portal_cache[key] = _void_connected_across_slice(
                V, F, tri_normals, mid_p, ax_n, e1_p, e2_p, segs_p, ld
            )
        return portal_cache[key]

    for sh in shells:
        sh_vol = flip * sh["signed_volume"]
        is_void_shell = sh_vol < -1e-12
        has_tunnel = sh["genus"] >= 1
        tri_ids = sh["tri_indices"]

        sh_tri_set = set(int(fi) for fi in tri_ids)
        shell_verts = sorted(set(F[tri_ids].ravel().tolist()))
        vert_tris: Dict[int, List[int]] = defaultdict(list)
        for fi in tri_ids:
            for vi in F[fi]:
                vert_tris[int(vi)].append(int(fi))

        samples = [(centroids[fi], tri_normals[fi], [int(fi)]) for fi in tri_ids]
        if has_tunnel:
            samples.extend([(V[vi], vert_normals[vi], vert_tris[int(vi)]) for vi in shell_verts])

        for p, n_out, local_fids in samples:
            hit0 = ray_mesh_first_hit(p, n_out, V, F, tri_normals, min_t=1e-6)
            tmp = np.array([1.0, 0.0, 0.0]) if abs(n_out[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            t1 = np.cross(n_out, tmp)
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(n_out, t1)

            best_hit = None
            ray_dirs = [n_out]
            if has_tunnel and hit0 is None:
                for deg in fan_angles_deg:
                    if deg == 0.0:
                        continue
                    rad = math.radians(deg)
                    c, s = math.cos(rad), math.sin(rad)
                    for tv in (t1, t2):
                        ray_dirs.append(c * n_out + s * tv)

            for rdir in ray_dirs:
                hit = ray_mesh_first_hit(p, rdir, V, F, tri_normals, min_t=1e-6)
                if hit is None:
                    continue
                t, nh, hit_fi = hit
                if float(np.dot(rdir, -nh)) < head_on_cos:
                    continue
                if best_hit is None or t < best_hit[0]:
                    best_hit = (t, rdir, hit_fi)

            if best_hit is None:
                continue
            t, rdir, hit_fi = best_hit

            if not is_void_shell and not has_tunnel:
                rejected_notches.append(t)
                continue

            mid = p + 0.5 * t * rdir
            u = rdir / np.linalg.norm(rdir)
            tmp2 = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            e1 = np.cross(u, tmp2)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(u, e1)

            # Collect exact local rim-adjacent face normals (handles arbitrarily tilted thin plates, MAJOR-3)
            # plus 18 uniform azimuthal planes (10 deg step).
            cand_frames: List[Tuple[np.ndarray, np.ndarray]] = []
            adj_fids = set(local_fids)
            for lfi in local_fids:
                for vi in F[lfi]:
                    adj_fids.update(vert_tris[int(vi)])
            for vi in F[int(hit_fi)]:
                adj_fids.update(vert_tris[int(vi)])
            for afi in adj_fids:
                nf = tri_normals[afi]
                proj = nf - float(np.dot(nf, u)) * u
                pn = float(np.linalg.norm(proj))
                if pn > 0.25:
                    ax_c = proj / pn
                    if not any(abs(float(np.dot(ax_c, prev_ax))) > 0.995 for _, prev_ax in cand_frames):
                        w_c = np.cross(ax_c, u)
                        wn = float(np.linalg.norm(w_c))
                        if wn > 1e-9:
                            cand_frames.append((w_c / wn, ax_c))

            n_planes = 6 if is_void_shell else 18
            for pi_idx in range(n_planes):
                phi = math.pi * pi_idx / n_planes
                w = math.cos(phi) * e1 + math.sin(phi) * e2
                axis_n = -math.sin(phi) * e1 + math.cos(phi) * e2
                cand_frames.append((w, axis_n))

            n_azim = 16
            thetas = np.linspace(0.0, 2.0 * math.pi, n_azim, endpoint=False)
            c_th = np.cos(thetas)[:, None]
            s_th = np.sin(thetas)[:, None]
            if is_void_shell:
                vk_step = max(0.15 * t, 0.03 * mesh_diag_top)
                vkey = (
                    int(round(float(mid[0]) / vk_step)),
                    int(round(float(mid[1]) / vk_step)),
                    int(round(float(mid[2]) / vk_step)),
                )
                if vkey in void_ep_cache:
                    local_d = void_ep_cache[vkey]
                    if local_d > 1e-9:
                        void_diams.append(local_d)
                        throat_samples.append({"midpoint": [round(float(x), 4) for x in mid], "L_throat": round(local_d, 5), "kind": "void"})
                    enclosed_planes = [(u, local_d, u, u, [])] if local_d > 1e-9 else []
                    skip_plane_loop = True
                else:
                    skip_plane_loop = False
            else:
                skip_plane_loop = False

            if not skip_plane_loop:
                enclosed_planes = []
                for w, axis_n in cand_frames:
                    dvecs = c_th * u[None, :] + s_th * w[None, :]
                    if np.all(_ray_mesh_batch_has_hits(mid, dvecs, v0, e1_tri, e2_tri, min_t=1e-6)):
                        loop_ok, inscr_d, e2_rh, loop_segs = _slice_plane_loop_contains_point(
                            V, F, tri_normals, mid, axis_n, u, w
                        )
                        if loop_ok and inscr_d > 1e-9:
                            enclosed_planes.append((axis_n, inscr_d, u, e2_rh, loop_segs))
                if is_void_shell:
                    best_vd = min((ep[1] for ep in enclosed_planes), default=0.0)
                    void_ep_cache[vkey] = best_vd
                    if best_vd > 1e-9:
                        void_diams.append(best_vd)
                        throat_samples.append({"midpoint": [round(float(x), 4) for x in mid], "L_throat": round(best_vd, 5), "kind": "void"})

            if not enclosed_planes:
                rejected_notches.append(t)
                continue

            if is_void_shell:
                if has_tunnel:
                    # Measure the solid eye/pillar threading the genus >= 1 void shell by casting -n_out into solid
                    eye_hit = ray_mesh_first_hit(p, -n_out, V, F, tri_normals, min_t=1e-6)
                    if eye_hit is not None:
                        t_eye, nh_eye, hit_fi_eye = eye_hit
                        if int(hit_fi_eye) in sh_tri_set and float(np.dot(-n_out, nh_eye)) >= 0.85:
                            mid_eye = p + 0.5 * t_eye * (-n_out)
                            ek_step = max(0.10 * t_eye, 0.008 * mesh_diag_top)
                            ekey = (
                                int(round(float(mid_eye[0]) / ek_step)),
                                int(round(float(mid_eye[1]) / ek_step)),
                                int(round(float(mid_eye[2]) / ek_step)),
                            )
                            if ekey in eye_cache:
                                inscr_cached = eye_cache[ekey]
                                if inscr_cached > 1e-9:
                                    tunnel_diams.append(inscr_cached)
                                    throat_samples.append({"midpoint": [round(float(x), 4) for x in mid_eye], "L_throat": round(inscr_cached, 5), "kind": "tunnel"})
                            else:
                                u_eye = -n_out / np.linalg.norm(n_out)
                                tmp_e = np.array([1.0, 0.0, 0.0]) if abs(u_eye[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                                e1_e = np.cross(u_eye, tmp_e)
                                e1_e /= np.linalg.norm(e1_e)
                                e2_e = np.cross(u_eye, e1_e)
                                eye_frames = [(w_c, ax_c) for w_c, ax_c in cand_frames]
                                for pi_idx in range(12):
                                    phi = math.pi * pi_idx / 12
                                    eye_frames.append((math.cos(phi) * e1_e + math.sin(phi) * e2_e, -math.sin(phi) * e1_e + math.cos(phi) * e2_e))
                                eye_cands: List[float] = []
                                for w_e, ax_e in eye_frames:
                                    dvecs_e = c_th * u_eye[None, :] + s_th * w_e[None, :]
                                    if np.all(_ray_mesh_batch_has_hits(mid_eye, dvecs_e, v0[tri_ids], e1_tri[tri_ids], e2_tri[tri_ids], min_t=1e-6)):
                                        ok_e, inscr_e, _, _ = _slice_plane_loop_contains_point(
                                            V, F, tri_normals, mid_eye, ax_e, u_eye, w_e, target_winding_sign=0
                                        )
                                        if ok_e and inscr_e > 1e-9:
                                            eye_cands.append(inscr_e)
                                best_eye = min(eye_cands) if eye_cands else 0.0
                                eye_cache[ekey] = best_eye
                                if best_eye > 1e-9:
                                    tunnel_diams.append(best_eye)
                                    throat_samples.append({"midpoint": [round(float(x), 4) for x in mid_eye], "L_throat": round(best_eye, 5), "kind": "tunnel"})
            else:
                # Non-void shells (V > 0, genus >= 1) never enclose b2 voids (MAJOR-4 fix):
                # every candidate must pass the void-BFS portal check to qualify as a through-tunnel.
                best_ep = min(enclosed_planes, key=lambda ep: ep[1])
                axis_n, local_d, e1_ep, e2_ep, segs_ep = best_ep
                if not _cached_portal(mid, axis_n, e1_ep, e2_ep, segs_ep, local_d):
                    rejected_blind.append(local_d)
                else:
                    tunnel_diams.append(local_d)
                    throat_samples.append({"midpoint": [round(float(x), 4) for x in mid], "L_throat": round(local_d, 5), "kind": "tunnel"})

    return {
        "shells_summary": [
            {"n_tris": s["n_tris"], "signed_vol": round(flip * s["signed_volume"], 4), "chi": s["euler_chi"], "genus": s["genus"]}
            for s in shells
        ],
        "detected_tunnel_count": len(tunnel_diams),
        "detected_tunnel_handles": sum(max(0, s["genus"]) for s in shells),
        "L_tunnel_min": round(float(np.min(tunnel_diams)), 5) if tunnel_diams else None,
        "L_tunnel_median": round(float(np.median(tunnel_diams)), 5) if tunnel_diams else None,
        "detected_void_count": len(void_diams),
        "detected_void_cavities": sum(1 for s in shells if (flip * s["signed_volume"]) < -1e-12),
        "L_void_min": round(float(np.min(void_diams)), 5) if void_diams else None,
        "L_void_median": round(float(np.median(void_diams)), 5) if void_diams else None,
        "rejected_notch_rays": len(rejected_notches),
        "rejected_blind_rays": len(rejected_blind),
        "throat_samples_count": len(throat_samples),
        "throat_samples_min": sorted(throat_samples, key=lambda d: d["L_throat"])[:5],
    }


def run_all() -> None:
    print("=== CERTIFIED 3D L_throat DETECTOR v3 (MAJ-2 REPAIRED) ===")
    cases = [
        ("thin_torus_R2.0_r0.6_eye2.8", make_3d_torus_mesh(2.0, 0.6, nu=20, nv=14), "exact eye = 2.80"),
        ("ultrathin_torus_R3.0_r0.3_eye5.4", make_3d_torus_mesh(3.0, 0.3, nu=24, nv=14), "exact eye = 5.40"),
        ("cyl_D1.0_overhang_notch0.05", make_3d_box_hole_overhang_notch(4.0, 2.0, 0.5, notch_w=0.05), "tunnel=1.00, overhang notch=0.05 (MUST REJECT)"),
        ("helmholtz_barrel_neck0.30_chamb2.00", make_3d_helmholtz_barrel(4.0, 4.0, r_neck=0.15, r_chamb=1.0), "neck=0.30, chamber=2.00 (L_tunnel_min ~ 0.30!)"),
        ("dumbbell_cavity_neck0.40_lobe3.20", make_3d_dumbbell_cavity_mesh((10.0, 7.0, 7.0), r_lobe=1.60, r_neck=0.20), "lobe=3.20, neck=0.40 (L_void_min ~ 0.40!)"),
        ("enclosed_torus_cavity_b111", make_3d_hollow_torus_box(8.0, R_maj=1.70, r_min=1.50), "b=(1,1,1), tube D=3.00"),
        ("u_bracket_slot0.04_genus0", make_3d_u_bracket_mesh(4.0, 2.0, slot_w=0.04, slot_d=2.5), "genus 0, slot=0.04 (MUST REJECT)"),
        ("hollow_box_sphere_void_D1.2", make_3d_hollow_box_mesh(4.0, r_void=0.6), "exact void D=1.20"),
    ]
    for name, mesh, note in cases:
        r = detect_l_hole_3d_v3(mesh)
        print(
            f"  [{name:<36s}] ({note}) -> "
            f"tunnel_min={r['L_tunnel_min']} (med={r['L_tunnel_median']}, n={r['detected_tunnel_count']}) | "
            f"void_min={r['L_void_min']} (med={r['L_void_median']}, n={r['detected_void_count']}) | "
            f"rej_notch={r['rejected_notch_rays']}"
        )


if __name__ == "__main__":
    run_all()
