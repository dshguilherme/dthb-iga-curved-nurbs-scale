#!/usr/bin/env python3
"""Experiment 2 v2 (Probe B, Route B): Upgraded 3D L_hole Detector Fixing the Thin-Torus
Single-Normal Miss Failure Mode and Testing True Parallel-Wall Exterior U-Notch Rejection.
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from exp2_lhole_detector import (
    TriMesh3D,
    classify_void_midpoint_3d,
    make_3d_hollow_box_mesh,
    make_3d_torus_mesh,
    make_3d_u_bracket_mesh,
    mesh_shell_topology,
    ray_mesh_first_hit,
)


def make_3d_box_hole_and_true_notch(
    L: float = 4.0,
    H: float = 2.0,
    R_hole: float = 0.5,
    notch_w: float = 0.05,
    notch_depth: float = 0.9,
    n_circ: int = 24,
) -> TriMesh3D:
    """Watertight genus-1 3D block [0,L]x[0,L]x[0,H] with:
      - Circular through-tunnel of radius R_hole centered at (1.5, 2.0) (D = 2*R_hole = 1.0)
      - True parallel-walled exterior U-notch cut into x=L face: x in [L-notch_depth, L], y in [2-notch_w/2, 2+notch_w/2].
    Constructed by splitting [0,L]x[0,L] cleanly into:
      - Left block [0, 3.0] x [0, 4.0] with circular hole at (1.5, 2.0) (star-shaped!)
      - Right-bottom flange [3.0, 4.0] x [0, 2 - notch_w/2]
      - Right-top flange    [3.0, 4.0] x [2 + notch_w/2, 4.0]
      - Right-bridge strip  [3.0, L - notch_depth] x [2 - notch_w/2, 2 + notch_w/2]
    All faces conformally stitched at shared vertices so the result is a single closed manifold genus-1 shell!
    """
    cx, cy = 1.5, 2.0
    xs_split = 3.0
    x_notch = L - notch_depth  # 3.1
    y_lo = 2.0 - 0.5 * notch_w
    y_hi = 2.0 + 0.5 * notch_w

    # Build a clean 2D triangulation of the top face z=H, then extrude to z=0 and stitch walls!
    # Left square [0, 3] x [0, 4] has outer boundary vertices including (3, y_lo) and (3, y_hi)
    outer_left = [
        (0.0, 0.0), (xs_split, 0.0),
        (xs_split, y_lo), (xs_split, y_hi),
        (xs_split, L), (0.0, L),
    ]
    # Collect angles around (cx, cy) = (1.5, 2.0) for all outer_left vertices + n_circ uniform
    angles = [2.0 * math.pi * k / n_circ for k in range(n_circ)]
    for ox, oy in outer_left:
        angles.append(math.atan2(oy - cy, ox - cx) % (2.0 * math.pi))
    angles.sort()
    uniq = []
    for a in angles:
        if not uniq or abs(a - uniq[-1]) > 1e-6:
            uniq.append(a)
    if abs(uniq[0] + 2.0 * math.pi - uniq[-1]) < 1e-6:
        uniq.pop()

    def ray_box_left(th: float) -> Tuple[float, float]:
        dx, dy = math.cos(th), math.sin(th)
        ts = []
        if dx > 1e-12:
            ts.append((xs_split - cx) / dx)
        elif dx < -1e-12:
            ts.append((0.0 - cx) / dx)
        if dy > 1e-12:
            ts.append((L - cy) / dy)
        elif dy < -1e-12:
            ts.append((0.0 - cy) / dy)
        t = min(ts)
        return (cx + t * dx, cy + t * dy)

    # Vertex registry (2D)
    pts2d: List[Tuple[float, float]] = []
    pt_map: Dict[Tuple[int, int], int] = {}

    def add_pt(x: float, y: float) -> int:
        key = (int(round(x * 1e7)), int(round(y * 1e7)))
        if key not in pt_map:
            pt_map[key] = len(pts2d)
            pts2d.append((x, y))
        return pt_map[key]

    M = len(uniq)
    outer_ids = [add_pt(*ray_box_left(a)) for a in uniq]
    inner_ids = [add_pt(cx + R_hole * math.cos(a), cy + R_hole * math.sin(a)) for a in uniq]

    tris_2d: List[Tuple[int, int, int]] = []
    # Annular region in [0, 3] x [0, 4]
    for i in range(M):
        inxt = (i + 1) % M
        tris_2d.append((inner_ids[i], outer_ids[i], outer_ids[inxt]))
        tris_2d.append((inner_ids[i], outer_ids[inxt], inner_ids[inxt]))

    # Collect all outer_ids lying on x = xs_split sorted by y!
    right_edge_ids = sorted(
        [pid for pid in set(outer_ids) if abs(pts2d[pid][0] - xs_split) < 1e-6],
        key=lambda pid: pts2d[pid][1],
    )
    # Partition right_edge_ids into 3 segments: [0, y_lo], [y_lo, y_hi], [y_hi, L]
    seg_bot = [pid for pid in right_edge_ids if pts2d[pid][1] <= y_lo + 1e-6]
    seg_mid = [pid for pid in right_edge_ids if y_lo - 1e-6 <= pts2d[pid][1] <= y_hi + 1e-6]
    seg_top = [pid for pid in right_edge_ids if pts2d[pid][1] >= y_hi - 1e-6]

    def extrude_strip_x(seg_ids: List[int], x_end: float) -> None:
        # Extrude vertical segment at x=xs_split rightward to x=x_end (CCW triangles)
        end_ids = [add_pt(x_end, pts2d[pid][1]) for pid in seg_ids]
        for k in range(len(seg_ids) - 1):
            a, b = seg_ids[k], seg_ids[k + 1]
            c, d = end_ids[k], end_ids[k + 1]
            tris_2d.append((a, c, d))
            tris_2d.append((a, d, b))

    extrude_strip_x(seg_bot, L)
    extrude_strip_x(seg_mid, x_notch)
    extrude_strip_x(seg_top, L)

    # Now find boundary directed edges of the 2D triangulated mesh (edges appearing once)
    edge_count: Dict[Tuple[int, int], int] = {}
    for a, b, c in tris_2d:
        for u, v in ((a, b), (b, c), (c, a)):
            edge_count[(u, v)] = edge_count.get((u, v), 0) + 1
    bnd_edges = [(u, v) for (u, v), cnt in edge_count.items() if edge_count.get((v, u), 0) == 0]

    # Extrude to 3D: 0..N-1 bottom (z=0), N..2N-1 top (z=H)
    N = len(pts2d)
    verts3 = [[x, y, 0.0] for x, y in pts2d] + [[x, y, H] for x, y in pts2d]
    tris3 = []
    # Top face (+z normal, CCW)
    for a, b, c in tris_2d:
        tris3.append([N + a, N + b, N + c])
    # Bottom face (-z normal, CW)
    for a, b, c in tris_2d:
        tris3.append([a, c, b])
    # Side walls from directed 2D boundary edges (solid is on LEFT of u->v, so outward normal is RIGHT)
    for u, v in bnd_edges:
        tris3.append([u, v, N + v])
        tris3.append([u, N + v, N + u])

    return TriMesh3D(np.asarray(verts3, dtype=float), np.asarray(tris3, dtype=int))


def detect_l_hole_3d_v2(
    mesh: TriMesh3D,
    head_on_cos: float = 0.5,
    fan_angles_deg: Tuple[float, ...] = (0.0, 10.0, -10.0, 20.0, -20.0),
) -> Dict[str, object]:
    """Upgraded 3D B-rep L_hole detector using:
      1. Connected-shell topology (signed volume -> b2 voids; Euler genus g >= 1 -> b1 tunnels).
      2. Both face centroids AND area-weighted smooth vertex normals (captures torus equators!)
         plus an elevation ray fan around +n to overcome curved thin-torus ray overshoot!
      3. Azimuthal cross-section enclosure classification to reject exterior U-notches and blind pockets.
    """
    V, F = mesh.verts, mesh.tris
    shells = mesh_shell_topology(mesh)
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    raw_n = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(raw_n, axis=1, keepdims=True)
    tri_normals = raw_n / np.maximum(lens, 1e-15)
    centroids = (v0 + v1 + v2) / 3.0

    total_vol = sum(s["signed_volume"] for s in shells)
    flip = -1.0 if total_vol < 0.0 else 1.0
    tri_normals = flip * tri_normals
    raw_n_oriented = flip * raw_n

    # Compute area-weighted vertex normals (lies EXACTLY in equatorial plane on symmetric tori!)
    vert_normals = np.zeros_like(V)
    for fi in range(len(F)):
        for k in range(3):
            vert_normals[F[fi, k]] += raw_n_oriented[fi]
    v_lens = np.linalg.norm(vert_normals, axis=1, keepdims=True)
    vert_normals = vert_normals / np.maximum(v_lens, 1e-15)

    tunnel_diams = []
    void_diams = []
    rejected_notches = []
    rejected_blind = []
    naive_single_normal_min = float("inf")
    naive_fan_min = float("inf")

    for sh in shells:
        sh_vol = flip * sh["signed_volume"]
        is_void_shell = sh_vol < -1e-12
        has_tunnel = sh["genus"] >= 1
        tri_ids = sh["tri_indices"]

        # Build sample list: face centroids + unique shell vertices
        shell_verts = sorted(set(F[tri_ids].ravel().tolist()))
        samples = [(centroids[fi], tri_normals[fi], True) for fi in tri_ids]
        if has_tunnel:
            # Add vertex-normal samples (critical for curved negative-curvature saddles like thin tori!)
            samples.extend([(V[vi], vert_normals[vi], False) for vi in shell_verts])

        for p, n_out, is_face in samples:
            # First check single-ray +n (for naive comparison)
            hit0 = ray_mesh_first_hit(p, n_out, V, F, tri_normals, min_t=1e-6)
            if is_face and hit0 is not None and float(np.dot(n_out, -hit0[1])) >= head_on_cos:
                naive_single_normal_min = min(naive_single_normal_min, hit0[0])

            # Build small tangent fan around n_out for curved thin-torus robustness
            tmp = np.array([1.0, 0.0, 0.0]) if abs(n_out[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            t1 = np.cross(n_out, tmp)
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(n_out, t1)

            best_hit = None
            ray_dirs = [n_out]
            if has_tunnel and hit0 is None:
                # Only cast cone rays if straight normal missed (saves compute while catching thin tori!)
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
                t, nh, _ = hit
                if float(np.dot(rdir, -nh)) < head_on_cos:
                    continue
                if best_hit is None or t < best_hit[0]:
                    best_hit = (t, rdir)

            if best_hit is None:
                continue

            t, rdir = best_hit
            naive_fan_min = min(naive_fan_min, t)

            if not is_void_shell and not has_tunnel:
                rejected_notches.append(t)
                continue

            mid = p + 0.5 * t * rdir
            cls, frac, cross_d = classify_void_midpoint_3d(mid, rdir, V, F, tri_normals)
            if is_void_shell or cls == "VOID_3D":
                void_diams.append(min(t, cross_d) if cross_d > 0 else t)
            elif cls == "THROUGH_TUNNEL":
                tunnel_diams.append(min(t, cross_d) if cross_d > 0 else t)
            elif cls == "BLIND_POCKET":
                rejected_blind.append(t)
            else:
                rejected_notches.append(t)

    return {
        "shells_summary": [
            {"n_tris": s["n_tris"], "signed_vol": round(flip * s["signed_volume"], 4), "chi": s["euler_chi"], "genus": s["genus"]}
            for s in shells
        ],
        "naive_single_normal_min": round(naive_single_normal_min, 5) if naive_single_normal_min < float("inf") else None,
        "naive_fan_min": round(naive_fan_min, 5) if naive_fan_min < float("inf") else None,
        "detected_tunnel_count": len(tunnel_diams),
        "L_tunnel_median": round(float(np.median(tunnel_diams)), 5) if tunnel_diams else None,
        "L_tunnel_min": round(float(np.min(tunnel_diams)), 5) if tunnel_diams else None,
        "detected_void_count": len(void_diams),
        "L_void_median": round(float(np.median(void_diams)), 5) if void_diams else None,
        "rejected_notch_rays": len(rejected_notches),
        "rejected_notch_min": round(float(np.min(rejected_notches)), 5) if rejected_notches else None,
        "rejected_blind_rays": len(rejected_blind),
    }


def run_exp2_v2() -> None:
    print("=== EXPERIMENT 2 v2: Upgraded 3D L_hole Detector (Thin Torus + True U-Notch Rejection) ===")
    cases = [
        ("thin_torus_R2.0_r0.6_eye2.8", make_3d_torus_mesh(2.0, 0.6, nu=20, nv=14), "exact eye = 2.80 (single face normal MISSES!)"),
        ("ultrathin_torus_R3.0_r0.3_eye5.4", make_3d_torus_mesh(3.0, 0.3, nu=24, nv=14), "exact eye = 5.40 (r/D = 0.055!)"),
        ("cyl_D1.0_plus_true_notch0.05", make_3d_box_hole_and_true_notch(4.0, 2.0, 0.5, notch_w=0.05, notch_depth=0.9, n_circ=20), "exact tunnel D=1.00, true notch=0.05 (MUST REJECT NOTCH)"),
        ("u_bracket_slot0.04_genus0", make_3d_u_bracket_mesh(4.0, 2.0, slot_w=0.04, slot_d=2.5), "genus 0, slot=0.04 (MUST REJECT)"),
        ("hollow_box_sphere_void_D1.2", make_3d_hollow_box_mesh(4.0, r_void=0.6), "exact void D=1.20 (b2=1)"),
    ]
    out = {}
    for name, mesh, note in cases:
        r = detect_l_hole_3d_v2(mesh)
        out[name] = {"note": note, **r}
        print(f"  [{name}] ({note})")
        print(f"    shells={r['shells_summary']}")
        print(
            f"    naive_single={r['naive_single_normal_min']} | naive_fan={r['naive_fan_min']} | "
            f"tunnel_med={r['L_tunnel_median']} (min={r['L_tunnel_min']}, n={r['detected_tunnel_count']}) | "
            f"void_med={r['L_void_median']} (n={r['detected_void_count']}) | "
            f"rejected_notches={r['rejected_notch_rays']} (min={r['rejected_notch_min']})"
        )
    out_path = os.path.join(os.path.dirname(__file__), "exp2_v2_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 2 v2 results to {out_path}")


if __name__ == "__main__":
    run_exp2_v2()
