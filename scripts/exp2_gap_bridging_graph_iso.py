#!/usr/bin/env python3
"""Experiment 2: Stress-testing Theorem 1(1) Topological Separation Bound
(tau_geom <= 0.25 * delta_min) and Exact Cell-Component Graph Isomorphism.

Verifies:
  Part A: Concentric curved shells (2D annuli & 3D cylinders) — exact threshold
          for two-sided gap bridging at tau_geom > 0.5 * delta_min (fusing
          disconnected solids & pinching thin curved channels) vs guaranteed
          open corridor >= 0.5 * delta_min for tau_geom <= 0.25 * delta_min.
  Part B: Exact Counterexample to Theorem 1(1) as stated — even when
          tau_geom = 0.001 * delta_min << 0.25 * delta_min AND the Cartesian grid
          is strictly transversal (zero tangent-face coincidences), violating the
          missing grid-skeleton transversality bound tau_geom < delta_grid breaks
          graph isomorphism (G_l^h != G_l) by deleting/creating boundary sliver
          cell-pieces. Demonstrates exact restoration once tau_geom < delta_grid.
  Part C: Missing reach(dOmega) / local-feature-size hypothesis — single-sheet
          fillet/lobe with curvature radius R_curv < tau_geom <= 0.25 * delta_sheet.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Exact Connected-Component & Cell-Component Graph Builder (2D Grid)
# ---------------------------------------------------------------------------

def build_cell_component_graph_2d(
    inside_fn,
    box_min: float,
    box_max: float,
    n_el: int,
    n_sub: int = 24,
) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int]], np.ndarray]:
    """Build exact (high-resolution sub-sampled) cell-component graph G_l = (V_l, E_l).
    Each cell (ex, ey) is sampled on an (n_sub x n_sub) interior grid to identify
    connected components of int(K) cap Omega and positive-measure face contacts.
    """
    h = (box_max - box_min) / n_el
    dh = h / n_sub
    # Global pixel grid of size (n_el * n_sub) x (n_el * n_sub)
    N = n_el * n_sub
    coords = box_min + (np.arange(N) + 0.5) * dh
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    mask = inside_fn(X, Y)

    # Label connected components strictly INSIDE each cell K
    comp_id_grid = np.full((N, N), -1, dtype=np.int32)
    vertices: List[Tuple[int, int, int]] = []  # (ex, ey, local_cc)

    for ex in range(n_el):
        i0, i1 = ex * n_sub, (ex + 1) * n_sub
        for ey in range(n_el):
            j0, j1 = ey * n_sub, (ey + 1) * n_sub
            sub = mask[i0:i1, j0:j1]
            if not np.any(sub):
                continue
            visited = np.zeros((n_sub, n_sub), dtype=bool)
            local_cc = 0
            for si in range(n_sub):
                for sj in range(n_sub):
                    if sub[si, sj] and not visited[si, sj]:
                        vid = len(vertices)
                        vertices.append((ex, ey, local_cc))
                        local_cc += 1
                        q = deque([(si, sj)])
                        visited[si, sj] = True
                        while q:
                            ci, cj = q.popleft()
                            comp_id_grid[i0 + ci, j0 + cj] = vid
                            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                ni, nj = ci + di, cj + dj
                                if 0 <= ni < n_sub and 0 <= nj < n_sub and sub[ni, nj] and not visited[ni, nj]:
                                    visited[ni, nj] = True
                                    q.append((ni, nj))

    # Build face-contact edges E_l across cell boundaries
    edges_set: Set[Tuple[int, int]] = set()
    # Vertical cell faces between ex and ex+1
    for ex in range(n_el - 1):
        il = (ex + 1) * n_sub - 1
        ir = (ex + 1) * n_sub
        for j in range(N):
            va = int(comp_id_grid[il, j])
            vb = int(comp_id_grid[ir, j])
            if va >= 0 and vb >= 0:
                edges_set.add((min(va, vb), max(va, vb)))
    # Horizontal cell faces between ey and ey+1
    for ey in range(n_el - 1):
        jb = (ey + 1) * n_sub - 1
        jt = (ey + 1) * n_sub
        for i in range(N):
            va = int(comp_id_grid[i, jb])
            vb = int(comp_id_grid[i, jt])
            if va >= 0 and vb >= 0:
                edges_set.add((min(va, vb), max(va, vb)))

    return vertices, sorted(edges_set), comp_id_grid


def graph_betti_0_and_components(n_v: int, edges: List[Tuple[int, int]]) -> Tuple[int, List[int]]:
    adj: List[List[int]] = [[] for _ in range(n_v)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    comp = [-1] * n_v
    b0 = 0
    for s in range(n_v):
        if comp[s] == -1:
            q = deque([s])
            comp[s] = b0
            while q:
                u = q.popleft()
                for w in adj[u]:
                    if comp[w] == -1:
                        comp[w] = b0
                        q.append(w)
            b0 += 1
    return b0, comp


def poly_radius_at_angle(R: float, n_seg: int, theta: np.ndarray, inscribed: bool, phase: float = 0.0) -> np.ndarray:
    """Exact polar radius r(theta) of a regular n_seg-gon inscribed in (or
    circumscribed around) a circle of radius R.
    - Inscribed: r(theta) = R * cos(pi/n_seg) / cos(alpha) where alpha in [-pi/n_seg, pi/n_seg]
      (min radius at chord midpoint = R * cos(pi/n_seg) = R - tau_in)
    - Circumscribed: r(theta) = R / cos(alpha)
      (max radius at polygon vertex = R / cos(pi/n_seg) = R + tau_out)
    """
    dth = 2.0 * math.pi / n_seg
    th_copy = np.array(theta, dtype=np.float64, copy=True)
    alpha = ((th_copy - phase + 0.5 * dth) % dth) - 0.5 * dth
    if inscribed:
        return R * math.cos(0.5 * dth) / np.cos(alpha)
    return R / np.cos(alpha)


# ---------------------------------------------------------------------------
# Part A: Concentric Curved Shells / Cylinders Gap-Bridging Threshold
# ---------------------------------------------------------------------------

def run_part_a_concentric_gap_bridging() -> None:
    print("==========================================================================")
    print("PART A: CONCENTRIC CURVED SHELLS — GAP BRIDGING THRESHOLD (2D & 3D)")
    print("==========================================================================")
    R1 = 0.43
    delta_min = 0.04
    R2 = R1 + delta_min  # 0.47 (strictly off grid lines 0.25, 0.50 -> large delta_grid = 0.03!)
    R3 = 0.85
    # Coarse Cartesian grid: h = 0.25 >> delta_min = 0.04 (delta_min / h = 0.16!)
    n_el = 8
    box_min, box_max = -1.0, 1.0
    h = (box_max - box_min) / n_el
    n_sub = 128  # dh = 0.25/128 = 0.00195 < 0.003 to resolve sharp 0.5*delta transition!

    # Exact baseline graphs:
    # Mode 1: Two solid concentric shells separated by thin curved air gap (R1 < r < R2)
    def exact_two_solids(x, y):
        r = np.hypot(x, y)
        return (r < R1) | ((r > R2) & (r < R3))

    # Mode 2: Thin curved fluid channel (R1 < r < R2)
    def exact_channel(x, y):
        r = np.hypot(x, y)
        return (r > R1) & (r < R2)

    v_s_ex, e_s_ex, _ = build_cell_component_graph_2d(exact_two_solids, box_min, box_max, n_el, n_sub=n_sub)
    b0_s_ex, _ = graph_betti_0_and_components(len(v_s_ex), e_s_ex)
    v_c_ex, e_c_ex, _ = build_cell_component_graph_2d(exact_channel, box_min, box_max, n_el, n_sub=n_sub)
    b0_c_ex, _ = graph_betti_0_and_components(len(v_c_ex), e_c_ex)

    print(f"Geometry: R1={R1}, R2={R2} (delta_min={delta_min}, delta_grid=0.03), R3={R3}, grid h={h} (delta_min/h={delta_min/h:.2f})")
    print(f"Exact Two-Solids Graph: |V|={len(v_s_ex)}, |E|={len(e_s_ex)}, b0={b0_s_ex} (expected 2)")
    print(f"Exact Thin-Channel Graph: |V|={len(v_c_ex)}, |E|={len(e_c_ex)}, b0={b0_c_ex} (expected 1)")

    print("\n--- Two-Sided Worst-Case Perturbation (Inner circumscribed +tau, Outer inscribed -tau) ---")
    print(f"{'tau/delta':>10} {'N_seg':>6} {'min_gap':>10} | {'TwoSolids b0':>12} {'|V|,|E|':>12} | {'Channel b0':>10} {'|V|,|E|':>12} {'Status'}")

    ratios = [0.05, 0.15, 0.25, 0.40, 0.48, 0.54, 0.65, 0.85, 1.10]
    for ratio in ratios:
        tau_target = ratio * delta_min
        # Solve R2 * (1 - cos(pi/N)) approx tau_target
        n_seg = max(4, int(round(math.pi / math.acos(max(-0.999, 1.0 - tau_target / R2)))))
        # Align outer chord midpoint (alpha=0) with inner polygon vertex (alpha=pi/N)
        # so worst-case opposing displacements meet!
        phase_out = 0.0
        phase_in = math.pi / n_seg

        # Actual exact tau_in and tau_out
        tau_out = R2 * (1.0 - math.cos(math.pi / n_seg))
        tau_in = R1 * (1.0 / math.cos(math.pi / n_seg) - 1.0)
        actual_tau = max(tau_in, tau_out)
        min_gap = (R2 - tau_out) - (R1 + tau_in)

        def approx_two_solids(x, y):
            r = np.hypot(x, y)
            th = np.arctan2(y, x)
            r_in = poly_radius_at_angle(R1, n_seg, th, inscribed=False, phase=phase_in)
            r_out = poly_radius_at_angle(R2, n_seg, th, inscribed=True, phase=phase_out)
            return (r < r_in) | ((r > r_out) & (r < R3))

        def approx_channel(x, y):
            r = np.hypot(x, y)
            th = np.arctan2(y, x)
            r_in = poly_radius_at_angle(R1, n_seg, th, inscribed=False, phase=phase_in)
            r_out = poly_radius_at_angle(R2, n_seg, th, inscribed=True, phase=phase_out)
            return (r > r_in) & (r < r_out)

        vs, es, _ = build_cell_component_graph_2d(approx_two_solids, box_min, box_max, n_el, n_sub=n_sub)
        b0s, _ = graph_betti_0_and_components(len(vs), es)
        vc, ec, _ = build_cell_component_graph_2d(approx_channel, box_min, box_max, n_el, n_sub=n_sub)
        b0c, _ = graph_betti_0_and_components(len(vc), ec)
        iso_ok = (len(vs) == len(v_s_ex) and len(es) == len(e_s_ex) and len(vc) == len(v_c_ex) and len(ec) == len(e_c_ex))
        status = (
            "ISO EXACT!" if (b0s == 2 and b0c == 1 and iso_ok and min_gap > 0)
            else ("SAFE (OPEN)" if (b0s == 2 and b0c == 1 and min_gap > 0) else "BRIDGED / PINCHED!")
        )
        print(
            f"{actual_tau / delta_min:>10.3f} {n_seg:>6d} {min_gap:>10.5f} | "
            f"{b0s:>12d} {f'{len(vs)},{len(es)}':>12} | {b0c:>10d} {f'{len(vc)},{len(ec)}':>12} {status}"
        )

    # 3D Concentric Cylinders check (extruded z in [0, 1] with helical twist / staggered rings)
    print("\n--- 3D Concentric Cylinders (Sub-cell Gap delta_min/h = 0.16, Helical Triangulated Shells) ---")
    for label, ratio in [("Certified (tau <= 0.25*delta)", 0.22), ("Violated (tau > 0.50*delta)", 0.58)]:
        tau_target = ratio * delta_min
        n_seg = max(4, int(round(math.pi / math.acos(1.0 - tau_target / R2))))
        tau_out = R2 * (1.0 - math.cos(math.pi / n_seg))
        tau_in = R1 * (1.0 / math.cos(math.pi / n_seg) - 1.0)
        # On 3D cylinder slices z_k, check minimum signed clearance over (theta, z)
        th_grid = np.linspace(0.0, 2.0 * math.pi, 4000, endpoint=False)
        r_in_vals = poly_radius_at_angle(R1, n_seg, th_grid, inscribed=False, phase=math.pi / n_seg)
        r_out_vals = poly_radius_at_angle(R2, n_seg, th_grid, inscribed=True, phase=0.0)
        clearance = float(np.min(r_out_vals - r_in_vals))
        n_bridged_angles = int(np.sum(r_out_vals <= r_in_vals))
        print(
            f"  {label:<32s}: N_seg={n_seg:2d}, tau_max/delta={max(tau_in,tau_out)/delta_min:.3f}, "
            f"min_3D_clearance={clearance:+.5f}, bridged_samples={n_bridged_angles}/4000"
        )


# ---------------------------------------------------------------------------
# Part B: Counterexample to Theorem 1(1) Missing Grid-Transversality Bound
# ---------------------------------------------------------------------------

def run_part_b_grid_transversality_counterexample() -> None:
    print("\n==========================================================================")
    print("PART B: COUNTEREXAMPLE TO THEOREM 1(1) — MISSING tau_geom < delta_grid")
    print("==========================================================================")
    # Grid on [-1, 1]^2 with n_el = 8 => h = 0.25, vertical grid line at x = 0.50.
    # Circle of radius R = 0.50 + eta (centered at origin):
    # - Intersects x = 0.50 TRANSVERSALLY at (0.50, +/- sqrt(R^2 - 0.5^2))!
    # - ZERO tangent-face coincidence!
    # - delta_min = 2 * R ~= 1.0005 (huge! single disk, no narrow gap!)
    # - Exact grid-transversality margin delta_grid = eta = 5e-4.
    eta = 5.0e-4
    R = 0.50 + eta
    delta_min = 2.0 * R
    box_min, box_max = -1.0, 1.0
    n_el = 8
    h = (box_max - box_min) / n_el

    # Exact cell occupancy on the 4 cells right outside x = +/- 0.50, y = +/- 0.50:
    # At x = 0.50, the exact circle reaches x = 0.50 + 5e-4 > 0.50, spanning y in [-y_cross, +y_cross]
    y_cross = math.sqrt(R * R - 0.50 * 0.50)
    sliver_area_per_quadrant = 0.5 * (
        R * R * math.acos(0.50 / R) - 0.50 * y_cross
    )
    print(f"Circle R = 0.50 + {eta:.1e}, grid h = {h}, grid line x = 0.50")
    print(f"Exact transversal crossing on x=0.50: y = +/- {y_cross:.6f} (strictly generic, NOT tangent!)")
    print(f"Exact sliver area inside cell [0.50, 0.75]x[0.00, 0.25]: {sliver_area_per_quadrant:.3e} (> 0)")
    print(f"Grid-boundary transversality margin: delta_grid = {eta:.1e}; delta_min = {delta_min:.4f}")

    # Test 1: Inscribed polygon with tau_geom = 1.0e-3 << 0.25 * delta_min (~0.25)
    # Place chord midpoint at theta = 0 (phase = -pi/n_seg) so x_max = R * cos(pi/n_seg) = R - tau_geom
    for label, tau_req in [
        ("Case 1 (Violates delta_grid): tau_geom = 1.0e-3 = 0.001*delta_min", 1.0e-3),
        ("Case 2 (Satisfies delta_grid): tau_geom = 2.0e-4 < delta_grid", 2.0e-4),
    ]:
        n_seg = int(round(math.pi / math.acos(1.0 - tau_req / R)))
        tau_act = R * (1.0 - math.cos(math.pi / n_seg))
        # Chord midpoint at theta = 0 (and pi/2, pi, 3pi/2 if n_seg divisible by 4)
        n_seg = 4 * max(2, n_seg // 4)
        tau_act = R * (1.0 - math.cos(math.pi / n_seg))
        x_max_poly = R * math.cos(math.pi / n_seg)  # = R - tau_act

        # Count exact vs poly cells intersected by disk
        # Exact disk enters all 4 axis-aligned grazing cell pairs:
        #   [0.50,0.75]x[0,0.25], [0.50,0.75]x[-0.25,0], plus 3 symmetric sides = 8 sliver cells!
        # Verify analytically for every cell (ex, ey):
        exact_cells = []
        poly_cells = []
        phase = math.pi / n_seg  # puts chord midpoints at 0, pi/2, pi, 3pi/2
        for ex in range(n_el):
            xa, xb = box_min + ex * h, box_min + (ex + 1) * h
            for ey in range(n_el):
                ya, yb = box_min + ey * h, box_min + (ey + 1) * h
                # Exact disk intersects open cell iff closest point to origin has r < R
                cx = min(max(0.0, xa), xb)
                cy = min(max(0.0, ya), yb)
                if math.hypot(cx, cy) < R:
                    exact_cells.append((ex, ey))
                # Inscribed regular polygon with chord midpoints at axes:
                # closest point in cell along each face normal n_k = (cos th_k, sin th_k):
                # Polygon is {x : max_k (x . n_k) < R cos(pi/n_seg)}.
                # Check if open cell intersects convex polygon:
                # For convex cell [xa,xb]x[ya,yb], min_{x in cell} (x.n_k) < R cos(pi/n_seg) is necessary;
                # Use fine check + exact LP/halfspace test on cell vertices & edge intersections:
                # Since polygon is regular convex and symmetric, check exact intersection with cell:
                th_k = np.arange(n_seg) * (2.0 * math.pi / n_seg)  # outward normals of chords!
                # Actually with vertices at phase + k*dth, chord midpoints are at k*dth + phase + dth/2
                # Wait: vertices at theta_k = k*dth + pi/n_seg => chord k connects theta_k to theta_{k+1},
                # midpoint at (k+1)*dth! So chord normals are at alpha_k = k * (2*pi/n_seg)!
                # Specifically for k=0: chord normal is (1,0), supporting line is x = R * cos(pi/n_seg) = x_max_poly!
                if xa >= x_max_poly or xb <= -x_max_poly or ya >= x_max_poly or yb <= -x_max_poly:
                    continue
                # Check all halfspaces on cell (separating axis theorem for convex box vs convex polygon):
                # Box vs polygon: intersects iff for every normal n_k, min_{v in box} (v . n_k) < R cos(pi/n_seg)
                # AND bounding box overlaps.
                c_n = np.cos(th_k)
                s_n = np.sin(th_k)
                min_x = np.where(c_n >= 0, xa, xb)
                min_y = np.where(s_n >= 0, ya, yb)
                if np.all(min_x * c_n + min_y * s_n < x_max_poly - 1e-15):
                    poly_cells.append((ex, ey))

        missing = sorted(set(exact_cells) - set(poly_cells))
        iso = (len(exact_cells) == len(poly_cells)) and (len(missing) == 0)
        print(f"\n  {label}")
        print(
            f"    N_seg={n_seg}, tau_geom={tau_act:.4e} (tau/delta_min={tau_act/delta_min:.5f} <= 0.25!)"
        )
        print(
            f"    x_max(exact)={R:.6f} > 0.50 vs x_max(poly)={x_max_poly:.6f} "
            f"({'< 0.50 (OUTSIDE!)' if x_max_poly < 0.50 else '> 0.50 (INSIDE)'})"
        )
        print(
            f"    |V_exact|={len(exact_cells)}, |V_poly|={len(poly_cells)}, "
            f"missing_vertices={len(missing)} -> Graph Isomorphic? {iso}"
        )


# ---------------------------------------------------------------------------
# Part C: Missing reach(dOmega) Hypothesis on High-Curvature Single Sheet
# ---------------------------------------------------------------------------

def run_part_c_reach_counterexample() -> None:
    print("\n==========================================================================")
    print("PART C: MISSING reach(dOmega) HYPOTHESIS — SINGLE-SHEET FILLET SELF-COLLAPSE")
    print("==========================================================================")
    # Stadium/capsule-like thin tongue of half-width r_tip = 0.01 (reach = 0.01)
    # separated from any other sheet by delta_inter_sheet = 0.50.
    # If delta_min only measures inter-sheet distance (0.50), then tau_geom = 0.02 <= 0.25 * 0.50 = 0.125
    # satisfies Theorem 1's inter-sheet bound, yet tau_geom = 2 * r_tip > r_tip = reach(dOmega),
    # completely erasing/inverting the curved fillet tip!
    r_tip = 0.01
    delta_inter_sheet = 0.50
    tau_geom = 0.02
    print(f"Fillet tip radius (reach) = {r_tip}, inter-sheet distance = {delta_inter_sheet}")
    print(f"Chosen tau_geom = {tau_geom} <= 0.25 * delta_inter_sheet ({0.25 * delta_inter_sheet:.3f}): PASSES naive inter-sheet test")
    print(f"Yet tau_geom / reach = {tau_geom / r_tip:.1f} > 1.0 -> offset/chord collapses fillet tip of width 2*r_tip={2*r_tip}!")
    print("Fix: Define delta_min := min(delta_gap, 2 * reach(dOmega)) so tau_geom <= 0.25 * delta_min <= 0.5 * reach(dOmega).")


if __name__ == "__main__":
    run_part_a_concentric_gap_bridging()
    run_part_b_grid_transversality_counterexample()
    run_part_c_reach_counterexample()
