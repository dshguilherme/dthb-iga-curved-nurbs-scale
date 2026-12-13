#!/usr/bin/env python3
"""Experiment 1D: Exact Verification of the 3D b2 Spherical Cavity Threshold
D_crit(p) = sqrt(2) * (p + 1) * h!

Tests:
  - p = 1, grid_vertex (0,0,0): predicts D_crit = 2*sqrt(2)*h = 2.8284h (breaks (p+1)h = 2.0h!)
  - p = 2, cell_center (0.5,0.5,0.5): predicts D_crit = 3*sqrt(2)*h = 4.2426h (breaks BOTH (p+1)h=3h AND (p+2)h=4h!)
  - p = 2, grid_vertex (0,0,0): predicts D_crit = 2*sqrt(2)*h = 2.8284h!
  - 3D tilted cylindrical tunnel along (1,1,1)/sqrt(3) at p=2 to check non-axis-aligned tunnel threshold.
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

sys.path.insert(0, os.path.dirname(__file__))
from exp1_scale_separation import betti_3d_single_level, build_3d_implicit_graph


def run_exp1d() -> None:
    print("=== EXPERIMENT 1D: Exact 3D b2 Spherical Cavity Threshold sqrt(2)*(p+1)*h ===")
    out = {}

    # 1. p = 1, grid_vertex (predicts 2*sqrt(2) = 2.8284h)
    p1_v = []
    print("\n-- p=1, grid_vertex (predicted D_crit = 2*sqrt(2)*h = 2.8284h) --")
    for D in [2.6, 2.75, 2.80, 2.86, 2.95]:
        R = 0.5 * D
        gl3 = build_3d_implicit_graph(6, 6, 6, lambda X, Y, Z, _R=R: ((X - 3.0) ** 2 + (Y - 3.0) ** 2 + (Z - 3.0) ** 2) > _R ** 2, sub=12)
        b = betti_3d_single_level(gl3, 1)
        p1_v.append({"D_over_h": D, "b0": b["b0"], "b1": b["b1"], "b2": b["b2"]})
        print(f"  p=1 grid_vertex D={D:.2f}h -> b=({b['b0']},{b['b1']},{b['b2']})")
    out["p1_grid_vertex"] = p1_v

    # 2. p = 2, cell_center (predicts 3*sqrt(2) = 4.2426h -> BREAKS (p+2)h = 4.0h!!)
    p2_c = []
    print("\n-- p=2, cell_center (predicted D_crit = 3*sqrt(2)*h = 4.2426h; grid 7x7x7) --")
    for D in [3.8, 4.0, 4.15, 4.20, 4.30, 4.40]:
        R = 0.5 * D
        gl3 = build_3d_implicit_graph(7, 7, 7, lambda X, Y, Z, _R=R: ((X - 3.5) ** 2 + (Y - 3.5) ** 2 + (Z - 3.5) ** 2) > _R ** 2, sub=10)
        n_emp = 7**3 - len(gl3.cell_to_verts)
        b = betti_3d_single_level(gl3, 2)
        p2_c.append({"D_over_h": D, "empty_cells": n_emp, "b0": b["b0"], "b1": b["b1"], "b2": b["b2"]})
        print(f"  p=2 cell_center D={D:.2f}h (empty={n_emp:2d}) -> b=({b['b0']},{b['b1']},{b['b2']})")
    out["p2_cell_center"] = p2_c

    # 3. p = 2, grid_vertex (predicts 2*sqrt(2) = 2.8284h)
    p2_v = []
    print("\n-- p=2, grid_vertex (predicted D_crit = 2*sqrt(2)*h = 2.8284h; grid 6x6x6) --")
    for D in [2.6, 2.75, 2.80, 2.86, 3.00]:
        R = 0.5 * D
        gl3 = build_3d_implicit_graph(6, 6, 6, lambda X, Y, Z, _R=R: ((X - 3.0) ** 2 + (Y - 3.0) ** 2 + (Z - 3.0) ** 2) > _R ** 2, sub=12)
        b = betti_3d_single_level(gl3, 2)
        p2_v.append({"D_over_h": D, "b0": b["b0"], "b1": b["b1"], "b2": b["b2"]})
        print(f"  p=2 grid_vertex D={D:.2f}h -> b=({b['b0']},{b['b1']},{b['b2']})")
    out["p2_grid_vertex"] = p2_v

    # 4. 3D Tilted Cylindrical Tunnel along axis (1, 1, 0)/sqrt(2) at 45 degrees (p = 2, 7x7x5)
    print("\n-- 3D Tilted 45-deg Cylindrical Tunnel along (1,1,0)/sqrt(2) (p=2, grid 7x7x5) --")
    tilted = []
    u = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    c = np.array([3.5, 3.5, 2.5])
    for D in [2.0, 2.5, 2.9, 3.1]:
        R = 0.5 * D

        def out_tilted(X, Y, Z, _R=R):
            X.setflags(write=False)
            Y.setflags(write=False)
            Z.setflags(write=False)
            dx = np.subtract(X, c[0])
            dy = np.subtract(Y, c[1])
            dz = np.subtract(Z, c[2])
            dx.setflags(write=False)
            dy.setflags(write=False)
            dz.setflags(write=False)
            proj = np.multiply(dx, u[0]) + np.multiply(dy, u[1]) + np.multiply(dz, u[2])
            proj.setflags(write=False)
            px = np.subtract(dx, np.multiply(proj, u[0]))
            py = np.subtract(dy, np.multiply(proj, u[1]))
            pz = np.subtract(dz, np.multiply(proj, u[2]))
            return (px * px + py * py + pz * pz) > _R * _R

        gl3 = build_3d_implicit_graph(7, 7, 5, out_tilted, sub=8)
        b = betti_3d_single_level(gl3, 2)
        tilted.append({"D_over_h": D, "b0": b["b0"], "b1": b["b1"], "b2": b["b2"]})
        print(f"  p=2 tilted_45deg_cyl D={D:.2f}h -> b=({b['b0']},{b['b1']},{b['b2']})")
    out["p2_tilted_45deg_cyl"] = tilted

    out_path = os.path.join(os.path.dirname(__file__), "exp1d_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 1D results to {out_path}")


if __name__ == "__main__":
    run_exp1d()
