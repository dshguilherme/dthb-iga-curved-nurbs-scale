"""Standalone smoke and regression tests for Paper 13 modules."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
for _p in (str(ROOT_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import p13_3d_curved_nurbs as c3d
import p13_coupled_bm5 as cbm5
import p13_healing as heal
import p13_lhole_detector as lh
import p13_mokris_closure as mok
from sim.exact_graph import Domain2D, build_bottom_up_poset_2d
from sim.p2_complex import build_dthb_complex_2d
from tests.verify_manuscript_sympy import (
    check_gauss_divergence_cell_piece,
    check_mokris_island_sympy,
    check_nurbs_exactness_and_scaling,
    check_ring_cohomology_scale_separation,
    check_strang_nitsche_scaling,
)


class TestPaper13Standalone(unittest.TestCase):
    def test_sympy_identities(self) -> None:
        check_nurbs_exactness_and_scaling()
        check_gauss_divergence_cell_piece()
        check_ring_cohomology_scale_separation()
        check_strang_nitsche_scaling()
        check_mokris_island_sympy()

    def test_nurbs_evaluator_and_stl_clipping(self) -> None:
        acc = c3d.verify_nurbs_cylinder_accuracy(R=0.72, H=1.44)
        self.assertLess(acc["max_radius_err"], 1e-14)
        self.assertLess(acc["max_normal_err"], 1e-14)
        self.assertLess(acc["max_pullback_pos_err"], 1e-13)
        self.assertLess(acc["max_pullback_nrm_err"], 1e-13)
        self.assertLess(acc["max_pullback_newton_res"], 1e-13)

        stl_txt = c3d.make_cylinder_stl_text(R=0.72, H=1.44, n_circ=24, n_ax=4)
        verts, tris = c3d.parse_ascii_stl(stl_txt)
        self.assertGreater(len(tris), 48)
        self.assertEqual(verts.shape[1], 3)
        self.assertEqual(tris.shape[1], 3)

    def test_healing_and_cell_piece_adjacency(self) -> None:
        v_tor, f_tor, vol_exact, n_sept = heal.make_septated_torus()
        v_h, f_h, log = heal.heal_certified_t2(v_tor, f_tor)
        self.assertEqual(log["septum_faces_removed"], n_sept)
        self.assertLess(abs(heal.signed_volume(v_h, f_h) - vol_exact) / vol_exact, 1e-12)
        self.assertLess(heal.gauss_divergence_residual(v_h, f_h), 1e-13)

        v_box = np.array(
            [
                [-1, 0, 0], [0.5, 0, 0], [0.5, 1, 0], [-1, 1, 0],
                [-1, 0, 1], [0.5, 0, 1], [0.5, 1, 1], [-1, 1, 1],
            ],
            dtype=float,
        )
        f_box = np.array(
            [
                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
            ],
            dtype=int,
        )
        boxes = [(-1.0, 0.0, 0.0, 1.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)]
        pieces, edges = heal.extract_cell_pieces_and_adjacency(v_box, f_box, boxes)
        self.assertEqual(len(pieces), 2)
        self.assertEqual(len(edges), 1)
        self.assertLess(abs(edges[0][2] - 1.0), 1e-10)

    def test_lhole_detector_tilted_plate_and_pockets(self) -> None:
        from exp2_lhole_detector import TriMesh3D

        m = lh.make_3d_helmholtz_barrel(L=4.0, H=0.10, r_neck=0.50, r_chamb=0.50, n_circ=24)
        c = np.mean(m.verts, axis=0)
        v_rel = m.verts - c
        th = math.radians(15.0)
        ax = np.array([1.0, 0.3, 0.0])
        ax /= np.linalg.norm(ax)
        k_mat = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        rot = np.eye(3) + math.sin(th) * k_mat + (1.0 - math.cos(th)) * (k_mat @ k_mat)
        mesh_rot = TriMesh3D(v_rel @ rot.T + c, m.tris.copy())
        res = lh.detect_l_hole_3d_v3(mesh_rot)
        self.assertIsNotNone(res["L_tunnel_min"])
        self.assertLess(abs(float(res["L_tunnel_min"]) - 0.99144), 0.02)
        self.assertEqual(res["rejected_notch_rays"], 0)

        enc = lh.detect_l_hole_3d_v3(lh.make_3d_hollow_torus_box(box_L=8.0, R_maj=1.70, r_min=1.50))
        self.assertIsNotNone(enc["L_tunnel_min"])
        self.assertLess(abs(float(enc["L_tunnel_min"]) - 0.40), 0.02)
        self.assertIsNotNone(enc["L_void_min"])
        self.assertLess(abs(float(enc["L_void_min"]) - 3.00), 0.25)

    def test_mokris_l2_ring_closure(self) -> None:
        dom = Domain2D.from_boxes((0.0, 8.0, 0.0, 8.0), [(0.0, 8.0, 0.0, 8.0)])
        pos = build_bottom_up_poset_2d(dom, 8, 8, max_level=2)
        u0 = list(range(len(pos.levels[0].vertices)))
        u1 = [
            v.vid
            for v in pos.levels[1].vertices
            if (2 <= v.cell_ij[0] <= 13 and 2 <= v.cell_ij[1] <= 13 and not (6 <= v.cell_ij[0] <= 9 and 6 <= v.cell_ij[1] <= 9))
        ]
        u2 = [v.vid for v in pos.levels[2].vertices if pos.pi[1][v.vid] in set(u1)]
        u_cl, _ = mok.close_vertex_masks_on_graph_2d_v2(pos, [u0, u1, u2], 2)
        cx = build_dthb_complex_2d(pos, 2, u_cl)
        d0, d1 = np.asarray(cx.D0), np.asarray(cx.D1)
        r0 = int(np.linalg.matrix_rank(d0, tol=1e-9))
        r1 = int(np.linalg.matrix_rank(d1, tol=1e-9))
        b0 = d0.shape[1] - r0
        b1 = (d1.shape[1] - r1) - r0
        b2 = d1.shape[0] - r1
        self.assertEqual((b0, b1, b2), (1, 0, 0))

    def test_coupled_bm5_end_to_end_pipeline(self) -> None:
        out = cbm5.run_coupled_bm5_pipeline()
        self.assertEqual(out["healed_stats"]["deg1"], 0)
        self.assertEqual(out["healed_stats"]["deg3p"], 0)
        self.assertLess(out["healed_div_res"], 1e-13)
        self.assertGreater(out["poset_L1_stats"]["n_pieces_L"], 0)
        self.assertGreater(out["poset_L1_stats"]["n_edges_L"], 0)
        self.assertEqual(out["poset_L1_stats"]["homomorphism_violations"], 0)
        self.assertEqual(tuple(out["cohomology_L0"]["b"]), (1, 0, 0))
        self.assertEqual(tuple(out["cohomology_L1_closed"]["b"]), (1, 1, 0))
        self.assertLess(out["cohomology_L1_closed"]["res"], 1e-12)
        self.assertLess(out["pde_L2"]["rel_l2"], out["pde_L1_roi"]["rel_l2"])
        self.assertLess(out["pde_L1_roi"]["rel_l2"], out["pde_L0"]["rel_l2"])
        cond_ratio = out["pde_L1_roi"]["cond_noghost"] / out["pde_L1_roi"]["cond_ghost"]
        self.assertGreater(cond_ratio, 10.0)


if __name__ == "__main__":
    unittest.main()
