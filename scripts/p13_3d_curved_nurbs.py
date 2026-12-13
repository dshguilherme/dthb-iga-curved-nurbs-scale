#!/usr/bin/env python3
"""3D Curved Crease-Conforming NURBS Trimming vs Real Triangulated STL Faceting Benchmark.

Solves 3D Poisson -Delta u = f on a C^0-creased finite curved cylinder
  Omega = { (x,y,z) : x^2 + y^2 < R^2, -H/2 < z < H/2 }
embedded unfitted inside [-1, 1]^3 with uniform C^{p-1} B-splines (p = 2, 3),
E_L-restricted ghost penalty, and cell-local symmetric Nitsche enforcement.

Implements:
  1. Genuine rational quadratic NURBS surface & curve evaluator (Cox-de Boor
     with weights {1, sqrt(2)/2, 1}, exact first & second partial derivatives,
     exact surface normal, and closest-point Newton pullback) for the curved
     cylinder barrel and C^0-creased flat endcap NURBS patches.
  2. Genuine 3D ASCII STL generator, parser, and 3D cell-box triangle-soup
     clipper (with signed tetrahedral Duffy quadrature on closed cell pieces)
     for planar_fixed and planar_oh2 facet representations.
"""

from __future__ import annotations

import math
import os
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

_HERE = os.path.dirname(os.path.abspath(__file__))
_PAPER_DIR = os.path.dirname(_HERE)
_REPO_DIR = os.path.dirname(_PAPER_DIR)
for _p in (_HERE, _PAPER_DIR, _REPO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sim.dthb import bspline_eval_1d, open_uniform_knots


def _gauss_legendre_01(n: int) -> Tuple[np.ndarray, np.ndarray]:
    xi, wi = np.polynomial.legendre.leggauss(n)
    return 0.5 * (xi + 1.0), 0.5 * wi


# ---------------------------------------------------------------------------
# 1. Genuine Rational NURBS Curve & Surface Evaluators (Cox-de Boor + Newton Pullback)
# ---------------------------------------------------------------------------

def cox_de_boor_1d(knots: np.ndarray, p: int, u: np.ndarray, max_deriv: int = 2) -> List[np.ndarray]:
    """Evaluate 1D B-spline basis functions and derivatives 0..max_deriv on an
    arbitrary open knot vector (including repeated interior knots) via Cox-de Boor.
    Returns list `out` of length max_deriv + 1 with `out[d]` of shape (len(u), n_basis).
    """
    knots = np.asarray(knots, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    m = len(knots) - 1
    n_basis = m - p
    nu = len(u)

    # Identify active knot span [knots[k], knots[k+1]) for each u (last span for u == knots[-1])
    u_min = knots[p]
    u_max = knots[m - p]
    u_clamped = np.clip(u, u_min, u_max)
    spans = np.searchsorted(knots, u_clamped, side="right") - 1
    spans = np.clip(spans, p, m - p - 1)
    # If knot[span] == knot[span+1] (impossible unless u >= u_max), step back to non-empty span
    while True:
        zero_len = (knots[spans + 1] - knots[spans]) <= 1e-15
        if not np.any(zero_len):
            break
        spans[zero_len] -= 1

    N0 = np.zeros((nu, m), dtype=np.float64)
    N0[np.arange(nu), spans] = 1.0
    tables = [N0]
    for k in range(1, p + 1):
        prev = tables[-1]
        cur = np.zeros((nu, m - k), dtype=np.float64)
        for i in range(m - k):
            d1 = knots[i + k] - knots[i]
            d2 = knots[i + k + 1] - knots[i + 1]
            if d1 > 1e-15:
                cur[:, i] += ((u_clamped - knots[i]) / d1) * prev[:, i]
            if d2 > 1e-15:
                cur[:, i] += ((knots[i + k + 1] - u_clamped) / d2) * prev[:, i + 1]
        tables.append(cur)

    def _dstep(prev: np.ndarray, q: int) -> np.ndarray:
        n_cur = prev.shape[1] - 1
        d_out = np.zeros((nu, n_cur), dtype=np.float64)
        if q < 1:
            return d_out
        for i in range(n_cur):
            d1 = knots[i + q] - knots[i]
            d2 = knots[i + q + 1] - knots[i + 1]
            if d1 > 1e-15:
                d_out[:, i] += (q / d1) * prev[:, i]
            if d2 > 1e-15:
                d_out[:, i] -= (q / d2) * prev[:, i + 1]
        return d_out

    out = [tables[p]]
    if max_deriv >= 1:
        out.append(_dstep(tables[p - 1], p) if p >= 1 else np.zeros((nu, n_basis)))
    if max_deriv >= 2:
        if p >= 2:
            d1_pm1 = _dstep(tables[p - 2], p - 1)
            out.append(_dstep(d1_pm1, p))
        else:
            out.append(np.zeros((nu, n_basis)))
    return out


@dataclass
class RationalNURBSCurve:
    """2D/3D rational NURBS curve C(u) = sum N_i(u) w_i P_i / sum N_i(u) w_i."""
    knots: np.ndarray
    p: int
    ctrl_pts: np.ndarray   # (N, D)
    weights: np.ndarray    # (N,)

    def eval(self, u: np.ndarray, max_deriv: int = 2) -> Tuple[np.ndarray, ...]:
        u_arr = np.atleast_1d(np.asarray(u, dtype=np.float64))
        ders = cox_de_boor_1d(self.knots, self.p, u_arr, max_deriv=max_deriv)
        wP = self.ctrl_pts * self.weights[:, None]
        W = ders[0] @ self.weights
        A = ders[0] @ wP
        C = A / W[:, None]
        if max_deriv == 0:
            return (C,)
        Wu = ders[1] @ self.weights
        Au = ders[1] @ wP
        Cu = (Au - Wu[:, None] * C) / W[:, None]
        if max_deriv == 1:
            return (C, Cu)
        Wuu = ders[2] @ self.weights
        Auu = ders[2] @ wP
        Cuu = (Auu - 2.0 * Wu[:, None] * Cu - Wuu[:, None] * C) / W[:, None]
        return (C, Cu, Cuu)

    def find_roots_axis(self, axis: int, val: float, u_lo: float, u_hi: float) -> List[float]:
        """Find all roots of C_axis(u) = val inside smooth span [u_lo, u_hi] via sampling + Newton."""
        us = np.linspace(u_lo, u_hi, 33)
        C = self.eval(us, max_deriv=0)[0]
        f = C[:, axis] - val
        roots: List[float] = []

        def _newton(ua: float, ub: float) -> float:
            u_cur = 0.5 * (ua + ub)
            for _ in range(30):
                c0, c1 = self.eval(np.array([u_cur]), max_deriv=1)
                fv = float(c0[0, axis] - val)
                if abs(fv) < 1e-15:
                    break
                dfv = float(c1[0, axis])
                if abs(dfv) > 1e-14:
                    u_nxt = u_cur - fv / dfv
                    if ua - 1e-12 <= u_nxt <= ub + 1e-12:
                        u_cur = max(ua, min(ub, u_nxt))
                        continue
                # Bisection fallback
                fa = float(self.eval(np.array([ua]), max_deriv=0)[0][0, axis] - val)
                if fa * fv <= 0.0:
                    ub = u_cur
                else:
                    ua = u_cur
                u_cur = 0.5 * (ua + ub)
            return u_cur

        for k in range(len(us) - 1):
            if abs(f[k]) < 1e-13:
                roots.append(float(us[k]))
            elif f[k] * f[k + 1] < 0.0:
                roots.append(_newton(float(us[k]), float(us[k + 1])))
        if abs(f[-1]) < 1e-13:
            roots.append(float(us[-1]))

        roots.sort()
        uniq: List[float] = []
        for r in roots:
            if not uniq or abs(r - uniq[-1]) > 1e-10:
                uniq.append(r)
        return uniq


@dataclass
class RationalNURBSSurface:
    """Rational tensor-product NURBS surface S(u, v) in R^3."""
    knots_u: np.ndarray
    knots_v: np.ndarray
    pu: int
    pv: int
    ctrl_pts: np.ndarray   # (Nu, Nv, 3)
    weights: np.ndarray    # (Nu, Nv)

    def __post_init__(self) -> None:
        self._table_uv: np.ndarray | None = None
        self._table_pts: np.ndarray | None = None

    def eval(self, u: np.ndarray, v: np.ndarray, max_deriv: int = 2) -> Dict[str, np.ndarray]:
        """Evaluate S(u,v), partials, outward unit normal, and surface area Jacobian ||Su x Sv||."""
        u_arr = np.atleast_1d(np.asarray(u, dtype=np.float64))
        v_arr = np.atleast_1d(np.asarray(v, dtype=np.float64))
        du = cox_de_boor_1d(self.knots_u, self.pu, u_arr, max_deriv=max_deriv)
        dv = cox_de_boor_1d(self.knots_v, self.pv, v_arr, max_deriv=max_deriv)

        wP = self.ctrl_pts * self.weights[:, :, None]  # (Nu, Nv, 3)
        W = np.einsum("qi,ij,qj->q", du[0], self.weights, dv[0])
        A = np.einsum("qi,ijk,qj->qk", du[0], wP, dv[0])
        S = A / W[:, None]
        res: Dict[str, np.ndarray] = {"S": S}
        if max_deriv == 0:
            return res

        Wu = np.einsum("qi,ij,qj->q", du[1], self.weights, dv[0])
        Wv = np.einsum("qi,ij,qj->q", du[0], self.weights, dv[1])
        Au = np.einsum("qi,ijk,qj->qk", du[1], wP, dv[0])
        Av = np.einsum("qi,ijk,qj->qk", du[0], wP, dv[1])
        Su = (Au - Wu[:, None] * S) / W[:, None]
        Sv = (Av - Wv[:, None] * S) / W[:, None]
        cross = np.cross(Su, Sv)
        jac = np.linalg.norm(cross, axis=1)
        normal = cross / np.maximum(jac[:, None], 1e-15)
        res.update({"Su": Su, "Sv": Sv, "normal": normal, "jac": jac})
        if max_deriv == 1:
            return res

        Wuu = np.einsum("qi,ij,qj->q", du[2], self.weights, dv[0])
        Wuv = np.einsum("qi,ij,qj->q", du[1], self.weights, dv[1])
        Wvv = np.einsum("qi,ij,qj->q", du[0], self.weights, dv[2])
        Auu = np.einsum("qi,ijk,qj->qk", du[2], wP, dv[0])
        Auv = np.einsum("qi,ijk,qj->qk", du[1], wP, dv[1])
        Avv = np.einsum("qi,ijk,qj->qk", du[0], wP, dv[2])
        Suu = (Auu - 2.0 * Wu[:, None] * Su - Wuu[:, None] * S) / W[:, None]
        Suv = (Auv - Wu[:, None] * Sv - Wv[:, None] * Su - Wuv[:, None] * S) / W[:, None]
        Svv = (Avv - 2.0 * Wv[:, None] * Sv - Wvv[:, None] * S) / W[:, None]
        res.update({"Suu": Suu, "Suv": Suv, "Svv": Svv})
        return res

    def closest_point_pullback(
        self,
        pts: np.ndarray,
        periodic_u: bool = True,
        n_seed_u: int = 64,
        n_seed_v: int = 8,
        tol: float = 1e-14,
        max_iter: int = 25,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Closest-point Newton pullback Pi_{S}(x) onto the NURBS surface patch.
        Returns (u, v, S(u,v), n(u,v), max_orthogonality_residual).
        """
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        u_lo, u_hi = float(self.knots_u[self.pu]), float(self.knots_u[-self.pu - 1])
        v_lo, v_hi = float(self.knots_v[self.pv]), float(self.knots_v[-self.pv - 1])

        if self._table_uv is None:
            ug = np.linspace(u_lo, u_hi, n_seed_u, endpoint=False)
            vg = np.linspace(v_lo, v_hi, n_seed_v)
            UU, VV = np.meshgrid(ug, vg, indexing="ij")
            uv_flat = np.column_stack([UU.ravel(), VV.ravel()])
            self._table_uv = uv_flat
            self._table_pts = self.eval(uv_flat[:, 0], uv_flat[:, 1], max_deriv=0)["S"]

        # Nearest seed lookup
        d2 = np.sum((pts[:, None, :] - self._table_pts[None, :, :]) ** 2, axis=2)
        idx0 = np.argmin(d2, axis=1)
        u = self._table_uv[idx0, 0].copy()
        v = self._table_uv[idx0, 1].copy()

        span_u = u_hi - u_lo
        for _ in range(max_iter):
            ev = self.eval(u, v, max_deriv=2)
            diff = ev["S"] - pts
            g_u = np.einsum("qi,qi->q", diff, ev["Su"])
            g_v = np.einsum("qi,qi->q", diff, ev["Sv"])
            # Normalized gradient scale
            su_n = np.linalg.norm(ev["Su"], axis=1)
            sv_n = np.linalg.norm(ev["Sv"], axis=1)
            res = np.maximum(np.abs(g_u) / np.maximum(su_n, 1e-12), np.abs(g_v) / np.maximum(sv_n, 1e-12))
            if float(np.max(res)) < tol:
                break

            Huu = np.einsum("qi,qi->q", ev["Su"], ev["Su"]) + np.einsum("qi,qi->q", diff, ev["Suu"])
            Huv = np.einsum("qi,qi->q", ev["Su"], ev["Sv"]) + np.einsum("qi,qi->q", diff, ev["Suv"])
            Hvv = np.einsum("qi,qi->q", ev["Sv"], ev["Sv"]) + np.einsum("qi,qi->q", diff, ev["Svv"])
            det = Huu * Hvv - Huv * Huv
            # Gauss-Newton fallback if Hessian is non-convex
            use_gn = det <= 1e-14
            if np.any(use_gn):
                Huu = np.where(use_gn, np.einsum("qi,qi->q", ev["Su"], ev["Su"]), Huu)
                Huv = np.where(use_gn, np.einsum("qi,qi->q", ev["Su"], ev["Sv"]), Huv)
                Hvv = np.where(use_gn, np.einsum("qi,qi->q", ev["Sv"], ev["Sv"]), Hvv)
                det = Huu * Hvv - Huv * Huv

            du_step = -(Hvv * g_u - Huv * g_v) / np.maximum(det, 1e-18)
            dv_step = -(-Huv * g_u + Huu * g_v) / np.maximum(det, 1e-18)
            du_step = np.clip(du_step, -0.1 * span_u, 0.1 * span_u)
            dv_step = np.clip(dv_step, -0.25 * (v_hi - v_lo), 0.25 * (v_hi - v_lo))

            u = u + du_step
            if periodic_u:
                u = u_lo + np.mod(u - u_lo, span_u)
            else:
                u = np.clip(u, u_lo, u_hi)
            v = np.clip(v + dv_step, v_lo, v_hi)

        ev_f = self.eval(u, v, max_deriv=1)
        diff_f = ev_f["S"] - pts
        g_u_f = np.abs(np.einsum("qi,qi->q", diff_f, ev_f["Su"])) / np.maximum(np.linalg.norm(ev_f["Su"], axis=1), 1e-12)
        g_v_f = np.abs(np.einsum("qi,qi->q", diff_f, ev_f["Sv"])) / np.maximum(np.linalg.norm(ev_f["Sv"], axis=1), 1e-12)
        max_res = float(max(np.max(g_u_f), np.max(g_v_f)))
        return u, v, ev_f["S"], ev_f["normal"], max_res


def make_nurbs_cylinder_brep(R: float, H: float) -> Tuple[RationalNURBSSurface, RationalNURBSCurve, RationalNURBSSurface, RationalNURBSSurface]:
    """Construct exact C^0-creased rational NURBS cylinder B-rep:
      - Barrel: rational quadratic (p_u=2) x linear (p_v=1) NURBS patch with
        9 azimuthal control points and weights {1, sqrt(2)/2, 1, ...}.
      - Cross-section boundary curve C(u): 2D rational quadratic NURBS circle.
      - Top & bottom endcap planar NURBS patches at z = +/- H/2.
    """
    knots_u = np.array([0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0], dtype=np.float64)
    s2 = math.sqrt(2.0) / 2.0
    w_u = np.array([1.0, s2, 1.0, s2, 1.0, s2, 1.0, s2, 1.0], dtype=np.float64)
    xy_ctrl = R * np.array([
        [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [-1.0, 1.0],
        [-1.0, 0.0], [-1.0, -1.0], [0.0, -1.0], [1.0, -1.0], [1.0, 0.0],
    ], dtype=np.float64)

    circle_curve = RationalNURBSCurve(knots=knots_u, p=2, ctrl_pts=xy_ctrl, weights=w_u)

    knots_v = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    ctrl_barrel = np.zeros((9, 2, 3), dtype=np.float64)
    ctrl_barrel[:, 0, :2] = xy_ctrl
    ctrl_barrel[:, 0, 2] = -0.5 * H
    ctrl_barrel[:, 1, :2] = xy_ctrl
    ctrl_barrel[:, 1, 2] = +0.5 * H
    w_barrel = np.column_stack([w_u, w_u])
    barrel = RationalNURBSSurface(knots_u=knots_u, knots_v=knots_v, pu=2, pv=1, ctrl_pts=ctrl_barrel, weights=w_barrel)

    knots_cap = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    w_cap = np.ones((2, 2), dtype=np.float64)

    def _cap_patch(z_val: float, flip_u: bool) -> RationalNURBSSurface:
        xs = [R, -R] if flip_u else [-R, R]
        cp = np.array([
            [[xs[0], -R, z_val], [xs[0], R, z_val]],
            [[xs[1], -R, z_val], [xs[1], R, z_val]],
        ], dtype=np.float64)
        return RationalNURBSSurface(knots_u=knots_cap, knots_v=knots_cap, pu=1, pv=1, ctrl_pts=cp, weights=w_cap)

    cap_bot = _cap_patch(-0.5 * H, flip_u=True)   # normal -z
    cap_top = _cap_patch(+0.5 * H, flip_u=False)  # normal +z
    return barrel, circle_curve, cap_bot, cap_top


def verify_nurbs_cylinder_accuracy(R: float = 0.72, H: float = 1.44) -> Dict[str, float]:
    """Verify rational quadratic NURBS exactness (radius, normal, Newton pullback) to machine precision."""
    barrel, _, _, _ = make_nurbs_cylinder_brep(R, H)
    ug = np.linspace(0.0, 1.0, 100, endpoint=False)
    vg = np.linspace(0.0, 1.0, 10)
    UU, VV = np.meshgrid(ug, vg, indexing="ij")
    ev = barrel.eval(UU.ravel(), VV.ravel(), max_deriv=1)
    S = ev["S"]
    n_nurbs = ev["normal"]
    rr = np.hypot(S[:, 0], S[:, 1])
    rad_err = float(np.max(np.abs(rr - R)))
    n_exact = np.column_stack([S[:, 0] / rr, S[:, 1] / rr, np.zeros(len(S))])
    nrm_err = float(np.max(np.linalg.norm(n_nurbs - n_exact, axis=1)))

    # Perturbed off-surface points -> closest-point Newton pullback
    rng = np.random.default_rng(13)
    idx_sub = np.arange(0, len(S), 5)
    pts_pert = S[idx_sub] + rng.uniform(-0.04, 0.04, size=3) * n_exact[idx_sub]
    pts_pert[:, 2] = np.clip(pts_pert[:, 2], -0.49 * H, 0.49 * H)
    _, _, S_pb, n_pb, pb_res = barrel.closest_point_pullback(pts_pert)
    rr_p = np.hypot(pts_pert[:, 0], pts_pert[:, 1])
    exact_pb = np.column_stack([R * pts_pert[:, 0] / rr_p, R * pts_pert[:, 1] / rr_p, pts_pert[:, 2]])
    pb_err = float(np.max(np.linalg.norm(S_pb - exact_pb, axis=1)))
    pb_nrm_err = float(np.max(np.linalg.norm(n_pb - np.column_stack([pts_pert[:, 0] / rr_p, pts_pert[:, 1] / rr_p, np.zeros(len(pts_pert))]), axis=1)))
    return {
        "max_radius_err": rad_err,
        "max_normal_err": nrm_err,
        "max_pullback_pos_err": pb_err,
        "max_pullback_nrm_err": pb_nrm_err,
        "max_pullback_newton_res": pb_res,
    }


# ---------------------------------------------------------------------------
# 2. Real 3D Triangulated ASCII STL Generator, Parser & Cell-Box Clipper
# ---------------------------------------------------------------------------

def make_cylinder_stl_text(R: float, H: float, n_circ: int, n_ax: int) -> str:
    """Generate a genuine watertight 3D triangulated ASCII STL of cylinder x^2+y^2<R^2, |z|<H/2."""
    th = np.linspace(0.0, 2.0 * math.pi, n_circ, endpoint=False)
    zs = np.linspace(-0.5 * H, 0.5 * H, n_ax + 1)
    c, s = np.cos(th), np.sin(th)
    lines = ["solid nurbs_cylinder_stl"]

    def _emit_tri(a: np.ndarray, b: np.ndarray, d: np.ndarray) -> None:
        nrm = np.cross(b - a, d - a)
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-16:
            return
        nrm /= ln
        lines.append(f"  facet normal {nrm[0]:.16e} {nrm[1]:.16e} {nrm[2]:.16e}")
        lines.append("    outer loop")
        for pt in (a, b, d):
            lines.append(f"      vertex {pt[0]:.16e} {pt[1]:.16e} {pt[2]:.16e}")
        lines.append("    endloop")
        lines.append("  endfacet")

    # Barrel triangles (outward normals)
    for kz in range(n_ax):
        z0, z1 = zs[kz], zs[kz + 1]
        for i in range(n_circ):
            inxt = (i + 1) % n_circ
            p00 = np.array([R * c[i], R * s[i], z0])
            p10 = np.array([R * c[inxt], R * s[inxt], z0])
            p01 = np.array([R * c[i], R * s[i], z1])
            p11 = np.array([R * c[inxt], R * s[inxt], z1])
            if (i + kz) % 2 == 0:
                _emit_tri(p00, p10, p11)
                _emit_tri(p00, p11, p01)
            else:
                _emit_tri(p00, p10, p01)
                _emit_tri(p10, p11, p01)

    # Bottom (-H/2, normal -z) and Top (+H/2, normal +z) endcap fans
    c_bot = np.array([0.0, 0.0, -0.5 * H])
    c_top = np.array([0.0, 0.0, +0.5 * H])
    for i in range(n_circ):
        inxt = (i + 1) % n_circ
        b0 = np.array([R * c[i], R * s[i], -0.5 * H])
        b1 = np.array([R * c[inxt], R * s[inxt], -0.5 * H])
        t0 = np.array([R * c[i], R * s[i], +0.5 * H])
        t1 = np.array([R * c[inxt], R * s[inxt], +0.5 * H])
        _emit_tri(c_bot, b1, b0)
        _emit_tri(c_top, t0, t1)

    lines.append("endsolid nurbs_cylinder_stl")
    return "\n".join(lines)


def parse_ascii_stl(stl_text: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parse ASCII STL text into triangle vertices (M, 3, 3) and unit facet normals (M, 3)."""
    tris: List[List[List[float]]] = []
    normals: List[List[float]] = []
    cur_n = [0.0, 0.0, 0.0]
    cur_v: List[List[float]] = []
    for raw in stl_text.splitlines():
        line = raw.strip()
        if line.startswith("facet normal"):
            parts = line.split()
            cur_n = [float(parts[2]), float(parts[3]), float(parts[4])]
            cur_v = []
        elif line.startswith("vertex"):
            parts = line.split()
            cur_v.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("endfacet"):
            if len(cur_v) == 3:
                tris.append(cur_v)
                normals.append(cur_n)
    return np.asarray(tris, dtype=np.float64), np.asarray(normals, dtype=np.float64)


def _clip_poly_halfspace_3d(poly: List[np.ndarray], axis: int, bound: float, keep_ge: bool) -> List[np.ndarray]:
    if not poly:
        return []
    out: List[np.ndarray] = []
    n = len(poly)
    for i in range(n):
        p1, p2 = poly[i], poly[(i + 1) % n]
        d1 = (p1[axis] - bound) if keep_ge else (bound - p1[axis])
        d2 = (p2[axis] - bound) if keep_ge else (bound - p2[axis])
        in1, in2 = d1 >= 0.0, d2 >= 0.0
        if in1 and in2:
            out.append(p2)
        elif in1 and not in2:
            t = d1 / (d1 - d2)
            q = p1 + t * (p2 - p1)
            q[axis] = bound
            out.append(q)
        elif not in1 and in2:
            t = d1 / (d1 - d2)
            q = p1 + t * (p2 - p1)
            q[axis] = bound
            out.append(q)
            out.append(p2)
    return out


def _tri_3d_gauss_quad(a: np.ndarray, b: np.ndarray, c: np.ndarray, gp1: np.ndarray, gw1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D Duffy Gauss quadrature on 3D triangle (a, b, c). Returns (pts (Q,3), wts (Q,), area_vec (3,))."""
    area_vec = 0.5 * np.cross(b - a, c - a)
    area2 = 2.0 * float(np.linalg.norm(area_vec))
    U, V = np.meshgrid(gp1, gp1, indexing="ij")
    Wu, Wv = np.meshgrid(gw1, gw1, indexing="ij")
    u = U.ravel()
    v = V.ravel()
    pts = a[None, :] + u[:, None] * (b - a)[None, :] + ((1.0 - u) * v)[:, None] * (c - a)[None, :]
    wts = area2 * (1.0 - u) * Wu.ravel() * Wv.ravel()
    return pts, wts, area_vec


def _tet_3d_gauss_quad(
    anchor: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, gp1: np.ndarray, gw1: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Signed 3D Duffy Gauss quadrature on tetrahedron (anchor, a, b, c) for divergence-theorem volume integration."""
    e1 = a - anchor
    e2 = b - anchor
    e3 = c - anchor
    det6 = float(np.dot(e1, np.cross(e2, e3)))
    if abs(det6) < 1e-16:
        return np.empty((0, 3)), np.empty(0), 0.0
    U, V, W = np.meshgrid(gp1, gp1, gp1, indexing="ij")
    Wu, Wv, Ww = np.meshgrid(gw1, gw1, gw1, indexing="ij")
    u = U.ravel()
    v = V.ravel()
    w = W.ravel()
    s1 = u
    s2 = (1.0 - u) * v
    s3 = (1.0 - u) * (1.0 - v) * w
    pts = anchor[None, :] + s1[:, None] * e1[None, :] + s2[:, None] * e2[None, :] + s3[:, None] * e3[None, :]
    wts = det6 * ((1.0 - u) ** 2) * (1.0 - v) * Wu.ravel() * Wv.ravel() * Ww.ravel()
    return pts, wts, det6 / 6.0


def _points_in_stl_batch(pts: np.ndarray, tri_verts: np.ndarray) -> np.ndarray:
    """Batch point-in-STL-polyhedron test via solid-angle generalized winding number."""
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    # pts: (P, 3), tri_verts: (F, 3, 3) -> (P, F, 3)
    a = tri_verts[None, :, 0, :] - pts[:, None, :]
    b = tri_verts[None, :, 1, :] - pts[:, None, :]
    c = tri_verts[None, :, 2, :] - pts[:, None, :]
    la = np.linalg.norm(a, axis=2)
    lb = np.linalg.norm(b, axis=2)
    lc = np.linalg.norm(c, axis=2)
    num = np.einsum("pfi,pfi->pf", a, np.cross(b, c))
    den = (
        la * lb * lc
        + np.einsum("pfi,pfi->pf", a, b) * lc
        + np.einsum("pfi,pfi->pf", b, c) * la
        + np.einsum("pfi,pfi->pf", c, a) * lb
    )
    w = np.sum(2.0 * np.arctan2(num, den), axis=1) / (4.0 * math.pi)
    return w > 0.5


def _point_in_stl_convex_cylinder(pt: np.ndarray, R: float, H: float, tri_verts: np.ndarray, tri_normals: np.ndarray) -> bool:
    """Single-point point-in-STL-polyhedron test."""
    return bool(_points_in_stl_batch(pt[None, :], tri_verts)[0])


def _stl_cell_quad_3d(
    cx0: float, cx1: float, cy0: float, cy1: float, cz0: float, cz1: float,
    tri_verts: np.ndarray, tri_normals: np.ndarray, tri_tmin: np.ndarray, tri_tmax: np.ndarray,
    gp_vol: np.ndarray, gw_vol: np.ndarray, gp_b: np.ndarray, gw_b: np.ndarray,
) -> Dict[str, object]:
    """Clip real 3D STL triangle soup against box K=[cx0,cx1]x[cy0,cy1]x[cz0,cz1],
    returning signed tetrahedral volume quadrature + crease-split barrel/endcap boundary quadrature.
    """
    bmin = np.array([cx0, cy0, cz0], dtype=np.float64)
    bmax = np.array([cx1, cy1, cz1], dtype=np.float64)
    center = 0.5 * (bmin + bmax)
    h_box = float(np.max(bmax - bmin))
    tol_f = 1e-10 * h_box

    cand = np.nonzero(
        np.all(tri_tmax >= bmin[None, :] - tol_f, axis=1) & np.all(tri_tmin <= bmax[None, :] + tol_f, axis=1)
    )[0]

    face_specs = [
        (0, cx0, True,  np.array([-1.0, 0.0, 0.0]), 2, 1),
        (0, cx1, False, np.array([+1.0, 0.0, 0.0]), 1, 2),
        (1, cy0, True,  np.array([0.0, -1.0, 0.0]), 0, 2),
        (1, cy1, False, np.array([0.0, +1.0, 0.0]), 2, 0),
        (2, cz0, True,  np.array([0.0, 0.0, -1.0]), 1, 0),
        (2, cz1, False, np.array([0.0, 0.0, +1.0]), 0, 1),
    ]

    phys_polys: List[Tuple[np.ndarray, np.ndarray]] = []
    face_cut_segs: List[List[Tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(6)]
    barrel_pts, barrel_nrm, barrel_wts = [], [], []
    cap_pts, cap_nrm, cap_wts = [], [], []

    for fi in cand:
        poly = [tri_verts[fi, 0].copy(), tri_verts[fi, 1].copy(), tri_verts[fi, 2].copy()]
        for axis, bound, keep_ge, _, _, _ in face_specs:
            poly = _clip_poly_halfspace_3d(poly, axis, bound, keep_ge)
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue
        arr = np.array(poly, dtype=np.float64)
        nvec = np.zeros(3)
        for k in range(1, len(arr) - 1):
            nvec += 0.5 * np.cross(arr[k] - arr[0], arr[k + 1] - arr[0])
        if np.linalg.norm(nvec) < 1e-15 * h_box * h_box:
            continue

        # Boundary STL facets lying on a box face belong to the STL boundary only if
        # they are physical endcaps at z = +/-H/2 coinciding with a grid face (assign to lower/interior cell).
        n_stl = tri_normals[fi]
        is_endcap = abs(float(n_stl[2])) > 0.5
        on_face_idx = [ax for ax, bd, _, _, _, _ in face_specs if np.all(np.abs(arr[:, ax] - bd) <= tol_f)]
        if on_face_idx:
            # Exclude physical coplanar z-endcap from interior cap_segs; include on lower z-slab if z == cz1 or top z == cz0
            if is_endcap and abs(arr[0, 2] - cz0) <= tol_f and n_stl[2] > 0.0:
                continue  # assign z=+H/2 endcap only to cell below it (cz1 == +H/2)
            if is_endcap and abs(arr[0, 2] - cz1) <= tol_f and n_stl[2] < 0.0:
                continue  # assign z=-H/2 endcap only to cell above it (cz0 == -H/2)
            if not is_endcap:
                continue
        else:
            phys_polys.append((arr, n_stl))
            m = len(arr)
            for k in range(m):
                p_pt, q_pt = arr[k], arr[(k + 1) % m]
                if np.linalg.norm(q_pt - p_pt) < 1e-12 * h_box:
                    continue
                for f_id, (ax, bd, _, _, _, _) in enumerate(face_specs):
                    if abs(p_pt[ax] - bd) <= tol_f and abs(q_pt[ax] - bd) <= tol_f:
                        face_cut_segs[f_id].append((q_pt.copy(), p_pt.copy()))

        # Quadrature on this STL boundary polygon
        for k in range(1, len(arr) - 1):
            qp, qw, _ = _tri_3d_gauss_quad(arr[0], arr[k], arr[k + 1], gp_b, gw_b)
            qn = np.broadcast_to(n_stl[None, :], qp.shape).copy()
            if is_endcap:
                cap_pts.append(qp)
                cap_nrm.append(qn)
                cap_wts.append(qw)
            else:
                barrel_pts.append(qp)
                barrel_nrm.append(qn)
                barrel_wts.append(qw)

    # Check if cell has no physical polygons inside -> either full interior or empty exterior
    if not phys_polys and not any(face_cut_segs):
        if _point_in_stl_convex_cylinder(center, 0.0, 0.0, tri_verts, tri_normals):
            px = cx0 + (cx1 - cx0) * gp_vol
            py = cy0 + (cy1 - cy0) * gp_vol
            pz = cz0 + (cz1 - cz0) * gp_vol
            X, Y, Z = np.meshgrid(px, py, pz, indexing="ij")
            WX, WY, WZ = np.meshgrid((cx1 - cx0) * gw_vol, (cy1 - cy0) * gw_vol, (cz1 - cz0) * gw_vol, indexing="ij")
            return {
                "vol_pts": np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]),
                "vol_wts": (WX * WY * WZ).ravel(),
                "is_cut": bool(cap_pts or barrel_pts),
                "barrel_pts": np.vstack(barrel_pts) if barrel_pts else np.empty((0, 3)),
                "barrel_nrm": np.vstack(barrel_nrm) if barrel_nrm else np.empty((0, 3)),
                "barrel_wts": np.concatenate(barrel_wts) if barrel_wts else np.empty(0),
                "cap_pts": np.vstack(cap_pts) if cap_pts else np.empty((0, 3)),
                "cap_nrm": np.vstack(cap_nrm) if cap_nrm else np.empty((0, 3)),
                "cap_wts": np.concatenate(cap_wts) if cap_wts else np.empty(0),
            }
        return {"vol_pts": np.empty((0, 3))}

    # Build closed 2D cap polygons on the 6 box faces for exact signed-tet volume quadrature
    vol_pts_l, vol_wts_l = [], []
    vol_total = 0.0

    for arr, _ in phys_polys:
        for k in range(1, len(arr) - 1):
            qp, qw, dv = _tet_3d_gauss_quad(center, arr[0], arr[k], arr[k + 1], gp_vol, gw_vol)
            if len(qp):
                vol_pts_l.append(qp)
                vol_wts_l.append(qw)
                vol_total += dv

    # Build 2D caps on each box face
    qscale_2d = 1e8 / max(h_box, 1e-12)
    for f_id, (ax, bd, _, n_out, u_ax, v_ax) in enumerate(face_specs):
        u0, u1 = float(bmin[u_ax]), float(bmax[u_ax])
        v0, v1 = float(bmin[v_ax]), float(bmax[v_ax])
        sq_2d = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        segs_2d: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        edge_splits: List[List[float]] = [[0.0, 1.0] for _ in range(4)]

        for p3, q3 in face_cut_segs[f_id]:
            pu, pv = float(p3[u_ax]), float(p3[v_ax])
            qu, qv = float(q3[u_ax]), float(q3[v_ax])
            segs_2d.append(((pu, pv), (qu, qv)))
            for pt_u, pt_v in ((pu, pv), (qu, qv)):
                if abs(pt_v - v0) <= tol_f:
                    edge_splits[0].append(float(np.clip((pt_u - u0) / (u1 - u0), 0.0, 1.0)))
                if abs(pt_u - u1) <= tol_f:
                    edge_splits[1].append(float(np.clip((pt_v - v0) / (v1 - v0), 0.0, 1.0)))
                if abs(pt_v - v1) <= tol_f:
                    edge_splits[2].append(float(np.clip((u1 - pt_u) / (u1 - u0), 0.0, 1.0)))
                if abs(pt_u - u0) <= tol_f:
                    edge_splits[3].append(float(np.clip((v1 - pt_v) / (v1 - v0), 0.0, 1.0)))

        test_pts: List[np.ndarray] = []
        test_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        for e_id in range(4):
            a2, b2 = sq_2d[e_id], sq_2d[(e_id + 1) % 4]
            ts = sorted(edge_splits[e_id])
            ut = [ts[0]]
            for t in ts[1:]:
                if t - ut[-1] > 1e-10:
                    ut.append(t)
            for k in range(len(ut) - 1):
                tm = 0.5 * (ut[k] + ut[k + 1])
                mu = a2[0] + tm * (b2[0] - a2[0])
                mv = a2[1] + tm * (b2[1] - a2[1])
                p_test = np.zeros(3, dtype=np.float64)
                p_test[ax] = bd - 1e-8 * n_out[ax] * h_box
                p_test[u_ax] = mu + 1e-8 * (0.5 * (u0 + u1) - mu)
                p_test[v_ax] = mv + 1e-8 * (0.5 * (v0 + v1) - mv)
                test_pts.append(p_test)
                s0 = (a2[0] + ut[k] * (b2[0] - a2[0]), a2[1] + ut[k] * (b2[1] - a2[1]))
                s1 = (a2[0] + ut[k + 1] * (b2[0] - a2[0]), a2[1] + ut[k + 1] * (b2[1] - a2[1]))
                test_segs.append((s0, s1))
        if test_pts:
            inside_mask = _points_in_stl_batch(np.asarray(test_pts, dtype=np.float64), tri_verts)
            for ins_f, seg_f in zip(inside_mask, test_segs):
                if ins_f:
                    segs_2d.append(seg_f)

        # Chain 2D loops
        out_adj: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        clean_segs = []
        for a2, b2 in segs_2d:
            if math.hypot(b2[0] - a2[0], b2[1] - a2[1]) < 1e-12 * h_box:
                continue
            idx = len(clean_segs)
            clean_segs.append((a2, b2))
            out_adj[(int(round(a2[0] * qscale_2d)), int(round(a2[1] * qscale_2d)))].append(idx)
        used = [False] * len(clean_segs)
        loops: List[List[Tuple[float, float]]] = []
        for s_idx in range(len(clean_segs)):
            if used[s_idx]:
                continue
            used[s_idx] = True
            a0, b0 = clean_segs[s_idx]
            sk = (int(round(a0[0] * qscale_2d)), int(round(a0[1] * qscale_2d)))
            pts = [a0]
            cur_pt = b0
            ck = (int(round(b0[0] * qscale_2d)), int(round(b0[1] * qscale_2d)))
            guard = 0
            while ck != sk and guard <= len(clean_segs):
                guard += 1
                pts.append(cur_pt)
                cands = [ni for ni in out_adj.get(ck, ()) if not used[ni]]
                if not cands:
                    break
                ni = cands[0]
                used[ni] = True
                cur_pt = clean_segs[ni][1]
                ck = (int(round(cur_pt[0] * qscale_2d)), int(round(cur_pt[1] * qscale_2d)))
            if len(pts) >= 3 and ck == sk:
                loops.append(pts)

        if not loops and not face_cut_segs[f_id]:
            p_mid = center.copy()
            p_mid[ax] = bd - 1e-8 * n_out[ax] * h_box
            if _point_in_stl_convex_cylinder(p_mid, 0.0, 0.0, tri_verts, tri_normals):
                loops = [list(sq_2d)]

        for lp in loops:
            pts3 = np.zeros((len(lp), 3), dtype=np.float64)
            pts3[:, ax] = bd
            pts3[:, u_ax] = [pt[0] for pt in lp]
            pts3[:, v_ax] = [pt[1] for pt in lp]
            # Signed-tet from box center (exact by divergence theorem even for concave loops!)
            for k in range(1, len(pts3) - 1):
                qp, qw, dv = _tet_3d_gauss_quad(center, pts3[0], pts3[k], pts3[k + 1], gp_vol, gw_vol)
                if len(qp):
                    vol_pts_l.append(qp)
                    vol_wts_l.append(qw)
                    vol_total += dv

    if vol_total <= 1e-14 or not vol_pts_l:
        return {"vol_pts": np.empty((0, 3))}

    return {
        "vol_pts": np.vstack(vol_pts_l),
        "vol_wts": np.concatenate(vol_wts_l),
        "is_cut": True,
        "barrel_pts": np.vstack(barrel_pts) if barrel_pts else np.empty((0, 3)),
        "barrel_nrm": np.vstack(barrel_nrm) if barrel_nrm else np.empty((0, 3)),
        "barrel_wts": np.concatenate(barrel_wts) if barrel_wts else np.empty(0),
        "cap_pts": np.vstack(cap_pts) if cap_pts else np.empty((0, 3)),
        "cap_nrm": np.vstack(cap_nrm) if cap_nrm else np.empty((0, 3)),
        "cap_wts": np.concatenate(cap_wts) if cap_wts else np.empty(0),
    }


# ---------------------------------------------------------------------------
# 3. Manufactured Exact 3D PDE Solution & NURBS-Trimmed Cell Quadrature
# ---------------------------------------------------------------------------

def u_exact_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sin(1.7 * x + 0.3) * np.cos(1.5 * y - 0.2) * np.cos(1.4 * z + 0.15)


def grad_u_exact_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sx = np.sin(1.7 * x + 0.3)
    cx = np.cos(1.7 * x + 0.3)
    cy = np.cos(1.5 * y - 0.2)
    sy = np.sin(1.5 * y - 0.2)
    cz = np.cos(1.4 * z + 0.15)
    sz = np.sin(1.4 * z + 0.15)
    ux = 1.7 * cx * cy * cz
    uy = -1.5 * sx * sy * cz
    uz = -1.4 * sx * cy * sz
    return ux, uy, uz


def f_rhs_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return (1.7**2 + 1.5**2 + 1.4**2) * u_exact_3d(x, y, z)


def _nurbs_disk_cell_quad_2d(
    cx0: float, cx1: float, cy0: float, cy1: float,
    circle_curve: RationalNURBSCurve,
    R: float, gp1: np.ndarray, gw1: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[float, float]]]:
    """2D cell quadrature on [cx0, cx1] x [cy0, cy1] trimmed by the exact rational
    quadratic NURBS boundary curve C(u) (zero trig evaluation!), plus NURBS parameter
    arcs (u0, u1) inside the cell.
    """
    corners = [(cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1)]
    r2_c = [x * x + y * y for x, y in corners]
    R2 = R * R
    if max(r2_c) <= R2 + 1e-14:
        px = cx0 + (cx1 - cx0) * gp1
        py = cy0 + (cy1 - cy0) * gp1
        X, Y = np.meshgrid(px, py, indexing="ij")
        W = np.outer((cx1 - cx0) * gw1, (cy1 - cy0) * gw1)
        return X.ravel(), Y.ravel(), W.ravel(), []

    dx0 = 0.0 if cx0 <= 0.0 <= cx1 else min(abs(cx0), abs(cx1))
    dy0 = 0.0 if cy0 <= 0.0 <= cy1 else min(abs(cy0), abs(cy1))
    if dx0 * dx0 + dy0 * dy0 >= R2 - 1e-14:
        return np.empty(0), np.empty(0), np.empty(0), []

    # Find parameter roots along the 4 quadratic NURBS arc spans [0,0.25], [0.25,0.5], [0.5,0.75], [0.75,1.0]
    u_breaks = [0.0, 0.25, 0.5, 0.75, 1.0]
    for s_idx in range(4):
        ua, ub = 0.25 * s_idx, 0.25 * (s_idx + 1)
        for xv in (cx0, cx1):
            u_breaks.extend(circle_curve.find_roots_axis(0, xv, ua, ub))
        for yv in (cy0, cy1):
            u_breaks.extend(circle_curve.find_roots_axis(1, yv, ua, ub))
    u_breaks = sorted(u_breaks)
    u_uniq = [u_breaks[0]]
    for u_val in u_breaks[1:]:
        if u_val - u_uniq[-1] > 1e-11:
            u_uniq.append(u_val)

    arcs: List[Tuple[float, float]] = []
    for k in range(len(u_uniq) - 1):
        u0, u1 = u_uniq[k], u_uniq[k + 1]
        if u1 - u0 < 1e-12:
            continue
        um = 0.5 * (u0 + u1)
        cm = circle_curve.eval(np.array([um]), max_deriv=0)[0][0]
        if cx0 - 1e-11 <= cm[0] <= cx1 + 1e-11 and cy0 - 1e-11 <= cm[1] <= cy1 + 1e-11:
            arcs.append((u0, u1))

    # Build x-slabs directly from the NURBS curve x-coordinates at u_uniq!
    C_pts = circle_curve.eval(np.array(u_uniq), max_deriv=0)[0]
    breaks_x = [cx0, cx1]
    for pt in C_pts:
        xv = float(pt[0])
        if cx0 + 1e-12 < xv < cx1 - 1e-12:
            breaks_x.append(xv)
    breaks_x = sorted(breaks_x)
    bx_uniq = [breaks_x[0]]
    for xv in breaks_x[1:]:
        if xv - bx_uniq[-1] > 1e-13:
            bx_uniq.append(xv)

    px_list, py_list, pw_list = [], [], []
    gq, gwq = _gauss_legendre_01(max(len(gp1) + 2, 6))

    # Helper: solve C_x(u) = x on upper half u in [0, 0.5] via NURBS curve Newton
    def _nurbs_y_lim_at_x(x_arr: np.ndarray) -> np.ndarray:
        # Upper arc u in [0, 0.5] maps monotonically x: +R -> -R
        u_cur = np.full(len(x_arr), 0.25, dtype=np.float64)
        for k_it in range(len(x_arr)):
            xv = float(x_arr[k_it])
            if xv >= R - 1e-15:
                u_cur[k_it] = 0.0
                continue
            if xv <= -R + 1e-15:
                u_cur[k_it] = 0.5
                continue
            ua, ub = 0.0, 0.5
            uk = 0.5 * (1.0 - xv / R) * 0.5
            for _ in range(24):
                c0, c1 = circle_curve.eval(np.array([uk]), max_deriv=1)
                fv = float(c0[0, 0] - xv)
                if abs(fv) < 1e-15:
                    break
                if fv > 0.0:
                    ua = uk
                else:
                    ub = uk
                dfv = float(c1[0, 0])
                u_nxt = uk - fv / dfv if abs(dfv) > 1e-14 else 0.5 * (ua + ub)
                if ua < u_nxt < ub:
                    uk = u_nxt
                else:
                    uk = 0.5 * (ua + ub)
            u_cur[k_it] = uk
        C_u = circle_curve.eval(u_cur, max_deriv=0)[0]
        return np.abs(C_u[:, 1])

    for k in range(len(bx_uniq) - 1):
        xa, xb = bx_uniq[k], bx_uniq[k + 1]
        if xb - xa < 1e-14:
            continue
        # If slab touches extreme x = +/-R (where dy/dx is singular), integrate in NURBS parameter u!
        if abs(xb - R) < 1e-11 or abs(xa + R) < 1e-11:
            # Find u_a, u_b in [0, 0.5] where C_x(u) = xa, xb
            roots_a = circle_curve.find_roots_axis(0, xa, 0.0, 0.25) + circle_curve.find_roots_axis(0, xa, 0.25, 0.5)
            roots_b = circle_curve.find_roots_axis(0, xb, 0.0, 0.25) + circle_curve.find_roots_axis(0, xb, 0.25, 0.5)
            ua_r = roots_a[0] if roots_a else (0.5 if abs(xa + R) < 1e-11 else 0.0)
            ub_r = roots_b[0] if roots_b else (0.0 if abs(xb - R) < 1e-11 else 0.5)
            u_lo_s, u_hi_s = min(ua_r, ub_r), max(ua_r, ub_r)
            uq = u_lo_s + (u_hi_s - u_lo_s) * gq
            C0, C1 = circle_curve.eval(uq, max_deriv=1)
            xs = C0[:, 0]
            wxs = (u_hi_s - u_lo_s) * np.abs(C1[:, 0]) * gwq
            y_lims = np.abs(C0[:, 1])
        else:
            xs = xa + (xb - xa) * gq
            wxs = (xb - xa) * gwq
            y_lims = _nurbs_y_lim_at_x(xs)

        for xv, wxv, lim in zip(xs, wxs, y_lims):
            if lim <= 1e-14:
                continue
            ya = max(cy0, -float(lim))
            yb = min(cy1, float(lim))
            if yb - ya > 1e-14:
                ys = ya + (yb - ya) * gq
                wys = (yb - ya) * gwq
                px_list.append(np.full_like(ys, float(xv)))
                py_list.append(ys)
                pw_list.append(float(wxv) * wys)

    if not px_list:
        return np.empty(0), np.empty(0), np.empty(0), arcs
    return np.concatenate(px_list), np.concatenate(py_list), np.concatenate(pw_list), arcs


# ---------------------------------------------------------------------------
# 4. 3D Crease-Conforming Cylinder Nitsche Solver (NURBS vs Real 3D STL)
# ---------------------------------------------------------------------------

def solve_3d_cylinder_nitsche(
    n_el: int,
    p: int,
    mode: str,  # "curved_nurbs" or "planar_oh2" or "planar_fixed"
    R: float = 0.72,
    H: float = 1.44,
) -> Dict[str, float]:
    """Solve 3D Poisson -Delta u = f on C^0-creased cylinder {x^2+y^2<R^2, |z|<H/2} in [-1,1]^3."""
    h = 2.0 / n_el
    knots = open_uniform_knots(-1.0, 1.0, n_el, p)
    nb = len(knots) - p - 1
    gp1, gw1 = _gauss_legendre_01(p + 2)
    gq_b, gw_b = _gauss_legendre_01(p + 3)

    z_lo, z_hi = -0.5 * H, 0.5 * H
    barrel_nurbs, circle_curve, _, _ = make_nurbs_cylinder_brep(R, H)

    # Active 3D cells & quadrature preparation
    active_cells: List[Tuple[int, int, int]] = []
    active_cell_set = set()
    cut_cells = set()
    cell_data: Dict[Tuple[int, int, int], Dict[str, object]] = {}

    if mode == "curved_nurbs":
        xy_cells: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[float, float]]]] = {}
        for ix in range(n_el):
            cx0, cx1 = -1.0 + ix * h, -1.0 + (ix + 1) * h
            for iy in range(n_el):
                cy0, cy1 = -1.0 + iy * h, -1.0 + (iy + 1) * h
                px, py, pw, arcs = _nurbs_disk_cell_quad_2d(cx0, cx1, cy0, cy1, circle_curve, R, gp1, gw1)
                if len(px) > 0:
                    xy_cells[(ix, iy)] = (px, py, pw, arcs)

        for iz in range(n_el):
            cz0, cz1 = -1.0 + iz * h, -1.0 + (iz + 1) * h
            za, zb = max(cz0, z_lo), min(cz1, z_hi)
            if zb - za <= 1e-14:
                continue
            pz1 = za + (zb - za) * gp1
            wz1 = (zb - za) * gw1
            v_lo = (za + 0.5 * H) / H
            v_hi = (zb + 0.5 * H) / H
            for (ix, iy), (px2, py2, pw2, arcs) in xy_cells.items():
                Q2, Qz = len(px2), len(pz1)
                vol_pts = np.column_stack([np.repeat(px2, Qz), np.repeat(py2, Qz), np.tile(pz1, Q2)])
                vol_wts = np.repeat(pw2, Qz) * np.tile(wz1, Q2)
                is_cut = bool(arcs) or abs(float(np.sum(pw2)) - h * h) > 1e-10 or (zb - za) < h - 1e-10

                # Barrel quadrature via genuine rational NURBS surface evaluation + Newton pullback
                bpts, bnrm, bwts = np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
                if arcs:
                    vq = v_lo + (v_hi - v_lo) * gq_b
                    wvq = (v_hi - v_lo) * gw_b
                    bp_l, bn_l, bw_l = [], [], []
                    for u0, u1 in arcs:
                        uq = u0 + (u1 - u0) * gq_b
                        wuq = (u1 - u0) * gw_b
                        UU, VV = np.meshgrid(uq, vq, indexing="ij")
                        WU, WV = np.meshgrid(wuq, wvq, indexing="ij")
                        ev_b = barrel_nurbs.eval(UU.ravel(), VV.ravel(), max_deriv=1)
                        bp_l.append(ev_b["S"])
                        bn_l.append(ev_b["normal"])
                        bw_l.append(ev_b["jac"] * WU.ravel() * WV.ravel())
                    bpts = np.vstack(bp_l)
                    bnrm = np.vstack(bn_l)
                    bwts = np.concatenate(bw_l)

                # Flat endcap quadrature at z = +/-H/2 (strictly crease-split!)
                cp_l, cn_l, cw_l = [], [], []
                for z_cap, n_z in ((z_lo, -1.0), (z_hi, +1.0)):
                    if cz0 - 1e-12 <= z_cap <= cz1 + 1e-12 and (abs(z_cap - za) < 1e-12 or abs(z_cap - zb) < 1e-12):
                        if abs(z_cap - cz0) < 1e-12 and iz > 0 and z_cap == z_hi:
                            continue
                        if abs(z_cap - cz1) < 1e-12 and iz < n_el - 1 and z_cap == z_lo:
                            continue
                        cp_l.append(np.column_stack([px2, py2, np.full(Q2, z_cap)]))
                        cn_l.append(np.column_stack([np.zeros(Q2), np.zeros(Q2), np.full(Q2, n_z)]))
                        cw_l.append(pw2)

                cell = (ix, iy, iz)
                active_cells.append(cell)
                active_cell_set.add(cell)
                if is_cut:
                    cut_cells.add(cell)
                cell_data[cell] = {
                    "vol_pts": vol_pts, "vol_wts": vol_wts,
                    "barrel_pts": bpts, "barrel_nrm": bnrm, "barrel_wts": bwts,
                    "cap_pts": np.vstack(cp_l) if cp_l else np.empty((0, 3)),
                    "cap_nrm": np.vstack(cn_l) if cn_l else np.empty((0, 3)),
                    "cap_wts": np.concatenate(cw_l) if cw_l else np.empty(0),
                }
    else:
        # Real 3D triangulated ASCII STL facet representation!
        if mode == "planar_fixed":
            n_circ, n_ax = 12, 4
        elif mode == "planar_oh2":
            n_circ = max(12, int(math.ceil(2.0 * math.pi * R / (0.65 * h))))
            n_ax = max(4, int(math.ceil(H / (0.65 * h))))
        else:
            raise ValueError(f"Unknown mode: {mode}")

        stl_text = make_cylinder_stl_text(R, H, n_circ=n_circ, n_ax=n_ax)
        tri_verts, tri_normals = parse_ascii_stl(stl_text)
        tri_tmin = np.min(tri_verts, axis=1)
        tri_tmax = np.max(tri_verts, axis=1)

        gp_s, gw_s = _gauss_legendre_01(max(p, 3))
        for ix in range(n_el):
            cx0, cx1 = -1.0 + ix * h, -1.0 + (ix + 1) * h
            dx_box = 0.0 if cx0 <= 0.0 <= cx1 else min(abs(cx0), abs(cx1))
            for iy in range(n_el):
                cy0, cy1 = -1.0 + iy * h, -1.0 + (iy + 1) * h
                dy_box = 0.0 if cy0 <= 0.0 <= cy1 else min(abs(cy0), abs(cy1))
                if dx_box * dx_box + dy_box * dy_box >= R * R + 1e-11:
                    continue
                for iz in range(n_el):
                    cz0, cz1 = -1.0 + iz * h, -1.0 + (iz + 1) * h
                    if cz1 <= z_lo - 1e-11 or cz0 >= z_hi + 1e-11:
                        continue
                    cd = _stl_cell_quad_3d(
                        cx0, cx1, cy0, cy1, cz0, cz1,
                        tri_verts, tri_normals, tri_tmin, tri_tmax,
                        gp_s, gw_s, gq_b, gw_b,
                    )
                    if len(cd["vol_pts"]) == 0:
                        continue
                    cell = (ix, iy, iz)
                    active_cells.append(cell)
                    active_cell_set.add(cell)
                    if cd["is_cut"]:
                        cut_cells.add(cell)
                    cell_data[cell] = cd

    # Active basis indices
    def supp1d(i: int) -> range:
        return range(max(0, i - p), min(n_el, i + 1))

    active_dofs: List[Tuple[int, int, int]] = []
    dof_map: Dict[Tuple[int, int, int], int] = {}
    for ix in range(nb):
        sx = supp1d(ix)
        for iy in range(nb):
            sy = supp1d(iy)
            for iz in range(nb):
                sz = supp1d(iz)
                hit = False
                for cx in sx:
                    for cy in sy:
                        for cz in sz:
                            if (cx, cy, cz) in active_cell_set:
                                hit = True
                                break
                        if hit:
                            break
                    if hit:
                        break
                if hit:
                    dof_map[(ix, iy, iz)] = len(active_dofs)
                    active_dofs.append((ix, iy, iz))

    n_dof = len(active_dofs)
    rows_l: List[np.ndarray] = []
    cols_l: List[np.ndarray] = []
    vals_l: List[np.ndarray] = []
    rhs = np.zeros(n_dof, dtype=np.float64)

    def _add_local(g_idx: np.ndarray, K_loc: np.ndarray, f_loc: np.ndarray | None = None) -> None:
        m = len(g_idx)
        rows_l.append(np.repeat(g_idx, m))
        cols_l.append(np.tile(g_idx, m))
        vals_l.append(K_loc.ravel())
        if f_loc is not None:
            np.add.at(rhs, g_idx, f_loc)

    def _eval_3d_basis(pts: np.ndarray, span: Tuple[int, int, int], max_d: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cx, cy, cz = span
        Bx = bspline_eval_1d(knots, p, pts[:, 0], max_deriv=max_d, span_idx=cx)
        By = bspline_eval_1d(knots, p, pts[:, 1], max_deriv=max_d, span_idx=cy)
        Bz = bspline_eval_1d(knots, p, pts[:, 2], max_deriv=max_d, span_idx=cz)
        g_idx = np.array(
            [dof_map.get((i, j, k), -1) for i in range(cx, cx + p + 1) for j in range(cy, cy + p + 1) for k in range(cz, cz + p + 1)],
            dtype=np.int64,
        )
        vx, dx = Bx[0][:, cx : cx + p + 1], Bx[1][:, cx : cx + p + 1]
        vy, dy = By[0][:, cy : cy + p + 1], By[1][:, cy : cy + p + 1]
        vz, dz = Bz[0][:, cz : cz + p + 1], Bz[1][:, cz : cz + p + 1]
        N = (vx[:, :, None, None] * vy[:, None, :, None] * vz[:, None, None, :]).reshape(len(pts), -1)
        Nx = (dx[:, :, None, None] * vy[:, None, :, None] * vz[:, None, None, :]).reshape(len(pts), -1)
        Ny = (vx[:, :, None, None] * dy[:, None, :, None] * vz[:, None, None, :]).reshape(len(pts), -1)
        Nz = (vx[:, :, None, None] * vy[:, None, :, None] * dz[:, None, None, :]).reshape(len(pts), -1)
        return g_idx, N, Nx, Ny, Nz

    gamma_nit = 20.0 * p * (p + 1)
    for cell in active_cells:
        cd = cell_data[cell]
        pts = cd["vol_pts"]
        wts = cd["vol_wts"]
        g_idx, N, Nx, Ny, Nz = _eval_3d_basis(pts, cell, max_d=1)
        K_loc = (Nx.T * wts) @ Nx + (Ny.T * wts) @ Ny + (Nz.T * wts) @ Nz
        f_vals = f_rhs_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        f_loc = N.T @ (wts * f_vals)

        # Crease-split barrel boundary via closest-point Newton pullback on NURBS barrel
        bpts = cd["barrel_pts"]
        if len(bpts) > 0:
            bnrm = cd["barrel_nrm"]
            bwts = cd["barrel_wts"]
            _, _, pb_pts, _, _ = barrel_nurbs.closest_point_pullback(bpts)
            _, Nb, Nxb, Nyb, Nzb = _eval_3d_basis(bpts, cell, max_d=1)
            dN_n = Nxb * bnrm[:, 0:1] + Nyb * bnrm[:, 1:2] + Nzb * bnrm[:, 2:3]
            K_loc += (gamma_nit / h) * ((Nb.T * bwts) @ Nb) - ((dN_n.T * bwts) @ Nb) - ((Nb.T * bwts) @ dN_n)
            gD = u_exact_3d(pb_pts[:, 0], pb_pts[:, 1], pb_pts[:, 2])
            f_loc += (gamma_nit / h) * (Nb.T @ (bwts * gD)) - (dN_n.T @ (bwts * gD))

        # Crease-split flat endcaps at z = +/-H/2
        cpts = cd["cap_pts"]
        if len(cpts) > 0:
            cnrm = cd["cap_nrm"]
            cwts = cd["cap_wts"]
            _, Nc, Nxc, Nyc, Nzc = _eval_3d_basis(cpts, cell, max_d=1)
            dN_nc = Nxc * cnrm[:, 0:1] + Nyc * cnrm[:, 1:2] + Nzc * cnrm[:, 2:3]
            K_loc += (gamma_nit / h) * ((Nc.T * cwts) @ Nc) - ((dN_nc.T * cwts) @ Nc) - ((Nc.T * cwts) @ dN_nc)
            gDc = u_exact_3d(cpts[:, 0], cpts[:, 1], np.clip(cpts[:, 2], z_lo, z_hi))
            f_loc += (gamma_nit / h) * (Nc.T @ (cwts * gDc)) - (dN_nc.T @ (cwts * gDc))

        _add_local(g_idx, K_loc, f_loc)

    # E_L-restricted Full-Face Ghost Penalty
    gamma_g = 0.02
    gp_f, gw_f = _gauss_legendre_01(p + 2)

    def eval_1d_span(coord_pts: np.ndarray, span: int, max_d: int) -> List[np.ndarray]:
        B = bspline_eval_1d(knots, p, coord_pts, max_deriv=max_d, span_idx=span)
        return [B[d][:, span : span + p + 1] for d in range(max_d + 1)]

    mass_1d: Dict[int, np.ndarray] = {}
    for s in range(n_el):
        x0s = -1.0 + s * h
        pts1 = x0s + h * gp_f
        B0 = eval_1d_span(pts1, s, 0)[0]
        mass_1d[s] = (B0.T * (h * gw_f)) @ B0

    for ix, iy, iz in active_cells:
        for axis, nxt in ((0, (ix + 1, iy, iz)), (1, (ix, iy + 1, iz)), (2, (ix, iy, iz + 1))):
            if nxt not in active_cell_set:
                continue
            if (ix, iy, iz) not in cut_cells and nxt not in cut_cells:
                continue
            cxL, cyL, czL = ix, iy, iz
            cxR, cyR, czR = nxt
            ixs_u = sorted(set(range(cxL, cxL + p + 1)) | set(range(cxR, cxR + p + 1)))
            iys_u = sorted(set(range(cyL, cyL + p + 1)) | set(range(cyR, cyR + p + 1)))
            izs_u = sorted(set(range(czL, czL + p + 1)) | set(range(czR, czR + p + 1)))
            g_u = np.array([dof_map[(i, j, k)] for i in ixs_u for j in iys_u for k in izs_u], dtype=np.int64)
            if axis == 0:
                xf = np.array([-1.0 + (ix + 1) * h])
                BL, BR = eval_1d_span(xf, cxL, p), eval_1d_span(xf, cxR, p)
                J_ax = np.zeros((len(ixs_u), len(ixs_u)))
                posL = {i: idx for idx, i in enumerate(ixs_u)}
                for k_d in range(1, p + 1):
                    vvec = np.zeros(len(ixs_u))
                    for loc, gi in enumerate(range(cxL, cxL + p + 1)):
                        vvec[posL[gi]] += BL[k_d][0, loc]
                    for loc, gi in enumerate(range(cxR, cxR + p + 1)):
                        vvec[posL[gi]] -= BR[k_d][0, loc]
                    J_ax += gamma_g * (h ** (2 * k_d - 1)) * np.outer(vvec, vvec)
                K_ghost = np.kron(J_ax, np.kron(mass_1d[iy], mass_1d[iz]))
            elif axis == 1:
                yf = np.array([-1.0 + (iy + 1) * h])
                BL, BR = eval_1d_span(yf, cyL, p), eval_1d_span(yf, cyR, p)
                J_ax = np.zeros((len(iys_u), len(iys_u)))
                posL = {i: idx for idx, i in enumerate(iys_u)}
                for k_d in range(1, p + 1):
                    vvec = np.zeros(len(iys_u))
                    for loc, gi in enumerate(range(cyL, cyL + p + 1)):
                        vvec[posL[gi]] += BL[k_d][0, loc]
                    for loc, gi in enumerate(range(cyR, cyR + p + 1)):
                        vvec[posL[gi]] -= BR[k_d][0, loc]
                    J_ax += gamma_g * (h ** (2 * k_d - 1)) * np.outer(vvec, vvec)
                K_ghost = np.kron(mass_1d[ix], np.kron(J_ax, mass_1d[iz]))
            else:
                zf = np.array([-1.0 + (iz + 1) * h])
                BL, BR = eval_1d_span(zf, czL, p), eval_1d_span(zf, czR, p)
                J_ax = np.zeros((len(izs_u), len(izs_u)))
                posL = {i: idx for idx, i in enumerate(izs_u)}
                for k_d in range(1, p + 1):
                    vvec = np.zeros(len(izs_u))
                    for loc, gi in enumerate(range(czL, czL + p + 1)):
                        vvec[posL[gi]] += BL[k_d][0, loc]
                    for loc, gi in enumerate(range(czR, czR + p + 1)):
                        vvec[posL[gi]] -= BR[k_d][0, loc]
                    J_ax += gamma_g * (h ** (2 * k_d - 1)) * np.outer(vvec, vvec)
                K_ghost = np.kron(mass_1d[ix], np.kron(mass_1d[iy], J_ax))
            _add_local(g_u, K_ghost)

    K_sp = sparse.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(n_dof, n_dof),
    ).tocsr()
    u_sol = spsolve(K_sp, rhs)
    u_sol_ext = np.append(u_sol, 0.0)

    # Evaluate L2 and H1 errors on EXACT NURBS-trimmed curved cylinder Omega!
    err_l2_sq, u_l2_sq, err_h1_sq, u_h1_sq = 0.0, 0.0, 0.0, 0.0
    for iz in range(n_el):
        cz0, cz1 = -1.0 + iz * h, -1.0 + (iz + 1) * h
        za, zb = max(cz0, z_lo), min(cz1, z_hi)
        if zb - za <= 1e-14:
            continue
        pz1 = za + (zb - za) * gp1
        wz1 = (zb - za) * gw1
        for ix in range(n_el):
            cx0, cx1 = -1.0 + ix * h, -1.0 + (ix + 1) * h
            for iy in range(n_el):
                cy0, cy1 = -1.0 + iy * h, -1.0 + (iy + 1) * h
                px2, py2, pw2, _ = _nurbs_disk_cell_quad_2d(cx0, cx1, cy0, cy1, circle_curve, R, gp1, gw1)
                if len(px2) == 0:
                    continue
                pts = np.column_stack([np.repeat(px2, len(pz1)), np.repeat(py2, len(pz1)), np.tile(pz1, len(px2))])
                wts = np.repeat(pw2, len(pz1)) * np.tile(wz1, len(px2))
                g_idx, N, Nx, Ny, Nz = _eval_3d_basis(pts, (ix, iy, iz), max_d=1)
                c_loc = u_sol_ext[g_idx]
                uh = N @ c_loc
                uhx, uhy, uhz = Nx @ c_loc, Ny @ c_loc, Nz @ c_loc
                ue = u_exact_3d(pts[:, 0], pts[:, 1], pts[:, 2])
                uex, uey, uez = grad_u_exact_3d(pts[:, 0], pts[:, 1], pts[:, 2])
                err_l2_sq += float(np.sum(wts * (uh - ue) ** 2))
                u_l2_sq += float(np.sum(wts * ue ** 2))
                err_h1_sq += float(np.sum(wts * ((uhx - uex) ** 2 + (uhy - uey) ** 2 + (uhz - uez) ** 2)))
                u_h1_sq += float(np.sum(wts * (uex ** 2 + uey ** 2 + uez ** 2)))

    return {
        "n_el": n_el,
        "h": h,
        "n_dof": n_dof,
        "rel_l2": math.sqrt(err_l2_sq / u_l2_sq),
        "rel_h1": math.sqrt(err_h1_sq / u_h1_sq),
    }


def run_3d_study() -> Dict[str, object]:
    t0 = time.perf_counter()
    print("=== 3D CURVED CREASE-CONFORMING NURBS vs REAL STL CONVERGENCE ===")
    nurbs_acc = verify_nurbs_cylinder_accuracy()
    print(
        f"  NURBS evaluator check: rad_err={nurbs_acc['max_radius_err']:.2e}, "
        f"nrm_err={nurbs_acc['max_normal_err']:.2e}, "
        f"pullback_err={nurbs_acc['max_pullback_pos_err']:.2e} "
        f"(Newton res={nurbs_acc['max_pullback_newton_res']:.2e})"
    )
    res: Dict[str, object] = {"nurbs_accuracy": nurbs_acc}
    for p in (2, 3):
        res[f"p{p}"] = {}
        for mode in ("planar_fixed", "planar_oh2", "curved_nurbs"):
            rows = []
            for n_el in (4, 6, 8, 12):
                r = solve_3d_cylinder_nitsche(n_el, p, mode)
                rows.append(r)
            rates_l2 = [
                round(math.log(rows[k]["rel_l2"] / rows[k + 1]["rel_l2"]) / math.log(rows[k]["h"] / rows[k + 1]["h"]), 2)
                for k in range(len(rows) - 1)
            ]
            rates_h1 = [
                round(math.log(rows[k]["rel_h1"] / rows[k + 1]["rel_h1"]) / math.log(rows[k]["h"] / rows[k + 1]["h"]), 2)
                for k in range(len(rows) - 1)
            ]
            res[f"p{p}"][mode] = {"rows": rows, "rates_l2": rates_l2, "rates_h1": rates_h1}
            print(
                f"  p={p} {mode:<13s} | N=12 L2={rows[-1]['rel_l2']:.3e} (rates {rates_l2}) | "
                f"H1={rows[-1]['rel_h1']:.3e} (rates {rates_h1}) | DOFs={rows[-1]['n_dof']}"
            )
    print(f"3D benchmark completed in {time.perf_counter() - t0:.2f} s")
    return res


if __name__ == "__main__":
    run_3d_study()
