#!/usr/bin/env python3
"""Experiment 1: Adversarial Strang Variational Crime & Normal-Consistency Study.

Tests curved 2D annulus immersed B-spline Nitsche FEM (p = 2, 3, 4) with
C^{p-1} ghost-penalty stabilization across three BVP classes:
  - Problem 1A: Scalar Poisson, pure Nitsche Dirichlet (inner & outer circles)
  - Problem 1B: Scalar Poisson, mixed Nitsche Dirichlet (inner) + Neumann (outer)
  - Problem 1C: Vector Laplace, full Dirichlet (inner) + normal-slip Nitsche (outer)

Compares geometric discretization regimes:
  (a1) Fixed-resolution planar facets (N_seg = 16 fixed)
  (a2) Mesh-proportional planar facets (h_seg ~ h  => tau_geom = Theta(h^2))
  (b1) Refined planar facets (tau_geom <= c_fid * h^(p+1)) WITH consistent flat normals n_h
  (b2) Refined planar facets (tau_geom <= c_fid * h^(p+1)) WITH exact NURBS normals n_NURBS
       plugged into boundary forms on polygonal Omega_h (mismatched Gauss identity)
  (b3) Exact curved volume Omega WITH flat facet normals n_h on polygonal boundary
  (c)  Exact curved NURBS geometry + exact NURBS normals + high-order curved quadrature

Also includes 3D Schwarz's Lantern counterexample verifying that tau_geom = O(h^(p+1))
alone fails to bound tau_n or surface area Jacobian dS_h/dS in 3D, plus 3D facet-count
explosion N_tri/cell ~ h^(1-p).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse
from scipy.sparse.linalg import spsolve


# ---------------------------------------------------------------------------
# 1D open uniform B-spline evaluation (values + derivatives up to order p)
# ---------------------------------------------------------------------------

def make_open_uniform_knots(a: float, b: float, n_el: int, p: int) -> np.ndarray:
    interior = np.linspace(a, b, n_el + 1)
    return np.concatenate([np.full(p, a), interior, np.full(p, b)])


def bspline_eval_all_derivs_1d(
    knots: np.ndarray, p: int, x: np.ndarray, span: int, max_deriv: int = 1
) -> np.ndarray:
    """Evaluate the (p+1) non-vanishing B-splines and derivatives 0..max_deriv
    on knot span `span` at points `x` (shape (m,)).

    Returns array `ders` of shape (max_deriv + 1, p + 1, m) where
    ders[k, r, q] = d^k/dx^k N_{span - p + r, p}(x[q]).
    Uses standard Piegl & Tiller Algorithm A2.3 vectorized over x.
    """
    m = x.shape[0]
    ndu = np.zeros((p + 1, p + 1, m), dtype=np.float64)
    left = np.zeros((p + 1, m), dtype=np.float64)
    right = np.zeros((p + 1, m), dtype=np.float64)

    ndu[0, 0, :] = 1.0
    for j in range(1, p + 1):
        left[j, :] = x - knots[span + 1 - j]
        right[j, :] = knots[span + j] - x
        saved = np.zeros(m, dtype=np.float64)
        for r in range(j):
            ndu[j, r, :] = right[r + 1, :] + left[j - r, :]
            temp = ndu[r, j - 1, :] / ndu[j, r, :]
            ndu[r, j, :] = saved + right[r + 1, :] * temp
            saved = left[j - r, :] * temp
        ndu[j, j, :] = saved

    ders = np.zeros((max_deriv + 1, p + 1, m), dtype=np.float64)
    for j in range(p + 1):
        ders[0, j, :] = ndu[j, p, :]

    if max_deriv == 0:
        return ders

    a = np.zeros((2, p + 1, m), dtype=np.float64)
    for r in range(p + 1):
        s1, s2 = 0, 1
        a[0, 0, :] = 1.0
        for k in range(1, max_deriv + 1):
            d = np.zeros(m, dtype=np.float64)
            rk = r - k
            pk = p - k
            if r >= k:
                a[s2, 0, :] = a[s1, 0, :] / ndu[pk + 1, rk, :]
                d = a[s2, 0, :] * ndu[rk, pk, :]
            j1 = 1 if rk >= -1 else -rk
            j2 = (k - 1) if (r - 1 <= pk) else (p - r)
            for j in range(j1, j2 + 1):
                a[s2, j, :] = (a[s1, j, :] - a[s1, j - 1, :]) / ndu[pk + 1, rk + j, :]
                d += a[s2, j, :] * ndu[rk + j, pk, :]
            if r <= pk:
                a[s2, k, :] = -a[s1, k - 1, :] / ndu[pk + 1, r, :]
                d += a[s2, k, :] * ndu[r, pk, :]
            ders[k, r, :] = d
            s1, s2 = s2, s1

    fac = p
    for k in range(1, max_deriv + 1):
        ders[k, :, :] *= fac
        fac *= (p - k)
    return ders


# ---------------------------------------------------------------------------
# Geometry: Exact Annulus & Polygonal Annulus Cut-Cell Quadrature
# ---------------------------------------------------------------------------

R_IN = 0.35
R_OUT = 0.85
BOX_MIN = -1.0
BOX_MAX = 1.0


def annulus_exact_cell_quad(
    xa: float, xb: float, ya: float, yb: float, ng: int = 8
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Gauss quadrature on cell [xa,xb]x[ya,yb] intersected with
    annulus R_IN < r < R_OUT via critical-x vertical slab splitting.
    """
    # Collect all x breakpoints in (xa, xb)
    x_events = [xa, xb]
    for R in (R_IN, R_OUT):
        for xv in (-R, R):
            if xa < xv < xb:
                x_events.append(xv)
        for yv in (ya, yb):
            val = R * R - yv * yv
            if val > 0.0:
                sx = math.sqrt(val)
                for xv in (-sx, sx):
                    if xa < xv < xb:
                        x_events.append(xv)

    x_events = sorted(x_events)
    uniq = [x_events[0]]
    for xv in x_events[1:]:
        if xv - uniq[-1] > 1e-13:
            uniq.append(xv)

    xi_1d, wi_1d = leggauss(ng)
    xs_list, ys_list, ws_list = [], [], []

    for i in range(len(uniq) - 1):
        x0, x1 = uniq[i], uniq[i + 1]
        xm = 0.5 * (x0 + x1)
        # Determine exact y-intervals inside annulus at x = xm
        if abs(xm) >= R_OUT:
            continue
        yo_m = math.sqrt(max(0.0, R_OUT * R_OUT - xm * xm))
        if abs(xm) >= R_IN:
            # Single vertical interval [-yo(x), +yo(x)]
            intervals_type = ["single"]
        else:
            intervals_type = ["lower", "upper"]

        # Choose smooth parametrization on [x0, x1]:
        # If x0 or x1 is near +/- R_OUT or +/- R_IN, use cosine substitution x = R cos(theta)
        # to eliminate the sqrt(R^2 - x^2) endpoint derivative singularity completely!
        sing_R = None
        for R_cand in (R_OUT, R_IN):
            if abs(abs(x0) - R_cand) < 1e-10 or abs(abs(x1) - R_cand) < 1e-10:
                if abs(x0) <= R_cand + 1e-12 and abs(x1) <= R_cand + 1e-12:
                    sing_R = R_cand
                    break

        if sing_R is not None:
            th0 = math.acos(max(-1.0, min(1.0, x0 / sing_R)))
            th1 = math.acos(max(-1.0, min(1.0, x1 / sing_R)))
            # th decreases as x increases; map [-1, 1] -> [th1, th0]
            thq = 0.5 * (th0 - th1) * xi_1d + 0.5 * (th0 + th1)
            xq = sing_R * np.cos(thq)
            wx = 0.5 * (th0 - th1) * sing_R * np.sin(thq) * wi_1d
        else:
            xq = 0.5 * (x1 - x0) * xi_1d + 0.5 * (x0 + x1)
            wx = 0.5 * (x1 - x0) * wi_1d

        for kind in intervals_type:
            yo = np.sqrt(np.maximum(0.0, R_OUT * R_OUT - xq * xq))
            if kind == "single":
                y_lo = np.maximum(ya, -yo)
                y_hi = np.minimum(yb, yo)
            elif kind == "lower":
                yi = np.sqrt(np.maximum(0.0, R_IN * R_IN - xq * xq))
                y_lo = np.maximum(ya, -yo)
                y_hi = np.minimum(yb, -yi)
            else:
                yi = np.sqrt(np.maximum(0.0, R_IN * R_IN - xq * xq))
                y_lo = np.maximum(ya, yi)
                y_hi = np.minimum(yb, yo)

            dy = y_hi - y_lo
            if np.max(dy) <= 1e-14:
                continue
            # Tensor product in (x_q, y_q)
            ym = 0.5 * (y_hi + y_lo)[:, None] + 0.5 * dy[:, None] * xi_1d[None, :]
            w2 = (wx * 0.5 * dy)[:, None] * wi_1d[None, :]
            xm_mat = np.broadcast_to(xq[:, None], ym.shape)
            mask = dy > 1e-14
            xs_list.append(xm_mat[mask].ravel())
            ys_list.append(ym[mask].ravel())
            ws_list.append(w2[mask].ravel())

    if not xs_list:
        return np.empty(0), np.empty(0), np.empty(0)
    return np.concatenate(xs_list), np.concatenate(ys_list), np.concatenate(ws_list)


def make_inscribed_circle_edges(R: float, n_seg: int, phase: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return vertices (n_seg, 2) and segment endpoints (p0, p1) of inscribed polygon."""
    th = phase + np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    pts = np.column_stack([R * np.cos(th), R * np.sin(th)])
    p0 = pts
    p1 = np.roll(pts, -1, axis=0)
    return p0, p1


def polygon_annulus_cell_quad(
    xa: float,
    xb: float,
    ya: float,
    yb: float,
    outer_edges: Tuple[np.ndarray, np.ndarray],
    inner_edges: Tuple[np.ndarray, np.ndarray],
    ng: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Gauss quadrature on cell [xa,xb]x[ya,yb] intersected with polygonal
    annulus (inside outer polygon, outside inner polygon) via exact vertical slabs.
    """
    p0_out, p1_out = outer_edges
    p0_in, p1_in = inner_edges

    # Bounding-box quick rejection for edges crossing [xa, xb]
    all_p0 = np.vstack([p0_out, p0_in])
    all_p1 = np.vstack([p1_out, p1_in])
    emin_x = np.minimum(all_p0[:, 0], all_p1[:, 0])
    emax_x = np.maximum(all_p0[:, 0], all_p1[:, 0])
    keep = (emax_x > xa - 1e-14) & (emin_x < xb + 1e-14)
    p0 = all_p0[keep]
    p1 = all_p1[keep]

    x_events = [xa, xb]
    if p0.shape[0] > 0:
        # Vertices inside (xa, xb)
        vx = p0[:, 0]
        for xv in vx[(vx > xa + 1e-14) & (vx < xb - 1e-14)]:
            x_events.append(float(xv))
        vx2 = p1[:, 0]
        for xv in vx2[(vx2 > xa + 1e-14) & (vx2 < xb - 1e-14)]:
            x_events.append(float(xv))
        # Intersections with y = ya, y = yb
        dy_e = p1[:, 1] - p0[:, 1]
        dx_e = p1[:, 0] - p0[:, 0]
        non_horiz = np.abs(dy_e) > 1e-14
        for yv in (ya, yb):
            t = (yv - p0[non_horiz, 1]) / dy_e[non_horiz]
            valid = (t > 1e-14) & (t < 1.0 - 1e-14)
            xc = p0[non_horiz, 0][valid] + t[valid] * dx_e[non_horiz][valid]
            for xv in xc[(xc > xa + 1e-14) & (xc < xb - 1e-14)]:
                x_events.append(float(xv))

    x_events.sort()
    uniq = [x_events[0]]
    for xv in x_events[1:]:
        if xv - uniq[-1] > 1e-13:
            uniq.append(xv)

    xi_1d, wi_1d = leggauss(ng)
    xs_list, ys_list, ws_list = [], [], []

    # Pre-split edges into outer & inner for crossing checks
    def crossing_ys_at_x(edges_p0: np.ndarray, edges_p1: np.ndarray, xm: float) -> List[Tuple[float, float, float]]:
        """Return list of (y_mid, slope_dy_dx, y_at_0) for edges strictly straddling xm."""
        x0e = edges_p0[:, 0]
        x1e = edges_p1[:, 0]
        straddle = ((x0e < xm) & (x1e > xm)) | ((x1e < xm) & (x0e > xm))
        idx = np.nonzero(straddle)[0]
        res = []
        for k in idx:
            dxk = x1e[k] - x0e[k]
            slope = (edges_p1[k, 1] - edges_p0[k, 1]) / dxk
            ym = edges_p0[k, 1] + slope * (xm - x0e[k])
            res.append((ym, slope, edges_p0[k, 1] - slope * x0e[k]))
        res.sort(key=lambda t: t[0])
        return res

    # Keep only edges overlapping [xa, xb] per ring
    ko = (np.maximum(p0_out[:, 0], p1_out[:, 0]) > xa - 1e-14) & (np.minimum(p0_out[:, 0], p1_out[:, 0]) < xb + 1e-14)
    ki = (np.maximum(p0_in[:, 0], p1_in[:, 0]) > xa - 1e-14) & (np.minimum(p0_in[:, 0], p1_in[:, 0]) < xb + 1e-14)
    po0, po1 = p0_out[ko], p1_out[ko]
    pi0, pi1 = p0_in[ki], p1_in[ki]

    for i in range(len(uniq) - 1):
        x0, x1 = uniq[i], uniq[i + 1]
        xm = 0.5 * (x0 + x1)
        out_c = crossing_ys_at_x(po0, po1, xm)
        if len(out_c) < 2:
            continue
        in_c = crossing_ys_at_x(pi0, pi1, xm)
        # Convex outer polygon has 2 crossings; convex inner polygon has 0 or 2 crossings
        if len(in_c) == 2:
            traps = [(out_c[0], in_c[0]), (in_c[1], out_c[1])]
        else:
            traps = [(out_c[0], out_c[1])]

        xq = 0.5 * (x1 - x0) * xi_1d + 0.5 * (x0 + x1)
        wx = 0.5 * (x1 - x0) * wi_1d

        for (ym_lo, sl_lo, b_lo), (ym_hi, sl_hi, b_hi) in traps:
            # Clamp trapezoid to [ya, yb]
            if ym_hi <= ya + 1e-14 or ym_lo >= yb - 1e-14:
                continue
            y_lo = np.maximum(ya, sl_lo * xq + b_lo)
            y_hi = np.minimum(yb, sl_hi * xq + b_hi)
            dy = y_hi - y_lo
            if np.max(dy) <= 1e-14:
                continue
            ym_mat = 0.5 * (y_hi + y_lo)[:, None] + 0.5 * dy[:, None] * xi_1d[None, :]
            w2 = (wx * 0.5 * dy)[:, None] * wi_1d[None, :]
            xm_mat = np.broadcast_to(xq[:, None], ym_mat.shape)
            mask = dy > 1e-14
            xs_list.append(xm_mat[mask].ravel())
            ys_list.append(ym_mat[mask].ravel())
            ws_list.append(w2[mask].ravel())

    if not xs_list:
        return np.empty(0), np.empty(0), np.empty(0)
    return np.concatenate(xs_list), np.concatenate(ys_list), np.concatenate(ws_list)


@dataclass
class BoundaryQuad:
    """Quadrature points along a boundary curve."""
    x: np.ndarray      # (m,)
    y: np.ndarray      # (m,)
    w: np.ndarray      # (m,) arc-length weights ds
    nx: np.ndarray     # (m,) normal x used in bilinear/linear forms
    ny: np.ndarray     # (m,) normal y used in bilinear/linear forms
    px: np.ndarray     # (m,) closest point on exact circle x
    py: np.ndarray     # (m,) closest point on exact circle y
    enx: np.ndarray    # (m,) exact circle outward normal x
    eny: np.ndarray    # (m,) exact circle outward normal y


def build_exact_circle_bquad(R: float, outward_sign: float, n_arcs: int, ng: int = 8) -> BoundaryQuad:
    """Exact high-order Gauss quadrature on circle of radius R."""
    xi, wi = leggauss(ng)
    th_edges = np.linspace(0.0, 2.0 * math.pi, n_arcs + 1)
    dth = th_edges[1] - th_edges[0]
    th = (0.5 * (th_edges[:-1] + th_edges[1:]))[:, None] + 0.5 * dth * xi[None, :]
    w = np.broadcast_to((0.5 * dth * R * wi)[None, :], th.shape)
    th = th.ravel()
    w = w.ravel()
    c, s = np.cos(th), np.sin(th)
    x = R * c
    y = R * s
    nx = outward_sign * c
    ny = outward_sign * s
    return BoundaryQuad(x=x, y=y, w=w, nx=nx, ny=ny, px=x, py=y, enx=nx, eny=ny)


def build_polygon_circle_bquad(
    R: float,
    outward_sign: float,
    n_seg: int,
    normal_mode: str,
    phase: float = 0.0,
    ng: int = 6,
) -> BoundaryQuad:
    """Gauss quadrature on inscribed polygon of circle R.
    normal_mode: 'flat' uses flat chord outward normal; 'nurbs' uses exact radial normal at Pi(x).
    """
    p0, p1 = make_inscribed_circle_edges(R, n_seg, phase=phase)
    xi, wi = leggauss(ng)
    t = 0.5 * (xi + 1.0)  # [0, 1]
    seg_vec = p1 - p0  # (n_seg, 2)
    seg_len = np.linalg.norm(seg_vec, axis=1)  # (n_seg,)
    # Outward normal for CCW polygon is (+dy, -dx)/L; for inner circle multiply by outward_sign
    fnx = outward_sign * (seg_vec[:, 1] / seg_len)
    fny = outward_sign * (-seg_vec[:, 0] / seg_len)

    x = (p0[:, 0:1] + seg_vec[:, 0:1] * t[None, :]).ravel()
    y = (p0[:, 1:2] + seg_vec[:, 1:2] * t[None, :]).ravel()
    w = (0.5 * seg_len[:, None] * wi[None, :]).ravel()

    r = np.hypot(x, y)
    px = R * x / r
    py = R * y / r
    enx = outward_sign * x / r
    eny = outward_sign * y / r

    if normal_mode == "flat":
        nx = np.broadcast_to(fnx[:, None], (n_seg, ng)).ravel()
        ny = np.broadcast_to(fny[:, None], (n_seg, ng)).ravel()
    elif normal_mode == "nurbs":
        nx = enx.copy()
        ny = eny.copy()
    else:
        raise ValueError(f"Unknown normal_mode={normal_mode}")

    return BoundaryQuad(x=x, y=y, w=w, nx=nx, ny=ny, px=px, py=py, enx=enx, eny=eny)


# ---------------------------------------------------------------------------
# Manufactured Exact Solutions
# ---------------------------------------------------------------------------

def u_scalar_exact(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return u, ux, uy, f = -Delta u."""
    a, b = 2.3, 1.9
    c, d = 0.7, -0.5
    s = np.sin(a * x + 0.4)
    co = np.cos(b * y - 0.3)
    ds = a * np.cos(a * x + 0.4)
    dco = -b * np.sin(b * y - 0.3)
    ex = 0.5 * np.exp(c * x + d * y)

    u = s * co + ex
    ux = ds * co + c * ex
    uy = s * dco + d * ex
    uxx = -(a * a) * s * co + (c * c) * ex
    uyy = -(b * b) * s * co + (d * d) * ex
    f = -(uxx + uyy)
    return u, ux, uy, f


def u_vector_exact(x: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
    """Smooth 2D vector field with non-zero tangential & normal components on circles."""
    a1, b1 = 2.1, 1.7
    s1 = np.sin(a1 * x - 0.3)
    c1 = np.cos(b1 * y + 0.2)
    e1 = 0.4 * np.exp(0.6 * x)
    u1 = s1 * c1 + e1
    u1x = a1 * np.cos(a1 * x - 0.3) * c1 + 0.6 * e1
    u1y = -b1 * s1 * np.sin(b1 * y + 0.2)
    f1 = -(-(a1 * a1 + b1 * b1) * s1 * c1 + 0.36 * e1)

    a2, b2 = 1.8, 2.2
    c2 = np.cos(a2 * x + 0.5)
    s2 = np.sin(b2 * y - 0.1)
    e2 = -0.3 * np.exp(-0.5 * y)
    u2 = c2 * s2 + e2
    u2x = -a2 * np.sin(a2 * x + 0.5) * s2
    u2y = b2 * c2 * np.cos(b2 * y - 0.1) - 0.5 * e2
    f2 = -(-(a2 * a2 + b2 * b2) * c2 * s2 + 0.25 * e2)

    return {
        "u1": u1, "u1x": u1x, "u1y": u1y, "f1": f1,
        "u2": u2, "u2x": u2x, "u2y": u2y, "f2": f2,
    }


# ---------------------------------------------------------------------------
# Tensor-Product B-Spline Assembly & Solvers
# ---------------------------------------------------------------------------

def _cell_span_indices(n_el: int, p: int, ex: int, ey: int) -> Tuple[int, int, np.ndarray, np.ndarray]:
    span_x = p + ex
    span_y = p + ey
    ix = np.arange(span_x - p, span_x + 1)
    iy = np.arange(span_y - p, span_y + 1)
    return span_x, span_y, ix, iy


def _eval_basis_2d_on_cell(
    knots: np.ndarray, p: int, span_x: int, span_y: int, x: np.ndarray, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return B, Bx, By of shape ((p+1)^2, m) at points (x, y) in cell (span_x, span_y)."""
    dx = bspline_eval_all_derivs_1d(knots, p, x, span_x, max_deriv=1)
    dy = bspline_eval_all_derivs_1d(knots, p, y, span_y, max_deriv=1)
    # Outer product over local indices (rx, ry) -> flat index rx*(p+1) + ry
    B = (dx[0, :, None, :] * dy[0, None, :, :]).reshape((p + 1) ** 2, -1)
    Bx = (dx[1, :, None, :] * dy[0, None, :, :]).reshape((p + 1) ** 2, -1)
    By = (dx[0, :, None, :] * dy[1, None, :, :]).reshape((p + 1) ** 2, -1)
    return B, Bx, By


def _assemble_ghost_penalty_scalar(
    knots: np.ndarray,
    n_el: int,
    p: int,
    cell_active: np.ndarray,
    cell_cut: np.ndarray,
    h: float,
    gamma_g: float,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Assemble C^{p-1} p-th normal derivative jump ghost penalty on all interior
    faces adjacent to at least one cut cell (both adjacent cells active).
    """
    nb = n_el + p
    xi_1d, wi_1d = leggauss(p + 1)
    rows, cols, vals = [], [], []
    fac = gamma_g * (h ** (2 * p - 1)) / (math.factorial(p) ** 2)

    # Vertical faces between (ex, ey) and (ex+1, ey) at x = x_face
    for ex in range(n_el - 1):
        xf = BOX_MIN + (ex + 1) * h
        dx_L = bspline_eval_all_derivs_1d(knots, p, np.array([xf - 1e-12 * h]), p + ex, max_deriv=p)[p, :, 0]
        dx_R = bspline_eval_all_derivs_1d(knots, p, np.array([xf + 1e-12 * h]), p + ex + 1, max_deriv=p)[p, :, 0]
        # Global x-indices involved: ex .. ex + p + 1 (length p+2)
        gx = np.arange(ex, ex + p + 2)
        jump_x = np.zeros(p + 2, dtype=np.float64)
        jump_x[: p + 1] -= dx_L
        jump_x[1:] += dx_R
        Jx = np.outer(jump_x, jump_x)  # (p+2, p+2)

        for ey in range(n_el):
            if not (cell_active[ex, ey] and cell_active[ex + 1, ey]):
                continue
            if not (cell_cut[ex, ey] or cell_cut[ex + 1, ey]):
                continue
            ya = BOX_MIN + ey * h
            yb = ya + h
            yq = 0.5 * (yb - ya) * xi_1d + 0.5 * (ya + yb)
            wy = 0.5 * (yb - ya) * wi_1d
            By = bspline_eval_all_derivs_1d(knots, p, yq, p + ey, max_deriv=0)[0]  # (p+1, ng)
            My = (By * wy[None, :]) @ By.T  # (p+1, p+1)

            gy = np.arange(ey, ey + p + 1)
            K_loc = fac * np.kron(Jx, My)
            dofs = (gx[:, None] * nb + gy[None, :]).ravel()
            rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
            rows.append(rr.ravel())
            cols.append(cc.ravel())
            vals.append(K_loc.ravel())

    # Horizontal faces between (ex, ey) and (ex, ey+1) at y = y_face
    for ey in range(n_el - 1):
        yf = BOX_MIN + (ey + 1) * h
        dy_B = bspline_eval_all_derivs_1d(knots, p, np.array([yf - 1e-12 * h]), p + ey, max_deriv=p)[p, :, 0]
        dy_T = bspline_eval_all_derivs_1d(knots, p, np.array([yf + 1e-12 * h]), p + ey + 1, max_deriv=p)[p, :, 0]
        gy = np.arange(ey, ey + p + 2)
        jump_y = np.zeros(p + 2, dtype=np.float64)
        jump_y[: p + 1] -= dy_B
        jump_y[1:] += dy_T
        Jy = np.outer(jump_y, jump_y)

        for ex in range(n_el):
            if not (cell_active[ex, ey] and cell_active[ex, ey + 1]):
                continue
            if not (cell_cut[ex, ey] or cell_cut[ex, ey + 1]):
                continue
            xa = BOX_MIN + ex * h
            xb = xa + h
            xq = 0.5 * (xb - xa) * xi_1d + 0.5 * (xa + xb)
            wx = 0.5 * (xb - xa) * wi_1d
            Bx = bspline_eval_all_derivs_1d(knots, p, xq, p + ex, max_deriv=0)[0]
            Mx = (Bx * wx[None, :]) @ Bx.T

            gx = np.arange(ex, ex + p + 1)
            K_loc = fac * np.kron(Mx, Jy)
            dofs = (gx[:, None] * nb + gy[None, :]).ravel()
            rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
            rows.append(rr.ravel())
            cols.append(cc.ravel())
            vals.append(K_loc.ravel())

    return rows, cols, vals


def solve_scalar_annulus(
    n_el: int,
    p: int,
    regime: str,
    bvp: str = "dirichlet",  # "dirichlet" or "mixed"
    c_fid: float = 0.25,
    gamma_g: float = 0.05,
) -> Dict[str, float]:
    """Solve scalar Poisson on 2D annulus for given (n_el, p, regime, bvp).

    Regimes:
      'a1_fixed'   : fixed coarse N_seg = 16 polygonal domain + flat normals
      'a2_oh2'     : h_seg ~ h polygonal domain (tau_geom = Theta(h^2)) + flat normals
      'b1_flat'    : tau_geom <= c_fid * h^(p+1) polygonal domain + consistent flat normals n_h
      'b2_nurbs_n' : tau_geom <= c_fid * h^(p+1) polygonal domain + exact NURBS normals on poly bdry
      'b3_exact_vol_flat_n': exact curved volume Omega + refined poly boundary with flat normals n_h
      'c_exact'    : exact curved volume Omega + exact curved boundary + exact NURBS normals
    """
    h = (BOX_MAX - BOX_MIN) / n_el
    knots = make_open_uniform_knots(BOX_MIN, BOX_MAX, n_el, p)
    nb = n_el + p
    n_tot = nb * nb
    gamma_nitsche = 25.0 * p * (p + 1)

    # Determine segment counts
    if regime == "a1_fixed":
        n_seg_out, n_seg_in = 16, 16
        use_exact_vol = False
        b_mode = "poly_flat"
    elif regime == "a2_oh2":
        n_seg_out = max(12, int(math.ceil(2.0 * math.pi * R_OUT / h)))
        n_seg_in = max(8, int(math.ceil(2.0 * math.pi * R_IN / h)))
        use_exact_vol = False
        b_mode = "poly_flat"
    elif regime in ("b1_flat", "b2_nurbs_n", "b3_exact_vol_flat_n"):
        tau_target = c_fid * (h ** (p + 1))
        # sagitta = R * (1 - cos(pi / N)) approx R * pi^2 / (2 N^2) <= tau_target
        n_seg_out = max(16, int(math.ceil(math.pi * math.sqrt(R_OUT / (2.0 * tau_target)))))
        n_seg_in = max(12, int(math.ceil(math.pi * math.sqrt(R_IN / (2.0 * tau_target)))))
        use_exact_vol = (regime == "b3_exact_vol_flat_n")
        b_mode = "poly_nurbs" if regime == "b2_nurbs_n" else "poly_flat"
    elif regime == "c_exact":
        n_seg_out = max(32, 4 * n_el)
        n_seg_in = max(24, 3 * n_el)
        use_exact_vol = True
        b_mode = "exact"
    else:
        raise ValueError(f"Unknown regime {regime}")

    phase_out, phase_in = 0.13, 0.27  # non-aligned generic orientation
    outer_edges = make_inscribed_circle_edges(R_OUT, n_seg_out, phase=phase_out)
    inner_edges = make_inscribed_circle_edges(R_IN, n_seg_in, phase=phase_in)

    tau_geom = (
        0.0
        if regime == "c_exact"
        else max(
            R_OUT * (1.0 - math.cos(math.pi / n_seg_out)),
            R_IN * (1.0 - math.cos(math.pi / n_seg_in)),
        )
    )
    tau_n = (
        0.0
        if regime in ("c_exact", "b2_nurbs_n")
        else max(math.sin(math.pi / n_seg_out), math.sin(math.pi / n_seg_in))
    )

    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []
    rhs = np.zeros(n_tot, dtype=np.float64)

    cell_active = np.zeros((n_el, n_el), dtype=bool)
    cell_cut = np.zeros((n_el, n_el), dtype=bool)
    cell_quads: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    ng_vol = max(p + 3, 7)
    xi_f, wi_f = leggauss(p + 2)
    area_tot = 0.0

    for ex in range(n_el):
        xa = BOX_MIN + ex * h
        xb = xa + h
        for ey in range(n_el):
            ya = BOX_MIN + ey * h
            yb = ya + h
            # Quick check whether cell is completely interior or completely exterior
            corners_r = [
                math.hypot(xa, ya), math.hypot(xb, ya),
                math.hypot(xa, yb), math.hypot(xb, yb),
            ]
            cx = min(max(0.0, xa), xb)
            cy = min(max(0.0, ya), yb)
            r_min = math.hypot(cx, cy)
            r_max = max(corners_r)
            if r_min >= R_OUT + 1e-12 or r_max <= R_IN - 1e-12:
                continue

            if r_min > R_IN + tau_geom + 1e-10 and r_max < R_OUT - tau_geom - 1e-10:
                # Fully interior cell
                xq = 0.5 * h * xi_f + 0.5 * (xa + xb)
                yq = 0.5 * h * xi_f + 0.5 * (ya + yb)
                wx = 0.5 * h * wi_f
                X, Y = np.meshgrid(xq, yq, indexing="ij")
                W = np.outer(wx, wx)
                qx, qy, qw = X.ravel(), Y.ravel(), W.ravel()
                is_cut = False
            else:
                if use_exact_vol:
                    qx, qy, qw = annulus_exact_cell_quad(xa, xb, ya, yb, ng=ng_vol)
                else:
                    qx, qy, qw = polygon_annulus_cell_quad(
                        xa, xb, ya, yb, outer_edges, inner_edges, ng=max(p + 2, 5)
                    )
                is_cut = True

            if qx.size == 0:
                continue
            vol_c = float(np.sum(qw))
            if vol_c < 1e-15:
                continue
            area_tot += vol_c
            cell_active[ex, ey] = True
            if is_cut and vol_c < (1.0 - 1e-12) * h * h:
                cell_cut[ex, ey] = True
            cell_quads[(ex, ey)] = (qx, qy, qw)

            span_x, span_y, ix, iy = _cell_span_indices(n_el, p, ex, ey)
            B, Bx, By = _eval_basis_2d_on_cell(knots, p, span_x, span_y, qx, qy)
            _, _, _, fq = u_scalar_exact(qx, qy)

            K_loc = (Bx * qw[None, :]) @ Bx.T + (By * qw[None, :]) @ By.T
            f_loc = B @ (fq * qw)

            dofs = (ix[:, None] * nb + iy[None, :]).ravel()
            rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
            rows.append(rr.ravel())
            cols.append(cc.ravel())
            vals.append(K_loc.ravel())
            rhs[dofs] += f_loc

    # Boundary quadratures
    if b_mode == "exact":
        bq_in = build_exact_circle_bquad(R_IN, -1.0, n_seg_in, ng=max(p + 4, 8))
        bq_out = build_exact_circle_bquad(R_OUT, +1.0, n_seg_out, ng=max(p + 4, 8))
    else:
        nmode = "nurbs" if b_mode == "poly_nurbs" else "flat"
        bq_in = build_polygon_circle_bquad(R_IN, -1.0, n_seg_in, nmode, phase=phase_in, ng=max(p + 2, 6))
        bq_out = build_polygon_circle_bquad(R_OUT, +1.0, n_seg_out, nmode, phase=phase_out, ng=max(p + 2, 6))

    def add_nitsche_dirichlet(bq: BoundaryQuad) -> None:
        # Group boundary quadrature points by containing Cartesian cell
        ex_arr = np.clip(np.floor((bq.x - BOX_MIN) / h).astype(int), 0, n_el - 1)
        ey_arr = np.clip(np.floor((bq.y - BOX_MIN) / h).astype(int), 0, n_el - 1)
        # Data evaluated on exact CAD boundary Pi(x)
        gD, _, _, _ = u_scalar_exact(bq.px, bq.py)
        cell_ids = ex_arr * n_el + ey_arr
        for cid in np.unique(cell_ids):
            mask = cell_ids == cid
            ex = int(cid // n_el)
            ey = int(cid % n_el)
            span_x, span_y, ix, iy = _cell_span_indices(n_el, p, ex, ey)
            B, Bx, By = _eval_basis_2d_on_cell(knots, p, span_x, span_y, bq.x[mask], bq.y[mask])
            w = bq.w[mask]
            nx = bq.nx[mask]
            ny = bq.ny[mask]
            dBn = Bx * nx[None, :] + By * ny[None, :]
            g = gD[mask]

            # Symmetric Nitsche: -<d_n u, v> - <u, d_n v> + (gamma/h) <u, v>
            K_b = (
                -(dBn * w[None, :]) @ B.T
                - (B * w[None, :]) @ dBn.T
                + (gamma_nitsche / h) * ((B * w[None, :]) @ B.T)
            )
            f_b = -(dBn @ (g * w)) + (gamma_nitsche / h) * (B @ (g * w))

            dofs = (ix[:, None] * nb + iy[None, :]).ravel()
            rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
            rows.append(rr.ravel())
            cols.append(cc.ravel())
            vals.append(K_b.ravel())
            rhs[dofs] += f_b

    def add_neumann(bq: BoundaryQuad) -> None:
        ex_arr = np.clip(np.floor((bq.x - BOX_MIN) / h).astype(int), 0, n_el - 1)
        ey_arr = np.clip(np.floor((bq.y - BOX_MIN) / h).astype(int), 0, n_el - 1)
        # Physical Neumann flux g_N = grad u(Pi(x)) . n_exact(Pi(x))
        _, ux_p, uy_p, _ = u_scalar_exact(bq.px, bq.py)
        gN = ux_p * bq.enx + uy_p * bq.eny
        cell_ids = ex_arr * n_el + ey_arr
        for cid in np.unique(cell_ids):
            mask = cell_ids == cid
            ex = int(cid // n_el)
            ey = int(cid % n_el)
            span_x, span_y, ix, iy = _cell_span_indices(n_el, p, ex, ey)
            B, _, _ = _eval_basis_2d_on_cell(knots, p, span_x, span_y, bq.x[mask], bq.y[mask])
            dofs = (ix[:, None] * nb + iy[None, :]).ravel()
            rhs[dofs] += B @ (gN[mask] * bq.w[mask])

    add_nitsche_dirichlet(bq_in)
    if bvp == "dirichlet":
        add_nitsche_dirichlet(bq_out)
    elif bvp == "mixed":
        add_neumann(bq_out)
    else:
        raise ValueError(f"Unknown bvp {bvp}")

    # Ghost penalty
    gr, gc, gv = _assemble_ghost_penalty_scalar(knots, n_el, p, cell_active, cell_cut, h, gamma_g)
    rows.extend(gr)
    cols.extend(gc)
    vals.extend(gv)

    A = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_tot, n_tot),
    ).tocsr()

    # Restrict to active DOFs (those with non-zero diagonal)
    diag = A.diagonal()
    active_dofs = np.nonzero(np.abs(diag) > 1e-18)[0]
    A_act = A[active_dofs, :][:, active_dofs]
    b_act = rhs[active_dofs]
    u_act = spsolve(A_act, b_act)
    u_full = np.zeros(n_tot, dtype=np.float64)
    u_full[active_dofs] = u_act

    # Evaluate L2 and H1 errors on Omega_h (the quadrature domain) AND on exact Omega
    l2_sq = 0.0
    h1_sq = 0.0
    u_l2_sq = 0.0
    u_h1_sq = 0.0

    for (ex, ey), (qx, qy, qw) in cell_quads.items():
        span_x, span_y, ix, iy = _cell_span_indices(n_el, p, ex, ey)
        B, Bx, By = _eval_basis_2d_on_cell(knots, p, span_x, span_y, qx, qy)
        dofs = (ix[:, None] * nb + iy[None, :]).ravel()
        u_loc = u_full[dofs]
        uh = u_loc @ B
        uhx = u_loc @ Bx
        uhy = u_loc @ By
        ue, uex, uey, _ = u_scalar_exact(qx, qy)
        l2_sq += float(np.sum(qw * (uh - ue) ** 2))
        h1_sq += float(np.sum(qw * ((uhx - uex) ** 2 + (uhy - uey) ** 2)))
        u_l2_sq += float(np.sum(qw * ue ** 2))
        u_h1_sq += float(np.sum(qw * (uex ** 2 + uey ** 2)))

    exact_area = math.pi * (R_OUT ** 2 - R_IN ** 2)
    return {
        "h": h,
        "ndof": float(active_dofs.size),
        "n_seg_out": float(n_seg_out),
        "tau_geom": tau_geom,
        "tau_n": tau_n,
        "rel_l2": math.sqrt(l2_sq / u_l2_sq),
        "rel_h1": math.sqrt(h1_sq / u_h1_sq),
        "vol_err": abs(area_tot - exact_area) / exact_area,
    }


def solve_vector_slip_annulus(
    n_el: int,
    p: int,
    regime: str,
    c_fid: float = 0.25,
    gamma_g: float = 0.05,
) -> Dict[str, float]:
    """Problem 1C: Vector Laplace -Delta u = f on annulus with:
      - Full vector Nitsche Dirichlet on inner circle r = R_IN
      - Normal-slip Nitsche Dirichlet (u . n = g_n) + Tangential Neumann (t^T grad u n = g_t)
        on outer circle r = R_OUT.

    Tests the non-cancelling quadratic penalty normal-crime term:
        (gamma/h) int (u_t . delta_n)(v_t . delta_n) ds = Theta(tau_n^2 / h).
    """
    h = (BOX_MAX - BOX_MIN) / n_el
    knots = make_open_uniform_knots(BOX_MIN, BOX_MAX, n_el, p)
    nb = n_el + p
    n_sc = nb * nb
    n_tot = 2 * n_sc
    gamma_nitsche = 25.0 * p * (p + 1)

    if regime == "a2_oh2":
        n_seg_out = max(12, int(math.ceil(2.0 * math.pi * R_OUT / h)))
        n_seg_in = max(8, int(math.ceil(2.0 * math.pi * R_IN / h)))
        use_exact_vol = False
        b_mode = "poly_flat"
    elif regime in ("b1_flat", "b2_nurbs_n"):
        tau_target = c_fid * (h ** (p + 1))
        n_seg_out = max(16, int(math.ceil(math.pi * math.sqrt(R_OUT / (2.0 * tau_target)))))
        n_seg_in = max(12, int(math.ceil(math.pi * math.sqrt(R_IN / (2.0 * tau_target)))))
        use_exact_vol = False
        b_mode = "poly_nurbs" if regime == "b2_nurbs_n" else "poly_flat"
    elif regime == "c_exact":
        n_seg_out = max(32, 4 * n_el)
        n_seg_in = max(24, 3 * n_el)
        use_exact_vol = True
        b_mode = "exact"
    else:
        raise ValueError(f"Unknown regime {regime}")

    phase_out, phase_in = 0.13, 0.27
    outer_edges = make_inscribed_circle_edges(R_OUT, n_seg_out, phase=phase_out)
    inner_edges = make_inscribed_circle_edges(R_IN, n_seg_in, phase=phase_in)

    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []
    rhs = np.zeros(n_tot, dtype=np.float64)

    cell_active = np.zeros((n_el, n_el), dtype=bool)
    cell_cut = np.zeros((n_el, n_el), dtype=bool)
    cell_quads: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    ng_vol = max(p + 3, 7)
    xi_f, wi_f = leggauss(p + 2)
    tau_geom = (
        0.0 if regime == "c_exact"
        else max(R_OUT * (1.0 - math.cos(math.pi / n_seg_out)), R_IN * (1.0 - math.cos(math.pi / n_seg_in)))
    )
    tau_n = (
        0.0 if regime in ("c_exact", "b2_nurbs_n")
        else max(math.sin(math.pi / n_seg_out), math.sin(math.pi / n_seg_in))
    )

    for ex in range(n_el):
        xa = BOX_MIN + ex * h
        xb = xa + h
        for ey in range(n_el):
            ya = BOX_MIN + ey * h
            yb = ya + h
            corners_r = [math.hypot(xa, ya), math.hypot(xb, ya), math.hypot(xa, yb), math.hypot(xb, yb)]
            cx = min(max(0.0, xa), xb)
            cy = min(max(0.0, ya), yb)
            r_min = math.hypot(cx, cy)
            r_max = max(corners_r)
            if r_min >= R_OUT + 1e-12 or r_max <= R_IN - 1e-12:
                continue

            if r_min > R_IN + tau_geom + 1e-10 and r_max < R_OUT - tau_geom - 1e-10:
                xq = 0.5 * h * xi_f + 0.5 * (xa + xb)
                yq = 0.5 * h * xi_f + 0.5 * (ya + yb)
                wx = 0.5 * h * wi_f
                X, Y = np.meshgrid(xq, yq, indexing="ij")
                W = np.outer(wx, wx)
                qx, qy, qw = X.ravel(), Y.ravel(), W.ravel()
                is_cut = False
            else:
                if use_exact_vol:
                    qx, qy, qw = annulus_exact_cell_quad(xa, xb, ya, yb, ng=ng_vol)
                else:
                    qx, qy, qw = polygon_annulus_cell_quad(
                        xa, xb, ya, yb, outer_edges, inner_edges, ng=max(p + 2, 5)
                    )
                is_cut = True

            if qx.size == 0 or float(np.sum(qw)) < 1e-15:
                continue
            cell_active[ex, ey] = True
            if is_cut and float(np.sum(qw)) < (1.0 - 1e-12) * h * h:
                cell_cut[ex, ey] = True
            cell_quads[(ex, ey)] = (qx, qy, qw)

            span_x, span_y, ix, iy = _cell_span_indices(n_el, p, ex, ey)
            B, Bx, By = _eval_basis_2d_on_cell(knots, p, span_x, span_y, qx, qy)
            ev = u_vector_exact(qx, qy)
            K_sc = (Bx * qw[None, :]) @ Bx.T + (By * qw[None, :]) @ By.T
            dofs0 = (ix[:, None] * nb + iy[None, :]).ravel()
            dofs1 = dofs0 + n_sc
            for dofs, fk in ((dofs0, ev["f1"]), (dofs1, ev["f2"])):
                rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
                rows.append(rr.ravel())
                cols.append(cc.ravel())
                vals.append(K_sc.ravel())
                rhs[dofs] += B @ (fk * qw)

    if b_mode == "exact":
        bq_in = build_exact_circle_bquad(R_IN, -1.0, n_seg_in, ng=max(p + 4, 8))
        bq_out = build_exact_circle_bquad(R_OUT, +1.0, n_seg_out, ng=max(p + 4, 8))
    else:
        nmode = "nurbs" if b_mode == "poly_nurbs" else "flat"
        bq_in = build_polygon_circle_bquad(R_IN, -1.0, n_seg_in, nmode, phase=phase_in, ng=max(p + 2, 6))
        bq_out = build_polygon_circle_bquad(R_OUT, +1.0, n_seg_out, nmode, phase=phase_out, ng=max(p + 2, 6))

    # Inner circle: full vector Nitsche Dirichlet
    ex_arr = np.clip(np.floor((bq_in.x - BOX_MIN) / h).astype(int), 0, n_el - 1)
    ey_arr = np.clip(np.floor((bq_in.y - BOX_MIN) / h).astype(int), 0, n_el - 1)
    ev_in = u_vector_exact(bq_in.px, bq_in.py)
    cids = ex_arr * n_el + ey_arr
    for cid in np.unique(cids):
        mask = cids == cid
        ex, ey = int(cid // n_el), int(cid % n_el)
        span_x, span_y, ix, iy = _cell_span_indices(n_el, p, ex, ey)
        B, Bx, By = _eval_basis_2d_on_cell(knots, p, span_x, span_y, bq_in.x[mask], bq_in.y[mask])
        w, nx, ny = bq_in.w[mask], bq_in.nx[mask], bq_in.ny[mask]
        dBn = Bx * nx[None, :] + By * ny[None, :]
        K_b = -(dBn * w[None, :]) @ B.T - (B * w[None, :]) @ dBn.T + (gamma_nitsche / h) * ((B * w[None, :]) @ B.T)
        dofs0 = (ix[:, None] * nb + iy[None, :]).ravel()
        dofs1 = dofs0 + n_sc
        for dofs, g_comp in ((dofs0, ev_in["u1"][mask]), (dofs1, ev_in["u2"][mask])):
            rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
            rows.append(rr.ravel())
            cols.append(cc.ravel())
            vals.append(K_b.ravel())
            rhs[dofs] += -(dBn @ (g_comp * w)) + (gamma_nitsche / h) * (B @ (g_comp * w))

    # Outer circle: normal-slip Nitsche (u . n = g_n) + tangential Neumann (t^T grad u n = g_t)
    ex_arr = np.clip(np.floor((bq_out.x - BOX_MIN) / h).astype(int), 0, n_el - 1)
    ey_arr = np.clip(np.floor((bq_out.y - BOX_MIN) / h).astype(int), 0, n_el - 1)
    ev_out = u_vector_exact(bq_out.px, bq_out.py)
    # Physical data on exact NURBS surface Gamma:
    etx = -bq_out.eny
    ety = bq_out.enx
    gn_phys = ev_out["u1"] * bq_out.enx + ev_out["u2"] * bq_out.eny
    du1_dn = ev_out["u1x"] * bq_out.enx + ev_out["u1y"] * bq_out.eny
    du2_dn = ev_out["u2x"] * bq_out.enx + ev_out["u2y"] * bq_out.eny
    gt_phys = du1_dn * etx + du2_dn * ety

    cids = ex_arr * n_el + ey_arr
    for cid in np.unique(cids):
        mask = cids == cid
        ex, ey = int(cid // n_el), int(cid % n_el)
        span_x, span_y, ix, iy = _cell_span_indices(n_el, p, ex, ey)
        B, Bx, By = _eval_basis_2d_on_cell(knots, p, span_x, span_y, bq_out.x[mask], bq_out.y[mask])
        w = bq_out.w[mask]
        nx, ny = bq_out.nx[mask], bq_out.ny[mask]
        tx, ty = -ny, nx
        dBn = Bx * nx[None, :] + By * ny[None, :]

        # Vector basis for normal projection: V_n = [B*nx; B*ny], dV_nn = [dBn*nx; dBn*ny]
        # Vector basis for tangential projection: V_t = [B*tx; B*ty]
        Vn = np.vstack([B * nx[None, :], B * ny[None, :]])
        dVnn = np.vstack([dBn * nx[None, :], dBn * ny[None, :]])
        Vt = np.vstack([B * tx[None, :], B * ty[None, :]])

        K_slip = (
            -(dVnn * w[None, :]) @ Vn.T
            - (Vn * w[None, :]) @ dVnn.T
            + (gamma_nitsche / h) * ((Vn * w[None, :]) @ Vn.T)
        )
        gn = gn_phys[mask]
        gt = gt_phys[mask]
        f_slip = -(dVnn @ (gn * w)) + (gamma_nitsche / h) * (Vn @ (gn * w)) + (Vt @ (gt * w))

        dofs0 = (ix[:, None] * nb + iy[None, :]).ravel()
        dofs_vec = np.concatenate([dofs0, dofs0 + n_sc])
        rr, cc = np.meshgrid(dofs_vec, dofs_vec, indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        vals.append(K_slip.ravel())
        rhs[dofs_vec] += f_slip

    # Ghost penalty for both components
    gr, gc, gv = _assemble_ghost_penalty_scalar(knots, n_el, p, cell_active, cell_cut, h, gamma_g)
    rows.extend(gr)
    cols.extend(gc)
    vals.extend(gv)
    rows.extend([r + n_sc for r in gr])
    cols.extend([c + n_sc for c in gc])
    vals.extend(gv)

    A = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_tot, n_tot),
    ).tocsr()
    active_dofs = np.nonzero(np.abs(A.diagonal()) > 1e-18)[0]
    u_full = np.zeros(n_tot, dtype=np.float64)
    u_full[active_dofs] = spsolve(A[active_dofs, :][:, active_dofs], rhs[active_dofs])

    l2_sq = h1_sq = u_l2_sq = u_h1_sq = 0.0
    for (ex, ey), (qx, qy, qw) in cell_quads.items():
        span_x, span_y, ix, iy = _cell_span_indices(n_el, p, ex, ey)
        B, Bx, By = _eval_basis_2d_on_cell(knots, p, span_x, span_y, qx, qy)
        dofs0 = (ix[:, None] * nb + iy[None, :]).ravel()
        u1h = u_full[dofs0] @ B
        u1hx = u_full[dofs0] @ Bx
        u1hy = u_full[dofs0] @ By
        u2h = u_full[dofs0 + n_sc] @ B
        u2hx = u_full[dofs0 + n_sc] @ Bx
        u2hy = u_full[dofs0 + n_sc] @ By
        ev = u_vector_exact(qx, qy)
        l2_sq += float(np.sum(qw * ((u1h - ev["u1"]) ** 2 + (u2h - ev["u2"]) ** 2)))
        h1_sq += float(
            np.sum(
                qw * (
                    (u1hx - ev["u1x"]) ** 2 + (u1hy - ev["u1y"]) ** 2
                    + (u2hx - ev["u2x"]) ** 2 + (u2hy - ev["u2y"]) ** 2
                )
            )
        )
        u_l2_sq += float(np.sum(qw * (ev["u1"] ** 2 + ev["u2"] ** 2)))
        u_h1_sq += float(
            np.sum(qw * (ev["u1x"] ** 2 + ev["u1y"] ** 2 + ev["u2x"] ** 2 + ev["u2y"] ** 2))
        )

    return {
        "h": h,
        "ndof": float(active_dofs.size),
        "n_seg_out": float(n_seg_out),
        "tau_geom": tau_geom,
        "tau_n": tau_n,
        "rel_l2": math.sqrt(l2_sq / u_l2_sq),
        "rel_h1": math.sqrt(h1_sq / u_h1_sq),
    }


def schwarz_lantern_demo() -> None:
    """3D Schwarz's Lantern counterexample:
    Cylinder R=1, H=1 with M circumferential divisions and N axial rings (twisted by pi/M).
    Choose M so tau_geom <= c_fid * h^(p+1), and N = alpha * M^2 (thin circumferential slivers).
    Shows tau_geom = O(h^(p+1)) -> 0 while tau_n = O(1) and Area_h / Area_exact != 1!
    """
    R, H = 1.0, 1.0
    exact_area = 2.0 * math.pi * R * H
    print("\n=== 3D SCHWARZ'S LANTERN COUNTEREXAMPLE (tau_geom = O(h^(p+1)) YET tau_n = O(1)) ===")
    print(f"{'p':>2} {'h':>8} {'M':>6} {'N':>8} {'tau_geom':>11} {'tau_n':>8} {'Area_h/Area':>12} {'N_tri/cell(reg)':>16}")
    c_fid = 0.25
    for p in (2, 3, 4):
        for n_el in (8, 16, 32):
            h = 1.0 / n_el
            tau_target = c_fid * (h ** (p + 1))
            M = max(8, int(math.ceil(math.pi * math.sqrt(R / (2.0 * tau_target)))))
            tau_geom = R * (1.0 - math.cos(math.pi / M))
            # Choose N so axial step dz = H/N = tau_geom (anisotropic CAD sliver)
            N = max(4, int(round(H / tau_geom)))
            dz = H / N
            # Exact triangle area in Schwarz lantern:
            # base = 2 R sin(pi/M), altitude = sqrt(dz^2 + tau_geom^2)
            base = 2.0 * R * math.sin(math.pi / M)
            alt = math.hypot(dz, tau_geom)
            # 2*M*N triangles total
            area_h = 2 * M * N * 0.5 * base * alt
            # Flat normal tilt angle phi: sin(phi) = tau_geom / alt
            # Exact normal deviation ||n_h - n|| = 2 sin(phi/2) (axial tilt) combined with circumferential
            sin_phi = tau_geom / alt
            cos_phi = dz / alt
            tau_n = math.sqrt(2.0 * (1.0 - cos_phi * math.cos(math.pi / M)))
            # Compare with shape-regular 3D triangulation facet count per cut cell:
            # cell area ~ h^2, regular triangle area ~ (sqrt(3)/4) * (2*pi*R/M)^2
            h_seg_reg = 2.0 * math.pi * R / M
            n_tri_per_cell_reg = (h * h) / (0.4330127 * h_seg_reg * h_seg_reg)
            print(
                f"{p:>2} {h:>8.4f} {M:>6d} {N:>8d} {tau_geom:>11.3e} {tau_n:>8.4f} "
                f"{area_h / exact_area:>12.6f} {n_tri_per_cell_reg:>16.1f}"
            )


def _rate(e1: float, e2: float, h1: float, h2: float) -> float:
    if e1 <= 0.0 or e2 <= 0.0:
        return float("nan")
    return math.log(e1 / e2) / math.log(h1 / h2)


def run_all() -> None:
    t0 = time.perf_counter()
    meshes = [6, 8, 12, 16, 24]
    regimes_scalar = ["a1_fixed", "a2_oh2", "b1_flat", "b2_nurbs_n", "b3_exact_vol_flat_n", "c_exact"]

    for bvp in ("dirichlet", "mixed"):
        print(f"\n======================================================================")
        print(f"SCALAR POISSON ON 2D ANNULUS — BVP: {bvp.upper()}")
        print(f"======================================================================")
        for p in (2, 3, 4):
            print(f"\n--- Degree p = {p} (Optimal: L2 = {p+1}.0, H1 = {p}.0) ---")
            for reg in regimes_scalar:
                res_list = [solve_scalar_annulus(n_el, p, reg, bvp=bvp) for n_el in meshes]
                l2_rates = [
                    _rate(res_list[i]["rel_l2"], res_list[i + 1]["rel_l2"], res_list[i]["h"], res_list[i + 1]["h"])
                    for i in range(len(meshes) - 1)
                ]
                h1_rates = [
                    _rate(res_list[i]["rel_h1"], res_list[i + 1]["rel_h1"], res_list[i]["h"], res_list[i + 1]["h"])
                    for i in range(len(meshes) - 1)
                ]
                last = res_list[-1]
                print(
                    f"  {reg:<20s} | N=24: L2={last['rel_l2']:.3e} (rates {[round(r,2) for r in l2_rates[-2:]]}) "
                    f"| H1={last['rel_h1']:.3e} (rates {[round(r,2) for r in h1_rates[-2:]]}) "
                    f"| tau_g={last['tau_geom']:.2e} tau_n={last['tau_n']:.2e} Nseg={int(last['n_seg_out'])}"
                )

    print(f"\n======================================================================")
    print(f"PROBLEM 1C: VECTOR SLIP/ROLLER NITSCHE (u.n = g_n on outer circle)")
    print(f"======================================================================")
    regimes_vec = ["a2_oh2", "b1_flat", "b2_nurbs_n", "c_exact"]
    for p in (2, 3, 4):
        print(f"\n--- Degree p = {p} (Optimal: L2 = {p+1}.0, H1 = {p}.0) ---")
        for reg in regimes_vec:
            res_list = [solve_vector_slip_annulus(n_el, p, reg) for n_el in meshes]
            l2_rates = [
                _rate(res_list[i]["rel_l2"], res_list[i + 1]["rel_l2"], res_list[i]["h"], res_list[i + 1]["h"])
                for i in range(len(meshes) - 1)
            ]
            h1_rates = [
                _rate(res_list[i]["rel_h1"], res_list[i + 1]["rel_h1"], res_list[i]["h"], res_list[i + 1]["h"])
                for i in range(len(meshes) - 1)
            ]
            last = res_list[-1]
            print(
                f"  {reg:<20s} | N=24: L2={last['rel_l2']:.3e} (rates {[round(r,2) for r in l2_rates[-2:]]}) "
                f"| H1={last['rel_h1']:.3e} (rates {[round(r,2) for r in h1_rates[-2:]]}) "
                f"| tau_g={last['tau_geom']:.2e} tau_n={last['tau_n']:.2e} Nseg={int(last['n_seg_out'])}"
            )

    schwarz_lantern_demo()
    print(f"\nTotal runtime: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    run_all()
