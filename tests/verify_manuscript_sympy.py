#!/usr/bin/env python3
"""Symbolic verification (SymPy) for Paper 13:
1. Exact rational quadratic NURBS circle, normal orthogonality, and chordal/normal scaling.
2. Gauss divergence identity on curved & polygonal cut cell-pieces.
3. Exact rational de Rham Betti-number check on a 3x3 ring (p=1 vs p=2 wrap-around & refined p=2).
4. Strang's First Lemma geometric Nitsche consistency scaling.
"""

from __future__ import annotations
import sys
import sympy as sp


def check_nurbs_exactness_and_scaling() -> None:
    t, R, dth = sp.symbols("t R dth", positive=True, real=True)
    w = sp.sqrt(2) / 2
    # Quarter circle P0=(R,0), P1=(R,R), P2=(0,R)
    b0 = (1 - t) ** 2
    b1 = 2 * t * (1 - t) * w
    b2 = t ** 2
    denom = b0 + b1 + b2
    x = (b0 * R + b1 * R) / denom
    y = (b1 * R + b2 * R) / denom

    circle_res = sp.simplify(x**2 + y**2 - R**2)
    assert circle_res == 0, f"NURBS circle identity failed: {circle_res}"

    dx = sp.simplify(sp.diff(x, t))
    dy = sp.simplify(sp.diff(y, t))
    ortho = sp.simplify(x * dx + y * dy)
    assert ortho == 0, f"NURBS normal orthogonality failed: {ortho}"

    # Chordal sagitta & normal deviation series as dth -> 0
    sagitta = R * (1 - sp.cos(dth / 2))
    sag_series = sp.series(sagitta, dth, 0, 5).removeO()
    assert sp.simplify(sag_series.coeff(dth, 2) - R / 8) == 0
    assert sp.simplify(sag_series.coeff(dth, 1)) == 0

    norm_dev = sp.sin(dth / 2)
    norm_series = sp.series(norm_dev, dth, 0, 4).removeO()
    assert sp.simplify(norm_series.coeff(dth, 1) - sp.Rational(1, 2)) == 0
    print("[Check 1 PASS] Exact NURBS circle x^2+y^2=R^2, n.C'=0, sagitta=(R/8)dth^2, normal_dev=(1/2)dth.")


def check_gauss_divergence_cell_piece() -> None:
    # Unit cell [0,1]^2 cut by circular arc x^2 + y^2 = r^2 with r in (0,1), piece inside r < 1 (quarter disk)
    # Plus polygon piece [0,1]^2 \ quarter disk
    r, th, s = sp.symbols("r th s", positive=True, real=True)
    # Quarter disk in [0,1]^2 for r < 1: boundaries: (x=0, y in [0,r]), (y=0, x in [0,r]), arc (r cos th, r sin th) th in [0, pi/2]
    # Outward normals: on x=0 -> (-1,0), on y=0 -> (0,-1), on arc -> (cos th, sin th)
    int_n_x = sp.integrate(-1, (s, 0, r)) + sp.integrate(0, (s, 0, r)) + sp.integrate(r * sp.cos(th), (th, 0, sp.pi / 2))
    int_n_y = sp.integrate(0, (s, 0, r)) + sp.integrate(-1, (s, 0, r)) + sp.integrate(r * sp.sin(th), (th, 0, sp.pi / 2))
    assert sp.simplify(int_n_x) == 0 and sp.simplify(int_n_y) == 0

    # Area via divergence theorem: (1/2) \int x.n ds
    # On x=0: x.n = 0; on y=0: x.n = 0; on arc: x.n = r
    area_div = sp.Rational(1, 2) * sp.integrate(r * r, (th, 0, sp.pi / 2))
    assert sp.simplify(area_div - sp.pi * r**2 / 4) == 0

    # Complement piece [0,1]^2 \ quarter disk: closed boundary flux must vanish identically
    # Top y=1: n=(0,1), len=1; Right x=1: n=(1,0), len=1; Left x=0 y in [r,1]: n=(-1,0); Bottom y=0 x in [r,1]: n=(0,-1); Arc inward: n=(-cos th, -sin th)
    comp_nx = 0 + 1 - (1 - r) + 0 + sp.integrate(-r * sp.cos(th), (th, 0, sp.pi / 2))
    comp_ny = 1 + 0 + 0 - (1 - r) + sp.integrate(-r * sp.sin(th), (th, 0, sp.pi / 2))
    assert sp.simplify(comp_nx) == 0 and sp.simplify(comp_ny) == 0
    print("[Check 2 PASS] Curved CellPiece Gauss divergence identity: int n dS = 0 and (1/2) int x.n dS = vol.")


def _trimmed_deriv_1d_exact(n_el: int, p: int) -> sp.Matrix:
    """Exact rational Curry-Schoenberg matrix D (n_{p-1}, n_p) on uniform open-knot [0, n_el]."""
    knots = [sp.Integer(0)] * p + [sp.Integer(i) for i in range(n_el + 1)] + [sp.Integer(n_el)] * p
    nb_p = len(knots) - p - 1
    nb_pm1 = nb_p - 1
    D = sp.zeros(nb_pm1, nb_p)
    for i in range(nb_p):
        d1 = knots[i + p] - knots[i]
        d2 = knots[i + p + 1] - knots[i + 1]
        if i > 0 and d1 != 0:
            D[i - 1, i] += sp.Rational(p, d1)
        if i < nb_pm1 and d2 != 0:
            D[i, i] -= sp.Rational(p, d2)
    return D


def _support_cells_1d(n_el: int, p: int) -> list[set[int]]:
    knots = [sp.Integer(0)] * p + [sp.Integer(i) for i in range(n_el + 1)] + [sp.Integer(n_el)] * p
    nb = len(knots) - p - 1
    supps = []
    for i in range(nb):
        a, b = knots[i], knots[i + p + 1]
        cells = {c for c in range(n_el) if c >= a and c + 1 <= b}
        supps.append(cells)
    return supps


def _betti_ring_exact(n_el: int, p: int, hole_cells: set[int]) -> tuple[int, int, int, tuple[int, int, int]]:
    r"""Compute exact (b0, b1, b2, dims) over Q for a connected 2D B-spline complex on [0,n_el]^2 \ hole."""
    active_cells = {(ix, iy) for ix in range(n_el) for iy in range(n_el) if (ix, iy) not in hole_cells}
    Dx = _trimmed_deriv_1d_exact(n_el, p)
    Dy = Dx

    sx_p = _support_cells_1d(n_el, p)
    sx_pm1 = _support_cells_1d(n_el, p - 1)
    nb_p = len(sx_p)
    nb_pm1 = len(sx_pm1)

    # Identify active basis functions (those whose support intersects active_cells)
    # Note: For symmetric ring where all supports on active_cells remain connected, no diversification split occurs.
    def active_2d(sup_x, sup_y):
        act = []
        idx_map = {}
        for ix, cx in enumerate(sup_x):
            for iy, cy in enumerate(sup_y):
                cells = {(ax, ay) for ax in cx for ay in cy}
                if cells & active_cells:
                    idx_map[(ix, iy)] = len(act)
                    act.append((ix, iy))
        return act, idx_map

    act0, map0 = active_2d(sx_p, sx_p)
    act1x, map1x = active_2d(sx_pm1, sx_p)
    act1y, map1y = active_2d(sx_p, sx_pm1)
    act2, map2 = active_2d(sx_pm1, sx_pm1)

    n0 = len(act0)
    n1 = len(act1x) + len(act1y)
    n2 = len(act2)

    # Build D0: grad (dx f, dy f)
    D0 = sp.zeros(n1, n0)
    for col, (ix, iy) in enumerate(act0):
        for jx in range(nb_pm1):
            if Dx[jx, ix] != 0 and (jx, iy) in map1x:
                D0[map1x[(jx, iy)], col] += Dx[jx, ix]
        for jy in range(nb_pm1):
            if Dy[jy, iy] != 0 and (ix, jy) in map1y:
                D0[len(act1x) + map1y[(ix, jy)], col] += Dy[jy, iy]

    # Build D1: rot = dx F_y - dy F_x
    D1 = sp.zeros(n2, n1)
    for col, (ix, iy) in enumerate(act1x):
        for jy in range(nb_pm1):
            if Dy[jy, iy] != 0 and (ix, jy) in map2:
                D1[map2[(ix, jy)], col] -= Dy[jy, iy]
    for col, (ix, iy) in enumerate(act1y):
        for jx in range(nb_pm1):
            if Dx[jx, ix] != 0 and (jx, iy) in map2:
                D1[map2[(jx, iy)], len(act1x) + col] += Dx[jx, ix]

    assert D1 * D0 == sp.zeros(n2, n0), "Complex exactness D1*D0 != 0"
    r0 = D0.rank()
    r1 = D1.rank()
    b0 = n0 - r0
    b1 = (n1 - r1) - r0
    b2 = n2 - r1
    return b0, b1, b2, (n0, n1, n2)


def check_ring_cohomology_scale_separation() -> None:
    # 3x3 ring (L_hole = 1 on [0,3]^2, central cell (1,1) removed):
    b0_p1, b1_p1, b2_p1, dims1 = _betti_ring_exact(3, 1, {(1, 1)})
    assert (b0_p1, b1_p1, b2_p1) == (1, 1, 0), f"3x3 p=1 expected (1,1,0), got {(b0_p1, b1_p1, b2_p1)}"

    b0_p2, b1_p2, b2_p2, dims2 = _betti_ring_exact(3, 2, {(1, 1)})
    assert (b0_p2, b1_p2, b2_p2) == (1, 0, 0), f"3x3 p=2 wrap-around expected (1,0,0), got {(b0_p2, b1_p2, b2_p2)}"

    # Refine 3x3 ring once -> 6x6 grid with 2x2 hole {(2,2),(2,3),(3,2),(3,3)}: p*h = 2*(1/2)*L_hole -> p*h <= L_hole
    hole_6x6 = {(2, 2), (2, 3), (3, 2), (3, 3)}
    b0_r, b1_r, b2_r, dims_r = _betti_ring_exact(6, 2, hole_6x6)
    assert (b0_r, b1_r, b2_r) == (1, 1, 0), f"6x6 p=2 refined expected (1,1,0), got {(b0_r, b1_r, b2_r)}"

    # 6x6 grid with 2x2 hole at p=3 -> p*h = 3*(0.5) = 1.5 > 1.0 -> wraps around? Let's test!
    b0_p3, b1_p3, b2_p3, dims_p3 = _betti_ring_exact(6, 3, hole_6x6)
    assert (b0_p3, b1_p3, b2_p3) == (1, 0, 0), f"6x6 p=3 expected (1,0,0), got {(b0_p3, b1_p3, b2_p3)}"
    print(
        f"[Check 3 PASS] Exact rational ring cohomology: "
        f"3x3 p=1 {dims1}->b=({b0_p1},{b1_p1}), "
        f"3x3 p=2 {dims2}->b=({b0_p2},{b1_p2}) [collapse], "
        f"6x6 p=2 {dims_r}->b=({b0_r},{b1_r}) [recovered at p*h=L_hole], "
        f"6x6 p=3 {dims_p3}->b=({b0_p3},{b1_p3}) [collapse at p*h>L_hole]."
    )


def check_strang_nitsche_scaling() -> None:
    h, tau_g, tau_n, phi = sp.symbols("h tau_g tau_n phi", positive=True)
    p = sp.Symbol("p", integer=True, positive=True)
    # 1. Scalar Dirichlet Nitsche energy consistency: O(h^{-1/2} * tau_g + h^{1/2} * ||n_h - tilde_n_h||)
    # 2. Vector normal-projected (slip/roller) Nitsche L^2 consistency: O(tau_g + tau_n + h^{-1} * tau_n^2)
    tau_g_opt = h ** (p + 1)
    tau_n_flat = h ** ((p + 1) * sp.Rational(1, 2))
    tau_n_gen = h ** (p + 1)
    tau_n_odd = h ** ((p + 2) * sp.Rational(1, 2))

    energy_geom_order = sp.simplify(sp.log(h ** (-sp.Rational(1, 2)) * tau_g_opt, h))
    l2_geom_order = sp.simplify(sp.log(tau_g_opt, h))
    slip_flat_order = sp.simplify(sp.log(h ** (-1) * tau_n_flat ** 2, h))
    slip_gen_lin_order = sp.simplify(sp.log(tau_n_gen, h))
    slip_gen_quad_order = sp.simplify(sp.log(h ** (-1) * tau_n_gen ** 2, h))
    slip_odd_quad_order = sp.simplify(sp.log(h ** (-1) * tau_n_odd ** 2, h))

    assert energy_geom_order == p + sp.Rational(1, 2)
    assert l2_geom_order == p + 1
    assert slip_flat_order == p, f"Expected p, got {slip_flat_order}"
    assert slip_gen_lin_order == p + 1
    assert sp.simplify(slip_gen_quad_order - (p + 1)).subs(p, 1) >= 0
    assert slip_odd_quad_order == p + 1

    # 3. Exact inscribed-chord Neumann surface Jacobian: dS_h/dS = sin(phi/2)/(phi/2) < 1 and n_h.n_m = 1 - 1/2 ||n_h - n_m||^2
    chord_ratio = sp.series(sp.sin(phi / 2) / (phi / 2), phi, 0, 4).removeO()
    assert sp.simplify(chord_ratio - (1 - phi**2 / 24)) == 0
    norm_sq = sp.series(2 * (1 - sp.cos(phi / 2)), phi, 0, 4).removeO()
    assert sp.simplify(sp.series(sp.cos(phi / 2), phi, 0, 4).removeO() - (1 - sp.Rational(1, 2) * norm_sq)) == 0
    print(
        f"[Check 4 PASS] Exact Strang exponents & chord Jacobian: Dirichlet h^(-1/2)*tau_g -> O(h^(p+1/2)), "
        f"vector slip flat -> O(h^p) [loses 1 order], general bound tau_n<=c*h^(p+1) -> O(h^(p+1)) for p>=1, "
        f"odd-chord quadratic -> O(h^(p+1)), and chord dS_h/dS = 1 - phi^2/24 < 1."
    )


def _two_scale_1d_exact(n_c: int, p: int) -> sp.Matrix:
    """Exact rational two-scale subdivision matrix M (n_c, n_f) for open-uniform knots on [0, n_c]."""
    k_c = [sp.Integer(0)] * p + [sp.Integer(i) for i in range(n_c + 1)] + [sp.Integer(n_c)] * p
    k_f = [sp.Integer(0)] * p + [sp.Rational(i, 2) for i in range(2 * n_c + 1)] + [sp.Integer(n_c)] * p

    def bspline_val(knots, deg, x):
        m = len(knots) - 1
        vals = [
            sp.Integer(1)
            if (knots[i] <= x < knots[i + 1]) or (x == knots[-1] and i == m - deg - 1 and knots[i] < knots[i + 1])
            else sp.Integer(0)
            for i in range(m)
        ]
        for q in range(1, deg + 1):
            nxt = []
            for i in range(m - q):
                d1 = knots[i + q] - knots[i]
                d2 = knots[i + q + 1] - knots[i + 1]
                v = sp.Integer(0)
                if d1 != 0:
                    v += (x - knots[i]) / d1 * vals[i]
                if d2 != 0:
                    v += (knots[i + q + 1] - x) / d2 * vals[i + 1]
                nxt.append(v)
            vals = nxt
        return vals

    pts = []
    for c in range(2 * n_c):
        a = sp.Rational(c, 2)
        for q in range(p + 1):
            pts.append(a + sp.Rational(2 * q + 1, 4 * (p + 1)))
    Af = sp.Matrix([bspline_val(k_f, p, x) for x in pts])
    Ac = sp.Matrix([bspline_val(k_c, p, x) for x in pts])
    MT = (Af.T * Af).LUsolve(Af.T * Ac)
    assert Af * MT == Ac, "Two-scale identity failed"
    return MT.T


def check_mokris_island_sympy() -> None:
    """Exact rational 2-level THB complex check on 6x6 grid (p=2) with an annular island vs Mokris closure."""
    n_c = 6
    p = 2
    M2 = _two_scale_1d_exact(n_c, p)
    M1 = _two_scale_1d_exact(n_c, p - 1)
    sx0_p = _support_cells_1d(n_c, p)
    sx0_pm1 = _support_cells_1d(n_c, p - 1)
    sx1_p = _support_cells_1d(2 * n_c, p)
    sx1_pm1 = _support_cells_1d(2 * n_c, p - 1)

    D0_f = _trimmed_deriv_1d_exact(2 * n_c, p) * 2

    def build_2level_betti(U1_cells: set[tuple[int, int]]) -> tuple[int, int, int]:
        U1_fine = {(2 * cx + dx, 2 * cy + dy) for (cx, cy) in U1_cells for dx in (0, 1) for dy in (0, 1)}

        def active_basis(sx_c, sy_c, sx_f, sy_f, Mx, My):
            act_c = []
            for ix, cx in enumerate(sx_c):
                for iy, cy in enumerate(sy_c):
                    cells = {(a, b) for a in cx for b in cy}
                    if not cells.issubset(U1_cells):
                        act_c.append((ix, iy))
            act_f = []
            act_f_set = set()
            for jx, fx in enumerate(sx_f):
                for jy, fy in enumerate(sy_f):
                    cells = {(a, b) for a in fx for b in fy}
                    if cells.issubset(U1_fine):
                        act_f.append((jx, jy))
                        act_f_set.add((jx, jy))
            nf = len(sx_f) * len(sy_f)
            E = sp.zeros(len(act_c) + len(act_f), nf)
            ny_f = len(sy_f)
            for row, (ix, iy) in enumerate(act_c):
                for jx in range(len(sx_f)):
                    if Mx[ix, jx] == 0:
                        continue
                    for jy in range(len(sy_f)):
                        if My[iy, jy] != 0 and (jx, jy) not in act_f_set:
                            E[row, jx * ny_f + jy] = Mx[ix, jx] * My[iy, jy]
            off = len(act_c)
            for row, (jx, jy) in enumerate(act_f):
                E[off + row, jx * ny_f + jy] = sp.Integer(1)
            return E

        E0 = active_basis(sx0_p, sx0_p, sx1_p, sx1_p, M2, M2)
        E1x = active_basis(sx0_pm1, sx0_p, sx1_pm1, sx1_p, M1, M2)
        E1y = active_basis(sx0_p, sx0_pm1, sx1_p, sx1_pm1, M2, M1)
        E2 = active_basis(sx0_pm1, sx0_pm1, sx1_pm1, sx1_pm1, M1, M1)

        nf_p = len(sx1_p)
        nf_pm1 = len(sx1_pm1)
        nf0 = nf_p * nf_p
        nf1x = nf_pm1 * nf_p
        nf1y = nf_p * nf_pm1
        nf2 = nf_pm1 * nf_pm1
        Df0 = sp.zeros(nf1x + nf1y, nf0)
        for ix in range(nf_p):
            for iy in range(nf_p):
                c0 = ix * nf_p + iy
                for jx in range(nf_pm1):
                    if D0_f[jx, ix] != 0:
                        Df0[jx * nf_p + iy, c0] = D0_f[jx, ix]
                for jy in range(nf_pm1):
                    if D0_f[jy, iy] != 0:
                        Df0[nf1x + ix * nf_pm1 + jy, c0] = D0_f[jy, iy]
        Df1 = sp.zeros(nf2, nf1x + nf1y)
        for ix in range(nf_pm1):
            for iy in range(nf_p):
                c1x = ix * nf_p + iy
                for jy in range(nf_pm1):
                    if D0_f[jy, iy] != 0:
                        Df1[ix * nf_pm1 + jy, c1x] -= D0_f[jy, iy]
        for ix in range(nf_p):
            for iy in range(nf_pm1):
                c1y = nf1x + ix * nf_pm1 + iy
                for jx in range(nf_pm1):
                    if D0_f[jx, ix] != 0:
                        Df1[jx * nf_pm1 + iy, c1y] += D0_f[jx, ix]

        E1 = sp.diag(E1x, E1y)
        n0, n1, n2 = E0.rows, E1.rows, E2.rows
        from sympy.polys.matrices import DomainMatrix
        from sympy.polys.domains import QQ

        def qrank(mat: sp.Matrix) -> int:
            return DomainMatrix.from_Matrix(mat, fmt="dense").convert_to(QQ).rank()

        Y0 = Df0 * E0.T
        assert qrank(E1.T.row_join(Y0)) == n1, "THB 0->1 cochain inclusion failed"
        Y1 = Df1 * E1.T
        assert qrank(E2.T.row_join(Y1)) == n2, "THB 1->2 cochain inclusion failed"
        r0 = qrank(Y0)
        r1 = qrank(Y1)
        return n0 - r0, (n1 - r1) - r0, n2 - r1

    ring = {(i, j) for i in range(1, 5) for j in range(1, 5) if not (2 <= i <= 3 and 2 <= j <= 3)}
    b_raw = build_2level_betti(ring)
    assert b_raw == (1, 1, 1), f"Expected spurious b=(1,1,1) on annular island, got {b_raw}"
    closed = ring | {(i, j) for i in (2, 3) for j in (2, 3)}
    b_closed = build_2level_betti(closed)
    assert b_closed == (1, 0, 0), f"Expected exact b=(1,0,0) after Mokris island closure, got {b_closed}"
    print(f"[Check 5 PASS] Exact rational 2-level THB Mokris check on 6x6 annular island (p=2): raw={b_raw} [spurious] -> closed={b_closed} [exact].")


if __name__ == "__main__":
    check_nurbs_exactness_and_scaling()
    check_gauss_divergence_cell_piece()
    check_ring_cohomology_scale_separation()
    check_strang_nitsche_scaling()
    check_mokris_island_sympy()
    print("ALL_SYMPY_CHECKS_PASSED")
