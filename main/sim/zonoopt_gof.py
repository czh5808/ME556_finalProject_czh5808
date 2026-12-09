"""Graph-of-function (GoF) hybrid zonotopes built with ZonoOpt.

Python ports of the MATLAB helpers in this folder:
    log_pwl_graph.m, sym2HZ.m (+ spaceBreak_unary_C3.m, next_xkp1.m),
    make_bilinear_GoF.m, make_power_GoF.m, make_ratio_GoF.m

All piecewise-linear graphs use the logarithmic binary encoding of
log_pwl_graph (ceil(log2(N)) binaries for N segments). Factors are in
[-1, 1] (ZonoOpt's default, same as zonoLAB).
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize_scalar
import zonoopt as zono


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def interval(lb, ub):
    """1-D set [lb, ub] (MATLAB: interval2hybZono([lb ub]))."""
    return zono.interval_2_zono(zono.Box([float(lb)], [float(ub)]))


def zono1d(G, c):
    """1-D set c + G*[-1, 1] (MATLAB: zono(G, c))."""
    return interval(c - abs(G), c + abs(G))


def rmat(n, rows):
    """Sparse matrix with len(rows) rows and n columns.

    rows is a list of {column_index: coefficient} dicts (0-based indices).
    """
    R = np.zeros((len(rows), n))
    for i, row in enumerate(rows):
        for j, a in row.items():
            R[i, j] = a
    return sp.csc_matrix(R)


def append_rows(Z, rows):
    """Lift Z by appending linear combinations of its dimensions.

    MATLAB: [eye(Z.n); R]*Z
    """
    n = Z.get_n()
    R = sp.vstack([sp.eye(n, format='csc'), rmat(n, rows)], format='csc')
    return zono.affine_map(Z, R)


def linear_leq(Z, dims, H, f=None):
    """{z in Z : H @ z[dims] <= f}   (f defaults to 0)."""
    H = np.atleast_2d(np.asarray(H, dtype=float))
    f = np.zeros(H.shape[0]) if f is None else np.asarray(f, dtype=float)
    R = rmat(Z.get_n(), [{d: 1.0} for d in dims])
    return zono.halfspace_intersection(Z, sp.csc_matrix(H), f, R)


# ----------------------------------------------------------------------------
# Logarithmically encoded PWL graph
# ----------------------------------------------------------------------------
def log_pwl_graph(P, Q, c):
    """Union of segments [P[:, j], Q[:, j]], bloated by +-c/2 vertically.

    Uses ceil(log2(nseg)) binaries. Each segment j gets endpoint weights
    la_j, lb_j >= 0 with sum(la + lb) = 1, and for each bit l of the code (j-1)
        sum over segments with bit l = 1 of (la_j + lb_j) = y_l,  y_l in {0,1}
    so all weight lands on the single segment whose code equals y.
    Factors: lambda = (1 + xi)/2, y = (1 + beta)/2.
    """
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    nseg = P.shape[1]
    k = int(np.ceil(np.log2(max(nseg, 1))))
    nl = 2 * nseg

    c0 = 0.5 * (P.sum(axis=1) + Q.sum(axis=1))
    Gc = np.hstack([0.5 * np.hstack([P, Q]), np.array([[0.0], [c / 2]])])
    Gb = np.zeros((2, k))

    Ac = np.zeros((1 + k, nl + 1))
    Ab = np.zeros((1 + k, k))
    b = np.zeros(1 + k)
    Ac[0, :nl] = 0.5
    b[0] = 1 - nseg
    codes = np.arange(nseg)
    for l in range(k):
        on = ((codes >> l) & 1) == 1
        Ac[1 + l, np.concatenate([on, on, [False]])] = 0.5
        Ab[1 + l, l] = -0.5
        b[1 + l] = 0.5 - np.count_nonzero(on)

    return zono.HybZono(sp.csc_matrix(Gc), sp.csc_matrix(Gb), c0,
                        sp.csc_matrix(Ac), sp.csc_matrix(Ab), b)


def _pwl_from_vertices(V, c):
    """log_pwl_graph through consecutive vertices V (2 x N), bloat +-c/2."""
    if V.shape[1] == 1:  # degenerate interval: a single point (+ bloat)
        return log_pwl_graph(V, V, c)
    return log_pwl_graph(V[:, :-1], V[:, 1:], c)


# ----------------------------------------------------------------------------
# sym2HZ  (spaceBreak_unary_C3 + next_xkp1)
# ----------------------------------------------------------------------------
def _next_xkp1(fpp, xk, T, d3):
    """Next breakpoint: solves d3/4*h^3 + |f''(xk)|/4*h^2 = T for h > 0."""
    h = np.roots([d3 / 4, abs(fpp(xk)) / 4, 0.0, -T])
    h = np.real(h[(np.abs(np.imag(h)) < 1e-12) & (np.real(h) > 0)])
    return np.inf if h.size == 0 else xk + h.min()


def space_break_c3(f, fpp, d3, bds, tol):
    """Breakpoints on the curve so each chord is within tol of f.

    f, fpp : callables for f and f''.   d3 : max |f'''| on bds.
    """
    V = [[bds[0], f(bds[0])]]
    while True:
        x = _next_xkp1(fpp, V[-1][0], tol, d3)
        if x >= bds[1]:
            V.append([bds[1], f(bds[1])])
            break
        V.append([x, f(x)])
    return np.array(V, dtype=float).T


def sym2hz(f, fpp, d3, bds, tol):
    """Graph [x; f(x)] over bds: chords from space_break_c3, bloated +-tol."""
    V = space_break_c3(f, fpp, d3, bds, tol)
    return _pwl_from_vertices(V, 2 * tol)


def square_gof(bds, tol):
    """Graph [x; x^2] over bds (MATLAB: sym2HZ(sym('x')^2, bds, tol))."""
    return sym2hz(lambda x: x ** 2, lambda x: 2.0, 0.0, bds, tol)


# ----------------------------------------------------------------------------
# make_bilinear_GoF
# ----------------------------------------------------------------------------
def _quad_bds(bds):
    lo, hi = bds
    if hi < lo:
        raise ValueError('Bounds must be in increasing order.')
    if lo >= 0:
        return [lo ** 2, hi ** 2]
    if hi <= 0:
        return [hi ** 2, lo ** 2]
    return [0.0, max(lo ** 2, hi ** 2)]


def make_bilinear_gof(w1_bds, w2_bds, global_tol):
    """Graph [w1; w2; w1*w2] via w1*w2 = ((w1+w2)^2 - (w1-w2)^2)/4."""
    if w1_bds[1] < w1_bds[0] or w2_bds[1] < w2_bds[0]:
        raise ValueError('Bounds must be in increasing order.')
    quad_tol = 2 * global_tol

    GoF = zono.cartesian_product(interval(*w1_bds), interval(*w2_bds))
    GoF = zono.affine_map(GoF, sp.csc_matrix([[1, 0], [0, 1], [1, 1], [1, -1]], dtype=float))

    w3_bds = [w1_bds[0] + w2_bds[0], w1_bds[1] + w2_bds[1]]
    w4_bds = [w1_bds[0] - w2_bds[1], w1_bds[1] - w2_bds[0]]
    quad1 = square_gof(w3_bds, quad_tol)
    quad2 = square_gof(w4_bds, quad_tol)

    GoF = zono.cartesian_product(GoF, interval(*_quad_bds(w3_bds)))
    GoF = zono.cartesian_product(GoF, interval(*_quad_bds(w4_bds)))

    GoF = zono.intersection(GoF, quad1, rmat(6, [{2: 1}, {4: 1}]))
    GoF = zono.intersection(GoF, quad2, rmat(6, [{3: 1}, {5: 1}]))

    return zono.affine_map(GoF, rmat(6, [{0: 1}, {1: 1}, {4: 0.25, 5: -0.25}]))


# ----------------------------------------------------------------------------
# make_power_GoF
# ----------------------------------------------------------------------------
def _chord_err(f, p, q):
    """Max vertical gap between f and its chord on [p, q]."""
    fp = f(p)
    s = (f(q) - fp) / (q - p)
    res = minimize_scalar(lambda t: -abs(fp + s * (t - p) - f(t)),
                          bounds=(p, q), method='bounded',
                          options={'xatol': 1e-8 * (q - p)})
    return -res.fun


def _pwl_breakpoints(f, bds, tol, splits):
    """Greedy breakpoints so every chord is within tol of f.

    Assumes f is convex or concave between consecutive split points.
    """
    a, b = bds
    ends = [s for s in np.atleast_1d(splits) if a < s < b] + [b]
    V = [a]
    x = a
    for e in ends:
        while x < e:
            if _chord_err(f, x, e) <= tol:
                x_next = e
            else:
                lo, hi = x, e
                while hi - lo > 1e-12 * max(1.0, abs(hi)):
                    mid = 0.5 * (lo + hi)
                    if _chord_err(f, x, mid) <= tol:
                        lo = mid
                    else:
                        hi = mid
                x_next = lo
                if x_next <= x:
                    raise RuntimeError(f'Breakpoint search stalled at x = {x:g}; increase global_tol.')
            x = x_next
            V.append(x)
    return np.array(V, dtype=float)


def make_power_gof(x_bds, n, global_tol):
    """Graph [x; x^n] over x_bds, every point within global_tol of the graph.

    Half the budget goes to the chord error, half to a +-global_tol/2 bloat.
    """
    if x_bds[1] < x_bds[0]:
        raise ValueError('Bounds must be in increasing order.')
    if global_tol <= 0:
        raise ValueError('global_tol must be positive.')
    if n != round(n) and x_bds[0] < 0:
        raise ValueError('Non-integer n requires x_bds[0] >= 0.')
    if n < 0 and x_bds[0] <= 0 <= x_bds[1]:
        raise ValueError('Negative n requires 0 to lie outside x_bds.')

    f = lambda x: x ** n
    xs = _pwl_breakpoints(f, x_bds, global_tol / 2, 0.0)
    V = np.vstack([xs, f(xs)])
    return _pwl_from_vertices(V, global_tol)


# ----------------------------------------------------------------------------
# make_ratio_GoF
# ----------------------------------------------------------------------------
def _recip_segments(y_pieces, c):
    """PWL segments of 1/y on one-signed intervals, chord error <= c."""
    P, Q = [], []
    for p in y_pieces:
        sg = np.sign(p[0] + p[1])
        u = 1.0 / np.sqrt(np.abs(np.asarray(p, dtype=float)))
        n = max(1, int(np.ceil(abs(u[1] - u[0]) / np.sqrt(c))))
        y = sg / np.linspace(u[0], u[1], n + 1) ** 2
        y[0], y[-1] = p[0], p[1]
        f = 1.0 / y - sg * c / 2
        P.append(np.vstack([y[:-1], f[:-1]]))
        Q.append(np.vstack([y[1:], f[1:]]))
    return np.hstack(P), np.hstack(Q)


def _square_segments(bds, c):
    """PWL segments of w^2 on bds, chord error <= c."""
    n = max(1, int(np.ceil((bds[1] - bds[0]) / (2 * np.sqrt(c)))))
    w = np.linspace(bds[0], bds[1], n + 1)
    f = w ** 2 - c / 2
    return np.vstack([w[:-1], f[:-1]]), np.vstack([w[1:], f[1:]])


def make_ratio_gof(x_bds, y_bds, global_tol, eps_y=1e-2):
    """Graph [x; y; x/y] via x/y = x*r, r = 1/y, x*r = ((x+r)^2 - (x-r)^2)/4.

    y in (-eps_y, eps_y) is excluded.
    """
    if x_bds[1] < x_bds[0] or y_bds[1] < y_bds[0]:
        raise ValueError('Bounds must be in increasing order.')
    if global_tol <= 0 or eps_y <= 0:
        raise ValueError('global_tol and eps_y must be positive.')

    y_pieces = []
    if y_bds[0] < 0:
        y_pieces.append([y_bds[0], min(y_bds[1], -eps_y)])
    if y_bds[1] > 0:
        y_pieces.append([max(y_bds[0], eps_y), y_bds[1]])
    y_pieces = [p for p in y_pieces if p[0] <= p[1]]
    if not y_pieces:
        raise ValueError('y_bds lies entirely inside (-eps_y, eps_y); decrease eps_y.')

    x_max = max(abs(x_bds[0]), abs(x_bds[1]))
    tol_r = global_tol / (2 * max(x_max, 1))
    tol_sq = global_tol

    P, Q = _recip_segments(y_pieces, tol_r)
    recip = log_pwl_graph(P, Q, tol_r)
    r_bds = [min(P[1].min(), Q[1].min()) - tol_r, max(P[1].max(), Q[1].max()) + tol_r]

    w3_bds = [x_bds[0] + r_bds[0], x_bds[1] + r_bds[1]]
    w4_bds = [x_bds[0] - r_bds[1], x_bds[1] - r_bds[0]]
    P3, Q3 = _square_segments(w3_bds, tol_sq)
    P4, Q4 = _square_segments(w4_bds, tol_sq)
    sq3 = log_pwl_graph(P3, Q3, tol_sq)
    sq4 = log_pwl_graph(P4, Q4, tol_sq)
    s3_bds = [min(P3[1].min(), Q3[1].min()) - tol_sq, max(P3[1].max(), Q3[1].max()) + tol_sq]
    s4_bds = [min(P4[1].min(), Q4[1].min()) - tol_sq, max(P4[1].max(), Q4[1].max()) + tol_sq]

    GoF = zono.cartesian_product(interval(*x_bds), recip)                # [x; y; r]
    GoF = zono.cartesian_product(GoF, interval(*s3_bds))                 # [x; y; r; s3]
    GoF = zono.intersection(GoF, sq3, rmat(4, [{0: 1, 2: 1}, {3: 1}]))   # s3 = (x+r)^2
    GoF = zono.cartesian_product(GoF, interval(*s4_bds))                 # [x; y; r; s3; s4]
    GoF = zono.intersection(GoF, sq4, rmat(5, [{0: 1, 2: -1}, {4: 1}]))  # s4 = (x-r)^2
    return zono.affine_map(GoF, rmat(5, [{0: 1}, {1: 1}, {3: 0.25, 4: -0.25}]))  # [x; y; x/y]
