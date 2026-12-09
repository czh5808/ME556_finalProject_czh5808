"""Low-binary approximation of the 4-D turning constraint (valid_ops).

Exact set, on [xiDot; etaDot; xiDDot; etaDDot] = [v; a] in [-2, 2]^4:

    |v x a| <= k |v|^3        (k = tan(delta_max)/L)

With heading theta = atan2(v_y, v_x), speed s = |v| and lateral acceleration
a_n = n(theta).a, n(theta) = [-sin(theta); cos(theta)], this is

    |a_n| <= k s^2            (the 2-D body-frame constraint)

so the 4-D set only needs the heading to turn (v, a) into (s, a_n).

Construction (regions = n_sec x n_seg):
  1. Heading sectors: velocity space is split into n_sec equal angular sectors
     (each clipped to the box). In sector j, with center heading theta_j, use the
     linear maps  s ~ c_j.v  and  a_n ~ n_j.a  (c_j = [cos; sin](theta_j),
     n_j = n(theta_j)). The union over sectors is one hybrid zonotope in
     [v; a; s; a_n] with logarithmically encoded sector binaries. The v-part of
     each sector is a V-polytope, and the a-box is disaggregated per sector,
     since n_j.a changes with j.
  2. Body-frame set: |a_n| <= g(s), g(s) = min(k s^2, a_max), as a PWL graph with
     n_seg segments (log encoded). Its breakpoints are uniform on [0, s_sat],
     where k s_sat^2 = a_max, with one flat segment after s_sat.
  3. Intersect over (s, a_n) and project onto [v; a].

Cost, as in the 2-D case, follows the number of regions:
    binaries   = ceil(log2 n_sec) + ceil(log2 n_seg)
    continuous ~ 7 n_sec + 2 n_seg   (3 velocity vertices + 4 a-corners per
                                      sector, 2 endpoints per segment)
Any counts work, not just powers of two: unused log codes are infeasible.

Error: the heading error inside a sector dominates (a_n off by up to about
|a| sin(pi/n_sec)). The chord error of k s^2 is k h^2/4 for segment width h,
so a few segments are enough. tol is the worst-case a_n error in m/s^2,
measured against the exact set on a fixed low-speed sample (where the limit is
active). choose_regions(tol) returns the cheapest (n_sec, n_seg) that meets it.
For comparison, the 25-binary GoF set in get_turningConstraint_HZ.py has a
worst-case error of about 2.2 m/s^2.

Running this file prints the region count, set size and error for several
tolerances. For the default tol, it builds the hybrid zonotope and checks it
point by point by projection (an MIQP; a point is inside if its distance to the
set is ~0): against its analytic model, and against the current valid_ops.

Use in other scripts:
    from approx_turningConstraint_HZ import build_valid_ops_approx
    valid_ops, info = build_valid_ops_approx(tol=0.5)          # or n_sec=16, n_seg=8
"""
import os
import sys
import time
from functools import lru_cache
import numpy as np
import scipy.sparse as sp
import zonoopt as zono

from main.sim.zonoopt_gof import interval, log_pwl_graph, linear_leq

# ----------------------------------------------------------------------------
# Problem data (same as get_turningConstraint_HZ.py)
# ----------------------------------------------------------------------------
L = 0.324
delta_max = np.deg2rad(35)
k = np.tan(delta_max) / L
V_BOX = 2.0                                  # |xiDot|, |etaDot| <= 2
A_BOX = 2.0                                  # |xiDDot|, |etaDDot| <= 2
v_max = np.hypot(V_BOX, V_BOX)               # 2*sqrt(2)
a_max = np.hypot(A_BOX, A_BOX)               # |a_n| <= |a| <= 2*sqrt(2)
s_sat = min(np.sqrt(a_max / k), v_max)       # k s^2 = a_max beyond this speed


def configure(v_box=None, a_box=None, delta_max_deg=None):
    """Set the velocity / acceleration component limits and the steering limit, and
    refresh everything derived.

    The caller owns these limits (proj_main_sim passes its v_comp_max / u_comp_max /
    delta_max_deg), so the turning set can never disagree with the MPC constraints.
    delta_max_deg is the max steering angle in degrees (k = tan(delta_max) / L).
    Must be called before build_valid_ops_approx; clears the cached region sizing.
    """
    global V_BOX, A_BOX, delta_max, k, v_max, a_max, s_sat
    V_BOX = float(V_BOX if v_box is None else v_box)
    A_BOX = float(A_BOX if a_box is None else a_box)
    if delta_max_deg is not None:
        delta_max = np.deg2rad(float(delta_max_deg))
        k = np.tan(delta_max) / L
    v_max = np.hypot(V_BOX, V_BOX)
    a_max = np.hypot(A_BOX, A_BOX)
    s_sat = min(np.sqrt(a_max / k), v_max)
    for f in (sector_polygons, worst_error, choose_regions):
        f.cache_clear()

DEFAULT_TOL = 0.5                            # m/s^2, worst-case a_n error
MAX_BINARIES = 10
N_SEC_RANGE = range(4, 129)
N_SEG_RANGE = range(2, 17)          # chord error is negligible past ~10 segments


def n_bits(n):
    return int(np.ceil(np.log2(n))) if n > 1 else 0


# ----------------------------------------------------------------------------
# Construction
# ----------------------------------------------------------------------------
def _ray_box(theta, half=None):
    """Point where the ray at angle theta leaves the box [-half, half]^2 (default V_BOX)."""
    half = V_BOX if half is None else half
    c, s = np.cos(theta), np.sin(theta)
    t = min(half / abs(c) if abs(c) > 1e-12 else np.inf,
            half / abs(s) if abs(s) > 1e-12 else np.inf)
    return np.array([t * c, t * s])


@lru_cache(maxsize=None)
def sector_polygons(n_sec):
    """Vertices (m x 2) of each angular sector of the velocity box, CCW."""
    w = 2 * np.pi / n_sec
    corners = [np.array([V_BOX, V_BOX]), np.array([-V_BOX, V_BOX]),
               np.array([-V_BOX, -V_BOX]), np.array([V_BOX, -V_BOX])]
    corner_ang = [np.arctan2(c[1], c[0]) % (2 * np.pi) for c in corners]
    polys = []
    for j in range(n_sec):
        ta, tb = j * w, (j + 1) * w
        inner = sorted([(ang, c) for ang, c in zip(corner_ang, corners)
                        if ta + 1e-12 < ang < tb - 1e-12], key=lambda t: t[0])
        V = [np.zeros(2), _ray_box(ta)] + [c for _, c in inner] + [_ray_box(tb)]
        polys.append(np.array(V))
    return tuple(polys)


def sector_union(n_sec, tangential=False):
    """Hybrid zonotope in [v; a; s; a_n] (6-D), log-encoded over n_sec sectors.

    With tangential=True a 7th row a_t = c_j.a (acceleration along the sector
    direction, xiDDot cos psi_j + etaDDot sin psi_j) is added; the inner set uses it.

    0-1 form. Per sector j there are weights lam_j (v-polygon vertices) and
    mu_j (corners of the a-box) with
        sum(all lam) = 1,   sum(lam_j) = sum(mu_j),
        sum over sectors whose code has bit l set of sum(lam_j) = y_l.
    Codes >= n_sec belong to no sector and are therefore infeasible.
    """
    b_sec = n_bits(n_sec)
    w = 2 * np.pi / n_sec
    a_corners = np.array([[A_BOX, A_BOX], [-A_BOX, A_BOX], [-A_BOX, -A_BOX], [A_BOX, -A_BOX]])
    polys = sector_polygons(n_sec)

    cols, lam_cols, mu_cols = [], [], []
    for j, V in enumerate(polys):
        th = (j + 0.5) * w
        c_j = np.array([np.cos(th), np.sin(th)])
        n_j = np.array([-np.sin(th), np.cos(th)])
        lj = []
        for v in V:                                   # [v; 0; c_j.v; 0 (; 0)]
            lj.append(len(cols))
            cols.append(np.r_[v, 0, 0, c_j @ v, 0, [0] * tangential])
        mj = []
        for a in a_corners:                           # [0; a; 0; n_j.a (; c_j.a)]
            mj.append(len(cols))
            cols.append(np.r_[0, 0, a, 0, n_j @ a, [c_j @ a] * tangential])
        lam_cols.append(lj)
        mu_cols.append(mj)

    nG = len(cols)
    n_out = 7 if tangential else 6
    Gc = np.array(cols).T                             # n_out x nG
    n_con = 1 + n_sec + b_sec
    Ac = np.zeros((n_con, nG))
    Ab = np.zeros((n_con, b_sec))
    b = np.zeros(n_con)
    Ac[0, [c for lj in lam_cols for c in lj]] = 1.0   # sum lam = 1
    b[0] = 1.0
    for j in range(n_sec):                            # sum lam_j - sum mu_j = 0
        Ac[1 + j, lam_cols[j]] = 1.0
        Ac[1 + j, mu_cols[j]] = -1.0
    for l in range(b_sec):                            # bit constraints
        r = 1 + n_sec + l
        for j in range(n_sec):
            if (j >> l) & 1:
                Ac[r, lam_cols[j]] = 1.0
        Ab[r, l] = -1.0
    return zono.HybZono(sp.csc_matrix(Gc), sp.csc_matrix(np.zeros((n_out, b_sec))), np.zeros(n_out),
                        sp.csc_matrix(Ac), sp.csc_matrix(Ab), b, zero_one_form=True)


def g_breakpoints(n_seg):
    """Breakpoints (s, g) of the PWL bound g(s) = min(k s^2, a_max), n_seg segments."""
    if s_sat < v_max and n_seg >= 2:
        s = np.r_[np.linspace(0, s_sat, n_seg), v_max]           # n_seg-1 curved + 1 flat
    else:
        s = np.linspace(0, v_max, n_seg + 1)
    return s, np.minimum(k * s ** 2, a_max)


def body_frame_set(n_seg):
    """{(s, a_n): s in [0, v_max], |a_n| <= g_pwl(s)}, ceil(log2 n_seg) binaries."""
    s, g = g_breakpoints(n_seg)
    V = np.vstack([s, g])
    graph = log_pwl_graph(V[:, :-1], V[:, 1:], 0.0)              # [s; g]
    Z = zono.cartesian_product(graph, interval(-a_max, a_max))   # [s; g; a_n]
    Z = linear_leq(Z, dims=[1, 2], H=[[-1, 1], [-1, -1]])        # |a_n| <= g
    return zono.project_onto_dims(Z, [0, 2])


def inner_segments(n_sec, n_seg, s_lo):
    """Segments (P, Q: 2 x m, rows s and g) of the inner bound g_in for the inner set.

    The inner set requires |n_j.a| + sigma |c_j.a| <= g_in(c_j.v), sigma = sin(pi/n_sec).
    Since |a_n| <= |n_j.a| + sigma |c_j.a| (heading inside the sector) and
    c_j.v <= |v|, any g_in <= k s^2 makes every accepted point satisfy the exact
    constraint |xiDot etaDDot - etaDot xiDDot| <= k |v|^3, i.e. |phi| <= phi_max.

    Segments (independent lines, one log code each):
      [0, s_lo]          low-speed segment, NOT guaranteed below s_lo: from sigma a_max
                         at s = 0 (from rest the vehicle can accelerate along a sector
                         direction) down to the first tangent's value at s = s_lo, so the
                         guarantee also holds at s = s_lo itself, which the minimum speed
                         s >= s_lo allows (the optimum often sits exactly there).
      [s_lo, s_sat]      n_seg - 2 segments, each the tangent of k s^2 at its midpoint
                         (= chord lowered by its error k h^2 / 4), so g_in <= k s^2.
      [s_sat, v_max]     flat at a_max sqrt(1 + sigma^2) (k s^2 >= a_max here, and
                         |n_j.a| + sigma |c_j.a| <= |a| sqrt(1 + sigma^2): no restriction).
    """
    if n_seg < 3:
        raise ValueError('inner set needs n_seg >= 3 (low, curved, flat)')
    if not 0 < s_lo < s_sat:
        raise ValueError(f's_lo = {s_lo} must lie in (0, s_sat = {s_sat:.3f})')
    sig = np.sin(np.pi / n_sec)
    sb = np.linspace(s_lo, s_sat, n_seg - 1)            # n_seg - 2 curved segments
    sm0 = 0.5 * (sb[0] + sb[1])
    t_lo = k * sm0 ** 2 + 2 * k * sm0 * (s_lo - sm0)    # first tangent at s_lo (<= k s_lo^2)
    P = [[0.0, sig * a_max]]
    Q = [[s_lo, t_lo]]
    for s0, s1 in zip(sb[:-1], sb[1:]):
        sm = 0.5 * (s0 + s1)
        t = lambda s: k * sm ** 2 + 2 * k * sm * (s - sm)  # tangent at the midpoint
        if t(s0) < 0:
            raise ValueError('inner tangent negative; raise s_lo or n_seg')
        P.append([s0, t(s0)])
        Q.append([s1, t(s1)])
    if s_sat < v_max:
        flat = a_max * np.sqrt(1 + sig ** 2)
        P.append([s_sat, flat])
        Q.append([v_max, flat])
    return np.array(P).T, np.array(Q).T


def body_frame_set_inner(n_sec, n_seg, s_lo):
    """{(s, a_n, a_t): |a_n| + sigma |a_t| <= g_in(s)}, ceil(log2 #segments) binaries."""
    sig = np.sin(np.pi / n_sec)
    P, Q = inner_segments(n_sec, n_seg, s_lo)
    graph = log_pwl_graph(P, Q, 0.0)                                  # [s; g]
    Z = zono.cartesian_product(graph, interval(-a_max, a_max))       # [s; g; a_n]
    Z = zono.cartesian_product(Z, interval(-a_max, a_max))           # [s; g; a_n; a_t]
    Z = linear_leq(Z, dims=[1, 2, 3], H=[[-1, 1, sig], [-1, 1, -sig],
                                         [-1, -1, sig], [-1, -1, -sig]])
    return zono.project_onto_dims(Z, [0, 2, 3])


def approx_cost(n_sec, n_seg):
    """(binaries, continuous generators) of build_valid_ops_approx(n_sec, n_seg)."""
    n_v = sum(len(V) for V in sector_polygons(n_sec))
    return n_bits(n_sec) + n_bits(n_seg), n_v + 4 * n_sec + 2 * n_seg + 3


# ----------------------------------------------------------------------------
# Analytic membership (exact set and the approximation)
# ----------------------------------------------------------------------------
def exact_member(X, eps=0.0):
    v, a = X[:, :2], X[:, 2:]
    num = v[:, 0] * a[:, 1] - v[:, 1] * a[:, 0]
    return np.abs(num) <= k * np.linalg.norm(v, axis=1) ** 3 + eps


def approx_member(X, n_sec, n_seg, inner=False, s_lo=None):
    """Mirror of build_valid_ops_approx (sector chosen by the heading of v)."""
    w = 2 * np.pi / n_sec
    v, a = X[:, :2], X[:, 2:]
    th = np.arctan2(v[:, 1], v[:, 0]) % (2 * np.pi)
    j = np.minimum((th // w).astype(int), n_sec - 1)
    thc = (j + 0.5) * w
    s_est = np.cos(thc) * v[:, 0] + np.sin(thc) * v[:, 1]
    an_est = -np.sin(thc) * a[:, 0] + np.cos(thc) * a[:, 1]
    if not inner:
        sb, gb = g_breakpoints(n_seg)
        return np.abs(an_est) <= np.interp(s_est, sb, gb)
    at_est = np.cos(thc) * a[:, 0] + np.sin(thc) * a[:, 1]
    P, Q = inner_segments(n_sec, n_seg, s_lo)
    g = np.full(len(X), -np.inf)                       # best segment containing s_est
    for p, q in zip(P.T, Q.T):
        on = (s_est >= p[0]) & (s_est <= q[0])
        val = p[1] + (q[1] - p[1]) * (s_est - p[0]) / (q[0] - p[0])
        g = np.where(on, np.maximum(g, val), g)
    return np.abs(an_est) + np.sin(np.pi / n_sec) * np.abs(at_est) <= g


def inner_check(n_sec, n_seg, s_lo, n=200_000, seed=0):
    """Sampled check that the inner set only accepts |phi| <= phi_max, where
    tan(phi) = L (xiDot etaDDot - etaDot xiDDot) / (xiDot^2 + etaDot^2)^{3/2}.

    Checks the analytic mirror (approx_member) on samples concentrated at the speeds
    where the limit binds. Returns (n accepted with |phi| > phi_max at sector speed
    >= s_lo [must be 0], same below s_lo [not guaranteed], fraction of exact-feasible
    samples accepted at sector speed >= s_lo)."""
    rng = np.random.default_rng(seed)
    X = samples(n, rng, v_radius=min(1.3 * s_sat, v_max))
    # a quarter of the samples exactly at sector speed s_lo (segment boundary; the
    # minimum-speed optimum sits there), with the heading offset inside the sector
    m = n // 4
    w = 2 * np.pi / n_sec
    jj = rng.integers(0, n_sec, m)
    off = rng.uniform(-w / 2, w / 2, m)
    r = s_lo / np.cos(off)
    X[:m, 0], X[:m, 1] = r * np.cos((jj + 0.5) * w + off), r * np.sin((jj + 0.5) * w + off)
    acc = approx_member(X, n_sec, n_seg, inner=True, s_lo=s_lo)
    v = X[:, :2]
    s = np.linalg.norm(v, axis=1)
    phi = np.arctan(L * np.abs(v[:, 0] * X[:, 3] - v[:, 1] * X[:, 2]) / np.maximum(s, 1e-12) ** 3)
    bad = acc & (phi > delta_max + 1e-9) & (s > 1e-9)
    th = np.arctan2(v[:, 1], v[:, 0]) % (2 * np.pi)
    thc = (np.minimum((th // w).astype(int), n_sec - 1) + 0.5) * w
    s_est = np.cos(thc) * v[:, 0] + np.sin(thc) * v[:, 1]
    hi = s_est >= s_lo - 1e-9
    ex = exact_member(X) & hi
    kept = float(np.sum(acc & ex) / max(np.sum(ex), 1))
    return int(np.sum(bad & hi)), int(np.sum(bad & ~hi)), kept


def lateral_terms(X):
    v, a = X[:, :2], X[:, 2:]
    s = np.linalg.norm(v, axis=1)
    num = v[:, 0] * a[:, 1] - v[:, 1] * a[:, 0]
    an = np.where(s > 1e-9, num / np.maximum(s, 1e-9), 0.0)
    return s, np.abs(an), k * s ** 2


def score(inside_approx, X):
    """Error metrics of a membership vector against the exact set."""
    ex = exact_member(X)
    s, an, lim = lateral_terms(X)
    fa = inside_approx & ~ex                                     # wrongly accepted
    fr = ~inside_approx & ex                                     # wrongly rejected
    m = dict(
        mismatch=100 * np.mean(fa | fr),
        false_acc=100 * np.mean(fa),
        false_rej=100 * np.mean(fr),
        max_excess=float((an - lim)[fa].max()) if fa.any() else 0.0,      # m/s^2 over the limit
        max_lost=float((lim - an)[fr].max()) if fr.any() else 0.0,        # m/s^2 of margin cut
        vol_ratio=float(inside_approx.sum() / max(ex.sum(), 1)),
    )
    m['worst'] = max(m['max_excess'], m['max_lost'])
    return m


def samples(n, rng, v_radius=None):
    """Uniform in [-2,2]^4, or with v uniform in a disc (the low-speed band where the limit is active)."""
    a = rng.uniform(-A_BOX, A_BOX, (n, 2))
    if v_radius is None:
        v = rng.uniform(-V_BOX, V_BOX, (n, 2))
    else:
        r = v_radius * np.sqrt(rng.uniform(0, 1, n))
        t = rng.uniform(0, 2 * np.pi, n)
        v = np.c_[r * np.cos(t), r * np.sin(t)]
    return np.c_[v, a]


# ----------------------------------------------------------------------------
# Tolerance-driven sizing
# ----------------------------------------------------------------------------
@lru_cache(maxsize=None)
def worst_error(n_sec, n_seg, n_phi=21, n_s=150):
    """Worst-case |a_n| error [m/s^2] of the approximation against the exact set.

    For a fixed sector j, heading offset phi and speed s, the approximation
    accepts a in box with |n_j.a| <= g(s cos phi); the exact set needs
    |n(theta).a| <= k s^2. Both errors are extremes of linear functions of a
    over box ∩ slab (or box ∩ half-plane), so they occur at polygon vertices:
    box corners, or points where a slab line crosses a box edge. These are
    evaluated over every sector, a grid in phi (edges included) and a grid in
    s (refined near 0). Returns max(worst excess, worst lost margin).
    Random sampling underestimated this by 5-15%.
    """
    w = 2 * np.pi / n_sec
    thj = ((np.arange(n_sec) + 0.5) * w)[:, None, None]
    phi = np.linspace(-w / 2, w / 2, n_phi)[None, :, None]
    # Above s_max both sets accept every a: g(s cos phi) = a_max >= |n_j.a| and k s^2 >= a_max >= |a_n|
    s_max = min(v_max, 1.02 * s_sat / np.cos(w / 2))
    s = np.unique(np.r_[np.geomspace(1e-3, 0.2, 40), np.linspace(0.2, s_max, n_s)])[None, None, :]
    th = thj + phi
    valid = (np.abs(s * np.cos(th)) <= V_BOX + 1e-12) & (np.abs(s * np.sin(th)) <= V_BOX + 1e-12)
    sb, gb = g_breakpoints(n_seg)
    g = np.interp(s * np.cos(phi), sb, gb) + 0 * th           # broadcast to (J, P, S)
    lim = k * s ** 2 + 0 * th
    njx, njy = -np.sin(thj) + 0 * th, np.cos(thj) + 0 * th
    ntx, nty = -np.sin(th), np.cos(th)

    # candidate vertices: (ax, ay, ok, kind) with kind 0 = corner, +1/-1 = on line n_j.a = +/-g
    cands = [(np.full_like(g, cx), np.full_like(g, cy), np.ones_like(g, bool), 0)
             for cx in (-A_BOX, A_BOX) for cy in (-A_BOX, A_BOX)]
    with np.errstate(divide='ignore', invalid='ignore'):
        for sg in (1.0, -1.0):
            for x in (-A_BOX, A_BOX):                         # edges ax = +/-2
                ay = (sg * g - njx * x) / njy
                cands.append((np.full_like(g, x), ay, (np.abs(njy) > 1e-12) & (np.abs(ay) <= A_BOX + 1e-9), sg))
            for y in (-A_BOX, A_BOX):                         # edges ay = +/-2
                ax = (sg * g - njy * y) / njx
                cands.append((ax, np.full_like(g, y), (np.abs(njx) > 1e-12) & (np.abs(ax) <= A_BOX + 1e-9), sg))

    excess = np.full_like(g, -np.inf)
    side_min = {1.0: np.full_like(g, np.inf), -1.0: np.full_like(g, np.inf)}
    side_max = {1.0: np.full_like(g, -np.inf), -1.0: np.full_like(g, -np.inf)}
    side_reach = {1.0: np.full_like(g, -np.inf), -1.0: np.full_like(g, -np.inf)}   # max sg n_j.a
    for ax, ay, ok, kind in cands:
        pj = njx * ax + njy * ay
        pt = ntx * ax + nty * ay
        acc = ok & (np.abs(pj) <= g + 1e-9)                   # vertex of box ∩ slab
        excess = np.where(acc, np.maximum(excess, np.abs(pt) - lim), excess)
        for sg in (1.0, -1.0):                                # vertex of box ∩ {sg n_j.a >= g}
            vert = ok & ((kind == sg) | ((kind == 0) & (sg * pj >= g - 1e-9)))
            side_min[sg] = np.where(vert, np.minimum(side_min[sg], pt), side_min[sg])
            side_max[sg] = np.where(vert, np.maximum(side_max[sg], pt), side_max[sg])
            if kind == 0:
                side_reach[sg] = np.maximum(side_reach[sg], sg * pj)
    lost = np.full_like(g, -np.inf)
    for sg in (1.0, -1.0):
        lo, hi = side_min[sg], side_max[sg]
        nonempty = side_reach[sg] > g + 1e-6                 # rejected region has nonzero area
        min_abs = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
        lost = np.where(nonempty, np.maximum(lost, lim - min_abs), lost)
    worst_ex = float(np.max(np.where(valid, excess, -np.inf)))
    worst_lo = float(np.max(np.where(valid, lost, -np.inf)))
    return max(worst_ex, worst_lo, 0.0)


@lru_cache(maxsize=None)
def choose_regions(tol=DEFAULT_TOL, max_binaries=MAX_BINARIES):
    """Cheapest (n_sec, n_seg) whose worst-case a_n error is <= tol [m/s^2].

    Cheapest = fewest continuous generators among the pairs within max_binaries.
    For each n_seg, the smallest adequate n_sec is found by bisection (the
    error falls with n_sec), then checked directly.
    """
    best = None
    n_lo = N_SEC_RANGE[0]
    max_sec_bits = max_binaries - 1                           # at least one bit for segments
    for n_seg in N_SEG_RANGE:
        n_hi = min(N_SEC_RANGE[-1], 2 ** (max_binaries - n_bits(n_seg)))
        if best is not None:                                  # prune: must beat best cost
            while n_hi > n_lo and approx_cost(n_hi, n_seg)[1] >= best[2]:
                n_hi -= 1
            if approx_cost(n_hi, n_seg)[1] >= best[2]:
                continue
        if n_hi < n_lo or n_bits(n_hi) > max_sec_bits or worst_error(n_hi, n_seg) > tol:
            continue
        lo, hi = n_lo, n_hi
        while lo < hi:
            mid = (lo + hi) // 2
            if worst_error(mid, n_seg) <= tol:
                hi = mid
            else:
                lo = mid + 1
        n_sec = lo
        while worst_error(n_sec, n_seg) > tol and n_sec < n_hi:   # guard non-monotone cases
            n_sec += 1
        nb, nG = approx_cost(n_sec, n_seg)
        if nb <= max_binaries and (best is None or nG < best[2]):
            best = (n_sec, n_seg, nG)
    if best is None:
        raise ValueError(f'No region count within {max_binaries} binaries meets tol = {tol} m/s^2.')
    return best[0], best[1]


def build_valid_ops_approx(tol=None, n_sec=None, n_seg=None, s_min=0.0, inner=False, s_lo=None):
    """Approximate turning set on [xiDot; etaDot; xiDDot; etaDDot].

    Give tol (worst-case a_n error in m/s^2; default DEFAULT_TOL) or explicit
    n_sec and n_seg. Returns (Z, info).

    inner=True builds the conservative set instead (needs explicit n_sec, n_seg and
    s_lo): every point with sector speed c_j.v >= s_lo satisfies |phi| <= phi_max
    exactly (see inner_segments). worst_error is then not meaningful (reported as None).

    s_min > 0 also imposes a minimum speed: the sector speed s = c_j.v must be at
    least s_min. Since c_j.v <= |v|, every v in the set then has |v| >= s_min (the
    excluded region is the n_sec-gon around v = 0 whose inner circle has radius
    s_min). It adds one constraint and one continuous factor, no binaries.
    """
    if inner:
        if n_sec is None or n_seg is None or s_lo is None:
            raise ValueError('inner=True needs n_sec, n_seg and s_lo')
        Zs = sector_union(n_sec, tangential=True)
        S2 = body_frame_set_inner(n_sec, n_seg, s_lo)               # [s; a_n; a_t]
        dims = [4, 5, 6]
    else:
        if n_sec is None or n_seg is None:
            n_sec, n_seg = choose_regions(DEFAULT_TOL if tol is None else tol)
        Zs = sector_union(n_sec)
        S2 = body_frame_set(n_seg)                                  # [s; a_n]
        dims = [4, 5]
    if s_min > 0:
        S2 = linear_leq(S2, dims=[0], H=[[-1.0]], f=[-float(s_min)])  # s >= s_min
    R = sp.csc_matrix((np.ones(len(dims)), (np.arange(len(dims)), dims)),
                      shape=(len(dims), Zs.get_n()))
    Z = zono.project_onto_dims(zono.intersection(Zs, S2, R), [0, 1, 2, 3])
    info = dict(n_sec=n_sec, n_seg=n_seg, nGc=Z.get_nGc(), nGb=Z.get_nGb(), nC=Z.get_nC(),
                worst_error=None if inner else worst_error(n_sec, n_seg), s_min=float(s_min),
                inner=bool(inner), s_lo=s_lo)
    return Z, info


# ----------------------------------------------------------------------------
# Point-wise verification with the actual hybrid zonotopes
# ----------------------------------------------------------------------------
class _quiet_stdout:
    """Silence C-level stdout (Gurobi prints its license banner on every solve)."""
    def __enter__(self):
        sys.stdout.flush()
        self.fd = os.dup(1)
        self.null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.null, 1)

    def __exit__(self, *exc):
        sys.stdout.flush()
        os.dup2(self.fd, 1)
        os.close(self.null)
        os.close(self.fd)


def hz_member(Z, X, settings, tol=1e-3):
    """Membership by projection: x in Z iff min ||z - x|| over z in Z is ~0.

    The objective includes the constant ||x||^2, so the optimum is the squared
    distance itself (0 for points inside) and the absolute MIP gap controls it.
    HybZono.contains_point is not used: it returned True for points 0.1-0.3
    away from these sets (ZonoOpt documents that it can give false positives).
    """
    out = np.zeros(len(X), dtype=bool)
    n = Z.get_n()
    P = sp.csc_matrix(2 * np.eye(n))
    t0 = time.perf_counter()
    with _quiet_stdout():
        for i, x in enumerate(X):
            p = np.asarray(Z.optimize_over(P, -2 * x, float(x @ x), settings=settings)).ravel()
            out[i] = np.linalg.norm(p - x) <= tol
    return out, (time.perf_counter() - t0) / len(X)


def solver_settings():
    try:
        s = zono.GurobiSettings()
        s.OutputFlag = 0
        s.MIPGap = 0.0
        s.MIPGapAbs = 1e-8
        with _quiet_stdout():
            zono.set_default_solver_settings(s)
        return s, 'gurobi'
    except RuntimeError:
        return zono.OptSettings(), 'zonoopt ADMM-BnB'


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def fmt(name, m):
    return (f"{name:22s} mismatch {m['mismatch']:6.2f}%  false-acc {m['false_acc']:5.2f}%  "
            f"false-rej {m['false_rej']:5.2f}%  max excess {m['max_excess']:5.3f}  "
            f"max lost {m['max_lost']:5.3f}  vol {m['vol_ratio']:5.3f}")


def main(tol=DEFAULT_TOL, n_eval=200_000, n_check=1000, seed=0):
    rng = np.random.default_rng(seed)
    X_low = samples(n_eval, rng, v_radius=1.3)           # speeds where |a_n| <= k s^2 is active

    from main.sim.get_turningConstraint_HZ import valid_ops as Z_old
    print(f'k = {k:.4f} 1/m, a_max = {a_max:.3f} m/s^2, s_sat = {s_sat:.3f} m/s')
    print('worst error = worst-case |a_n| error vs. the exact set [m/s^2] (vertex/grid evaluation);')
    print(f'mismatch = % of {n_eval} low-speed samples classified differently from the exact set\n')
    print('   tol  | sectors x segments = regions | binaries   nGc   nC | worst error  mismatch')
    for t in [2.0, 1.0, 0.5, 0.3, 0.2]:
        try:
            n_sec, n_seg = choose_regions(t)
        except ValueError:
            print(f'  {t:4.2f}  | (not reachable within {MAX_BINARIES} binaries)')
            continue
        Z, info = build_valid_ops_approx(n_sec=n_sec, n_seg=n_seg)
        m = score(approx_member(X_low, n_sec, n_seg), X_low)
        print(f'  {t:4.2f}  | {n_sec:7d} x {n_seg:2d} = {n_sec * n_seg:4d}          | '
              f'{info["nGb"]:8d} {info["nGc"]:5d} {info["nC"]:4d} | {info["worst_error"]:11.3f} '
              f'{m["mismatch"]:8.2f}%')
    print(f'current GoF valid_ops (tol 0.2 per GoF)  | {Z_old.get_nGb():8d} {Z_old.get_nGc():5d} '
          f'{Z_old.get_nC():4d} |  >2.2 (sampled by projection below)')

    # Point-wise check of the actual hybrid zonotope for the chosen tol
    Z_new, info = build_valid_ops_approx(tol=tol)
    settings, solver = solver_settings()
    Xc = X_low[:n_check]
    in_new, t_new = hz_member(Z_new, Xc, settings)
    in_old, t_old = hz_member(Z_old, Xc, settings)
    model = approx_member(Xc, info['n_sec'], info['n_seg'])
    print(f'\ntol = {tol}: {info["n_sec"]} sectors x {info["n_seg"]} segments, '
          f'nGb={info["nGb"]}, nGc={info["nGc"]}, nC={info["nC"]}')
    print(f'Projection-based membership check on {n_check} low-speed samples ({solver}):')
    print(f'  approx HZ vs analytic model: {np.mean(in_new == model) * 100:.2f}% agree')
    print('  ' + fmt(f'approx ({info["nGb"]} bin)', score(in_new, Xc)) + f'   {t_new * 1e3:6.1f} ms/pt')
    print('  ' + fmt(f'current ({Z_old.get_nGb()} bin)', score(in_old, Xc)) + f'   {t_old * 1e3:6.1f} ms/pt')
    return Z_new, info


if __name__ == '__main__':
    main()
