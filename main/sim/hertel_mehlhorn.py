"""Convex partition of a 2-D free space with the Hertel-Mehlhorn algorithm.

Python replacement for MPT's  map_PH \\ obs_full_PH  in proj_main_sim.m.

    1. Free-space polygon: the map rectangle, with obstacles that share an edge
       with the map boundary carved into the outer boundary and every other
       obstacle kept as a hole.
    2. Holes are bridged to the outer boundary, making one weakly simple polygon.
    3. That polygon is triangulated by ear clipping.
    4. Hertel-Mehlhorn: an internal edge (diagonal) is removed whenever the two
       pieces it separates merge into a convex polygon. The result has at most
       4x the minimum number of convex pieces.

Obstacles are taken as the convex hulls of their vertices and must not overlap.
"""
import numpy as np
from scipy.spatial import ConvexHull

EPS = 1e-9


# ----------------------------------------------------------------------------
# Geometry primitives (points are tuples (x, y))
# ----------------------------------------------------------------------------
def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _on_segment(p, a, b):
    return (abs(_cross(a, b, p)) <= EPS
            and min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS
            and min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS)


def _segments_touch(a, b, c, d):
    """True if closed segments ab and cd share any point."""
    d1, d2 = _cross(c, d, a), _cross(c, d, b)
    d3, d4 = _cross(a, b, c), _cross(a, b, d)
    if ((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS)) and \
       ((d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS)):
        return True
    return (_on_segment(a, c, d) or _on_segment(b, c, d)
            or _on_segment(c, a, b) or _on_segment(d, a, b))


def _in_polygon(p, poly):
    """Ray-casting point-in-polygon (boundary points are unreliable)."""
    inside = False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (a[1] > p[1]) != (b[1] > p[1]):
            x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x > p[0]:
                inside = not inside
    return inside


def _in_triangle(p, a, b, c):
    """Closed triangle test for CCW triangle abc."""
    return _cross(a, b, p) >= -EPS and _cross(b, c, p) >= -EPS and _cross(c, a, p) >= -EPS


def _ccw_hull(V):
    """Convex hull of vertex array V (2 x m or m x 2) as a CCW list of tuples."""
    V = np.asarray(V, dtype=float)
    if V.shape[0] == 2 and V.shape[1] != 2:
        V = V.T
    hull = ConvexHull(V)
    return [tuple(map(float, V[i])) for i in hull.vertices]   # CCW in 2-D


# ----------------------------------------------------------------------------
# Step 1-2: free-space polygon and hole bridging
# ----------------------------------------------------------------------------
def _carve_boundary(outer, obs):
    """Carve obs into outer if an obs edge lies on an outer edge.

    Both polygons are CCW, so a shared edge a->b of obs runs in the same
    direction as the outer edge p->q that contains it. The free-space boundary
    then goes p -> a -> (obs backwards from a to b) -> b -> q.
    Returns the new outer polygon, or None if obs does not touch the boundary.
    """
    m = len(obs)
    for k in range(m):
        a, b = obs[k], obs[(k + 1) % m]
        for j in range(len(outer)):
            p, q = outer[j], outer[(j + 1) % len(outer)]
            if not (_on_segment(a, p, q) and _on_segment(b, p, q)):
                continue
            path = [obs[(k - s) % m] for s in range(m)]         # a, prev(a), ..., b
            if path[0] == p:
                path = path[1:]
            if path[-1] == q:
                path = path[:-1]
            return outer[:j + 1] + path + outer[j + 1:]
    return None


def _bridge_hole(poly, hole_cw, other_holes):
    """Join a CW hole to poly with the shortest valid two-way bridge edge."""
    edges = [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]
    for h in [hole_cw] + other_holes:
        edges += [(h[i], h[(i + 1) % len(h)]) for i in range(len(h))]

    best = None
    for i, m in enumerate(hole_cw):
        for j, p in enumerate(poly):
            d = (m[0] - p[0]) ** 2 + (m[1] - p[1]) ** 2
            if best is not None and d >= best[0]:
                continue
            blocked = False
            for c, e in edges:
                if c in (m, p) or e in (m, p):
                    continue          # edges ending at the bridge's own endpoints
                if _segments_touch(m, p, c, e):
                    blocked = True
                    break
            mid = ((m[0] + p[0]) / 2, (m[1] + p[1]) / 2)
            if blocked or not _in_polygon(mid, poly) or _in_polygon(mid, hole_cw) \
                    or any(_in_polygon(mid, h) for h in other_holes):
                continue
            best = (d, i, j)
    if best is None:
        raise RuntimeError('Could not bridge a hole to the outer boundary.')
    _, i, j = best
    loop = hole_cw[i:] + hole_cw[:i]
    return poly[:j + 1] + loop + [loop[0], poly[j]] + poly[j + 1:]


def free_space_polygon(map_box, obstacles):
    """Weakly simple CCW polygon of map_box minus the obstacles.

    map_box : (xmin, ymin, xmax, ymax).   obstacles : list of 2 x m vertex arrays.
    """
    x0, y0, x1, y1 = map(float, map_box)
    outer = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    holes = []
    for V in obstacles:
        obs = _ccw_hull(V)
        carved = _carve_boundary(outer, obs)
        if carved is not None:
            outer = carved
        elif all(x0 + EPS < v[0] < x1 - EPS and y0 + EPS < v[1] < y1 - EPS for v in obs):
            holes.append(obs[::-1])                               # holes are CW
        else:
            raise ValueError('Obstacles must lie strictly inside the map or share '
                             'a full edge with the map boundary.')
    poly = outer
    for k, h in enumerate(holes):
        poly = _bridge_hole(poly, h, holes[k + 1:])
    return poly


# ----------------------------------------------------------------------------
# Step 3: ear clipping
# ----------------------------------------------------------------------------
def ear_clip(poly):
    """Triangulate a weakly simple CCW polygon. Returns a list of CCW triangles."""
    P = list(poly)
    tris = []
    while len(P) > 3:
        n = len(P)
        for i in range(n):
            a, b, c = P[i - 1], P[i], P[(i + 1) % n]
            cr = _cross(a, b, c)
            if abs(cr) <= EPS and np.dot(np.subtract(b, a), np.subtract(c, b)) > 0:
                del P[i]                                    # straight-through vertex
                break
            if cr <= EPS:
                continue                                    # reflex vertex
            if any(_in_triangle(p, a, b, c) for p in P if p not in (a, b, c)):
                continue
            tris.append([a, b, c])
            del P[i]
            break
        else:
            raise RuntimeError('Ear clipping failed: no ear found.')
    if abs(_cross(*P)) > EPS:
        tris.append(P)
    return tris


# ----------------------------------------------------------------------------
# Step 4: Hertel-Mehlhorn merging
# ----------------------------------------------------------------------------
def _is_convex(poly):
    if len(set(poly)) != len(poly):
        return False
    n = len(poly)
    for i in range(n):
        a, b, c = poly[i - 1], poly[i], poly[(i + 1) % n]
        cr = _cross(a, b, c)
        if cr < -EPS:
            return False
        if abs(cr) <= EPS and np.dot(np.subtract(b, a), np.subtract(c, b)) <= 0:
            return False                                    # spike / fold-back
    return True


def _merge(A, B, u, v):
    """Union of A (has edge u->v) and B (has edge v->u) as one vertex loop."""
    iv = A.index(v)
    A_rot = A[iv:] + A[:iv]                                 # v, ..., u
    iu = B.index(u)
    B_rot = B[iu:] + B[:iu]                                 # u, ..., v
    return A_rot + B_rot[1:-1]


def _drop_collinear(poly):
    out = [p for i, p in enumerate(poly)
           if abs(_cross(poly[i - 1], p, poly[(i + 1) % len(poly)])) > EPS]
    return out


def hertel_mehlhorn(triangles):
    """Remove inessential diagonals until no two adjacent pieces merge convexly."""
    pieces = [list(t) for t in triangles]
    merged = True
    while merged:
        merged = False
        owner = {}
        for k, P in enumerate(pieces):
            for i in range(len(P)):
                owner[(P[i], P[(i + 1) % len(P)])] = k
        for (u, v), ia in owner.items():
            ib = owner.get((v, u))
            if ib is None or ib == ia:
                continue
            cand = _merge(pieces[ia], pieces[ib], u, v)
            if _is_convex(cand):
                pieces[ia] = cand
                del pieces[ib]
                merged = True
                break
    return [_drop_collinear(P) for P in pieces]


def convex_partition(map_box, obstacles):
    """Convex pieces (list of m x 2 arrays, CCW) covering the free space."""
    tris = ear_clip(free_space_polygon(map_box, obstacles))
    return [np.array(P) for P in hertel_mehlhorn(tris)]
