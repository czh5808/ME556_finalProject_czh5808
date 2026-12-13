"""
Closed-loop hybrid-zonotope MPC simulation. Run from the repo root:

    python -m main.sim.proj_main_sim [--solver {gurobi,scip,admm_fp,bnb}] [--no-plot]

--solver picks the MPC solver (default: SOLVER below); see -h and the README.
"""
import os
import time
from contextlib import nullcontext
import numpy as np
import scipy.sparse as sp
import zonoopt as zono

import main.sim.grb_direct as grb_direct

from main.sim.hertel_mehlhorn import convex_partition
import main.sim.approx_turningConstraint_HZ as turn
from main.sim.approx_turningConstraint_HZ import build_valid_ops_approx, _quiet_stdout

# Scenario, all on the same 9 x 5 m map. 'tight35' is a slalom sized for a 35 deg
# steering limit (R_min = L/tan(35) ~ 0.46 m); 'chicane' and 'original' are the earlier
# layouts scaled down to the map. Each sets the obstacles (below) and the limits here.
LAYOUT = 'tight35'

# Temporal-logic problem of des-project/TL_multigoal.m (sub-mission horizon): reach g1,
# then g2, then the final goal, in that order. The reference is the centre of the region
# for the current phase, and the phase advances when the simulated state enters that region.
# The waypoints belong to TL_multigoal's map, which is the 'original' layout here, so this
# flag overrides LAYOUT. If False, the script solves the single-goal problem as before.
useTLproblem = True
TL_TERMINAL_REST = True   # TL only: x_N at rest (v_N = 0), as in TL_multigoal.m's sub-mission branch
if useTLproblem:
    LAYOUT = 'original'

if LAYOUT == 'tight35':
    # 35 deg: k = 2.16 1/m, R_min = 0.46 m. |v_i| <= 1 gives |v| <= 1.41 m/s.
    # With |u_i| <= 2 the constraint only binds below sqrt(2.83/k) ~ 1.14 m/s; above
    # that both vehicles share the box-limited radius s^2/2.83 (>= 0.46 m). So the map
    # needs bends tighter than 0.46 m: the unconstrained vehicle takes them by slowing
    # (r = s^2/2.83, e.g. 0.3 m at ~0.9 m/s), the constrained one cannot at any speed.
    delta_max_deg, v_comp_max = 35.0, 1.0
elif LAYOUT == 'chicane':
    delta_max_deg, v_comp_max = 35.0, 1.0
else:
    delta_max_deg, v_comp_max = 35.0, 1.0

# Per-component limits. These are the single source for both the MPC and the turning
# set (passed to the turning module, so they can never disagree).
# v_comp_max (set by LAYOUT above): |xiDot|, |etaDot| <= v_comp_max   [m/s]
u_comp_max = 2.0       # |xiDDot|, |etaDDot| <= u_comp_max   [m/s^2]  (input bound)

useTurningConstraint = True   # if False, the MPC only enforces obstacle avoidance + speed limit
# Turning set on [xiDot; etaDot; xiDDot; etaDDot] for |phi| <= delta_max_deg, where
# tan(phi) = L (xiDot etaDDot - etaDot xiDDot) / (xiDot^2 + etaDot^2)^{3/2}:
#   'inner': conservative. Every accepted point at speed >= S_MIN satisfies |phi| <= phi_max
#            exactly, so coarse sectors make the plan cautious instead of over the limit.
#            Sized by TURN_N_SEC x TURN_N_SEG (16 x 6: 7 binaries, ~130 factors per step).
#   'outer': the earlier set, sized by TURN_TOL (worst-case lateral-acceleration error in
#            m/s^2, either side; 0.1 needs 104 x 8: 10 binaries, ~750 factors per step).
TURN_APPROX = 'inner'
TURN_N_SEC, TURN_N_SEG = 16, 6     # 'inner' only
TURN_TOL = 0.1                     # 'outer' only
# Turning-constraint horizon: the turning set applies to (v_k, u_k) for k < TURN_HORIZON
# (u_0 always, through allowed_u0); later steps get the speed box only. N = all steps.
TURN_HORIZON = 3
# Gurobi / SCIP: also give the MIP start the binaries of the last plan (shifted one step),
# so the solver completes the start with an LP instead of a sub-MIP.
GUROBI_BIN_START = True
# With the turning constraint on: solve the unconstrained problem first each step and
# keep its plan if it already satisfies |v_k x u_k| <= k |v_k|^3 for k = 0..N-1 (exact
# constraint, lateral-acceleration excess <= TURN_CHECK_TOL [m/s^2]); otherwise re-solve
# with the turning constraint.
SCREEN_UNCONSTRAINED = True
TURN_CHECK_TOL = 1e-6
# Minimum speed (needs useTurningConstraint). The turning constraint |a_n| <= k s^2 says
# nothing at s = 0, and the point-mass model has no heading, so a plan can stop and leave
# in any direction (a hairpin with no turn). useMinSpeed requires |v_k| >= S_MIN for
# k = 1..N-1 (v_1 included, since v_1 is the velocity the vehicle actually reaches; v_N is
# never applied). S_MIN is the larger of
#   - sqrt(2) u_comp_max dt / 2: v_k and v_{k+1} differ by at most sqrt(2) u_comp_max dt,
#     so above this the speed between samples cannot pass through 0;
#   - sqrt(TURN_TOL / k) ('outer' only): below this the limit k s^2 is smaller than the
#     turning set's approximation error ('inner' is exact above S_MIN instead);
# plus S_MIN_MARGIN, the lowest speed allowed between samples.
# From rest (or below S_MIN), the bound starts at the first step that can reach S_MIN.
# TL_TERMINAL_REST is ignored while this is on (v_N = 0 conflicts with v_{N-1} >= S_MIN).
useMinSpeed = True
S_MIN_MARGIN = 0.2    # [m/s]

# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
nx, nu = 4, 2
dt = 0.25
N = 10
sim_dur = 35 if useTLproblem else 20   # TL: as in TL_multigoal.m; stops early at the final goal
# delta_max_deg (set by LAYOUT above): max steering angle to one side [deg];
# sets the turning limit k = tan(delta)/L
Ad = np.array([[1, 0, dt, 0],
               [0, 1, 0, dt],
               [0, 0, 1, 0],
               [0, 0, 0, 1]], dtype=float)
Bd = np.array([[0.5 * dt ** 2, 0],
               [0, 0.5 * dt ** 2],
               [dt, 0],
               [0, dt]], dtype=float)

# Turning set (needs the limits above): configure the turning module, then build.
turn.configure(v_box=v_comp_max, a_box=u_comp_max, delta_max_deg=delta_max_deg)
box_set = zono.interval_2_zono(zono.Box([-v_comp_max] * 2, [v_comp_max] * 2))   # per-step set on v_k
MIN_SPEED_ON = useMinSpeed and useTurningConstraint
S_MIN = 0.0
TURN_INNER = TURN_APPROX == 'inner'
if TURN_APPROX not in ('inner', 'outer'):
    raise ValueError(f"TURN_APPROX must be 'inner' or 'outer', not {TURN_APPROX!r}")
TURN_M = min(max(int(TURN_HORIZON), 1), N)     # turning set on steps k < TURN_M
valid_ops_ms = None
if useTurningConstraint:
    S_MIN = np.sqrt(2) * u_comp_max * dt / 2 + S_MIN_MARGIN
    if not TURN_INNER:
        S_MIN = max(S_MIN, np.sqrt(TURN_TOL / turn.k) + S_MIN_MARGIN)
    # 'inner': exact above the sector speed S_MIN (the low-speed segment below it is
    # only used before the minimum speed starts, e.g. accelerating from rest)
    if TURN_INNER:
        kw = dict(n_sec=TURN_N_SEC, n_seg=TURN_N_SEG, inner=True, s_lo=S_MIN)
    else:
        kw = dict(tol=TURN_TOL)
    valid_ops, turn_info = build_valid_ops_approx(**kw)
    if MIN_SPEED_ON:
        if S_MIN > v_comp_max:
            raise ValueError(f'S_MIN = {S_MIN:.3f} m/s exceeds v_comp_max = {v_comp_max} m/s')
        # same regions as valid_ops, plus s >= S_MIN
        kw.update(n_sec=turn_info['n_sec'], n_seg=turn_info['n_seg'], tol=None)
        valid_ops_ms, _ = build_valid_ops_approx(s_min=S_MIN, **kw)
    else:
        S_MIN = 0.0
else:
    valid_ops = turn_info = None
TL_REST = useTLproblem and TL_TERMINAL_REST and not MIN_SPEED_ON   # v_N = 0 imposed

# ----------------------------------------------------------------------------
# Map, goal, obstacles
# ----------------------------------------------------------------------------
map_width, map_height = 9.0, 5.0       # same map for every LAYOUT  [m]
goal_tolerance = 0.15
mid = map_height / 2

if LAYOUT == 'tight35':
    # Slalom of three walls, alternating top / bottom, with 0.6 m gaps between them,
    # centred on the map. Walls are 0.6 m thick: obstacles are only checked at the
    # samples, so a wall must be thicker than one step. Each opening sits 0.4 m past
    # the start-goal line (y = mid), so the S between two walls (0.8 m rise over 0.6 m)
    # needs bends of ~0.3 m radius, below R_min = 0.46 m. Openings near the line keep
    # "toward the opening" also "toward the goal" (no local-minimum trap).
    start_point = np.array([0.4, mid])
    goal_point = np.array([8.4, mid])
    lo, hi = mid - 1.0, mid + 1.0                                     # opening edges
    obs_verts = [
        np.array([[3.0, 3.6, 3.6, 3.0], [lo, lo, map_height, map_height]]),     # top wall, gap y < lo
        np.array([[4.2, 4.8, 4.8, 4.2], [0.0, 0.0, hi, hi]]),                   # bottom wall, gap y > hi
        np.array([[5.4, 6.0, 6.0, 5.4], [lo, lo, map_height, map_height]]),     # top wall, gap y < lo
    ]
else:
    # The 'chicane' and 'original' layouts were drawn on a 35 x 20 m map; they are
    # scaled to the 9 x 5 m map (x * 9/35, y * 5/20).
    _sx, _sy = map_width / 35.0, map_height / 20.0

    def _scaled(V):
        return np.diag([_sx, _sy]) @ np.asarray(V, dtype=float)

    start_point = _scaled([0.2, 10.0])
    goal_point = _scaled([30.0, 10.0])
    if LAYOUT == 'chicane':
        # S-bend: a wall from the top, then one from the bottom (openings near the
        # start-goal line, so no local-minimum trap). Scaled, the S needs a ~1 m radius.
        obs_verts = [_scaled(V) for V in (
            [[10, 11, 11, 10], [8, 8, 20, 20]],
            [[18, 19, 19, 18], [0, 0, 12, 12]],
        )]
    else:
        obs_verts = [_scaled(V) for V in (
            [[10, 11, 17, 15], [20, 15, 20, 17]],
            [[5, 8, 5, 8], [7, 3, 13, 17]],
            [[15, 23, 19, 19], [10, 10, 6, 14]],
            [[8, 17, 12.5], [0, 0, 8]],
        )]
all_obs_hz = zono.vrep_2_hybzono([V.T for V in obs_verts])          # for plotting

# Plotting only: the obstacles above are enforced at the samples x_1..x_N only, so the path
# between samples can cut their corners. Between samples the velocity stays in the box
# |xiDot|, |etaDot| <= v_comp_max (it is linear in time between two velocities in the box),
# so one step covers at most sqrt(2) v_comp_max dt of path, and every point of it (or of
# the straight segment drawn between the samples) lies within half of that of a sample
# point in free space. Each obstacle shrunk by OBS_BUFFER ("Obstacle" in the plots, grey)
# is therefore never entered; the full obstacle is drawn as the "Buffer" (red).
OBS_BUFFER = np.sqrt(2) * v_comp_max * dt / 2


def shrink_polygon(V, d):
    """Vertices (n x 2, ordered) of the convex hull of V (2 x n) with every edge moved
    inward by d (Minkowski erosion of a convex polygon), or None if nothing is left."""
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    from scipy.optimize import linprog
    eq = ConvexHull(V.T).equations.copy()            # n . x + b <= 0, |n| = 1
    eq[:, 2] += d
    # Chebyshev centre: interior point of the shrunk polygon (radius r > 0 if non-empty)
    res = linprog([0, 0, -1], A_ub=np.c_[eq[:, :2], np.ones(len(eq))], b_ub=-eq[:, 2],
                  bounds=[(None, None), (None, None), (0, None)])
    if not res.success or res.x[2] < 1e-9:
        return None
    P = HalfspaceIntersection(eq, res.x[:2]).intersections
    return P[ConvexHull(P).vertices]


obs_inner = [shrink_polygon(V, OBS_BUFFER) for V in obs_verts]      # None: fully buffer
goal_zono = zono.interval_2_zono(zono.Box(list(goal_point - goal_tolerance),
                                          list(goal_point + goal_tolerance)))

if useTLproblem:
    # TL_multigoal.m's waypoint regions (goal2_v, goal3_v on the 35 x 20 m map), scaled
    # like the obstacles. Each is a box [[xmin, xmax], [ymin, ymax]]; the last one is the
    # final goal. Visit order: tl_regions[0], [1], [2].
    tl_regions = [_scaled([[17, 18], [15, 16]]),
                  _scaled([[18, 19], [3, 4]]),
                  np.c_[goal_point - goal_tolerance, goal_point + goal_tolerance]]
    tl_centers = [B.mean(axis=1) for B in tl_regions]


def in_region(p, B):
    """True if position p lies in the box B = [[xmin, xmax], [ymin, ymax]]."""
    return bool(np.all((p >= B[:, 0]) & (p <= B[:, 1])))

# Free space: Hertel-Mehlhorn convex partition -> union of V-polytopes
fs_pieces = convex_partition((0, 0, map_width, map_height), obs_verts)
fs_HZ = zono.vrep_2_hybzono(fs_pieces)

# ----------------------------------------------------------------------------
# Controller formulation
# ----------------------------------------------------------------------------
Q = 100 * np.eye(2)
R = 6 * np.eye(nu)
Q_N = 10000 * np.eye(2)   # terminal position weight on x_N (large relative to Q, R)
# MPC solver (default for --solver, which overrides it):
#   'gurobi' : Gurobi, called directly (grb_direct.py). Needs a Gurobi license.
#   'scip'   : SCIP, open source, called directly (scip_direct.py, pip install pyscipopt).
#              Same MIQP, MIP start and stopping rule (GUROBI_STOP) as 'gurobi'.
#   'admm_fp': ZonoOpt's own ADMM feasibility pump (no license; heuristic, no gap).
#   'bnb'    : ZonoOpt's own ADMM branch-and-bound (no license).
SOLVER = 'gurobi'
SOLVERS = ('gurobi', 'scip', 'admm_fp', 'bnb')
DIRECT_SOLVERS = ('gurobi', 'scip')     # MIQP solvers called directly, with MIP start
# Tolerances for the selected solver (library defaults shown). Any attribute of
# GurobiSettings / zono.OptSettings can be listed here.
#   gurobi : MIPGap = relative optimality gap
#   admm_fp: eps_prim = feasibility tol on the ADMM factors (NOT metres: with map-scale
#            generators 1e-2 allowed ~1 m obstacle violations in testing); eps_dual
#   bnb    : eps_r / eps_a = relative / absolute optimality gap
SOLVER_TOL = {
    'gurobi': {'MIPFocus': 1},   # any Gurobi parameter name works here (gap/time: see GUROBI_STOP)
    'admm_fp': {'eps_prim': 1e-3, 'eps_dual': 1e-2},
    'bnb': {'eps_r': 1e-2, 'eps_a': 1e-1},
    'scip': {},   # any SCIP parameter by name, e.g. 'limits/nodes' (gap/time: see GUROBI_STOP)
}
SCIP_EMPHASIS = 'FEASIBILITY'   # SCIP emphasis, the counterpart of Gurobi's MIPFocus = 1 (None = default)
WARM_START = True       # ADMM warm start (ZonoOpt) / MIP start from the shifted last plan (gurobi, scip)
# When each Gurobi MPC solve stops (Gurobi is called directly via grb_direct.py):
#   'time': stop at GUROBI_TIME_LIMIT [s] and use the best solution found so far, like
#           MATLAB's supportFuncFast (stops earlier if proven within GUROBI_TIME_GAP).
#           The step fails only if no feasible point was found by then.
#   'gap' : no time limit; stop at the first solution proven within GUROBI_GAP of optimal
#           (relative gap |best bound - incumbent| / |incumbent|, Gurobi's MIPGap).
#   'hybrid': aim for GUROBI_TIME_GAP within GUROBI_TIME_LIMIT; if not reached, use the best
#           solution at the limit if it is within GUROBI_GAP, otherwise keep searching (same
#           search, no restart) until the first solution within GUROBI_GAP, or until
#           GUROBI_MAX_TIME in total, where it uses the best solution found whatever its
#           gap (the step fails only if there is none).
#   SOLVER = 'scip' uses the same rule and values (also one search, stopped by an event handler).
GUROBI_STOP = 'hybrid'
GUROBI_TIME_LIMIT = 5      # [s]  'time' and 'hybrid'
GUROBI_TIME_GAP = 1e-4      # gap that counts as "optimal" in 'time' and 'hybrid'
GUROBI_GAP = 0.05           # fallback gap, 'gap' and 'hybrid'  (0.05 = 5 %)
GUROBI_MAX_TIME = 60        # [s]  'hybrid': hard cap per solve (None = no cap)
# On a failed step (incl. time limit with no incumbent), apply the next input of the last
# successful plan (shifted by the steps since it was solved) instead of u = 0, while it lasts.
FALLBACK_PREV_PLAN = True

# Velocity bounds are imposed through the per-step sets (step_sets): the domain of valid_ops
# is v, a in [-2, 2]^2 (or a plain velocity box if useTurningConstraint is False),
# so it bounds v_1..v_{N-1} (v_0 is measured and, as in the MATLAB version, v_N is
# unconstrained).

nz = nx * N + nu * N                   # z = [x_1; ...; x_N; u_0; ...; u_{N-1}]


def ix(k):
    """Indices of x_k (k = 1..N) in z."""
    return np.arange(nx * (k - 1), nx * k)


def iu(k):
    """Indices of u_k (k = 0..N-1) in z."""
    return nx * N + np.arange(nu * k, nu * (k + 1))


def select(idx):
    """Sparse selector S with S @ z = z[idx]."""
    idx = np.atleast_1d(idx)
    return sp.csc_matrix((np.ones(len(idx)), (np.arange(len(idx)), idx)), shape=(len(idx), nz))


# Condensed prediction  [x_1; ...; x_N] = Sx [u_0; ...; u_{N-1}] + Tx x0
Sx = np.zeros((nx * N, nu * N))
Tx = np.zeros((nx * N, nx))
for k in range(1, N + 1):
    Tx[nx * (k - 1):nx * k] = np.linalg.matrix_power(Ad, k)
    for j in range(k):
        Sx[nx * (k - 1):nx * k, nu * j:nu * (j + 1)] = np.linalg.matrix_power(Ad, k - 1 - j) @ Bd
_lift = sp.csc_matrix(np.vstack([Sx, np.eye(nu * N)]))                # u -> z
_U = zono.interval_2_zono(zono.Box([-u_comp_max] * (nu * N), [u_comp_max] * (nu * N)))


def min_speed_start(v0):
    """First step k whose velocity v_k gets the minimum-speed bound, given the measured v0.

    1 when |v0| >= S_MIN. Below that, the vehicle can gain at least u_comp_max dt of
    speed per step along its heading (or along any sector centre from rest), so the
    bound starts at the first k that can reach S_MIN (divided by cos(pi/n_sec), since the
    set bounds the sector speed c_j.v, not |v|). Returns N (no bound) when the minimum
    speed is off.
    """
    if not MIN_SPEED_ON:
        return N
    s_need = S_MIN / np.cos(np.pi / turn_info['n_sec'])
    gap = s_need - np.hypot(*v0)
    if gap <= 0:
        return 1
    return min(N, max(1, int(np.ceil(gap / (u_comp_max * dt) - 1e-9))))


def step_sets(x0, turning):
    """Per-step set for k = 1..N-1: valid_ops_ms / valid_ops on [v_k; u_k] for
    k < TURN_M (with / without the minimum speed), else box_set on v_k."""
    k_ms = min_speed_start(x0[2:])
    out = []
    for k in range(1, N):
        if turning and k < TURN_M:
            out.append(valid_ops_ms if (MIN_SPEED_ON and k >= k_ms) else valid_ops)
        else:
            out.append(box_set)
    return out


def factor_layout(x0, turning):
    """Factor block sizes of build_mpc_set(x0, turning): list over k = 1..N of the
    sets added at step k ([fs, per-step set] for k < N, [fs] for k = N), each as
    (nGc, nGb). Continuous factors start after U (nu N); allowed_u0 comes last."""
    sets = step_sets(x0, turning) + [None]
    return [[(fs_HZ.get_nGc(), fs_HZ.get_nGb())]
            + ([] if S is None else [(S.get_nGc(), S.get_nGb())]) for S in sets]


def shift_factors(v, lay_old, lay_new, n_new, which, fill):
    """Shift the continuous ('c', without U) or binary ('b') factors of a solution
    one MPC step: the block of step k+1 in lay_old goes to step k in lay_new, set by
    set, where the sizes agree. Everything else (last step, allowed_u0) is fill."""
    i = 0 if which == 'c' else 1
    out = np.full(n_new, fill, dtype=float)

    def offsets(lay):
        off, o = [], 0
        for parts in lay:
            row = []
            for p in parts:
                row.append((o, p[i]))
                o += p[i]
            off.append(row)
        return off
    old, new = offsets(lay_old), offsets(lay_new)
    for k in range(len(new) - 1):                    # new step k+1 <- old step k+2
        for (on, ln), (oo, lo) in zip(new[k], old[k + 1]):
            if ln == lo and on + ln <= n_new and oo + lo <= len(v):
                out[on:on + ln] = v[oo:oo + lo]
    return out


def build_mpc_set(x0, turning=None):
    """Hybrid zonotope of all feasible trajectories z from state x0.

    turning: impose the turning constraint (default useTurningConstraint); False gives
    obstacle avoidance + speed limit only. With the turning constraint and useMinSpeed,
    v_k for k >= min_speed_start(v0) also satisfies |v_k| >= S_MIN.

    Factor layout (used by shift_warm_start): continuous = [U | fs_1 vo_1 | ... |
    fs_{N-1} vo_{N-1} | fs_N | uo_0], binary = [fs_1 vo_1 | ... | fs_N | uo_0], where
    fs_k is the free-space copy for x_k, vo_k the per-step set copy (valid_ops on
    [v_k; u_k], or the speed box on v_k) and uo_0 the allowed-u_0 set at the measured
    v_0 (turning constraint only; appended last so the step-block offsets are
    unchanged and shift_warm_start leaves it as is).
    """
    if turning is None:
        turning = useTurningConstraint
    Z = zono.affine_map(_U, _lift, np.r_[Tx @ x0, np.zeros(nu * N)])
    sets = step_sets(x0, turning)
    for k in range(1, N + 1):
        Z = zono.intersection(Z, fs_HZ, select(ix(k)[:2]))            # position of x_k free
        if k < N:
            S = sets[k - 1]
            if S is box_set:                                          # speed limit only
                Z = zono.intersection(Z, box_set, select(ix(k)[2:]))
            else:                                                     # turning (+ min speed)
                Z = zono.intersection(Z, S, select(np.r_[ix(k)[2:], iu(k)]))
    if TL_REST:                                                       # v_N = 0 (adds no factors)
        Z = zono.intersection(Z, zono.Point(np.zeros(2)), select(ix(N)[2:]))
    if turning:                                                      # the applied input u_0
        Z = zono.intersection(Z, allowed_u0(x0[2:]), select(iu(0)))
    return Z


def turning_excess(z, v0):
    """Largest violation of the exact turning constraint by plan z, as lateral
    acceleration over the limit, max_k (|a_n,k| - k s_k^2) [m/s^2], over the pairs
    (v_k, u_k), k = 0..TURN_M-1 (v_0 measured; the steps the constrained solve
    restricts). <= 0 means the plan satisfies it."""
    V = np.vstack([v0, z[:nx * N].reshape(N, nx)[:TURN_M - 1, 2:]])  # v_0 .. v_{M-1}
    A = z[nx * N:].reshape(N, nu)[:TURN_M]                            # u_0 .. u_{M-1}
    s = np.hypot(V[:, 0], V[:, 1])
    cross = np.abs(V[:, 0] * A[:, 1] - V[:, 1] * A[:, 0])           # |v x a| = s |a_n|
    moving = s > 1e-9                                                 # at s = 0 it holds
    excess = np.zeros(len(s))
    excess[moving] = cross[moving] / s[moving] - turn.k * s[moving] ** 2
    return float(excess.max())


def steering_angles(V, A):
    """phi_k [deg] from tan(phi) = L (xiDot etaDDot - etaDot xiDDot) / |v|^3 (0 at rest)."""
    s = np.hypot(V[:, 0], V[:, 1])
    cross = V[:, 0] * A[:, 1] - V[:, 1] * A[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        phi = np.degrees(np.arctan(turn.L * cross / s ** 3))
    return np.where(s > 1e-9, phi, 0.0)


def speed_shortfall(z, k_ms):
    """Largest amount by which |v_k| falls below S_MIN in plan z, over the bounded steps
    k = k_ms..TURN_M-1 [m/s]. <= 0 means the plan meets the minimum speed."""
    if not MIN_SPEED_ON or k_ms >= TURN_M:
        return -np.inf
    V = z[:nx * N].reshape(N, nx)[k_ms - 1:TURN_M - 1, 2:]            # v_{k_ms} .. v_{M-1}
    return float((S_MIN - np.hypot(V[:, 0], V[:, 1])).max())


_SEL_V = sp.csc_matrix(np.hstack([np.eye(2), np.zeros((2, 2))]))     # [v; a] -> v


def allowed_u0(v0):
    """Inputs u_0 that satisfy the turning constraint at the measured velocity v0:
    the slice of valid_ops at v = v0, projected onto a. v0 is clipped to the velocity
    box so that a measurement just outside it cannot make the slice empty."""
    v0 = np.clip(np.asarray(v0, dtype=float), -v_comp_max, v_comp_max)
    S = zono.intersection(valid_ops, zono.Point(v0), _SEL_V)
    return zono.project_onto_dims(S, [2, 3])


def build_cost():
    """P, q-builder for  sum_k (p_k - r_k)'Q(p_k - r_k) + u_k'R u_k  (MATLAB's stage cost)
    plus the terminal cost  (p_N - r_N)'Q_N(p_N - r_N).

    MATLAB sums positions of x_0..x_{N-1}; x_0 is fixed, so only x_1..x_{N-1}
    enter here. ref[:, k] is the reference for stage k (column 0 belongs to x_0,
    column N to the terminal state x_N).
    """
    P = sp.lil_matrix((nz, nz))
    for k in range(1, N):
        p = ix(k)[:2]
        P[np.ix_(p, p)] = 2 * Q
    pN = ix(N)[:2]
    P[np.ix_(pN, pN)] = 2 * Q_N                                       # terminal cost
    for k in range(N):
        P[np.ix_(iu(k), iu(k))] = 2 * R
    P = sp.csc_matrix(P)

    def q_of(ref):
        q = np.zeros(nz)
        for k in range(1, N):
            q[ix(k)[:2]] = -2 * Q @ ref[:, k]
        q[pN] = -2 * Q_N @ ref[:, N]                                  # terminal cost
        return q
    return P, q_of


def shift_warm_start(v, nGc_old, lay_old, Z, lay_new):
    """Shift an ADMM vector [continuous; binary] over the factors of a previous MPC set
    (nGc_old continuous factors, layout lay_old) one MPC step forward, onto Z (layout
    lay_new). Inputs u_1..u_{N-1} move to u_0..u_{N-2}, and step k+1's blocks move to
    step k where the sizes agree; the rest keeps the old values when the sizes match,
    else 0."""
    v = np.asarray(v, dtype=float).ravel()
    nGc, nGb = Z.get_nGc(), Z.get_nGb()
    same = v.size == nGc + nGb and nGc_old == nGc
    vc, vb = v[nu * N:nGc_old], v[nGc_old:]
    U = v[:nu * N].reshape(N, nu)
    cont = shift_factors(vc, lay_old, lay_new, nGc - nu * N, 'c', np.nan)
    binr = shift_factors(vb, lay_old, lay_new, nGb, 'b', np.nan)
    out = np.r_[np.vstack([U[1:], U[-1:]]).ravel(), cont, binr]
    keep = v if same else np.zeros(nGc + nGb)
    return np.where(np.isnan(out), keep, out)


def solver_output():
    """Hide Gurobi's license banner, which OutputFlag = 0 does not suppress."""
    return _quiet_stdout() if SOLVER == 'gurobi' else nullcontext()


def shift_plan(z):
    """MIP start for the next step: shift trajectory z one step forward, repeat the last input."""
    X = z[:nx * N].reshape(N, nx)
    U = z[nx * N:].reshape(N, nu)
    X = np.vstack([X[1:], Ad @ X[-1] + Bd @ U[-1]])
    U = np.vstack([U[1:], U[-1:]])
    return np.r_[X.ravel(), U.ravel()]


def make_solver_settings():
    if SOLVER == 'gurobi':
        # ZonoOpt settings stay the default for anything else that solves (e.g. plotting);
        # the MPC itself is solved by GurobiDirect so time-limited solves keep the incumbent.
        s = zono.GurobiSettings()
        s.OutputFlag = 0
        for key, val in SOLVER_TOL.get(SOLVER, {}).items():
            if hasattr(s, key):
                setattr(s, key, val)
        with solver_output():
            zono.set_default_solver_settings(s)
        from main.sim.grb_direct import GurobiDirect
        params = dict(SOLVER_TOL.get('gurobi', {}))
        extend = total = None
        if GUROBI_STOP == 'hybrid':
            params['MIPGap'] = float(GUROBI_TIME_GAP)
            params['TimeLimit'] = float(GUROBI_TIME_LIMIT)
            extend = {'MIPGap': float(GUROBI_GAP), 'TimeLimit': None}   # None = no limit
            total = GUROBI_MAX_TIME                                     # caps phase 2
            cap = f', best found at {GUROBI_MAX_TIME} s' if GUROBI_MAX_TIME is not None else ''
            name = (f'gurobi direct (gap {100 * GUROBI_TIME_GAP:g} % within {GUROBI_TIME_LIMIT} s, '
                    f'else first within {100 * GUROBI_GAP:g} %{cap})')
        elif GUROBI_STOP == 'time':
            params['MIPGap'] = float(GUROBI_TIME_GAP)
            if GUROBI_TIME_LIMIT is not None:
                params['TimeLimit'] = float(GUROBI_TIME_LIMIT)
            name = f'gurobi direct (time limit {GUROBI_TIME_LIMIT} s)'
        elif GUROBI_STOP == 'gap':
            params['MIPGap'] = float(GUROBI_GAP)
            params.pop('TimeLimit', None)
            name = f'gurobi direct (stop at gap {100 * GUROBI_GAP:g} %)'
        else:
            raise ValueError(f"GUROBI_STOP must be 'hybrid', 'time' or 'gap', not {GUROBI_STOP!r}")
        return GurobiDirect(params, extend, total_time=total), name
    elif SOLVER == 'admm_fp':
        s = zono.OptSettings()
        s.n_threads_bnb = 0                    # feasibility pump only
        s.n_threads_admm_fp = 4
        name = 'zonoopt ADMM-FP'
    elif SOLVER == 'bnb':
        s = zono.OptSettings()
        s.n_threads_admm_fp = 0                # branch and bound only
        # Keep n_threads_bnb at 4: with 16 threads the B&B never found a feasible
        # point in 90 s, while 2-8 threads solve the N=5 problem in 0.1-0.3 s.
        s.n_threads_bnb = 4
        name = 'zonoopt ADMM-BnB'
    elif SOLVER == 'scip':
        # SCIP called directly, same stopping rule and values as the Gurobi run
        from main.sim.scip_direct import ScipDirect
        if GUROBI_STOP == 'hybrid':
            stop = (GUROBI_TIME_GAP, GUROBI_TIME_LIMIT, GUROBI_GAP, GUROBI_MAX_TIME)
            cap = f', best found at {GUROBI_MAX_TIME} s' if GUROBI_MAX_TIME is not None else ''
            name = (f'scip direct (gap {100 * GUROBI_TIME_GAP:g} % within {GUROBI_TIME_LIMIT} s, '
                    f'else first within {100 * GUROBI_GAP:g} %{cap})')
        elif GUROBI_STOP == 'time':
            stop = (GUROBI_TIME_GAP, GUROBI_TIME_LIMIT, np.inf, GUROBI_TIME_LIMIT)
            name = f'scip direct (time limit {GUROBI_TIME_LIMIT} s)'
        elif GUROBI_STOP == 'gap':
            stop = (GUROBI_GAP, 0.0, GUROBI_GAP, None)
            name = f'scip direct (stop at gap {100 * GUROBI_GAP:g} %)'
        else:
            raise ValueError(f"GUROBI_STOP must be 'hybrid', 'time' or 'gap', not {GUROBI_STOP!r}")
        return ScipDirect(*stop, emphasis=SCIP_EMPHASIS, params=SOLVER_TOL.get('scip', {})), name
    else:
        raise ValueError(f"SOLVER must be one of {SOLVERS}, not {SOLVER!r}")
    for key, val in SOLVER_TOL.get(SOLVER, {}).items():
        setattr(s, key, val)
    with solver_output():
        zono.set_default_solver_settings(s)
    return s, name


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
def simulate():
    x_init = np.r_[start_point, 0, 0]
    t0 = time.perf_counter()
    Z_mpc = build_mpc_set(x_init)
    P, q_of = build_cost()
    settings, solver_name = make_solver_settings()
    use_ws = WARM_START
    if useTurningConstraint:
        if TURN_INNER:
            kind = f'inner, exact above {S_MIN:.3f} m/s'
        else:
            kind = f'outer, tol {TURN_TOL} m/s^2, worst error {turn_info["worst_error"]:.3f}'
        print(f'turning set ({kind}): {turn_info["n_sec"]} sectors x {turn_info["n_seg"]} '
              f'segments, nGb={turn_info["nGb"]}, nGc={turn_info["nGc"]}, nC={turn_info["nC"]}; '
              f'on (v_k, u_k) for k < {TURN_M}', flush=True)
        if MIN_SPEED_ON:
            print(f'minimum speed: |v_k| >= {S_MIN:.3f} m/s for k = 1..{TURN_M - 1} (from step '
                  f'{min_speed_start(x_init[2:])} at the start)', flush=True)
    else:
        print('turning constraint: OFF (obstacle avoidance + speed limit only)', flush=True)
    if useMinSpeed and not useTurningConstraint:
        print('minimum speed: OFF (needs useTurningConstraint)', flush=True)
    print(f'MPC set: n={Z_mpc.get_n()}, nGc={Z_mpc.get_nGc()}, nGb={Z_mpc.get_nGb()}, '
          f'nC={Z_mpc.get_nC()}  (built in {time.perf_counter() - t0:.3f} s, solver: {solver_name}, '
          f'warm start: {use_ws})', flush=True)

    N_sim = int(sim_dur / dt)
    r = np.tile(goal_point[:, None], (1, N_sim + N))                 # reference preview

    x_sim = np.zeros((nx, N_sim + 1))
    x_sim[:, 0] = x_init
    u_sim = np.zeros((nu, N_sim))
    sol_times = np.zeros(N_sim)
    gaps = np.full(N_sim, np.nan)                                     # optimality gap of the plan used
    used_constrained = np.zeros(N_sim)                                # 1 if the plan came from the constrained solve
    set_size = np.full((N_sim, 3), np.nan)                            # nGc, nGb, nC of the set the plan came from
    sizes0 = [('mpc_set_start', Z_mpc)]                               # problem size at x_init, as printed
    if useTurningConstraint and SCREEN_UNCONSTRAINED:
        sizes0.append(('mpc_set_start_unconstrained', build_mpc_set(x_init, turning=False)))
    sizes0 = [(name, dict(n=Z.get_n(), nGc=Z.get_nGc(), nGb=Z.get_nGb(), nC=Z.get_nC()))
              for name, Z in sizes0]
    prev_sol = {}                                                     # last ZonoOpt solve per set layout
    prev_z, prev_age = None, 0                                        # last successful plan, steps since
    n_fail = 0                                                        # steps where the solver failed
    screen = useTurningConstraint and SCREEN_UNCONSTRAINED
    n_kept = 0                                                        # steps that kept the unconstrained plan
    if screen:
        print(f'screening: unconstrained solve first, kept if the turning excess is '
              f'<= {TURN_CHECK_TOL:g} m/s^2', flush=True)
    phase = 0                                                         # TL: index of the region to reach next
    n_steps = N_sim                                                   # steps actually simulated
    if useTLproblem:
        rest = 'off (minimum speed on)' if TL_TERMINAL_REST and not TL_REST else TL_REST
        print(f'TL problem: visit {len(tl_regions)} regions in order, terminal rest: {rest}',
              flush=True)

    prev_xb = {}                                                      # Gurobi/SCIP: last binaries per turning flag

    def solve(Zk, q, start, turning, x0, it):
        """One MPC solve over Zk (built from x0 at iteration it). Returns (z, ok, note, gap):
        gap is the relative optimality gap of the returned plan (nan if none, or for the
        ZonoOpt solvers, which do not report one)."""
        lay = factor_layout(x0, turning)
        if SOLVER in DIRECT_SOLVERS:                                  # grb_direct / scip_direct
            start_xb = None
            last = prev_xb.get(turning)
            if GUROBI_BIN_START and use_ws and start is not None and last is not None:
                xb, lay_old, it_old = last
                for _ in range(it - it_old):                          # one shift per step since
                    xb = shift_factors(xb, lay_old, lay, Zk.get_nGb(), 'b', np.nan)
                    lay_old = lay
                start_xb = xb
            try:
                res = settings.solve(Zk, P, q, start=start, start_xb=start_xb)
            except RuntimeError as e:
                return None, False, f'  [{e}]', np.nan
            z, ok = res['z'], res['z'] is not None
            if ok and res.get('xb') is not None:
                prev_xb[turning] = (res['xb'], lay, it)
            ext = ', past time limit' if res.get('extended') else ''
            if res.get('capped'):
                ext = f', stopped at the {GUROBI_MAX_TIME} s cap'
                if ok and res['gap'] > GUROBI_GAP:
                    ext += ', over GUROBI_GAP'
            if ok and res['status'] != grb_direct.OPTIMAL:
                note = f'  [{res["status_name"]}: best found, gap {100 * res["gap"]:.1f}%{ext}]'
            elif ok:
                note = f'  [gap {100 * res["gap"]:.1f}%{ext}]'
            else:
                note = f'  [{res["status_name"]}, no feasible point]'
            return z, ok, note, (float(res['gap']) if ok else np.nan)
        ws = zono.WarmStartParams()
        # keyed by layout: below S_MIN the first steps use valid_ops, so the size changes
        key = (turning, Zk.get_nGc(), Zk.get_nGb())
        last = prev_sol.get(key)
        if use_ws and last is not None:
            sol_old, lay_old = last
            ws.z = shift_warm_start(sol_old.z, key[1], lay_old, Zk, lay)
            ws.u = shift_warm_start(sol_old.u, key[1], lay_old, Zk, lay)
        sol = zono.OptSolution()
        try:
            with solver_output():
                z = Zk.optimize_over(P, q, settings=settings, solution=sol, warm_start_params=ws)
            ok = (not sol.infeasible) and sol.converged
        except RuntimeError:
            z, ok = None, False
        if ok:
            prev_sol[key] = (sol, lay)
        return z, ok, '', np.nan

    for i in range(N_sim):
        x0 = x_sim[:, i]
        if useTLproblem:                                              # centre of the current region
            ref = np.tile(tl_centers[phase][:, None], (1, N + 1))
        else:
            ref = r[:, i:i + N + 1]                                   # stages 0..N
        q = q_of(ref)
        print(f'iter {i + 1:3d}/{N_sim}: solving...', end='', flush=True)
        tic = time.perf_counter()
        start = None                                                  # Gurobi / SCIP MIP start
        if SOLVER in DIRECT_SOLVERS:
            if prev_z is None and np.allclose(x0[2:], 0) and not MIN_SPEED_ON:
                start = np.r_[np.tile(x0, N), np.zeros(nu * N)]        # at rest: stay put, u = 0
            elif use_ws and prev_z is not None:
                start = prev_z
                for _ in range(prev_age + 1):                         # last plan, moved to now
                    start = shift_plan(start)
        need_constrained = True
        if screen:                                                    # unconstrained first
            Zk = build_mpc_set(x0, turning=False)
            z, ok, note, gap = solve(Zk, q, start, False, x0, i)
            if ok:
                zu = np.asarray(z).ravel()
                excess = turning_excess(zu, x0[2:])
                short = speed_shortfall(zu, min_speed_start(x0[2:]))
                if excess <= TURN_CHECK_TOL and short <= 0:
                    need_constrained = False
                    n_kept += 1
                    note += '  [unconstrained plan kept]'
                elif excess > TURN_CHECK_TOL:
                    why = f'unconstrained plan over the turning limit by {excess:.3f} m/s^2'
                else:
                    why = f'unconstrained plan under the minimum speed by {short:.3f} m/s'
            else:
                why = 'unconstrained solve failed'
        if need_constrained:
            Zk = Z_mpc if i == 0 else build_mpc_set(x0)               # same structure, new x0
            z, ok, note, gap = solve(Zk, q, start, useTurningConstraint, x0, i)
            used_constrained[i] = float(useTurningConstraint)
            if screen:
                note += f'  [constrained: {why}]'
        sol_times[i] = time.perf_counter() - tic
        print(f' solve time {sol_times[i]:8.3f} s{note}', flush=True)
        if ok:
            gaps[i] = gap
            set_size[i] = Zk.get_nGc(), Zk.get_nGb(), Zk.get_nC()
            prev_z, prev_age = np.asarray(z).ravel().copy(), 0
            u = prev_z[iu(0)]
        else:
            why = 'failed'
            n_fail += 1
            prev_age += 1
            if FALLBACK_PREV_PLAN and prev_z is not None and prev_age < N:
                u = prev_z[iu(prev_age)]
                act = f'applying u_{prev_age} of last plan'
            else:
                u = np.zeros(nu)
                act = 'applying u = 0'
            print(f'  WARNING: Solver {why}; {act}. x0=[{x0[0]:.3f}, {x0[1]:.3f}]', flush=True)
        u_sim[:, i] = u
        x_sim[:, i + 1] = Ad @ x0 + Bd @ u
        if useTLproblem and in_region(x_sim[:2, i + 1], tl_regions[phase]):
            print(f'  TL: region {phase + 1}/{len(tl_regions)} reached', flush=True)
            if phase == len(tl_regions) - 1:                          # final goal: done
                n_steps = i + 1
                phase += 1                                            # = regions reached
                break
            phase += 1

    if n_steps < N_sim:                                               # TL stopped at the final goal
        x_sim, u_sim, sol_times = x_sim[:, :n_steps + 1], u_sim[:, :n_steps], sol_times[:n_steps]
        gaps, used_constrained = gaps[:n_steps], used_constrained[:n_steps]
        set_size = set_size[:n_steps]
    elif useTLproblem:
        print(f'TL problem: only {phase} of {len(tl_regions)} regions reached in {sim_dur} s')
    print(f'mean / max solve time: {sol_times.mean() * 1e3:.1f} / {sol_times.max() * 1e3:.1f} ms')
    phi = steering_angles(x_sim[2:, :-1].T, u_sim.T)                 # applied (v_k, u_k)
    s = np.hypot(x_sim[2, :-1], x_sim[3, :-1])
    fast = s >= S_MIN if S_MIN > 0 else s > 1e-9
    print(f'applied steering angle: max |phi| = {np.abs(phi).max():.1f} deg (limit {delta_max_deg:g}), '
          f'{np.sum(np.abs(phi) > delta_max_deg + 1e-6)} / {len(phi)} steps over; '
          f'at |v| >= {S_MIN:.3f} m/s: max {np.abs(phi[fast]).max() if fast.any() else 0:.1f} deg')
    if screen:
        print(f'unconstrained plan kept on {n_kept} / {n_steps} steps; '
              f'constrained solve on {n_steps - n_kept}')
    info = dict(sol_times=sol_times, gaps=gaps, used_constrained=used_constrained,
                set_size=set_size, sizes0=sizes0,
                n_fail=n_fail, n_kept=n_kept, n_steps=n_steps, n_steps_max=N_sim,
                tl_regions_reached=phase if useTLproblem else None)
    return x_sim, u_sim, sol_times, n_fail, info


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def run_tag():
    """Run settings for file names: e.g. 'N10_dt0p25_constrained' ('.' in dt becomes 'p')."""
    kind = 'constrained' if useTurningConstraint else 'unconstrained'
    return f'N{N}_dt{dt:g}_{kind}'.replace('.', 'p')


def run_style():
    """Trajectory color and legend label for this run's turning-constraint setting."""
    return ('m', 'Constrained Sim') if useTurningConstraint else ('b', 'Unconstrained Sim')


def draw_map(ax):
    """Draw the free-space partition, obstacles, goal and TL regions on ax, and set the
    axes up. Returns the legend handles and labels for the goal, buffer and obstacles:
    the obstacles as enforced by the MPC (red, "Buffer") and the same obstacles shrunk by
    OBS_BUFFER (grey, "Obstacle"), which the path between samples cannot reach."""
    from matplotlib.patches import Polygon
    from scipy.spatial import ConvexHull

    for Pc in fs_pieces:                                              # HM partition
        ax.add_patch(Polygon(Pc, closed=True, facecolor='none', edgecolor='0.8', lw=0.8))
    for V in obs_verts:
        Vt = V.T[ConvexHull(V.T).vertices]
        ax.add_patch(Polygon(Vt, closed=True, facecolor='r', alpha=0.2, edgecolor='r'))
    for Vi in obs_inner:                                              # after the red ones
        if Vi is not None:
            ax.add_patch(Polygon(Vi, closed=True, facecolor='grey', edgecolor='grey'))
    buf_handle = Polygon([[0, 0]], facecolor='r', alpha=0.2, edgecolor='r')
    obs_handle = Polygon([[0, 0]], facecolor='grey', edgecolor='grey')
    with solver_output():                                             # plot may solve
        zono.plot(goal_zono, ax=ax, color='g', alpha=0.8)
    goal_handle = Polygon([[0, 0]], facecolor='g', alpha=0.8)

    if useTLproblem:                                                  # waypoint regions g_1, g_2 (+ final goal g_3)
        for j, B in enumerate(tl_regions):
            if j < len(tl_regions) - 1:
                corners = np.c_[B[0, [0, 1, 1, 0]], B[1, [0, 0, 1, 1]]]
                ax.add_patch(Polygon(corners, closed=True, facecolor='g', alpha=0.2 + 0.3 * j))
            if j == 1:                                                # g_2: left of the box (trajectories pass above it)
                ax.text(B[0, 0] - 0.08, tl_centers[j][1], f'$g_{j + 1}$', fontsize=13,
                        ha='right', va='center')
            else:
                ax.text(tl_centers[j][0] - 0.08, B[1, 1] + 0.15, f'$g_{j + 1}$', fontsize=13)

    ax.set_xlim(0, map_width-0.8)
    ax.set_ylim(0, map_height)
    ax.set_aspect('equal')
    ax.set_xlabel(r'x-pos. ($\xi$) [m]', fontsize=13)
    ax.set_ylabel(r'y-pos. ($\eta$) [m]', fontsize=13)
    ax.tick_params(labelsize=13)
    return [goal_handle, buf_handle, obs_handle], ['Goal', 'Buffer', 'Obstacle']


def final_step_of(x_sim):
    """Last column of x_sim to plot: the first step in the goal (single-goal problem),
    else the end of the run (TL stops at the final goal by itself)."""
    in_goal = np.where(np.all(np.abs(x_sim[:2] - goal_point[:, None]) <= goal_tolerance, axis=0))[0]
    return in_goal[0] if in_goal.size and not useTLproblem else x_sim.shape[1] - 1


def plot_results(x_sim):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    handles, labels = draw_map(ax)
    color, label = run_style()
    final_step = final_step_of(x_sim)
    sim_line, = ax.plot(x_sim[0, 1:final_step + 1], x_sim[1, 1:final_step + 1], '-o',
                        color=color, mfc=color, ms=4, lw=2)
    start = ax.scatter(x_sim[0, 0], x_sim[1, 0], s=30, c='r', zorder=5)

    horizon = 'Full-Mission' if N > 50 else 'Sub-Mission'
    turning = 'ON' if useTurningConstraint else 'OFF'
    ax.set_title(f'{horizon} Horizon: $N$ = {N}, $\\Delta t$ = {dt:g} s, '
                 f'turning constraint {turning}')
    # Legend sits just above the title: offset its anchor from the axes top by the
    # title's height (measured in inches, so it holds when tight_layout resizes the axes).
    fig.canvas.draw()
    title_box = ax.title.get_window_extent()
    axes_top = ax.get_window_extent().y1
    lift = (title_box.y1 - axes_top) / fig.dpi + 0.05                 # inches above the axes
    from matplotlib.transforms import ScaledTranslation
    anchor = ax.transAxes + ScaledTranslation(0, lift, fig.dpi_scale_trans)
    ax.legend(handles + [start, sim_line], labels + ['Start', label],
              ncol=4, frameon=False, fontsize=14, loc='lower center',
              bbox_to_anchor=(0.5, 1.0), bbox_transform=anchor)
    fig.tight_layout()
    plt.show(block=False)                                             # shown while we ask below
    plt.pause(0.1)                                                    # let the window draw first
    return fig


def run_settings():
    """(name, value) of every flag and limit that can change a run's result."""
    names = ['LAYOUT', 'useTLproblem', 'TL_TERMINAL_REST', 'TL_REST',
             'N', 'dt', 'sim_dur', 'delta_max_deg', 'v_comp_max', 'u_comp_max',
             'useTurningConstraint', 'TURN_APPROX', 'TURN_N_SEC', 'TURN_N_SEG', 'TURN_TOL',
             'TURN_HORIZON', 'TURN_M', 'SCREEN_UNCONSTRAINED', 'TURN_CHECK_TOL',
             'useMinSpeed', 'MIN_SPEED_ON', 'S_MIN_MARGIN', 'S_MIN',
             'map_width', 'map_height', 'goal_tolerance', 'start_point', 'goal_point',
             'Q', 'R', 'Q_N', 'SOLVER', 'SOLVER_TOL', 'SCIP_EMPHASIS', 'WARM_START', 'GUROBI_BIN_START',
             'GUROBI_STOP', 'GUROBI_TIME_LIMIT', 'GUROBI_TIME_GAP', 'GUROBI_GAP',
             'GUROBI_MAX_TIME', 'FALLBACK_PREV_PLAN']
    g = globals()
    out = [(n, g[n]) for n in names]
    out += [('turn.L', turn.L), ('turn.k', turn.k)]
    if useTLproblem:
        out.append(('tl_regions', tl_regions))
    if turn_info is not None:
        out += [(f'turn_info.{key}', turn_info[key]) for key in ('n_sec', 'n_seg', 'nGb', 'nGc', 'nC')]
    return out


def _fmt(v):
    """One-line text of a setting (arrays and matrices without line breaks)."""
    if isinstance(v, np.ndarray):
        return repr(np.round(v, 10).tolist())
    if isinstance(v, (list, tuple)) and any(isinstance(e, np.ndarray) for e in v):
        return '[' + ', '.join(_fmt(e) for e in v) + ']'
    if isinstance(v, (float, np.floating)):
        return f'{float(v):.10g}'
    return repr(v)


def result_metadata(info):
    """Comment lines for the results file: run summary (solve time and gap totals and
    averages) and every setting from run_settings()."""
    t, gap = info['sol_times'], info['gaps']
    has_gap = np.isfinite(gap)
    lines = ['Run summary',
             f'steps = {info["n_steps"]} (of at most {info["n_steps_max"]})',
             f'solver_failures = {info["n_fail"]}',
             f'steps_unconstrained_plan_kept = {info["n_kept"]}']
    if info['tl_regions_reached'] is not None:
        lines.append(f'tl_regions_reached = {info["tl_regions_reached"]} of {len(tl_regions)}')
    lines += [f'solve_time_total = {t.sum():.6g} s',
              f'solve_time_mean = {t.mean():.6g} s',
              f'solve_time_max = {t.max():.6g} s',
              f'gap_steps_reported = {int(has_gap.sum())}']
    if has_gap.any():
        lines += [f'gap_total = {gap[has_gap].sum():.6g}',
                  f'gap_mean = {gap[has_gap].mean():.6g}',
                  f'gap_max = {gap[has_gap].max():.6g}']
    else:
        lines.append(f'gap_total = gap_mean = nan (solver {SOLVER!r} does not report a gap)')
    lines += ['', 'Problem size (hybrid zonotope of the MPC problem: n = dimension of z,',
              'nGc / nGb = continuous / binary factors, nC = equality constraints)']
    lines += [f'{name}: ' + ', '.join(f'{k} = {v}' for k, v in d.items())
              for name, d in info['sizes0']]
    if turn_info is not None:
        lines.append('turning_set: ' + ', '.join(f'{k} = {turn_info[k]}' for k in ('nGc', 'nGb', 'nC'))
                     + f' (one copy per step k < {TURN_M})')
    sz = info['set_size']
    solved = np.isfinite(sz[:, 0])
    if solved.any():
        for j, name in enumerate(('nGc', 'nGb', 'nC')):
            col = sz[solved, j]
            lines.append(f'{name}_per_step: min = {int(col.min())}, max = {int(col.max())}, '
                         f'mean = {col.mean():.6g}')
    lines += ['', 'Settings']
    lines += [f'{n} = {_fmt(v)}' for n, v in run_settings()]
    lines += ['', 'Columns: solve_time [s] is the wall time of step k (both solves when screening);',
              'gap is the relative optimality gap (fraction, not %) of the plan applied at step k',
              '(nan: failed step or no gap reported); constrained_solve is 1 if that plan came',
              'from the turning-constrained solve, 0 if from the unconstrained one;',
              'nGc, nGb, nC are the size of the set that plan was solved over (nan: failed step).']
    return lines


def result_columns(info):
    """Per-step columns for the results file, after the inputs."""
    sz = info['set_size']
    return {'solve_time': info['sol_times'], 'gap': info['gaps'],
            'constrained_solve': info['used_constrained'],
            'nGc': sz[:, 0], 'nGb': sz[:, 1], 'nC': sz[:, 2]}


def ask_save(x_sim, u_sim, fig, info):
    """After a successful run, offer to save the figure (PDF) and the state/input data (text)."""
    try:
        answer = input('Save figure and data? [y/N] ').strip().lower()
    except EOFError:                                                  # no terminal to ask
        return
    if answer in ('y', 'yes'):
        from main.sim.figData_save import save_all             # never overwrites: ..._1, ..._2, ...
        for p in save_all(x_sim, u_sim, dt, fig, basename=f'result_{run_tag()}', sep='_',
                          extra_cols=result_columns(info), meta=result_metadata(info)):
            print('saved', p)


def parse_args(argv=None):
    """Command-line options. --solver overrides SOLVER (the MPC solver for this run)."""
    import argparse
    p = argparse.ArgumentParser(description='Closed-loop hybrid-zonotope MPC simulation.')
    p.add_argument('--no-plot', action='store_true', help='skip the figures')
    p.add_argument('--solver', choices=SOLVERS, default=SOLVER,
                   help="MPC solver: 'gurobi' (Gurobi, needs a license), 'scip' (open-source "
                        "SCIP, pip install pyscipopt), 'admm_fp' / 'bnb' (ZonoOpt's own ADMM "
                        f"feasibility pump / branch-and-bound). Default: {SOLVER!r}")
    return p.parse_args(argv)


if __name__ == '__main__':
    args = parse_args()
    SOLVER = args.solver                                              # read by the solver functions
    x_sim, u_sim, sol_times, n_fail, info = simulate()
    fig = None if args.no_plot else plot_results(x_sim)
    if n_fail == 0:
        ask_save(x_sim, u_sim, fig, info)
    else:
        print(f'Solver failed on {n_fail} step(s); not offering to save.')
    if fig is not None:
        import matplotlib.pyplot as plt
        plt.show()                                                    # keep the window open
